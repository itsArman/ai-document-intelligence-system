"""Document processing: digital PDF text page-by-page, multi-pass OCR for
scanned/images (clean, skewed, rotated, blurred, noisy, low-contrast scans),
spreadsheet parsing (multi-sheet), corrupted / poor-quality handling.

OCR strategy (professional hardening pass):
  1. Original image first.
  2. Enhanced variant (grayscale + CLAHE contrast + upscale + unsharp mask).
  3. If the best result is still weak, extra variants are tried: adaptive
     threshold, denoise+sharpen, deskew (estimated text angle), 90/180/270
     rotations, and inversion for dark-background scans.
Every pass is scored (extractable invoice fields + keyword hits + OCR
confidence - glued-token penalties) and the best-scoring text wins. The chosen
pass and number of passes tried are recorded in processing metadata.
"""

import io
import logging
import os
import re
import shutil
import subprocess
import tempfile

log = logging.getLogger("docintel.processing")

SUPPORTED = {".pdf", ".jpg", ".jpeg", ".png", ".tiff", ".tif", ".xlsx", ".xls", ".csv"}

_MAGIC = {
    ".pdf": [b"%PDF"],
    ".png": [b"\x89PNG\r\n\x1a\n"],
    ".jpg": [b"\xff\xd8\xff"],
    ".jpeg": [b"\xff\xd8\xff"],
    ".tiff": [b"II*\x00", b"MM\x00*"],
    ".tif": [b"II*\x00", b"MM\x00*"],
    ".xlsx": [b"PK\x03\x04"],
    ".xls": [b"\xd0\xcf\x11\xe0"],
}


class ProcessingError(Exception):
    """Raised with a stable machine-readable code prefix, e.g. CORRUPTED_PDF."""


_rapidocr_engine = None
_rapidocr_failed = False


def _get_rapidocr():
    """Lazy singleton: RapidOCR (ONNX) ships its models in the pip package."""
    global _rapidocr_engine, _rapidocr_failed
    if _rapidocr_engine is not None or _rapidocr_failed:
        return _rapidocr_engine
    try:
        from rapidocr_onnxruntime import RapidOCR

        _rapidocr_engine = RapidOCR()
    except Exception:
        _rapidocr_failed = True
    return _rapidocr_engine


def tesseract_cmd() -> str | None:
    """Locate Tesseract: TESSERACT_CMD env, PATH, or Windows install dirs.

    The winget UB-Mannheim package installs to Program Files and does NOT
    add itself to PATH, so the known locations must be checked explicitly.
    """
    env = os.getenv("TESSERACT_CMD")
    if env and os.path.exists(env):
        return env
    found = shutil.which("tesseract")
    if found:
        return found
    guesses = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    local = os.getenv("LOCALAPPDATA")
    if local:
        guesses.append(os.path.join(local, "Programs", "Tesseract-OCR", "tesseract.exe"))
    for guess in guesses:
        if os.path.exists(guess):
            return guess
    return None


def project_tessdata_dir() -> str:
    """Project-local tessdata (repo root /tessdata) filled by run.py.

    The winget Tesseract ships only eng+osd, and writing ben.traineddata
    into Program Files needs admin — so the launcher downloads ben+eng
    here instead (no admin) and the backend points Tesseract at it.
    """
    return os.path.join(os.path.dirname(__file__), "..", "..", "tessdata")


def tessdata_dir() -> str | None:
    """Tessdata dir to force via TESSDATA_PREFIX, or None for system data.

    A forced prefix hides the system tessdata entirely, so it is only
    used when it contains BOTH ben and eng (the ben+eng pass needs both).
    """
    for cand in (os.getenv("TESSDATA_PREFIX"), project_tessdata_dir()):
        if cand and all(
            os.path.exists(os.path.join(cand, f"{lang}.traineddata")) for lang in ("ben", "eng")
        ):
            return os.path.abspath(cand)
    return None


_tess_langs_cache: set | None = None


def tesseract_langs() -> set:
    global _tess_langs_cache
    if _tess_langs_cache is not None:
        return _tess_langs_cache
    langs = set()
    cmd = tesseract_cmd()
    if cmd:
        try:
            out = subprocess.run(
                [cmd, "--list-langs"], capture_output=True, text=True, timeout=30, env=_tess_env()
            )
            langs = {ln.strip() for ln in out.stdout.splitlines()[1:] if ln.strip()}
        except Exception:
            langs = set()
    _tess_langs_cache = langs
    return langs


def bangla_ocr_available() -> bool:
    """True when Tesseract with the ben (Bangla) traineddata is usable."""
    return "ben" in tesseract_langs()


def bangla_ocr_status() -> dict:
    """Bangla OCR readiness with a machine-readable reason for the UI."""
    if tesseract_cmd() is None:
        return {"available": False, "reason": "tesseract_not_installed"}
    if "ben" not in tesseract_langs():
        return {"available": False, "reason": "ben_data_missing"}
    return {"available": True, "reason": "ready", "tessdata_dir": tessdata_dir()}


def ocr_engine_name() -> str | None:
    """Which OCR engine will actually run (RapidOCR preferred, Tesseract fallback)."""
    if _get_rapidocr() is not None:
        return "rapidocr-onnxruntime"
    if tesseract_cmd() is not None:
        return "tesseract"
    return None


def ocr_available() -> bool:
    """True if any OCR engine is usable on this host."""
    return ocr_engine_name() is not None


def _rapidocr_run(engine, img) -> tuple[str, float]:
    """OCR one PIL image; return (reading-order text, mean box confidence)."""
    import numpy as np

    result, _elapse = engine(np.array(img.convert("RGB")))
    if not result:
        return "", 0.0
    boxes, confs = [], []
    for box, text, conf in result:
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        boxes.append(
            {
                "x": min(xs),
                "yc": (min(ys) + max(ys)) / 2,
                "h": max(max(ys) - min(ys), 1),
                "text": text,
            }
        )
        confs.append(float(conf))
    boxes.sort(key=lambda b: (b["yc"], b["x"]))
    lines = []
    for b in boxes:
        if lines and abs(b["yc"] - lines[-1][0]["yc"]) <= 0.5 * max(b["h"], lines[-1][0]["h"]):
            lines[-1].append(b)
        else:
            lines.append([b])
    text = "\n".join(
        " ".join(b["text"] for b in sorted(line, key=lambda b: b["x"])) for line in lines
    )
    return text, (sum(confs) / len(confs) if confs else 0.0)


def _tess_env() -> dict:
    env = dict(os.environ)
    prefix = tessdata_dir()
    if prefix:
        env["TESSDATA_PREFIX"] = prefix
    return env


def _tesseract_text(img, lang: str | None = None) -> str:
    cmd = tesseract_cmd()
    if not cmd:
        raise ProcessingError("OCR_UNAVAILABLE: tesseract not found")
    if lang is None:
        lang = os.getenv("OCR_LANG", "ben+eng" if bangla_ocr_available() else "eng")
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        img.save(f.name)
        path = f.name
    try:
        out = subprocess.run(
            [cmd, path, "stdout", "--psm", "6", "-l", lang],
            capture_output=True,
            text=True,
            timeout=120,
            env=_tess_env(),
        )
        if out.returncode != 0:
            raise ProcessingError(f"OCR_FAILED: {out.stderr.strip()[:200]}")
        return out.stdout
    finally:
        os.unlink(path)


_KEYWORDS = (
    "invoice",
    "total",
    "subtotal",
    "tax",
    "vat",
    "supplier",
    "vendor",
    "customer",
    "date",
    "currency",
    "amount",
    "bill",
    "ইনভয়েস",
    "সর্বমোট",
    "উপমোট",
    "ভ্যাট",
    "সরবরাহকারী",
    "ক্রেতা",
    "তারিখ",
)


def _ocr_score(text: str, conf: float) -> float:
    """Quality score for one OCR pass (higher is better).

    Rewards extractable invoice fields and keyword hits; penalises glued
    tokens (``DhakaTradersLtd``) — the classic blur/low-res space-loss symptom.
    """
    if not text.strip():
        return -100.0
    low = text.lower()
    score = sum(2.0 for k in _KEYWORDS if k in low)
    score += conf * 5.0 + min(len(text) / 500.0, 1.0)
    try:
        from .extraction import extract_invoice

        result = extract_invoice(text)
        fields = (
            "invoice_number",
            "invoice_date",
            "supplier_name",
            "customer_name",
            "subtotal",
            "tax",
            "total",
            "currency",
        )
        score += 10.0 * sum(1 for f in fields if result.get(f) is not None)
        score += 5.0 if result.get("line_items") else 0.0
        score += 5.0 if len(result.get("line_items") or []) >= 2 else 0.0
        for f in ("supplier_name", "customer_name"):
            v = result.get(f) or ""
            if len(v) > 40 or re.search(r"(?i)invoice|total|currency", v):
                score -= 10.0
        try:
            from .validation import validate

            score -= 5.0 * len(validate(result))
        except Exception:
            pass
    except Exception:
        pass
    score -= min(len(re.findall(r"[a-z][A-Z]", text)) * 3.0, 24.0)
    # Suspicious OCR confusions: "1NV-..." invoice numbers, letter-in-date
    score -= 8.0 * len(re.findall(r"\b1NV[-/]", text))
    score -= 8.0 * len(re.findall(r"\d{4}-\d{1,2}-[\dsS]*[sS]\b", text))
    return score


def _to_pil(arr):
    from PIL import Image

    return Image.fromarray(arr)


def _deskew(gray):
    """Rotate grayscale image by the estimated text skew angle, or None."""
    import cv2

    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(bw)
    if coords is None or len(coords) < 200:
        return None
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle += 90
    elif angle > 45:
        angle -= 90
    if abs(angle) < 0.4 or abs(angle) > 30:
        return None
    h, w = gray.shape
    matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    log.debug("deskew correction angle=%.2f", angle)
    return cv2.warpAffine(gray, matrix, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)


def _variants(img):
    """Yield (name, PIL image) preprocessing variants, cheapest first.

    The caller stops iterating once a pass scores well enough, so expensive
    variants only run for genuinely weak scans.
    """
    import numpy as np
    from PIL import Image

    rgb = img.convert("RGB")
    if max(rgb.size) < 1000:
        scale = 1600 / max(rgb.size)
        yield (
            "original_upscaled",
            rgb.resize((int(rgb.width * scale), int(rgb.height * scale)), Image.LANCZOS),
        )
    else:
        yield "original", rgb
    try:
        import cv2
    except Exception:
        return
    gray = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    if clahe.shape[1] < 1600:
        clahe = cv2.resize(clahe, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(clahe, (0, 0), 3)
    yield "enhanced_clahe_sharpen", _to_pil(cv2.addWeighted(clahe, 1.8, blur, -0.8, 0))
    deskewed = _deskew(gray)
    if deskewed is not None:
        yield "deskew", _to_pil(deskewed)
    thr = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 12
    )
    if thr.shape[1] < 1600:
        thr = cv2.resize(thr, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    yield "adaptive_threshold", _to_pil(thr)
    den = cv2.fastNlMeansDenoising(gray, None, 18, 7, 21)
    blur2 = cv2.GaussianBlur(den, (0, 0), 3)
    yield "denoise_sharpen", _to_pil(cv2.addWeighted(den, 1.6, blur2, -0.6, 0))
    for angle in (90, 270, 180):
        yield f"rotate_{angle}", rgb.rotate(angle, expand=True, fillcolor="white")
    if float(gray.mean()) < 110:
        yield "inverted", _to_pil(255 - gray)


_OCR_ACCEPT_SCORE = 92.0  # clean scans score ~96-100; degraded stay below


def _ocr_acceptable(text: str, score: float) -> bool:
    """Fast-path accept: good score AND all core fields extractable, so a
    rotated scan missing the supplier still gets its rotation passes."""
    if score < _OCR_ACCEPT_SCORE:
        return False
    try:
        from .extraction import extract_invoice

        r = extract_invoice(text)
        return all(
            r.get(f) is not None
            for f in ("invoice_number", "invoice_date", "supplier_name", "total")
        )
    except Exception:
        return False


def _ocr_image(data: bytes) -> tuple[str, dict]:
    """Multi-pass OCR; returns (best text, metadata incl. chosen pass)."""
    from PIL import Image

    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        if getattr(img, "n_frames", 1) > 1:  # multi-frame TIFF: first frame
            img.seek(0)
    except Exception as e:
        raise ProcessingError(f"CORRUPTED_IMAGE: {e}") from e
    if img.mode not in ("L", "RGB"):
        img = img.convert("RGB")
    if max(img.size) > 2400:  # very large scans: cap OCR cost, keep legibility
        scale = 2400 / max(img.size)
        from PIL import Image as _Image

        img = img.resize((int(img.width * scale), int(img.height * scale)), _Image.LANCZOS)
    engine = _get_rapidocr()
    if engine is None:
        if tesseract_cmd() is not None:
            return _tesseract_text(img), {
                "ocr_engine": "tesseract",
                "ocr_pass": "tesseract",
                "ocr_passes_tried": 1,
            }
        raise ProcessingError(
            "OCR_UNAVAILABLE: no OCR engine on this host; "
            "pip install rapidocr-onnxruntime or install tesseract-ocr"
        )
    best_text, best_score, best_pass, best_conf, tried = "", -1e9, None, None, 0
    for name, variant in _variants(img):
        tried += 1
        try:
            text, conf = _rapidocr_run(engine, variant)
        except Exception as e:
            log.warning("OCR pass %s failed: %s", name, e)
            continue
        score = _ocr_score(text, conf)
        log.debug("OCR pass %s score=%.1f conf=%.2f chars=%d", name, score, conf, len(text))
        if score > best_score:
            best_text, best_score, best_pass, best_conf = text, score, name, conf
        if _ocr_acceptable(best_text, best_score):  # fast path: first good pass wins
            break
        if tried >= 2 and best_score < 40 and bangla_ocr_available():
            break  # likely non-English script: go straight to the Bangla pass
    # Bangla pass: RapidOCR is English/Chinese; when its best result is weak
    # (e.g. a Bangla invoice) and Tesseract+ben is available, OCR again with
    # ben+eng and keep whichever text scores higher. OCR_LANG=ben forces it.
    force_bn = "ben" in os.getenv("OCR_LANG", "")
    if bangla_ocr_available() and (force_bn or not _ocr_acceptable(best_text, best_score)):
        try:
            bn_text = _tesseract_text(img, lang="ben+eng")
            bn_score = _ocr_score(bn_text, 0.85)
            tried += 1
            if bn_score > best_score:
                return bn_text, {
                    "ocr_engine": "tesseract-ben+eng",
                    "ocr_pass": "bangla_tesseract",
                    "ocr_passes_tried": tried,
                    "ocr_score": round(bn_score, 1),
                    "ocr_confidence": None,
                }
        except Exception as e:
            log.warning("Bangla OCR pass failed: %s", e)
    if best_pass is None:
        if tesseract_cmd() is not None:
            return _tesseract_text(img), {
                "ocr_engine": "tesseract",
                "ocr_pass": "tesseract_fallback",
                "ocr_passes_tried": tried,
            }
        raise ProcessingError("OCR_FAILED: all OCR passes failed")
    return best_text, {
        "ocr_engine": "rapidocr-onnxruntime",
        "ocr_pass": best_pass,
        "ocr_passes_tried": tried,
        "ocr_score": round(best_score, 1),
        "ocr_confidence": round(best_conf, 4) if best_conf is not None else None,
    }


def ocr_image_bytes(data: bytes) -> str:
    """OCR an image (multi-pass). See module docstring for the strategy."""
    text, _meta = _ocr_image(data)
    return text


def _sniff(ext: str, data: bytes) -> None:
    """Reject files whose magic bytes do not match the claimed extension."""
    sigs = _MAGIC.get(ext)
    if sigs and not any(data.startswith(s) for s in sigs):
        raise ProcessingError(
            f"CORRUPTED_OR_MISMATCHED_FILE: content does not match extension {ext}"
        )


def process_pdf(data: bytes) -> tuple[str, dict]:
    """Digital text page-by-page; scanned pages go through multi-pass OCR."""
    import pymupdf

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as e:
        raise ProcessingError(f"CORRUPTED_PDF: {e}") from e
    if doc.needs_pass:
        raise ProcessingError("ENCRYPTED_PDF: password-protected PDF is not supported")
    pages_text, ocr_pages, ocr_passes = [], 0, []
    for page in doc:  # one page at a time: never render a 1000-page PDF at once
        text = page.get_text().strip()
        if len(text) < 20:
            try:
                pix = page.get_pixmap(dpi=220)
                ocr_text, meta = _ocr_image(pix.tobytes("png"))
                if len(ocr_text.strip()) > len(text):
                    text = ocr_text.strip()
                ocr_pages += 1
                ocr_passes.append(meta.get("ocr_pass"))
            except ProcessingError as e:
                log.warning("scanned page OCR failed: %s", e)
        pages_text.append(text)
    return "\n".join(pages_text), {
        "pages": len(pages_text),
        "ocr_pages": ocr_pages,
        "ocr_passes": ocr_passes,
        "method": "pdf",
    }


def process_spreadsheet(data: bytes, ext: str) -> tuple[str, dict]:
    """Parse CSV/XLSX/XLS (all sheets); label:value rows normalised so the
    same extraction rules apply across PDF, Excel and CSV."""
    import pandas as pd

    try:
        if ext == ".csv":
            sheets = {
                "csv": pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, header=None)
            }
        else:
            sheets = pd.read_excel(
                io.BytesIO(data), sheet_name=None, dtype=str, keep_default_na=False, header=None
            )
    except Exception as e:
        raise ProcessingError(f"CORRUPTED_SPREADSHEET: {e}") from e
    lines, rows = [], 0
    for name, df in sheets.items():
        lines.append(f"[Sheet: {name}]")
        rows += len(df)
        for _, row in df.iterrows():
            cells = [str(c).strip() for c in row.tolist()]
            if not any(cells):
                continue
            if (
                len(cells) >= 2
                and cells[0]
                and cells[1]
                and not cells[0].replace(".", "").replace(",", "").isdigit()
            ):
                lines.append(f"{cells[0]}: {cells[1]}")
                if len(cells) > 2:
                    lines.append(" | ".join(cells))
            else:
                lines.append(" | ".join(cells))
    return "\n".join(lines), {"sheets": list(sheets.keys()), "rows": rows, "method": "spreadsheet"}


def process_document(filename: str, data: bytes) -> tuple[str, dict]:
    """Dispatch by extension (after magic-byte sniffing) to the right pipeline."""
    ext = os.path.splitext(filename)[1].lower()
    if ext not in SUPPORTED:
        raise ProcessingError(f"UNSUPPORTED_TYPE: {ext or filename}")
    if not data:
        raise ProcessingError("EMPTY_FILE")
    _sniff(ext, data)
    if ext == ".pdf":
        return process_pdf(data)
    if ext in (".xlsx", ".xls", ".csv"):
        return process_spreadsheet(data, ext)
    text, meta = _ocr_image(data)
    return text, {"method": "ocr_image", **meta}
