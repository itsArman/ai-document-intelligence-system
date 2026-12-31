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
import threading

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


# --- Performance mode (lightweight default for office PCs) -----------------
# light:    2 workers, 1 OCR at a time, 1600px OCR cap, 2 Bangla passes
# balanced: 3 workers, 2 OCR at a time (page-wise parallel), 2000px cap
# max:      4 workers, 4 OCR at a time, 2400px cap, 4 Bangla passes (old)
# OCR is the heavy part (ONNX + OpenCV variants + Tesseract subprocesses);
# running 4 at once peaked >1.4 GB RSS in profiling, while the ONNX engine
# is already multithreaded internally, so serialising OCR loses little
# throughput and cuts peak memory several-fold. Light formats (PDF/sheets)
# still process in parallel on the other workers.
PERFORMANCE_MODE = os.getenv("PERFORMANCE_MODE", "balanced").lower()
if PERFORMANCE_MODE not in ("light", "balanced", "max"):
    PERFORMANCE_MODE = "balanced"
_PRESETS = {
    "light": {
        "workers": 2,
        "ocr_concurrency": 1,
        "ocr_max_px": 1600,
        "bangla_passes": 2,
        "onnx_threads": 2,
    },
    "balanced": {
        "workers": 3,
        "ocr_concurrency": 2,
        "ocr_max_px": 2000,
        "bangla_passes": 2,
        "onnx_threads": 1,
    },
    "max": {
        "workers": 4,
        "ocr_concurrency": 4,
        "ocr_max_px": 2400,
        "bangla_passes": 4,
        "onnx_threads": -1,
    },
}
PRESET = _PRESETS[PERFORMANCE_MODE]
OCR_CONCURRENCY = max(1, int(os.getenv("OCR_CONCURRENCY", str(PRESET["ocr_concurrency"]))))
_ocr_semaphore = threading.BoundedSemaphore(OCR_CONCURRENCY)


def performance_info() -> dict:
    return {
        "performance_mode": PERFORMANCE_MODE,
        "ocr_concurrency": OCR_CONCURRENCY,
        "ocr_max_px": PRESET["ocr_max_px"],
        "ocr_engine_loaded": _rapidocr_engine is not None,
    }


_rapidocr_engine = None
_rapidocr_failed = False
_rapidocr_lock = threading.Lock()


def _get_rapidocr():
    """Lazy singleton: RapidOCR (ONNX) ships its models in the pip package.

    Double-checked locking: concurrent cold-start workers must not each
    build an engine (BUG-10 race)."""
    global _rapidocr_engine, _rapidocr_failed
    if _rapidocr_engine is not None or _rapidocr_failed:
        return _rapidocr_engine
    with _rapidocr_lock:
        if _rapidocr_engine is not None or _rapidocr_failed:
            return _rapidocr_engine
        try:
            from rapidocr_onnxruntime import RapidOCR

            threads = PRESET["onnx_threads"]
            _rapidocr_engine = (
                RapidOCR(intra_op_num_threads=threads, inter_op_num_threads=1)
                if threads > 0
                else RapidOCR()
            )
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
    """Which OCR engine will run. Does NOT load it: the engine (and its
    ~150 MB of ONNX sessions) loads lazily on the first image, so idle
    startup/health stays light."""
    import importlib.util

    if _rapidocr_engine is not None or importlib.util.find_spec("rapidocr_onnxruntime"):
        return "rapidocr-onnxruntime"
    if tesseract_cmd() is not None:
        return "tesseract"
    return None


def ocr_available() -> bool:
    """True if any OCR engine is usable on this host."""
    return ocr_engine_name() is not None


def _rapidocr_boxes(engine, img) -> list[dict]:
    """RapidOCR word/line boxes with positions (for Bangla/English merge)."""
    import numpy as np

    result, _elapse = engine(np.array(img.convert("RGB")))
    boxes = []
    for box, text, conf in result or []:
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        boxes.append(
            {
                "x": min(xs),
                "y": min(ys),
                "w": max(max(xs) - min(xs), 1),
                "h": max(max(ys) - min(ys), 1),
                "yc": (min(ys) + max(ys)) / 2,
                "text": text,
                "conf": float(conf),
                "src": "rapid",
            }
        )
    return boxes


def _boxes_to_text(boxes: list[dict]) -> str:
    boxes = sorted(boxes, key=lambda b: (b["yc"], b["x"]))
    lines = []
    for b in boxes:
        if lines and abs(b["yc"] - lines[-1][0]["yc"]) <= 0.5 * max(b["h"], lines[-1][0]["h"]):
            lines[-1].append(b)
        else:
            lines.append([b])
    return "\n".join(
        " ".join(b["text"] for b in sorted(line, key=lambda b: b["x"])) for line in lines
    )


def _rapidocr_run(engine, img) -> tuple[str, float]:
    """OCR one PIL image; return (reading-order text, mean box confidence)."""
    boxes = _rapidocr_boxes(engine, img)
    if not boxes:
        return "", 0.0
    return _boxes_to_text(boxes), sum(b["conf"] for b in boxes) / len(boxes)


def _tess_env() -> dict:
    env = dict(os.environ)
    prefix = tessdata_dir()
    if prefix:
        env["TESSDATA_PREFIX"] = prefix
    return env


def _tesseract_run(img, lang: str, psm: int = 6, tsv: bool = False) -> str:
    cmd = tesseract_cmd()
    if not cmd:
        raise ProcessingError("OCR_UNAVAILABLE: tesseract not found")
    path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            path = f.name
        img.save(path)  # if save fails, finally still removes the temp file
        args = [cmd, path, "stdout", "--psm", str(psm), "-l", lang]
        if tsv:
            # -c instead of the "tsv" config file: project tessdata has no
            # configs/ dir, so the config name would silently do nothing.
            args += ["-c", "tessedit_create_tsv=1"]
        out = subprocess.run(args, capture_output=True, text=True, timeout=120, env=_tess_env())
        if out.returncode != 0:
            raise ProcessingError(f"OCR_FAILED: {out.stderr.strip()[:200]}")
        return out.stdout
    finally:
        if path:
            try:
                os.unlink(path)
            except OSError:
                pass


def _tesseract_text(img, lang: str | None = None, psm: int = 6) -> str:
    if lang is None:
        lang = os.getenv("OCR_LANG", "ben+eng" if bangla_ocr_available() else "eng")
    return _tesseract_run(img, lang, psm=psm)


def _tesseract_boxes(img, lang: str = "ben+eng", psm: int = 6, scale: float = 1.0) -> list[dict]:
    """Tesseract word boxes (TSV), coordinates divided by ``scale`` so they
    align with the original image / RapidOCR boxes."""
    import csv as _csv

    raw = _tesseract_run(img, lang, psm=psm, tsv=True)
    boxes = []
    for row in _csv.DictReader(io.StringIO(raw), delimiter="\t", quoting=_csv.QUOTE_NONE):
        try:
            if int(row.get("level") or 0) != 5:
                continue
            conf = float(row.get("conf") or -1)
            text = (row.get("text") or "").strip()
            if conf < 0 or not text:
                continue
            x, y = float(row["left"]) / scale, float(row["top"]) / scale
            w, h = float(row["width"]) / scale, float(row["height"]) / scale
        except (TypeError, ValueError, KeyError):
            continue
        boxes.append(
            {
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "yc": y + h / 2,
                "text": text,
                "conf": conf / 100.0,
                "src": "tess",
            }
        )
    return boxes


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
    "পরিমাণ",
    "খরচ",
    "ট্রানজেকশন",
    "সময়",
    "প্রাপক",
    "রিচার্জ",
    "charge",
    "transaction",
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
    # Bangla script credit: a ben+eng pass that actually reads the Bangla
    # labels must beat an English pass that drops them entirely.
    score += min(len(re.findall(r"[\u0980-\u09FF]", text)) * 0.25, 25.0)
    # Garbage penalty: CJK tokens are RapidOCR misreading Bangla glyphs.
    score -= min(len(re.findall(r"[\u4e00-\u9fff]", text)) * 3.0, 24.0)
    try:
        from .extraction import extract_invoice

        result = extract_invoice(text, use_llm=False)  # scoring: never call the LLM (BUG-01)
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
    cv2.setNumThreads(2)
    gray = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    if max(clahe.shape) < 1200:  # upscale small scans only; cap by max dim
        clahe = cv2.resize(clahe, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(clahe, (0, 0), 3)
    yield "enhanced_clahe_sharpen", _to_pil(cv2.addWeighted(clahe, 1.8, blur, -0.8, 0))
    deskewed = _deskew(gray)
    if deskewed is not None:
        yield "deskew", _to_pil(deskewed)
    # Rotations before the expensive threshold/denoise variants: a rotated
    # scan is common and cheap to fix; fastNlMeansDenoising is the single
    # most expensive variant and is now tried last.
    for angle in (90, 270, 180):
        yield f"rotate_{angle}", rgb.rotate(angle, expand=True, fillcolor="white")
    thr = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 12
    )
    if max(thr.shape) < 1200:
        thr = cv2.resize(thr, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    yield "adaptive_threshold", _to_pil(thr)
    den = cv2.fastNlMeansDenoising(gray, None, 18, 7, 21)
    blur2 = cv2.GaussianBlur(den, (0, 0), 3)
    yield "denoise_sharpen", _to_pil(cv2.addWeighted(den, 1.6, blur2, -0.6, 0))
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

        r = extract_invoice(text, use_llm=False)  # scoring: never call the LLM (BUG-01)
        return all(
            r.get(f) is not None
            for f in ("invoice_number", "invoice_date", "supplier_name", "total")
        )
    except Exception:
        return False


def _has_bangla(text: str) -> bool:
    return bool(re.search(r"[\u0980-\u09FF]", text))


def _merge_boxes(rapid: list[dict], tess: list[dict]) -> str:
    """Merge RapidOCR (English/numbers) + Tesseract ben+eng by position.

    Not winner-take-all: Bangla stays Bangla in its place, English/numbers
    stay English in theirs, original reading order preserved. Per line
    cluster, Bangla tokens come from the ben pass; Latin/digit tokens use
    the cleaner reading (RapidOCR when confident); overlapping readings
    are deduped, never duplicated.
    """
    clusters: list[list[dict]] = []
    for b in sorted(rapid + tess, key=lambda b: (b["yc"], b["x"])):
        if clusters and abs(b["yc"] - clusters[-1][0]["yc"]) <= 0.6 * max(
            b["h"], clusters[-1][0]["h"]
        ):
            clusters[-1].append(b)
        else:
            clusters.append([b])
    lines = []
    for cluster in clusters:
        tess_toks = sorted((b for b in cluster if b["src"] == "tess"), key=lambda b: b["x"])
        rapid_toks = sorted((b for b in cluster if b["src"] == "rapid"), key=lambda b: b["x"])

        def overlaps(a, b):
            lo, hi = max(a["x"], b["x"]), min(a["x"] + a["w"], b["x"] + b["w"])
            return hi - lo > 0.3 * min(a["w"], b["w"])

        if any(_has_bangla(b["text"]) for b in tess_toks):
            chosen = []
            for tok in tess_toks:
                text = tok["text"]
                if not _has_bangla(text):
                    match = next((r for r in rapid_toks if overlaps(r, tok)), None)
                    if (
                        match
                        and match["conf"] >= 0.75
                        and " " not in match["text"].strip()  # word, not a whole line
                        and match["w"] <= 1.8 * tok["w"]
                        and not re.search(r"[\u4e00-\u9fff]", match["text"])
                        and re.search(r"[A-Za-z0-9]", match["text"])
                    ):
                        text = match["text"]
                chosen.append({**tok, "text": text})
            # Rapid tokens with no Tesseract counterpart (e.g. a phone/id
            # the ben pass missed) join the line in position order.
            for r in rapid_toks:
                if (
                    not any(overlaps(r, t) for t in tess_toks)
                    and re.search(r"\d", r["text"])
                    and not re.search(r"[\u4e00-\u9fff]", r["text"])
                ):
                    chosen.append(r)
            toks = sorted(chosen, key=lambda b: b["x"])
        else:
            toks = rapid_toks or tess_toks
            toks = [t for t in toks if not re.fullmatch(r"[\u4e00-\u9fff]+", t["text"])]
        # Dedupe overlapping identical readings.
        deduped = []
        for t in toks:
            if any(t["text"] == d["text"] and overlaps(t, d) for d in deduped):
                continue
            deduped.append(t)
        line = " ".join(t["text"] for t in deduped).strip()
        if not line:
            continue
        if len(line) <= 1 and all(t["conf"] < 0.8 for t in deduped):
            continue  # stray glyph from a coloured header/icon
        # ৳ misreads glued to amounts on Bangla-labelled lines -> ৳.
        if _has_bangla(line):
            line = re.sub(r"(?<=\s)[$tTচ](?=\d)", "৳", line)
            line = re.sub(r"(?<![0-9০-৯])৮(?=[0-9])", "৳", line)
        lines.append(line)
    return "\n".join(lines)


def _union_boxes(box_lists: list[list[dict]]) -> list[dict]:
    """Union of Tesseract variant boxes: overlapping readings keep the
    highest-confidence one, so a header only one variant reads survives
    alongside the cleanest amount another variant reads."""
    kept: list[dict] = []
    for boxes in box_lists:
        for b in boxes:
            if b["conf"] < 0.3:
                continue
            dup = None
            for k in kept:
                lo = max(b["x"], k["x"])
                hi = min(b["x"] + b["w"], k["x"] + k["w"])
                if hi - lo > 0.5 * min(b["w"], k["w"]) and abs(b["yc"] - k["yc"]) <= 0.6 * max(
                    b["h"], k["h"]
                ):
                    dup = k
                    break
            if dup is None:
                kept.append(b)
            elif b["conf"] > dup["conf"]:
                kept[kept.index(dup)] = b
    return kept


def _tesseract_variants(img):
    """(name, image, psm, scale) ben+eng passes for screenshots/scans.

    Coloured/gradient UI backgrounds (recharge screenshots) need the
    grayscale+upscale+autocontrast variant with psm 4 to read white
    header text and label/value rows; plain scans read best at psm 6.
    """
    from PIL import Image, ImageOps

    yield "bangla_tesseract", img, 6, 1.0
    scale = 2.0 if max(img.size) < 1600 else 1.0
    big = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
    gray = ImageOps.autocontrast(ImageOps.grayscale(big))
    yield "bangla_tesseract_gray_psm4", gray, 4, scale
    if PRESET["bangla_passes"] > 2:  # max mode: the two extra passes
        yield "bangla_tesseract_psm4", img, 4, 1.0
        yield "bangla_tesseract_gray_psm6", gray, 6, scale


def _pass_summary(passes) -> dict:
    """OCR pass counts only (PERF-02): a 1,000-page job must not copy a
    1,000-entry ocr_passes list into every child record."""
    summary: dict[str, int] = {}
    for name in passes or []:
        key = str(name) if name else "unknown"
        summary[key] = summary.get(key, 0) + 1
    return summary


def _ocr_image_inner(data: bytes, progress_cb=None) -> tuple[str, dict]:
    """OCR an image; multi-frame TIFFs OCR *every* frame (page markers).

    Frames beyond MAX_TIFF_FRAMES are not silently dropped: the metadata
    flags ``frames_truncated`` so the record goes to manual review.
    """
    from PIL import Image

    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        frames = getattr(img, "n_frames", 1)
    except Exception as e:
        raise ProcessingError(f"CORRUPTED_IMAGE: {e}") from e
    if frames <= 1:
        return _ocr_pil_inner(img)
    cap_frames = _env_int("MAX_TIFF_FRAMES", 50)
    texts, failed, passes, engines = [], [], [], []
    for i in range(min(frames, cap_frames)):
        try:
            img.seek(i)
            frame = img.copy()
            text, meta = _ocr_pil_inner(frame)
            passes.append(meta.get("ocr_pass"))
            if meta.get("ocr_engine") and meta["ocr_engine"] not in engines:
                engines.append(meta["ocr_engine"])
        except Exception as e:  # one bad frame must not lose the others
            log.warning("TIFF frame %d OCR failed: %s", i + 1, e)
            text, failed = "", failed + [i + 1]
        texts.append(f"[Page {i + 1}]\n{text.strip()}")
        if progress_cb:
            progress_cb(
                {
                    "pages_done": i + 1,
                    "pages_total": frames,
                    "failed_pages": list(failed),
                    "stage": "ocr_frames",
                }
            )
    meta = {
        # Actual engine(s) that ran per frame (BUG-12), not hardcoded.
        "ocr_engine": "+".join(engines) if engines else ocr_engine_name(),
        "ocr_engines": engines,
        "ocr_pass": "multi_frame_tiff",
        "ocr_pass_summary": _pass_summary(passes),
        "ocr_passes_tried": len(passes),
        "frames": frames,
        "pages": frames,
        "pages_done": min(frames, cap_frames),
        "pages_total": frames,
        "failed_pages": failed,
        "frames_truncated": frames > cap_frames,
    }
    return "\n".join(texts), meta


def _ocr_pil_inner(img) -> tuple[str, dict]:
    """Multi-pass OCR of one PIL image; (best text, metadata)."""
    if img.mode not in ("L", "RGB"):
        img = img.convert("RGB")
    cap = PRESET["ocr_max_px"]
    if max(img.size) > cap:  # very large scans: cap OCR cost, keep legibility
        scale = cap / max(img.size)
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
    # Bangla/English merge: RapidOCR is English/Chinese and drops Bangla
    # labels; Tesseract ben+eng reads Bangla but mangles some Latin/digits.
    # When the English result is not clearly acceptable (or OCR_LANG=ben),
    # run ben+eng variants and merge by position — Bangla in its place,
    # English/numbers in theirs. Clean English invoices keep the fast path.
    force_bn = "ben" in os.getenv("OCR_LANG", "")
    if bangla_ocr_available() and (force_bn or not _ocr_acceptable(best_text, best_score)):
        try:
            rapid_boxes = _rapidocr_boxes(engine, img)
            bn_best_text, bn_best_score, bn_best_pass = "", -1e9, None
            variant_boxes = []
            for name, variant, psm, scale in _tesseract_variants(img):
                boxes = _tesseract_boxes(variant, lang="ben+eng", psm=psm, scale=scale)
                variant_boxes.append(boxes)
                text = _boxes_to_text(boxes)
                score = _ocr_score(text, 0.85)
                tried += 1
                log.debug("Bangla pass %s score=%.1f chars=%d", name, score, len(text))
                if score > bn_best_score:
                    bn_best_text, bn_best_score, bn_best_pass = text, score, name
            # Merge the union of variants with RapidOCR: the grayscale/psm4
            # pass reads the coloured header the plain pass misses, and the
            # plain pass reads amounts cleaner — both survive, in place.
            merged = _merge_boxes(rapid_boxes, _union_boxes(variant_boxes))
            merged_score = _ocr_score(merged, 0.9)
            candidates = [
                (merged_score, merged, "rapidocr+tesseract-ben+eng-merged", "bangla_english_merge"),
                (bn_best_score, bn_best_text, "tesseract-ben+eng", bn_best_pass),
                (best_score, best_text, "rapidocr-onnxruntime", best_pass),
            ]
            # Prefer the merged layout when it carries real Bangla and is
            # within a small margin of the best single-engine score.
            if _has_bangla(merged) and merged_score >= max(c[0] for c in candidates) - 5:
                chosen = candidates[0]
            else:
                chosen = max(candidates, key=lambda c: c[0])
            if chosen[1].strip():
                return chosen[1], {
                    "ocr_engine": chosen[2],
                    "ocr_pass": chosen[3],
                    "ocr_passes_tried": tried,
                    "ocr_score": round(chosen[0], 1),
                    "ocr_confidence": None,
                }
        except Exception as e:
            log.warning("Bangla OCR merge failed: %s", e)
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


def _ocr_image(data: bytes, progress_cb=None) -> tuple[str, dict]:
    """OCR under the mode's concurrency cap (see PERFORMANCE_MODE).

    Multi-frame TIFFs release the semaphore between frames via the inner
    per-frame calls only when called through process_document_parts; here
    the whole image is one unit of OCR work.
    """
    with _ocr_semaphore:
        return _ocr_image_inner(data, progress_cb=progress_cb)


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


def process_pdf(
    data: bytes = b"", progress_cb=None, cached_pages=None, page_cb=None, source_path=None
) -> tuple[str, dict]:
    """Digital text page-by-page; scanned pages OCR in parallel, streamed.

    Page OCR concurrency is bounded by PERFORMANCE_MODE (OCR_CONCURRENCY:
    light 1 / balanced 2 / max 4). Pages are rendered one at a time and
    handed to the OCR pool with a bounded number in flight
    (2 x OCR_CONCURRENCY rendered PNGs at most), so a 1000-page scanned
    PDF never holds every rendered page in RAM at once — the previous
    render-all-first version peaked >2.5 GB RSS and was OOM-killed at
    page 30/1000 on a shared 6 GB host (see
    evaluation/scanned_pdf_report.json). Rendering overlaps OCR.
    ``progress_cb`` receives pages_done/pages_total/failed_pages as each
    page finishes. ``cached_pages`` ({page_no: text}) resumes a previous
    run: cached pages are reused and only missing/failed pages are OCR'd
    again; ``page_cb(page_no, text)`` persists each finished page so a
    crash/restart can resume. ``source_path`` opens the PDF by path
    (pymupdf.open(path), streamed from disk) instead of from bytes.
    """
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    import pymupdf

    try:
        # Path open streams from disk; bytes are the fallback (PERF-02).
        doc = (
            pymupdf.open(source_path) if source_path else pymupdf.open(stream=data, filetype="pdf")
        )
    except Exception as e:
        raise ProcessingError(f"CORRUPTED_PDF: {e}") from e
    try:
        if doc.needs_pass:
            raise ProcessingError("ENCRYPTED_PDF: password-protected PDF is not supported")
        total_pages = doc.page_count
        cached_pages = cached_pages or {}
        pages_text: list[str] = [""] * total_pages
        failed_pages: list[int] = []
        ocr_passes: list = []
        ocr_pages = 0
        done = 0

        def report_progress() -> None:
            if progress_cb:
                progress_cb(
                    {
                        "pages_done": done,
                        "pages_total": total_pages,
                        "failed_pages": sorted(failed_pages),
                        "stage": "ocr_pages",
                    }
                )

        def finish_page(i: int, persist: bool = True) -> None:
            nonlocal done
            if persist and page_cb and pages_text[i].strip():
                page_cb(i + 1, pages_text[i])
            done += 1
            report_progress()

        workers = max(1, OCR_CONCURRENCY)
        max_in_flight = workers * 2  # rendered PNGs held at once, hard bound
        report_progress()
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="pageocr") as pool:
            in_flight: dict = {}  # future -> page index

            def collect(futures) -> None:
                for fut in futures:
                    i = in_flight.pop(fut)
                    try:
                        ocr_text, meta = fut.result()
                        if len(ocr_text.strip()) > len(pages_text[i]):
                            pages_text[i] = ocr_text.strip()
                        ocr_passes.append(meta.get("ocr_pass"))
                        if not pages_text[i].strip():
                            failed_pages.append(i + 1)
                    except Exception as e:
                        log.warning("scanned page %d OCR failed: %s", i + 1, e)
                        failed_pages.append(i + 1)
                    finish_page(i)

            for i, page in enumerate(doc):
                if i + 1 in cached_pages:
                    pages_text[i] = cached_pages[i + 1]
                    finish_page(i, persist=False)
                    continue
                text = page.get_text().strip()
                if len(text) >= 20:
                    pages_text[i] = text
                    finish_page(i)
                    continue
                # Scanned page: render -> submit -> release our reference.
                # Block on the oldest completions when the bound is reached
                # so rendering never runs ahead of OCR into memory.
                while len(in_flight) >= max_in_flight:
                    finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                    collect(finished)
                pages_text[i] = text
                ocr_pages += 1
                png = page.get_pixmap(dpi=220).tobytes("png")
                in_flight[pool.submit(_ocr_image, png)] = i
                del png
            while in_flight:
                finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                collect(finished)
        text = "\n".join(
            f"[Page {i + 1}]\n{t}" if total_pages > 1 else t for i, t in enumerate(pages_text)
        )
        return text, {
            "pages": total_pages,
            "ocr_pages": ocr_pages,
            "ocr_pass_summary": _pass_summary(ocr_passes),
            "ocr_passes_tried": len(ocr_passes),
            "pages_done": total_pages,
            "pages_total": total_pages,
            "failed_pages": sorted(failed_pages),
            "resumed_pages": len(cached_pages),
            "page_texts": pages_text,
            "method": "pdf",
        }
    finally:
        doc.close()


_SHEET_NAME_WORDS = ("description", "item", "product", "particulars", "বিবরণ", "পণ্যের নাম", "পণ্য")
_SHEET_COL_WORDS = {
    "quantity": ("quantity", "qty", "পরিমাণ", "সংখ্যা"),
    "unit_price": ("unit price", "price", "rate", "দর", "একক মূল্য", "মূল্য"),
    "amount": ("amount", "total", "মোট", "টাকা"),
}


def _sheet_item_header(cells: list[str]):
    """(name_col, {col: kind}) if the row is an item-table header.

    Structured rows keep their column meaning here instead of being
    flattened to "Name: qty" label lines that lose the item name.
    """
    name_col, cols = None, {}
    for i, cell in enumerate(cells):
        low = re.sub(r"\s+", " ", cell.lower()).strip(" :#")
        if not low:
            continue
        if name_col is None and any(w == low or low.startswith(w + " ") for w in _SHEET_NAME_WORDS):
            name_col = i
            continue
        for kind, words in _SHEET_COL_WORDS.items():
            if kind not in cols.values() and any(
                w == low or low.startswith(w + " ") or low.endswith(" " + w) for w in words
            ):
                cols[i] = kind
                break
    if name_col is not None and len(cols) >= 2:
        return name_col, cols
    return None


def _emit_sheet_item(lines, cells, name_col, item_cols) -> bool:
    """Emit one canonical ``name | qty | price | amount`` line."""
    from .extraction import _num

    name = cells[name_col] if name_col < len(cells) else ""
    if not name or not re.search(r"[A-Za-z\u0980-\u09FF]", name):
        return False
    if re.match(
        r"(?i)^(sub\s*total|grand\s*total|total|tax|vat|discount|shipping|"
        r"উপমোট|সর্বমোট|মোট|ভ্যাট|ছাড়)\b",
        name,
    ):
        return False
    vals = {}
    for idx, kind in item_cols.items():
        # NEW-BUG-04: quantity/unit_price keep 4 places, amount 2.
        places = 4 if kind in ("quantity", "unit_price") else 2
        vals[kind] = _num(cells[idx], places) if idx < len(cells) else None
    if vals.get("amount") is None and vals.get("quantity") and vals.get("unit_price"):
        vals["amount"] = _num(vals["quantity"] * vals["unit_price"])
    if vals.get("amount") is None:
        return False

    def fmt(v, places):
        if v is None:
            return "-"
        return f"{v:.{places}f}".rstrip("0").rstrip(".") or "0"

    lines.append(
        f"{name} | {fmt(vals.get('quantity'), 4)} | "
        f"{fmt(vals.get('unit_price'), 4)} | {fmt(vals.get('amount'), 2)}"
    )
    return True


def _cell_str(value) -> str:
    """Spreadsheet cell -> text, preserving dates/numbers readably."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return ""
        return str(int(value)) if value.is_integer() and abs(value) < 1e15 else repr(value)
    # datetime/date/time from openpyxl/xlrd
    if hasattr(value, "year") and hasattr(value, "isoformat"):
        text = value.isoformat(sep=" ") if hasattr(value, "hour") else value.isoformat()
        return text[:-9] if text.endswith(" 00:00:00") else text
    if hasattr(value, "hour") and hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _decode_csv(data: bytes) -> tuple[str, str]:
    """CSV bytes -> (text, encoding): utf-8-sig, then UTF-16 (BOM or NUL
    pattern), then latin-1. Excel's UTF-16 export must not quarantine."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16"), "utf-16"
    if data.startswith(b"\xef\xbb\xbf"):
        return data.decode("utf-8-sig"), "utf-8-sig"
    sample = data[:4096]
    if b"\x00" in sample:
        even_zeros = sum(1 for i in range(0, len(sample), 2) if sample[i] == 0)
        odd_zeros = sum(1 for i in range(1, len(sample), 2) if sample[i] == 0)
        pairs = max(len(sample) // 2, 1)
        # UTF-16LE ASCII text: NULs on odd bytes; BE: NULs on even bytes.
        if odd_zeros > pairs * 0.3 and even_zeros < pairs * 0.05:
            return data.decode("utf-16-le"), "utf-16-le"
        if even_zeros > pairs * 0.3 and odd_zeros < pairs * 0.05:
            return data.decode("utf-16-be"), "utf-16-be"
    try:
        return data.decode("utf-8-sig"), "utf-8-sig"
    except UnicodeDecodeError:
        return data.decode("latin-1"), "latin-1"


def _csv_delimiter(text: str) -> str:
    """Sniff , ; tab | — European Excel exports use ; with comma decimals."""

    lines = [ln for ln in text.splitlines()[:50] if ln.strip()]
    if not lines:
        return ","
    # Score by lines split (not raw count): pipe-separated line-item rows
    # inside a comma CSV must not hijack the delimiter (csv.Sniffer did,
    # leaving "Label,value" rows unsplit and fields null). Tie-break
    # prefers comma, then semicolon/tab, pipe last.
    scores = {d: sum(1 for ln in lines if d in ln) for d in ",;\t|"}
    best = max(",;\t|", key=lambda d: scores[d])
    return best if scores[best] else ","


def _check_sheet_caps(sheet_count: int, rows: int, cols: int) -> None:
    if sheet_count > _env_int("MAX_SHEETS", 50):
        raise QuarantineError("QUARANTINED_SPREADSHEET_TOO_LARGE: too many sheets")
    if cols > _env_int("MAX_SHEET_COLUMNS", 256):
        raise QuarantineError("QUARANTINED_SPREADSHEET_TOO_LARGE: too many columns")
    if rows > _env_int("MAX_SHEET_ROWS", 200000):
        raise QuarantineError("QUARANTINED_SPREADSHEET_TOO_LARGE: too many rows")


def _load_csv(data: bytes) -> tuple[dict, dict]:
    import csv as _csv

    text, encoding = _decode_csv(data)
    delimiter = _csv_delimiter(text)
    rows = []
    max_cols = 0
    for row in _csv.reader(io.StringIO(text, newline=""), delimiter=delimiter):
        max_cols = max(max_cols, len(row))
        _check_sheet_caps(1, len(rows) + 1, max_cols)
        rows.append([str(c).strip() for c in row])
    return {"csv": rows}, {"encoding": encoding, "delimiter": delimiter}


def _load_xlsx(data: bytes) -> tuple[dict, dict]:
    """openpyxl data_only=True: formula cells yield their cached values.
    Hidden sheets are skipped and flagged; merged cells are filled."""
    from openpyxl import load_workbook

    try:
        wb = load_workbook(io.BytesIO(data), data_only=True, read_only=False)
    except Exception as e:
        raise ProcessingError(f"CORRUPTED_SPREADSHEET: {e}") from e
    sheets: dict[str, list[list[str]]] = {}
    hidden: list[str] = []
    merged_filled = 0
    total_rows = 0
    try:
        _check_sheet_caps(len(wb.worksheets), 0, 0)
        for ws in wb.worksheets:
            if ws.sheet_state != "visible":
                hidden.append(ws.title)
                continue
            _check_sheet_caps(0, 0, ws.max_column or 0)
            fill: dict[tuple[int, int], str] = {}
            for rng in ws.merged_cells.ranges:
                value = _cell_str(ws.cell(row=rng.min_row, column=rng.min_col).value).strip()
                if not value:
                    continue
                if (rng.max_row - rng.min_row + 1) * (rng.max_col - rng.min_col + 1) > 1_000_000:
                    raise QuarantineError(
                        "QUARANTINED_SPREADSHEET_TOO_LARGE: merged range too large"
                    )
                for r in range(rng.min_row, rng.max_row + 1):
                    for c in range(rng.min_col, rng.max_col + 1):
                        if (r, c) != (rng.min_row, rng.min_col):
                            fill[(r, c)] = value
            rows = []
            for r_idx, row in enumerate(ws.iter_rows(values_only=True), start=1):
                total_rows += 1
                _check_sheet_caps(0, total_rows, 0)
                cells = []
                for c_idx, value in enumerate(row, start=1):
                    text = _cell_str(value).strip()
                    if not text and (r_idx, c_idx) in fill:
                        text = fill[(r_idx, c_idx)]
                        merged_filled += 1
                    cells.append(text)
                rows.append(cells)
            sheets[ws.title] = rows
    finally:
        wb.close()
    return sheets, {"hidden_sheets": hidden, "merged_cells_filled": merged_filled}


def _load_xls(data: bytes) -> tuple[dict, dict]:
    """Legacy .xls via xlrd: cached formula values, hidden sheets skipped
    and flagged, merged cells filled, date cells as ISO text."""
    import xlrd

    try:
        try:
            book = xlrd.open_workbook(file_contents=data, formatting_info=True)
        except Exception:
            book = xlrd.open_workbook(file_contents=data)
    except Exception as e:
        raise ProcessingError(f"CORRUPTED_SPREADSHEET: {e}") from e
    sheets: dict[str, list[list[str]]] = {}
    hidden: list[str] = []
    merged_filled = 0
    total_rows = 0
    _check_sheet_caps(book.nsheets, 0, 0)
    for idx in range(book.nsheets):
        sh = book.sheet_by_index(idx)
        if getattr(sh, "visibility", 0) != 0:
            hidden.append(sh.name)
            continue
        _check_sheet_caps(0, 0, sh.ncols)
        fill: dict[tuple[int, int], str] = {}
        for rlo, rhi, clo, chi in getattr(sh, "merged_cells", []) or []:
            value = _cell_str(sh.cell_value(rlo, clo)).strip()
            if not value:
                continue
            for r in range(rlo, rhi):
                for c in range(clo, chi):
                    if (r, c) != (rlo, clo):
                        fill[(r, c)] = value
        rows = []
        for r in range(sh.nrows):
            total_rows += 1
            _check_sheet_caps(0, total_rows, 0)
            cells = []
            for c in range(sh.ncols):
                cell = sh.cell(r, c)
                if cell.ctype == xlrd.XL_CELL_DATE:
                    value = xlrd.xldate_as_datetime(cell.value, book.datemode)
                elif cell.ctype in (xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK):
                    value = None
                else:
                    value = cell.value
                text = _cell_str(value).strip()
                if not text and (r, c) in fill:
                    text = fill[(r, c)]
                    merged_filled += 1
                cells.append(text)
            rows.append(cells)
        sheets[sh.name] = rows
    return sheets, {"hidden_sheets": hidden, "merged_cells_filled": merged_filled}


def _load_sheets(data: bytes, ext: str) -> tuple[dict, dict]:
    """Parse a spreadsheet ONCE into {sheet: [[cell, ...], ...]} + meta.
    Callers pass the result on instead of re-parsing (BUG-09 double-parse)."""
    if ext == ".csv":
        return _load_csv(data)
    if ext == ".xlsx":
        return _load_xlsx(data)
    if ext == ".xls":
        return _load_xls(data)
    raise ProcessingError(f"UNSUPPORTED_TYPE: {ext}")


def process_spreadsheet(data: bytes, ext: str, _loaded=None) -> tuple[str, dict]:
    """Parse CSV/XLSX/XLS (visible sheets); label:value rows normalised so
    the same extraction rules apply across PDF, Excel and CSV. Hidden
    sheets are skipped and flagged in meta, never silently read."""
    sheets, sheet_meta = _loaded if _loaded is not None else _load_sheets(data, ext)
    lines, rows = [], 0
    for name, sheet_rows in sheets.items():
        rows += len(sheet_rows)
        lines.append(f"[Sheet: {name}]")
        item_cols = None  # {column index: qty/price/amount} under a header row
        name_col = 0
        for cells in sheet_rows:
            cells = [str(c).strip() for c in cells]
            if not any(cells):
                item_cols = None
                continue
            header = _sheet_item_header(cells)
            if header is not None:
                name_col, item_cols = header
                lines.append(" | ".join(c for c in cells if c))
                continue
            if item_cols is not None and _emit_sheet_item(lines, cells, name_col, item_cols):
                continue
            nonempty = [c for c in cells if c]
            if len(nonempty) > 1 and len(set(nonempty)) == 1:
                # Merged title filled across columns: emit it once.
                lines.append(nonempty[0])
            elif (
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
    meta = {"sheets": list(sheets.keys()), "rows": rows, "method": "spreadsheet", **sheet_meta}
    return "\n".join(lines), meta


class QuarantineError(ProcessingError):
    """Suspicious file: quarantined, never processed (see SECURITY.md)."""


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _guard_xlsx(data: bytes) -> None:
    """ZIP-level guard for .xlsx (it is a zip): zip-bomb ratios, entry
    count/size caps, traversal entry names, macros (vbaProject), external
    links, embedded OLE/ActiveX objects. Header sizes can lie, so after
    the header checks every entry is streamed through the decompressor
    with an actual byte cap (BUG-09); the ZipFile is always closed."""
    import zipfile

    max_entries = _env_int("MAX_XLSX_ENTRIES", 1000)
    max_uncompressed = _env_int("MAX_XLSX_UNCOMPRESSED_MB", 200) * 1024 * 1024
    max_ratio = _env_int("MAX_DECOMPRESSION_RATIO", 100)
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            infos = zf.infolist()
            if len(infos) > max_entries:
                raise QuarantineError(f"QUARANTINED_ZIP_BOMB: {len(infos)} zip entries")
            total_uncompressed = sum(i.file_size for i in infos)
            total_compressed = sum(i.compress_size for i in infos) or 1
            if total_uncompressed > max_uncompressed:
                raise QuarantineError("QUARANTINED_ZIP_BOMB: uncompressed size over cap")
            if (
                total_uncompressed / total_compressed > max_ratio
                and total_uncompressed > 10 * 1024 * 1024
            ):
                raise QuarantineError("QUARANTINED_ZIP_BOMB: decompression ratio over cap")
            for info in infos:
                name = info.filename.replace("\\", "/")
                if name.startswith("/") or ".." in name.split("/"):
                    raise QuarantineError("QUARANTINED_PATH_TRAVERSAL: zip entry escapes archive")
                low = name.lower()
                if "vbaproject" in low or low.endswith((".bin", ".vba")) and "vba" in low:
                    raise QuarantineError("QUARANTINED_MACRO: spreadsheet contains VBA macros")
                if "externallinks/" in low:
                    raise QuarantineError(
                        "QUARANTINED_EXTERNAL_LINK: spreadsheet links outside itself"
                    )
                if "embeddings/" in low or "activex/" in low or "oleobject" in low:
                    raise QuarantineError(
                        "QUARANTINED_EMBEDDED_OBJECT: embedded OLE/ActiveX object"
                    )
                if info.file_size > 1024 * 1024 and info.compress_size:
                    if info.file_size / info.compress_size > max_ratio:
                        raise QuarantineError("QUARANTINED_ZIP_BOMB: entry decompression ratio")
            # Streamed actual-size verification: count real decompressed
            # bytes, aborting the moment the cap is crossed.
            actual_total = 0
            for info in infos:
                if info.is_dir():
                    continue
                actual_entry = 0
                try:
                    with zf.open(info) as entry:
                        while True:
                            chunk = entry.read(1024 * 1024)
                            if not chunk:
                                break
                            actual_entry += len(chunk)
                            actual_total += len(chunk)
                            if actual_total > max_uncompressed:
                                raise QuarantineError(
                                    "QUARANTINED_ZIP_BOMB: streamed uncompressed size over cap"
                                )
                except QuarantineError:
                    raise
                except Exception as e:
                    raise ProcessingError(
                        f"CORRUPTED_SPREADSHEET: unreadable xlsx entry {info.filename} ({e})"
                    ) from e
                if (
                    actual_entry > 1024 * 1024
                    and info.compress_size
                    and actual_entry / info.compress_size > max_ratio
                ):
                    raise QuarantineError("QUARANTINED_ZIP_BOMB: entry decompression ratio")
    except (QuarantineError, ProcessingError):
        raise
    except Exception as e:
        raise ProcessingError(f"CORRUPTED_SPREADSHEET: not a valid xlsx zip ({e})") from e


def _ole_storage_entry(name: str) -> bytes:
    """Exact OLE directory-entry prefix for a storage named ``name``:
    UTF-16LE name in the fixed 64-byte name field (NUL-terminated,
    zero-padded), then cbName and object-type 0x01 (storage). Cell
    text merely mentioning the name never matches this layout."""
    encoded = name.encode("utf-16-le")
    return (
        encoded
        + b"\x00\x00"
        + b"\x00" * (64 - len(encoded) - 2)
        + (len(encoded) + 2).to_bytes(2, "little")
        + b"\x01"
    )


def _guard_xls(data: bytes) -> None:
    """Legacy .xls (OLE): quarantine VBA macro storage (SEC-03).

    Only real macro-storage/stream names match — ``_VBA_PROJECT``
    (incl. ``_VBA_PROJECT_CUR``), the ``PROJECTwm`` / ``__SRP_*``
    project streams, and exact OLE storage entries named ``VBA`` /
    ``Macros``. Bare UTF-16 ``VBA``/``Macros`` substrings are NOT
    markers: a cell reading "VBA Macros training" is benign text,
    not a macro (previous broad markers false-positived on it)."""
    markers = (
        b"_VBA_PROJECT",
        "_VBA_PROJECT".encode("utf-16-le"),
        "PROJECTwm".encode("utf-16-le"),
        "__SRP_".encode("utf-16-le"),
        _ole_storage_entry("VBA"),
        _ole_storage_entry("Macros"),
    )
    for marker in markers:
        if marker in data:
            raise QuarantineError("QUARANTINED_MACRO: legacy spreadsheet contains macros")


def _guard_csv(data: bytes) -> None:
    """UTF-16 CSV (BOM or NUL pattern, Excel's Unicode export) is allowed;
    other NUL-bearing binary claimed as CSV is quarantined."""
    try:
        text, _encoding = _decode_csv(data[:262144])
    except Exception as e:
        raise QuarantineError(f"QUARANTINED_BINARY_CSV: undecodable claimed CSV ({e})") from e
    if "\x00" in text:
        raise QuarantineError("QUARANTINED_BINARY_CSV: NUL bytes in claimed CSV")
    head = text[:4096].lstrip()
    if head[:1] == "<" and "<script" in text[:65536].lower():
        raise QuarantineError("QUARANTINED_SCRIPT_CSV: script markup in claimed CSV")


# Active-content keys in a PDF object dictionary. /OpenAction or /AA
# alone can be a benign view setting; they quarantine only via the
# JavaScript/launch action they point at, which these keys catch.
_PDF_ACTIVE_RE = re.compile(r"/(?:JavaScript|JS|Launch)\b")


def _strip_pdf_strings(text: str) -> str:
    """Remove literal (...) and hex <...> strings and % comments from a
    PDF object dictionary, so benign text mentioning /JavaScript (a
    title, an annotation, page text) is not a false positive, while
    real dictionary keys remain. Also decodes #xx name escapes
    (/J#53 -> /JS) so hex-obfuscated keys cannot hide."""
    out = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == "(":
            depth = 1
            i += 1
            while i < n and depth:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == "(":
                    depth += 1
                elif text[i] == ")":
                    depth -= 1
                i += 1
            out.append("()")
        elif ch == "<" and text[i + 1 : i + 2] == "<":
            out.append("<<")  # dictionary delimiter, not a hex string
            i += 2
        elif ch == "<":
            end = text.find(">", i)
            i = n if end == -1 else end + 1
            out.append("<>")
        elif ch == "%":
            end = text.find("\n", i)
            i = n if end == -1 else end
        else:
            out.append(ch)
            i += 1
    cleaned = "".join(out)
    return re.sub(r"#([0-9A-Fa-f]{2})", lambda m: chr(int(m.group(1), 16)), cleaned)


def _guard_pdf(data: bytes, source_path=None) -> None:
    """PDF guard: page/object caps, JavaScript, launch actions, embedded
    files. Digital text extraction never executes PDF code, but a file
    carrying active content is quarantined rather than trusted.

    Object-level scan (SEC-01): every xref object's dictionary is
    checked with strings stripped — /JS(alert(1)) with no space, hex-
    obfuscated names, and objects inside compressed object streams
    (xref_object decompresses ObjStm members; ObjStm streams are also
    scanned decompressed) are all caught, while benign page/metadata
    text mentioning JavaScript is not. Data appended after the final
    %%EOF is scanned too. The document is always closed.
    """
    import pymupdf

    try:
        doc = (
            pymupdf.open(source_path) if source_path else pymupdf.open(stream=data, filetype="pdf")
        )
    except Exception as e:
        raise ProcessingError(f"CORRUPTED_PDF: {e}") from e
    try:
        if doc.page_count > _env_int("MAX_PDF_PAGES", 5000):
            raise QuarantineError(f"QUARANTINED_PDF_TOO_LARGE: {doc.page_count} pages")
        try:
            xref_len = doc.xref_length()
        except AttributeError:
            xref_len = 0
        if xref_len > _env_int("MAX_PDF_OBJECTS", 200000):
            raise QuarantineError("QUARANTINED_PDF_TOO_LARGE: too many PDF objects")
        if doc.embfile_count() > 0:
            raise QuarantineError("QUARANTINED_EMBEDDED_FILE: PDF carries embedded files")
        for xref in range(1, xref_len):
            try:
                obj = doc.xref_object(xref)
            except Exception:
                continue
            if _PDF_ACTIVE_RE.search(_strip_pdf_strings(obj)):
                raise QuarantineError("QUARANTINED_ACTIVE_PDF: JavaScript/launch action")
            # Decompressed object-stream bodies, scanned the same way.
            if "/ObjStm" in obj:
                try:
                    stream = doc.xref_stream(xref) or b""
                except Exception:
                    stream = b""
                if _PDF_ACTIVE_RE.search(_strip_pdf_strings(stream.decode("latin-1", "ignore"))):
                    raise QuarantineError(
                        "QUARANTINED_ACTIVE_PDF: JavaScript/launch action in object stream"
                    )
        # NEW-BUG-02: run_job passes only the first 64 KB as ``data``
        # (head sniff) for path-opened PDFs, so scanning ``data`` for
        # %%EOF silently skipped the appended-payload check on every
        # PDF > 64 KB. With source_path, read the file's last 64 KB
        # and scan after the final %%EOF found there.
        scan = data or b""
        if source_path:
            try:
                with open(source_path, "rb") as fh:
                    fh.seek(0, os.SEEK_END)
                    fh.seek(max(0, fh.tell() - 65536))
                    scan = fh.read(65536)
            except OSError:
                scan = data or b""  # doc already opened; fall back to head
        if scan:
            eof = scan.rfind(b"%%EOF")
            tail = scan[eof + 5 :] if eof != -1 else b""
            if tail.strip() and _PDF_ACTIVE_RE.search(
                _strip_pdf_strings(tail.decode("latin-1", "ignore"))
            ):
                raise QuarantineError("QUARANTINED_ACTIVE_PDF: active content appended after %%EOF")
    finally:
        doc.close()


def _guard_image(data: bytes) -> None:
    """Image decompression-bomb guard: dimensions checked from the header
    BEFORE pixels are decoded."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = _env_int("MAX_IMAGE_PIXELS", 100_000_000)
    try:
        img = Image.open(io.BytesIO(data))
        width, height = img.size
        frames = getattr(img, "n_frames", 1)
    except Image.DecompressionBombError as e:
        raise QuarantineError(f"QUARANTINED_IMAGE_BOMB: {e}") from e
    except Exception as e:
        raise ProcessingError(f"CORRUPTED_IMAGE: {e}") from e
    if width * height > Image.MAX_IMAGE_PIXELS or max(width, height) > 20000:
        raise QuarantineError(f"QUARANTINED_IMAGE_BOMB: {width}x{height} over pixel cap")
    if frames > _env_int("MAX_IMAGE_FRAMES", 100):
        raise QuarantineError(f"QUARANTINED_IMAGE_BOMB: {frames} frames")


def security_scan(filename: str, data: bytes, source_path=None) -> None:
    """Upload guard: run before any parsing/OCR. Raises QuarantineError
    for suspicious files (status=quarantined, never processed) and
    ProcessingError for corrupt/mismatched files."""
    ext = os.path.splitext(filename)[1].lower()
    _sniff(ext, data)
    if ext == ".xlsx":
        _guard_xlsx(data)
    elif ext == ".xls":
        _guard_xls(data)
    elif ext == ".csv":
        _guard_csv(data)
    elif ext == ".pdf":
        _guard_pdf(data, source_path=source_path)
    elif ext in (".jpg", ".jpeg", ".png", ".tiff", ".tif"):
        _guard_image(data)


def process_document(filename: str, data: bytes, source_path=None) -> tuple[str, dict]:
    """Dispatch by extension (after magic-byte sniffing) to the right pipeline."""
    ext = os.path.splitext(filename)[1].lower()
    if ext not in SUPPORTED:
        raise ProcessingError(f"UNSUPPORTED_TYPE: {ext or filename}")
    if not data and not source_path:
        raise ProcessingError("EMPTY_FILE")
    security_scan(filename, data, source_path=source_path)
    if ext == ".pdf":
        return process_pdf(data, source_path=source_path)
    if ext in (".xlsx", ".xls", ".csv"):
        return process_spreadsheet(data, ext)
    text, meta = _ocr_image(data)
    return text, {"method": "ocr_image", **meta}


# --- Multi-invoice splitting + spreadsheet registers -----------------------
# A file may contain several invoices (3-invoice PDF, register CSV/XLSX
# with one invoice per row, multi-frame TIFF). Each invoice becomes its
# own document record (part_index/part_total, same source file) so nothing
# is silently lost and PDF<->Excel cross-check works per invoice.

_INVOICE_NO_RE = re.compile(
    r"(?im)^[^\n]{0,40}?(?:[il1]nvoice|bill|receipt)\s*(?:no\.?|number|#)\s*[:#]?\s*"
    r"([A-Za-z0-9][A-Za-z0-9\-/]*)"
    r"|(?:ইনভয়েস|চালান|বিল)\s*(?:নম্বর|নং|নাম্বার)?\s*[:#]?\s*([A-Za-z0-9][A-Za-z0-9\-/]*)"
)
_TOTAL_RE = re.compile(
    r"(?im)^\s*(?:grand\s*total|total(?:\s*(?:due|amount|payable))?|amount\s*(?:payable|due)|"
    r"সর্বমোট|মোট(?:\s*টাকা)?|পরিশোধযোগ্য)\s*[:#]?\s*(?:৳|Tk\.?|BDT|\$|USD|€|EUR|£|GBP)?\s*"
    r"[-+]?(?:\d{1,3}(?:[., ]\d{3})+(?:[.,]\d{1,3})?|\d+(?:[.,]\d{1,3})?)"
)
_HEADING_RE = re.compile(r"(?i)^\s*(?:tax\s+)?(?:invoice|bill|receipt|ইনভয়েস|চালান|বিল)\s*$")


def _invoice_numbers_in(text: str) -> list[str]:
    out = []
    for m in _INVOICE_NO_RE.finditer(text or ""):
        num = (m.group(1) or m.group(2) or "").strip()
        if num and num.lower() not in ("date", "number", "no"):
            out.append(num)
    return out


def split_text_into_invoices(text: str) -> list[str]:
    """Split text holding several invoices into one chunk per invoice.

    Boundary evidence: a *different* invoice number after the current
    chunk already has a total. A reference like "Previous Bill No:"
    before any total never splits (the old ``or len(seen) >= 1``
    condition was a tautology that split on any second number). A
    repeated same number (page header on a multi-page single invoice)
    never splits. The boundary backs up to an "Invoice" heading /
    supplier line directly above the new number when present.
    """
    lines = (text or "").splitlines()
    starts: list[int] = []
    seen_numbers: list[str] = []
    chunk_has_total = False
    for i, line in enumerate(lines):
        nums = _invoice_numbers_in(line)
        if nums and seen_numbers and nums[0] not in seen_numbers and chunk_has_total:
            # New invoice starts here; back up over a heading line.
            start = i
            j = i - 1
            while j >= 0 and not lines[j].strip():
                j -= 1
            if j >= 0 and _HEADING_RE.match(lines[j].strip()):
                start = j
            if start > 0:
                starts.append(start)
                seen_numbers = [nums[0]]
                chunk_has_total = False
                continue
        if nums and nums[0] not in seen_numbers:
            seen_numbers.append(nums[0])
        if _TOTAL_RE.search(line):
            chunk_has_total = True
    if not starts:
        return [text]
    chunks, prev = [], 0
    for start in starts:
        chunks.append("\n".join(lines[prev:start]).strip())
        prev = start
    chunks.append("\n".join(lines[prev:]).strip())
    return [c for c in chunks if c]


_REGISTER_COLUMNS = {
    "invoice_number": (
        "invoice number",
        "invoice no",
        "invoice #",
        "invoice",
        "bill no",
        "bill number",
        "receipt no",
        "ইনভয়েস নম্বর",
        "চালান নং",
        "বিল নম্বর",
    ),
    "invoice_date": ("invoice date", "date", "bill date", "তারিখ", "ইনভয়েসের তারিখ"),
    "supplier_name": ("supplier", "supplier name", "vendor", "seller", "সরবরাহকারী", "বিক্রেতা"),
    "customer_name": (
        "customer",
        "customer name",
        "buyer",
        "client",
        "billed to",
        "ক্রেতা",
        "গ্রাহক",
        "প্রাপক",
    ),
    "subtotal": ("subtotal", "sub total", "net amount", "উপমোট", "সাবটোটাল"),
    "tax": ("tax", "vat", "tax amount", "vat amount", "gst", "ভ্যাট", "কর"),
    "total": (
        "total",
        "grand total",
        "amount payable",
        "total amount",
        "amount",
        "সর্বমোট",
        "মোট",
        "মোট টাকা",
        "পরিশোধযোগ্য",
    ),
    "currency": ("currency", "curr", "মুদ্রা"),
    "due_date": ("due date", "পরিশোধের তারিখ"),
    "discount": ("discount", "ছাড়"),
    "shipping_charge": ("shipping", "shipping charge", "delivery charge", "ডেলিভারি চার্জ"),
}
_REGISTER_LABELS = {
    "invoice_number": "Invoice Number",
    "invoice_date": "Date",
    "supplier_name": "Supplier",
    "customer_name": "Customer",
    "subtotal": "Subtotal",
    "tax": "Tax",
    "total": "Total",
    "currency": "Currency",
    "due_date": "Due Date",
    "discount": "Discount",
    "shipping_charge": "Shipping Charge",
}


def _register_header(cells: list[str]) -> dict[int, str] | None:
    """Column mapping if the row is a register header (one invoice/row).

    Requires >=3 mapped columns including invoice_number or
    (date + total), so a single-invoice sheet or an item table
    (description/qty/price/amount) is never mistaken for a register.
    """
    mapping: dict[int, str] = {}
    for i, cell in enumerate(cells):
        low = re.sub(r"\s+", " ", cell.lower()).strip(" :#")
        if not low:
            continue
        for field, words in _REGISTER_COLUMNS.items():
            if field not in mapping.values() and low in words:
                mapping[i] = field
                break
    fields = set(mapping.values())
    if len(mapping) >= 3 and ("invoice_number" in fields or {"invoice_date", "total"} <= fields):
        return mapping
    return None


def _sheet_rows(data: bytes, ext: str):
    """{sheet: [[cell, ...], ...]} — see _load_sheets for the rules."""
    return _load_sheets(data, ext)[0]


def spreadsheet_parts(data: bytes, ext: str, _loaded=None) -> list[dict] | None:
    """Register sheets -> one part per data row; None if not a register.

    The header row is column metadata, never data (the old bug produced
    invoice_number="Date"). Values are copied verbatim; empty cells stay
    absent (null downstream), never invented.
    """
    sheets, sheet_meta = _loaded if _loaded is not None else _load_sheets(data, ext)
    parts: list[dict] = []
    found_register = False
    for name, sheet_rows in sheets.items():
        rows = [[str(c).strip() for c in row] for row in sheet_rows]
        header_idx, mapping = None, None
        for i, cells in enumerate(rows[:10]):  # header may sit under a title row
            mapping = _register_header(cells)
            if mapping:
                header_idx = i
                break
        if mapping is None:
            continue
        found_register = True
        header_cells = rows[header_idx]
        for r in range(header_idx + 1, len(rows)):
            cells = rows[r]
            if not any(cells):
                continue
            first = next((c for c in cells if c), "")
            if re.match(r"(?i)^(grand\s*)?total|সর্বমোট|মোট$", first) and not (
                mapping
                and any(
                    f == "invoice_number" and idx < len(cells) and cells[idx]
                    for idx, f in mapping.items()
                )
            ):
                continue  # register footer total row, not an invoice
            lines = []
            for idx, field in sorted(mapping.items()):
                value = cells[idx] if idx < len(cells) else ""
                if value:
                    lines.append(f"{_REGISTER_LABELS[field]}: {value}")
            for idx, cell in enumerate(cells):  # unmapped columns keep their header
                if idx not in mapping and cell and idx < len(header_cells) and header_cells[idx]:
                    lines.append(f"{header_cells[idx]}: {cell}")
            if lines:
                parts.append(
                    {
                        "text": "\n".join(lines),
                        "meta": {
                            "method": "spreadsheet_register",
                            "sheet": name,
                            "register_row": r + 1,
                            "sheets": [name],
                            **(
                                {"hidden_sheets": sheet_meta["hidden_sheets"]}
                                if sheet_meta.get("hidden_sheets")
                                else {}
                            ),
                        },
                    }
                )
    return parts if found_register and parts else None


def process_document_parts(
    filename: str,
    data: bytes,
    progress_cb=None,
    cached_pages=None,
    page_cb=None,
    source_path=None,
) -> list[dict]:
    """Process a file into one part per invoice it contains.

    Returns [{text, meta}, ...]; single-invoice files return one part.
    Multi-invoice PDFs/images split on repeated invoice-number/total
    blocks; register spreadsheets split per row; multi-frame TIFFs OCR
    all frames then split the same way.
    """
    ext = os.path.splitext(filename)[1].lower()
    if ext not in SUPPORTED:
        raise ProcessingError(f"UNSUPPORTED_TYPE: {ext or filename}")
    if not data and not source_path:
        raise ProcessingError("EMPTY_FILE")
    security_scan(filename, data, source_path=source_path)
    if ext in (".xlsx", ".xls", ".csv"):
        loaded = _load_sheets(data, ext)  # parse once, reuse below (BUG-09)
        parts = spreadsheet_parts(data, ext, _loaded=loaded)
        if parts:
            for i, part in enumerate(parts):
                part["meta"].update(
                    part_index=i + 1, part_total=len(parts), split_reason="register_row"
                )
            return parts
        text, meta = process_spreadsheet(data, ext, _loaded=loaded)
        return [{"text": text, "meta": {**meta, "part_index": 1, "part_total": 1}}]
    if ext == ".pdf":
        text, meta = process_pdf(
            data,
            progress_cb=progress_cb,
            cached_pages=cached_pages,
            page_cb=page_cb,
            source_path=source_path,
        )
        page_texts = meta.pop("page_texts", None)
        # Page-aware split first: group consecutive pages per invoice so a
        # multi-page single invoice stays one record.
        chunks = _split_pages(page_texts) if page_texts else split_text_into_invoices(text)
        return _parts_from_chunks(chunks, meta, "multi_invoice_pdf")
    text, meta = _ocr_image(data, progress_cb=progress_cb)
    chunks = split_text_into_invoices(text)
    parts = _parts_from_chunks(chunks, meta, "multi_invoice_image")
    if len(parts) == 1 and len(_TOTAL_RE.findall(text)) >= 2 and not _invoice_numbers_in(text):
        parts[0]["meta"]["possible_multi_invoice"] = True
    return parts


def _split_pages(page_texts: list[str]) -> list[str]:
    """Group PDF pages into invoices; a page whose invoice number differs
    from the current group's starts a new invoice. Continuation pages
    (no number, or the same number repeated) stay with their invoice."""
    groups: list[list[str]] = []
    group_number: str | None = None
    for text in page_texts:
        nums = _invoice_numbers_in(text)
        # A page may itself hold several invoices.
        chunks = split_text_into_invoices(text)
        if len(chunks) > 1:
            for chunk in chunks:
                groups.append([chunk])
                group_number = (_invoice_numbers_in(chunk) or [group_number])[0]
            continue
        if nums and group_number and nums[0] != group_number and groups:
            groups.append([text])
            group_number = nums[0]
        elif groups and (not nums or nums[0] == group_number or group_number is None):
            groups[-1].append(text)
            if nums:
                group_number = nums[0]
        else:
            groups.append([text])
            group_number = nums[0] if nums else None
    return ["\n".join(g) for g in groups if any(t.strip() for t in g)] or [""]


def _parts_from_chunks(chunks: list[str], meta: dict, reason: str) -> list[dict]:
    # PERF-02: never copy a per-page ocr_passes list into every child;
    # children carry the pass summary counts only.
    base = dict(meta)
    passes = base.pop("ocr_passes", None)
    if passes is not None and "ocr_pass_summary" not in base:
        base["ocr_pass_summary"] = _pass_summary(passes)
        base["ocr_passes_tried"] = len(passes)
    parts = []
    for i, chunk in enumerate(chunks):
        m = dict(base)
        m.update(part_index=i + 1, part_total=len(chunks))
        if len(chunks) > 1:
            m["split_reason"] = reason
        parts.append({"text": chunk, "meta": m})
    return parts
