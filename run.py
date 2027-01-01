#!/usr/bin/env python3
"""Easy setup + start launcher (stdlib only).

One run after `git clone` installs everything and starts the tool:
  Windows: double-click START.bat
  Linux/Mac: bash start.sh
Both end up here. This script:
  1. finds Python 3.12 exactly (rapidocr-onnxruntime has no 3.13+ wheel),
     re-execing itself with it when launched by another Python;
  2. creates .venv and pip-installs backend requirements (skipped when
     already installed, so re-runs are fast);
  3. npm-ci's the frontend when node_modules is missing (npm.cmd on
     Windows, so PowerShell execution policy cannot block it);
  4. sets up Bangla OCR: on Windows installs Tesseract via winget when
     missing (silent; may show one UAC prompt), then downloads ben+eng
     traineddata into project-local tessdata/ (the winget package ships
     only eng+osd and Program Files needs admin to write). Failure at any
     step prints exact manual steps and startup continues without it;
  5. starts backend (:8000) + frontend (:5173), waits for health,
     opens the browser. Ctrl+C stops both.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND_PORT = 8000
FRONTEND_PORT = 5173
REQUIRED_PY = (3, 12)


def say(bn: str, en: str) -> None:
    print(f"==> {bn} | {en}", flush=True)


def is_windows(platform: str | None = None) -> bool:
    return (platform or sys.platform).startswith("win")


def python_candidates(platform: str | None = None) -> list[list[str]]:
    """Commands that might be Python 3.12, best first, per OS."""
    if is_windows(platform):
        return [["py", "-3.12"], ["python3.12"], ["python"]]
    return [["python3.12"], ["python3"], ["python"]]


def _version_of(cmd: list[str]) -> tuple[int, int] | None:
    try:
        out = subprocess.run(
            [*cmd, "-c", "import sys;print(sys.version_info[0],sys.version_info[1])"],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    try:
        major, minor = out.stdout.split()
        return int(major), int(minor)
    except ValueError:
        return None


def find_python312(platform: str | None = None) -> list[str] | None:
    """First candidate command that really is Python 3.12, else None."""
    if sys.version_info[:2] == REQUIRED_PY and platform is None:
        return [sys.executable]
    for cmd in python_candidates(platform):
        if shutil.which(cmd[0]) and _version_of(cmd) == REQUIRED_PY:
            return cmd
    return None


def venv_python(root: Path = ROOT, platform: str | None = None) -> Path:
    if is_windows(platform):
        return root / ".venv" / "Scripts" / "python.exe"
    return root / ".venv" / "bin" / "python"


def npm_command(platform: str | None = None) -> str:
    # npm.cmd, not npm.ps1: PowerShell with scripts disabled blocks npm.ps1
    # ("running scripts is disabled on this system") but runs npm.cmd fine.
    return "npm.cmd" if is_windows(platform) else "npm"


def backend_command(root: Path = ROOT, platform: str | None = None) -> list[str]:
    return [
        str(venv_python(root, platform)),
        "-m",
        "uvicorn",
        "app.main:app",
        "--port",
        str(BACKEND_PORT),
    ]


def frontend_command(platform: str | None = None) -> list[str]:
    return [npm_command(platform), "run", "dev", "--", "--port", str(FRONTEND_PORT), "--strictPort"]


def port_free(port: int) -> bool:
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def python_missing_help(platform: str | None = None) -> str:
    if is_windows(platform):
        install = (
            "winget install -e --id Python.Python.3.12 "
            "--accept-source-agreements --accept-package-agreements"
        )
    elif (platform or sys.platform) == "darwin":
        install = "brew install python@3.12"
    else:
        install = "sudo apt install python3.12 python3.12-venv  (or your distro's package)"
    return (
        "Python 3.12 পাওয়া যায় নাই / Python 3.12 not found.\n"
        "এই project-এর OCR library (rapidocr-onnxruntime) Python 3.13+ এ চলে না,\n"
        "তাই ঠিক 3.12 লাগবে (পাশাপাশি install করলেই হবে, পুরানো Python মুছতে হবে না)।\n"
        "Install it alongside your current Python, then run START again:\n"
        f"  {install}\n"
        "  or download from https://www.python.org/downloads/release/python-3120/"
    )


def ensure_venv(py312: list[str]) -> Path:
    vpy = venv_python()
    if vpy.exists():
        if _version_of([str(vpy)]) == REQUIRED_PY:
            return vpy
        say(
            "পুরানো .venv ভুল Python দিয়ে বানানো, নতুন করে বানাইতেছি",
            "Existing .venv uses the wrong Python; recreating it",
        )
        shutil.rmtree(ROOT / ".venv")
    say("Virtual environment বানাইতেছি", "Creating .venv")
    subprocess.run([*py312, "-m", "venv", str(ROOT / ".venv")], check=True)
    return vpy


def backend_deps_ready(vpy: Path) -> bool:
    probe = "import fastapi, uvicorn, fitz, pandas, rapidocr_onnxruntime"
    return subprocess.run([str(vpy), "-c", probe], capture_output=True).returncode == 0


def ensure_backend_deps(vpy: Path) -> None:
    if backend_deps_ready(vpy):
        say("Backend package আগেই install করা আছে", "Backend packages already installed")
        return
    say(
        "Backend package install হইতেছে (প্রথমবার কয়েক মিনিট লাগতে পারে)",
        "Installing backend packages (first run can take a few minutes)",
    )
    req = ROOT / "backend" / "requirements.txt"
    result = subprocess.run([str(vpy), "-m", "pip", "install", "-r", str(req)])
    if result.returncode != 0:  # old pip is a common first-run failure; retry once
        subprocess.run([str(vpy), "-m", "pip", "install", "--upgrade", "pip"])
        subprocess.run([str(vpy), "-m", "pip", "install", "-r", str(req)], check=True)


def ensure_embeddings(vpy: Path) -> None:
    """Real semantic-search embeddings (fastembed) installed by default.

    Only the package is installed here; the ~130 MB model downloads
    lazily on the first semantic search (backend reports the status in
    /health). Failure never blocks startup — search falls back to
    TF-IDF, labelled as such. Opt out with SKIP_EMBEDDINGS=1.
    """
    if os.environ.get("SKIP_EMBEDDINGS") == "1" or os.environ.get("EMBEDDINGS") == "off":
        say("Semantic embeddings skip করা হইছে (TF-IDF fallback)", "Embeddings skipped (TF-IDF)")
        return
    probe = subprocess.run([str(vpy), "-c", "import fastembed"], capture_output=True)
    if probe.returncode == 0:
        say("Semantic embeddings ready (model প্রথম search-এ নামবে)", "Embeddings ready (lazy model)")
        return
    say(
        "Semantic search-এর জন্য fastembed install হইতেছে",
        "Installing fastembed for real semantic search (one-time)",
    )
    result = subprocess.run([str(vpy), "-m", "pip", "install", "fastembed==0.10.0"])
    if result.returncode != 0:
        say(
            "fastembed install হয় নাই — semantic search TF-IDF fallback-এ চলবে",
            "fastembed install failed — semantic search uses labelled TF-IDF fallback",
        )


def ensure_frontend_deps() -> None:
    if (ROOT / "frontend" / "node_modules" / "vite").exists():
        say("Frontend package আগেই install করা আছে", "Frontend packages already installed")
        return
    npm = npm_command()
    if not shutil.which(npm) and not shutil.which("node"):
        raise SystemExit(
            "Node.js পাওয়া যায় নাই / Node.js not found. Install Node 22+ from "
            "https://nodejs.org (Windows: winget install OpenJS.NodeJS.LTS), "
            "then run START again."
        )
    say("Frontend package install হইতেছে", "Installing frontend packages (npm ci)")
    cwd = ROOT / "frontend"
    if subprocess.run([npm, "ci"], cwd=cwd).returncode != 0:
        subprocess.run([npm, "install"], cwd=cwd, check=True)


TESSDATA_URL = "https://raw.githubusercontent.com/tesseract-ocr/tessdata/main/{lang}.traineddata"
# Pinned SHA-256 of the official tessdata models (verified 2026-12-31);
# a download that does not match is rejected, never used.
TRAINEDDATA_SHA256 = {
    "ben": "6023b62209ffcc089452781ab963144f7b21cea78f61d1cfb0d98d490249f828",
    "eng": "daa0c97d651c19fba3b25e81317cd697e9908c8208090c94c3905381c23fc047",
}
WINGET_TESSERACT_ID = "UB-Mannheim.TesseractOCR"


def tessdata_dir(root: Path = ROOT) -> Path:
    """Project-local tessdata: no admin needed, survives reinstalls."""
    return root / "tessdata"


def traineddata_url(lang: str) -> str:
    return TESSDATA_URL.format(lang=lang)


def winget_tesseract_command() -> list[str]:
    """Silent winget install. Verified behaviour of this package: installs
    to C:\\Program Files\\Tesseract-OCR (so Windows may show one UAC prompt),
    ships only eng+osd language data, and does not add itself to PATH."""
    return [
        "winget",
        "install",
        "-e",
        "--id",
        WINGET_TESSERACT_ID,
        "--silent",
        "--disable-interactivity",
        "--accept-source-agreements",
        "--accept-package-agreements",
    ]


def find_tesseract(platform: str | None = None) -> str | None:
    exe = os.environ.get("TESSERACT_CMD")
    if exe and Path(exe).exists():
        return exe
    found = shutil.which("tesseract")
    if found:
        return found
    if is_windows(platform):
        guesses = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        ]
        local = os.environ.get("LOCALAPPDATA")
        if local:
            guesses.append(str(Path(local) / "Programs" / "Tesseract-OCR" / "tesseract.exe"))
        for guess in guesses:
            if Path(guess).exists():
                return guess
    return None


def tesseract_langs(exe: str, prefix: Path | None = None) -> set[str]:
    env = dict(os.environ)
    if prefix is not None:
        env["TESSDATA_PREFIX"] = str(prefix)
    try:
        out = subprocess.run(
            [exe, "--list-langs"], capture_output=True, text=True, timeout=30, env=env
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return set()
    return {ln.strip() for ln in out.splitlines()[1:] if ln.strip()}


def download_traineddata(lang: str, dest_dir: Path) -> bool:
    """Download one .traineddata atomically; reject HTML/error pages."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{lang}.traineddata"
    if dest.exists() and dest.stat().st_size > 100_000:
        return True
    tmp = dest.with_suffix(".part")
    try:
        with urllib.request.urlopen(traineddata_url(lang), timeout=120) as resp:
            data = resp.read()
    except OSError:
        return False
    if len(data) < 100_000 or data[:1] == b"<":  # real models are MBs, not HTML
        return False
    expected = TRAINEDDATA_SHA256.get(lang)
    if expected and hashlib.sha256(data).hexdigest() != expected:
        return False  # tampered/truncated download: reject, fall back gracefully
    tmp.write_bytes(data)
    tmp.replace(dest)
    return True


def _bangla_manual_help() -> None:
    if is_windows():
        print(
            "  হাতে install / Manual: winget install UB-Mannheim.TesseractOCR"
            " তারপর আবার START দাও (ben data নিজে নেমে যাবে) / then run START"
            " again (Bengali data downloads automatically)."
        )
    elif sys.platform == "darwin":
        print("  হাতে install / Manual: brew install tesseract tesseract-lang, তারপর START আবার দাও")
    else:
        print(
            "  হাতে install / Manual: sudo apt install tesseract-ocr"
            " tesseract-ocr-ben, তারপর START আবার দাও"
        )


def ensure_bangla_ocr() -> dict[str, str]:
    """Make Bangla OCR work if at all possible; return env for the backend.

    Never blocks startup: any failure prints manual steps and returns {}
    (English OCR + Bangla digital-text extraction still work).
    Opt out with SKIP_BANGLA_OCR_INSTALL=1.
    """
    if os.environ.get("SKIP_BANGLA_OCR_INSTALL"):
        say("Bangla OCR setup skip করা হইছে", "Bangla OCR setup skipped by env")
        return {}
    exe = find_tesseract()
    if exe is None and is_windows() and shutil.which("winget"):
        say(
            "Bangla OCR-এর জন্য Tesseract install হইতেছে (UAC prompt আসলে Yes দিও)",
            "Installing Tesseract for Bangla OCR via winget (approve UAC if asked)",
        )
        try:
            subprocess.run(winget_tesseract_command(), timeout=900)
        except (OSError, subprocess.TimeoutExpired):
            pass
        exe = find_tesseract()
    if exe is None:
        say(
            "Tesseract নাই, Bangla scan OCR ছাড়াই চলবে",
            "Tesseract not found; continuing without Bangla scan OCR",
        )
        _bangla_manual_help()
        return {}
    if {"ben", "eng"} <= tesseract_langs(exe):
        say("Bangla OCR ready (Tesseract ben+eng)", "Bangla OCR ready (Tesseract ben+eng)")
        return {"TESSERACT_CMD": exe}
    # Binary exists but ben missing (the winget default): fetch ben+eng
    # into project-local tessdata — no admin, and both are needed because
    # TESSDATA_PREFIX hides the system tessdata entirely.
    local = tessdata_dir()
    say(
        "Bangla (ben) OCR data download হইতেছে",
        "Downloading Bengali (ben) + English OCR data into tessdata/",
    )
    if all(download_traineddata(lang, local) for lang in ("ben", "eng")) and {
        "ben",
        "eng",
    } <= tesseract_langs(exe, local):
        say("Bangla OCR ready (project tessdata)", "Bangla OCR ready (project tessdata/)")
        return {"TESSERACT_CMD": exe, "TESSDATA_PREFIX": str(local)}
    say(
        "Bangla data download হয় নাই, Bangla scan OCR ছাড়াই চলবে",
        "Bengali data download failed; continuing without Bangla scan OCR",
    )
    _bangla_manual_help()
    return {"TESSERACT_CMD": exe}


def spawn(cmd: list[str], cwd: Path, env: dict | None = None) -> subprocess.Popen:
    """Start in its own process group so Ctrl+C cleanup kills children
    too (npm -> vite would otherwise survive as an orphan)."""
    if is_windows():
        return subprocess.Popen(
            cmd, cwd=cwd, env=env, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
        )
    return subprocess.Popen(cmd, cwd=cwd, env=env, start_new_session=True)


def stop_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        if is_windows():
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (OSError, ProcessLookupError):
        proc.terminate()


def wait_healthy(url: str, timeout: float = 120.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status < 500:
                    return True
        except OSError:
            time.sleep(1)
    return False


def ensure_local_llm(interactive: bool = True) -> dict[str, str]:
    """Optional free local LLM (Ollama) for label-less invoices.

    Never blocks the no-hassle start: if Ollama is absent we just print
    how to enable it. If Ollama exists but the model is missing, offer
    the one-time ~1 GB pull (interactive prompt, or INSTALL_LOCAL_LLM=1;
    SKIP_LOCAL_LLM=1 silences). Backend auto-detects it at runtime.
    """
    model = os.environ.get("OLLAMA_MODEL", "qwen2.5:1.5b")
    if os.environ.get("SKIP_LOCAL_LLM") == "1" or os.environ.get("LLM_MODE") == "off":
        return {}
    exe = shutil.which("ollama")
    if not exe:
        say(
            "Local LLM (Ollama) নাই — label-ছাড়া invoice-এ rules-only চলবে। "
            "চাইলে ollama.com থাইকা install কইরা আবার START দাও",
            "Local LLM (Ollama) not found — rules-only extraction. "
            "Install from ollama.com and restart to enable label-less invoices",
        )
        return {}
    try:
        out = subprocess.run([exe, "list"], capture_output=True, text=True, timeout=20)
        have = model.split(":")[0] in (out.stdout or "")
    except Exception:
        have = False
    if have:
        say(f"Local LLM ready ({model})", f"Local LLM ready ({model})")
        return {"LLM_MODE": "auto"}
    want = os.environ.get("INSTALL_LOCAL_LLM") == "1"
    if not want and interactive and sys.stdin.isatty():
        try:
            ans = (
                input(
                    f"Ollama আছে, model {model} (~1 GB) download করবো? [y/N] "
                    f"/ Pull local LLM model {model}? [y/N] "
                )
                .strip()
                .lower()
            )
            want = ans in ("y", "yes")
        except EOFError:
            want = False
    if want:
        say(f"Model download হইতেছে ({model})…", f"Pulling model {model} (one-time)…")
        try:
            subprocess.run([exe, "pull", model], timeout=1800)
        except Exception:
            say("Model download হয় নাই, rules-only চলবে", "Model pull failed; continuing rules-only")
    else:
        say(
            f"Local LLM model নাই — পরে চাইলে: ollama pull {model}",
            f"Local LLM model missing — enable later with: ollama pull {model}",
        )
    return {"LLM_MODE": "auto"}


def setup() -> tuple[Path, dict[str, str]]:
    py312 = find_python312()
    if py312 is None:
        raise SystemExit(python_missing_help())
    vpy = ensure_venv(py312)
    ensure_backend_deps(vpy)
    ensure_embeddings(vpy)
    ensure_frontend_deps()
    bangla_env = ensure_bangla_ocr()
    llm_env = ensure_local_llm()
    return vpy, {**bangla_env, **llm_env}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Easy setup + start")
    parser.add_argument(
        "--setup-only", action="store_true", help="install everything, do not start servers"
    )
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--backend-only", action="store_true")
    parser.add_argument("--frontend-only", action="store_true")
    args = parser.parse_args(argv)

    # Launched by the wrong Python but 3.12 exists: hand over to it so the
    # venv and every later step use 3.12, never silently the wrong one.
    if sys.version_info[:2] != REQUIRED_PY and not os.environ.get("RUN_PY_REEXEC"):
        py312 = find_python312()
        if py312 is None:
            print(python_missing_help())
            return 1
        say(
            f"Python {sys.version_info[0]}.{sys.version_info[1]} দিয়ে শুরু হইছিল, "
            "3.12 দিয়ে আবার চালাইতেছি",
            "Restarting launcher under Python 3.12",
        )
        env = {**os.environ, "RUN_PY_REEXEC": "1"}
        return subprocess.run(
            [*py312, str(Path(__file__).resolve()), *(argv or sys.argv[1:])], env=env
        ).returncode

    _vpy, bangla_env = setup()
    if args.setup_only:
        say(
            "Setup শেষ। চালাইতে START.bat / bash start.sh দাও",
            "Setup done. Run START.bat / bash start.sh to start",
        )
        return 0

    procs: list[subprocess.Popen] = []
    try:
        if not args.frontend_only:
            if not port_free(BACKEND_PORT):
                raise SystemExit(
                    f"Port {BACKEND_PORT} আগেই ব্যবহার হইতেছে / already in use — "
                    "আগের backend window বন্ধ কইরা আবার চালাও / close the old "
                    "backend window and run START again."
                )
            say("Backend চালু হইতেছে", f"Starting backend on :{BACKEND_PORT}")
            procs.append(
                spawn(backend_command(), ROOT / "backend", env={**os.environ, **bangla_env})
            )
        if not args.backend_only:
            if not port_free(FRONTEND_PORT):
                raise SystemExit(
                    f"Port {FRONTEND_PORT} আগেই ব্যবহার হইতেছে / already in use — "
                    "আগের frontend window বন্ধ কইরা আবার চালাও / close the old "
                    "frontend window and run START again."
                )
            say("Frontend চালু হইতেছে", f"Starting frontend on :{FRONTEND_PORT}")
            procs.append(spawn(frontend_command(), ROOT / "frontend"))

        if not args.frontend_only and not wait_healthy(f"http://127.0.0.1:{BACKEND_PORT}/health"):
            raise SystemExit(
                "Backend চালু হয় নাই / backend did not become healthy; "
                "উপরের error দেখো / see errors above"
            )
        url = f"http://localhost:{FRONTEND_PORT}"
        if not args.backend_only and not wait_healthy(url):
            raise SystemExit(
                "Frontend চালু হয় নাই / frontend did not become ready; "
                "উপরের error দেখো / see errors above"
            )
        say(
            f"সব ready! Dashboard: {url}  (বন্ধ করতে Ctrl+C)",
            f"All ready! Dashboard: {url}  (Ctrl+C stops everything)",
        )
        if not args.no_browser and not args.backend_only:
            webbrowser.open(url)
        while all(p.poll() is None for p in procs):
            time.sleep(0.5)
        dead = next(p for p in procs if p.poll() is not None)
        say("একটা server বন্ধ হইয়া গেছে, বাকিটাও বন্ধ করতেছি", "A server exited; stopping the other")
        return dead.returncode or 1
    except KeyboardInterrupt:
        say("বন্ধ করতেছি", "Stopping")
        return 0
    finally:
        for p in procs:
            stop_process(p)
        for p in procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    raise SystemExit(main())
