"""Unit tests for the easy-setup launcher (run.py at repo root)."""

import importlib.util
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("run_launcher", ROOT / "run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def test_windows_candidates_prefer_py_launcher_312():
    assert run.python_candidates("win32")[0] == ["py", "-3.12"]
    assert run.python_candidates("linux")[0] == ["python3.12"]


def test_npm_cmd_on_windows_avoids_powershell_policy():
    assert run.npm_command("win32") == "npm.cmd"
    assert run.npm_command("linux") == "npm"
    assert run.frontend_command("win32")[0] == "npm.cmd"


def test_venv_and_backend_paths_per_os():
    assert run.venv_python(ROOT, "win32").name == "python.exe"
    assert "Scripts" in str(run.venv_python(ROOT, "win32"))
    assert run.venv_python(ROOT, "linux").name == "python"
    cmd = run.backend_command(ROOT, "linux")
    assert cmd[1:4] == ["-m", "uvicorn", "app.main:app"]
    assert str(run.BACKEND_PORT) in cmd


def test_find_python312_returns_current_interpreter():
    # The test suite itself runs on 3.12; launcher must accept it as-is.
    assert sys.version_info[:2] == (3, 12)
    assert run.find_python312() == [sys.executable]


def test_python_missing_help_names_install_command():
    assert "Python.Python.3.12" in run.python_missing_help("win32")
    assert "python@3.12" in run.python_missing_help("darwin")
    assert "3.13" in run.python_missing_help("linux")


def test_port_free_detects_bound_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        assert run.port_free(s.getsockname()[1]) is False
    assert run.port_free(0) in (True, False)  # never raises


def test_start_files_exist_and_call_run_py():
    bat = (ROOT / "START.bat").read_text()
    sh = (ROOT / "start.sh").read_text()
    assert "py -3.12 run.py" in bat
    assert "run.py" in sh


def test_winget_tesseract_command_silent():
    cmd = run.winget_tesseract_command()
    assert cmd[:2] == ["winget", "install"]
    assert "UB-Mannheim.TesseractOCR" in cmd
    assert "--silent" in cmd and "--accept-package-agreements" in cmd


def test_traineddata_url_and_dir():
    assert run.traineddata_url("ben").endswith("/tessdata/main/ben.traineddata")
    assert run.tessdata_dir(ROOT).name == "tessdata"


def test_download_traineddata_rejects_html_and_writes_atomically(tmp_path, monkeypatch):
    class Resp:
        def __init__(self, data):
            self._data = data

        def read(self):
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(run.urllib.request, "urlopen", lambda url, timeout=0: Resp(b"<html>404"))
    assert run.download_traineddata("ben", tmp_path) is False
    assert not (tmp_path / "ben.traineddata").exists()
    payload = b"\x00" * 200_000
    import hashlib

    monkeypatch.setitem(run.TRAINEDDATA_SHA256, "ben", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(run.urllib.request, "urlopen", lambda url, timeout=0: Resp(payload))
    assert run.download_traineddata("ben", tmp_path) is True
    assert (tmp_path / "ben.traineddata").stat().st_size == 200_000
    assert not list(tmp_path.glob("*.part"))


def test_ensure_bangla_ocr_missing_binary_guidance_only(monkeypatch):
    monkeypatch.delenv("SKIP_BANGLA_OCR_INSTALL", raising=False)
    monkeypatch.setattr(run, "find_tesseract", lambda platform=None: None)
    monkeypatch.setattr(run, "is_windows", lambda platform=None: False)
    assert run.ensure_bangla_ocr() == {}  # never blocks startup


def test_ensure_bangla_ocr_downloads_ben_eng_when_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("SKIP_BANGLA_OCR_INSTALL", raising=False)
    monkeypatch.setattr(run, "find_tesseract", lambda platform=None: "/fake/tesseract")
    monkeypatch.setattr(run, "tessdata_dir", lambda root=run.ROOT: tmp_path)
    langs = iter([{"eng", "osd"}, {"ben", "eng", "osd"}])  # winget default -> after download
    monkeypatch.setattr(run, "tesseract_langs", lambda exe, prefix=None: next(langs))
    got = []
    monkeypatch.setattr(run, "download_traineddata", lambda lang, dest: got.append(lang) or True)
    env = run.ensure_bangla_ocr()
    assert got == ["ben", "eng"]  # both: prefix hides system tessdata
    assert env == {"TESSERACT_CMD": "/fake/tesseract", "TESSDATA_PREFIX": str(tmp_path)}
