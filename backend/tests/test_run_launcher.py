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
