"""Final-audit (v2.2.1) polish regression tests."""

import hashlib
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load_run():
    spec = importlib.util.spec_from_file_location("launcher", ROOT / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_api_version_matches_changelog():
    from app.main import app

    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## {app.version} " in changelog


def test_traineddata_hashes_pinned_and_match_local_models():
    run = _load_run()
    assert set(run.TRAINEDDATA_SHA256) == {"ben", "eng"}
    for lang, expected in run.TRAINEDDATA_SHA256.items():
        local = ROOT / "tessdata" / f"{lang}.traineddata"
        if local.exists():
            assert hashlib.sha256(local.read_bytes()).hexdigest() == expected


def test_traineddata_download_rejects_hash_mismatch(tmp_path, monkeypatch):
    run = _load_run()

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b"x" * 200_000  # big enough, wrong hash

    monkeypatch.setattr(run.urllib.request, "urlopen", lambda *a, **k: _Resp())
    assert run.download_traineddata("ben", tmp_path) is False
    assert not (tmp_path / "ben.traineddata").exists()
