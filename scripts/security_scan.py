#!/usr/bin/env python3
"""Repo secret scan (stdlib only, CI-friendly).

Fails if a real-looking secret is committed: private keys, cloud/GitHub
tokens, or long key/token/password assignments. Placeholders, env-var
references and short test dummies are allowed. This is a guardrail, not
a substitute for a full scanner (gitleaks/trufflehog) in real deployment.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {
    ".git",
    ".venv",
    "node_modules",
    "dist",
    "tessdata",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "uploads",
}
SKIP_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".tiff",
    ".tif",
    ".pdf",
    ".xlsx",
    ".xls",
    ".db",
    ".traineddata",
    ".pyc",
    ".zip",
}
PATTERNS = [
    ("private key", re.compile(r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("aws access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github token", re.compile(r"\b(ghp|gho|github_pat)_[A-Za-z0-9_]{20,}\b")),
    ("slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    (
        "long secret assignment",
        re.compile(
            r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*[\"']([A-Za-z0-9_\-]{24,})[\"']"
        ),
    ),
]
ALLOW = (
    "example",
    "placeholder",
    "change-me",
    "test-",
    "dummy",
    "your-",
    "os.getenv",
    "environ",
    "${",
    "redacted",
)


def scan(root: Path = ROOT) -> list[str]:
    findings = []
    for path in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in path.parts) or not path.is_file():
            continue
        if path.suffix.lower() in SKIP_SUFFIXES or path.name == "security_scan.py":
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="strict")
        except (UnicodeDecodeError, OSError):
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            low = line.lower()
            if any(a in low for a in ALLOW):
                continue
            for name, pattern in PATTERNS:
                if pattern.search(line):
                    findings.append(f"{path.relative_to(root)}:{lineno}: {name}")
    return findings


if __name__ == "__main__":
    hits = scan()
    if hits:
        print("SECRET SCAN FAILED:")
        print("\n".join(hits))
        sys.exit(1)
    print("secret scan clean")
