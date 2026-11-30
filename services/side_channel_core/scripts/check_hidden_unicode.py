#!/usr/bin/env python3
# services/side_channel_core/scripts/check_hidden_unicode.py
"""
Fail when a tracked text file holds a character that hides or reorders code: bidirectional controls
("Trojan Source", CVE-2021-42574), zero-width characters, Unicode tag characters and invisible operators.
A byte-order mark at the very start of a file and ordinary no-break spaces are allowed.

    python services/side_channel_core/scripts/check_hidden_unicode.py [repository root]

Exit 0 when none is found, 1 otherwise (each finding as path:line:column and the character's name).
Run by scripts/run_cicd.sh.

Author: Shraddha Mishra
"""

from __future__ import annotations

import subprocess
import sys
import unicodedata
from pathlib import Path

HIDDEN = {
    "bidirectional control": set(range(0x202A, 0x202F)) | set(range(0x2066, 0x206A)) | {0x200E, 0x200F, 0x061C},
    "zero-width character": {0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF, 0x180E},
    "invisible operator": {0x2061, 0x2062, 0x2063, 0x2064, 0x00AD, 0x034F},
    "tag character": set(range(0xE0000, 0xE0080)),
}
KIND = {cp: kind for kind, points in HIDDEN.items() for cp in points}
MAX_BYTES = 5_000_000


def tracked_files(root: Path) -> list[Path]:
    """The repository's tracked files (git ls-files), else every file under root."""
    try:
        out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True).stdout
        return [root / p.decode() for p in out.split(b"\0") if p]
    except (OSError, subprocess.CalledProcessError):
        return [p for p in root.rglob("*") if p.is_file() and ".git" not in p.parts]


def findings(path: Path) -> list[str]:
    try:
        data = path.read_bytes()
    except (IsADirectoryError, FileNotFoundError, PermissionError):
        return []
    if len(data) > MAX_BYTES or b"\0" in data[:8192]:
        return []                                   # binary or too large to be source
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return []
    found = []
    for line_no, line in enumerate(text.splitlines(), 1):
        for col, ch in enumerate(line, 1):
            kind = KIND.get(ord(ch))
            if kind and not (ord(ch) == 0xFEFF and line_no == 1 and col == 1):
                found.append(f"{line_no}:{col} U+{ord(ch):04X} {unicodedata.name(ch, '?')} ({kind})")
    return found


def main(argv: list[str]) -> int:
    root = Path(argv[1] if len(argv) > 1 else ".").resolve()
    bad = 0
    for path in tracked_files(root):
        for item in findings(path):
            print(f"{path.relative_to(root)}:{item}")
            bad += 1
    print(f"hidden Unicode: {bad} found" if bad else "hidden Unicode: none")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
