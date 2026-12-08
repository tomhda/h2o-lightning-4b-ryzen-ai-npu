"""Scan every parts file, including ZIP members, for machine-specific paths (CPU only)."""
from __future__ import annotations
import argparse
import pathlib
import re
import zipfile

# Scan binary files too: the runtime's state and meta files can contain embedded strings.
PATH = re.compile(rb"(?:[a-z]:[\\/][a-z0-9_. ()-]{2,}[\\/]|\\\\[a-z0-9_.-]+\\[a-z0-9_.-]+\\|/(?:home|Users|tmp)/)", re.I)
# Quantized weights can randomly contain a short fragment such as y:\u8\6yv. Binary paths must be part of a
# readable string; the exact build directory and explicitly forbidden text are checked regardless of length.
READABLE_PATH = re.compile(rb"[\x20-\x7e]{18}")
USER_PATH = re.compile(rb"(?:[a-z]:[\\/]Users[\\/]|/(?:home|Users)/)", re.I)
TEXT_SUFFIXES = {".json", ".txt", ".md", ".yaml", ".yml"}


def scan(stream, forbidden, text=False):
    tail = b""
    while chunk := stream.read(8 << 20):
        data = tail + chunk
        # UTF-16LE strings become ASCII without dropping binary bytes from the raw scan.
        for block in (data, data.replace(b"\x00", b"")):
            if any(text or USER_PATH.match(block, match.start()) or READABLE_PATH.match(block, match.start())
                   for match in PATH.finditer(block)):
                return True
            if forbidden and any(s in block.lower() for s in forbidden):
                return True
        tail = data[-4096:]
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--forbid", action="append", default=[], help="additional private text; may be repeated")
    a = ap.parse_args()
    root = pathlib.Path(a.folder)
    if not root.is_dir():
        ap.error("folder does not exist")
    forbidden = [s.lower().encode("utf-8") for s in a.forbid]
    absolute = str(root.resolve())
    forbidden.extend(s.lower().encode("utf-8") for s in (absolute, absolute.replace("\\", "/")))
    bad, count = [], 0
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        count += 1
        name = p.relative_to(root).as_posix()
        with p.open("rb") as f:
            if scan(f, forbidden, p.suffix.lower() in TEXT_SUFFIXES):
                bad.append(name)
        if p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as z:
                for member in z.infolist():
                    with z.open(member) as f:
                        if scan(f, forbidden, pathlib.PurePosixPath(member.filename).suffix.lower() in TEXT_SUFFIXES):
                            bad.append(name + "!" + member.filename)
    for name in bad:
        print(f"machine-specific path or forbidden text: {name}")
    print(f"paths: {'FAIL' if bad else 'PASS'} ({count} files, {len(bad)} matches)")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
