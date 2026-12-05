"""Write manifest.json for a parts folder: the size and SHA256 of every file the runtime reads, under the folder.

  python tools/make_manifest.py <parts folder> [--compare <other manifest.json>]

The model card (README.md), LICENSE, LICENSE-AMD, NOTICE, .gitattributes and manifest.json itself are listed separately in
"documents" without hashes. --compare prints which files have the same SHA256 as in the other manifest.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from download import sha256  # noqa: E402

DOCUMENTS = {"README.md", "LICENSE", "LICENSE-AMD", "NOTICE", ".gitattributes", "manifest.json"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--compare", default=None)
    ap.add_argument("--print-only", action="store_true", help="do not write manifest.json")
    a = ap.parse_args()
    root = pathlib.Path(a.folder)
    files, documents = {}, []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or ".cache" in p.relative_to(root).parts:
            continue
        name = p.relative_to(root).as_posix()
        if name in DOCUMENTS:
            documents.append(name)
            continue
        files[name] = {"size": p.stat().st_size, "sha256": sha256(p)}
    out = {"files": files, "documents": documents}
    if not a.print_only:
        (root / "manifest.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"{len(files)} files, {sum(f['size'] for f in files.values()) / 1e9:.2f} GB", flush=True)
    if a.compare:
        other = json.loads(pathlib.Path(a.compare).read_text(encoding="utf-8"))["files"]
        same = [n for n in other if n in files and files[n]["sha256"] == other[n]["sha256"]]
        for n in other:
            if n not in files:
                print(f"  missing: {n}")
            elif files[n]["sha256"] != other[n]["sha256"]:
                print(f"  differs: {n}")
        print(f"same as {a.compare}: {len(same)}/{len(other)}", flush=True)


if __name__ == "__main__":
    main()
