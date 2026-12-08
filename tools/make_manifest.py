"""Write manifest.json for a parts folder: the size and SHA256 of every file the runtime reads, under the folder.

  python tools/make_manifest.py <parts folder> [--compare <other manifest.json>]

The model card (README.md), LICENSE, LICENSE-AMD, NOTICE, .gitattributes and manifest.json itself are listed separately in
"documents" without hashes. --compare prints which files have the same SHA256 as in the other manifest; an ONNX file
whose SHA256 differs is also compared with the other folder's file with the graph's value_info in name order (the
conversions can write it in another order). The vision encoder's dd_metastate_*.state and .meta files are written by the
NPU runtime at the first session and differ between two first sessions on the same model, so only their sizes are
compared.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from download import sha256  # noqa: E402

DOCUMENTS = {"README.md", "LICENSE", "LICENSE-AMD", "NOTICE", ".gitattributes", "manifest.json"}


def same_graph(a: pathlib.Path, b: pathlib.Path) -> bool:
    """two ONNX files that are the same once the graph's value_info is put in name order"""
    import onnx

    def canon(p):
        m = onnx.load(str(p), load_external_data=False)
        vi = sorted(m.graph.value_info, key=lambda v: v.name)
        del m.graph.value_info[:]
        m.graph.value_info.extend(vi)
        return m.SerializeToString()
    return canon(a) == canon(b)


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
    out = {"ryzen_ai_version": "1.9.0", "reading": "one-way", "files": files, "documents": documents}
    if not a.print_only:
        (root / "manifest.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"{len(files)} files, {sum(f['size'] for f in files.values()) / 1e9:.2f} GB", flush=True)
    if a.compare:
        other_dir = pathlib.Path(a.compare).parent
        other = json.loads(pathlib.Path(a.compare).read_text(encoding="utf-8"))["files"]
        same = [n for n in other if n in files and files[n]["sha256"] == other[n]["sha256"]]
        graph, runtime = [], []
        for n in other:
            if n not in files:
                print(f"  missing: {n}")
            elif files[n]["sha256"] != other[n]["sha256"]:
                if n.endswith(".onnx") and (other_dir / n).is_file() and same_graph(root / n, other_dir / n):
                    graph.append(n)
                    print(f"  same graph, value_info in another order: {n}")
                elif pathlib.PurePosixPath(n).name.startswith("dd_metastate_") and n.endswith((".state", ".meta"))                         and files[n]["size"] == other[n]["size"]:
                    runtime.append(n)
                    print(f"  written by the NPU runtime, same size: {n}")
                else:
                    print(f"  differs: {n}")
        for n in files:
            if n not in other:
                print(f"  not in the other manifest: {n}")
        print(f"same as {a.compare}: {len(same)}/{len(other)}"
              + (f", {len(graph)} more with the same graph" if graph else "")
              + (f", {len(runtime)} runtime files of the same size" if runtime else ""), flush=True)


if __name__ == "__main__":
    main()
