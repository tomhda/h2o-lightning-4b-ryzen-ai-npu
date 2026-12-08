"""Keep only files read by lm_worker sessions, including graph-referenced external weights."""
import argparse
import json
import pathlib


def graphs(g):
    import onnx
    yield g
    for n in g.node:
        for a in n.attribute:
            if a.type == onnx.AttributeProto.GRAPH:
                yield from graphs(a.g)


def trim(folder, model, language):
    import onnx
    m = onnx.load(str(folder / model), load_external_data=False)
    keep = {model}
    for g in graphs(m.graph):
        for t in g.initializer:
            keep.update(e.value for e in t.external_data if e.key == "location")
    if language:
        keep.add("genai_config.json")
        config = json.loads((folder / "genai_config.json").read_text(encoding="utf-8"))
        for p in config["model"]["decoder"]["session_options"].get("provider_options") or []:
            ext = p.get("RyzenAI", {}).get("external_data_file")
            if ext:
                keep.add(ext)
                # the descriptor names the weight file it points into (model.pb.bin -> model.bin)
                described = (folder / ext).read_bytes()
                keep.update(q.name for q in folder.iterdir()
                            if q.is_file() and q.suffix == ".bin" and q.name != ext and q.name.encode() in described)
    for name in keep:
        if pathlib.PureWindowsPath(name).is_absolute() or ".." in pathlib.PurePosixPath(name).parts:
            raise RuntimeError(f"non-portable external reference: {name}")
    # Runtime custom ops load transactions and constants by convention from cache/.
    # DynamicDispatch consumes its JSON description, constants and transaction archive on first load.
    for p in list(folder.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(folder).as_posix()
        if rel in keep or p.name.startswith("dd_metastate_"):
            continue
        if rel.startswith("cache/") and p.suffix in (".bin", ".const", ".json", ".zip"):
            continue
        p.unlink()
    for p in sorted(folder.rglob("*"), reverse=True):
        if p.is_dir() and not any(p.iterdir()):
            p.rmdir()
    for name in keep:
        if not (folder / name).is_file():
            raise RuntimeError(f"missing runtime file: {name}")
    print(f"trimmed {folder.name}: graph/config, external weights, cache binaries and dd_metastate only")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    a = ap.parse_args()
    root = pathlib.Path(a.folder)
    trim(root / "language-npu", "model.onnx", True)
    trim(root / "vision-npu", "replaced.onnx", False)


if __name__ == "__main__":
    main()
