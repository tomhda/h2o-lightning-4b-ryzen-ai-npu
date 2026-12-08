"""Download and verify what serve.ps1 and convert.ps1 read, at the revisions in the config (setup.ps1 and convert.ps1 run
this in the engine environment).

  python tools/download.py --config <local json> [--check-only] [--skip-model] [--skip-parts] [--vision-source <file>]

- the model (model_repo at model_revision) into model_path: every file of that revision, checked against the
  repository's sizes and, for the files stored with LFS, their SHA256
- the NPU parts (parts_repo at parts_revision) into parts_path: every file listed in the parts' manifest.json, checked
  for size and SHA256
- --vision-source <file>: vision_source_file of vision_source_repo at vision_source_revision (for convert.ps1), checked
  against vision_source_sha256
--check-only downloads nothing and checks the files already there. Exit code 0: all checks passed; 1: a check failed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

CHUNK = 16 << 20


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(CHUNK):
            h.update(b)
    return h.hexdigest()


def check_file(path: pathlib.Path, size: int | None, digest: str | None) -> str | None:
    """None if the file matches, else what is wrong"""
    if not path.is_file():
        return "missing"
    if size is not None and path.stat().st_size != size:
        return f"size {path.stat().st_size}, expected {size}"
    if digest and sha256(path) != digest:
        return "SHA256 differs"
    return None


def model(cfg, check_only):
    from huggingface_hub import HfApi, snapshot_download
    repo, rev, dest = cfg["model_repo"], cfg["model_revision"], pathlib.Path(cfg["model_path"])
    info = HfApi().model_info(repo, revision=rev, files_metadata=True)
    if not check_only:
        print(f"downloading {repo}@{rev[:12]} to {dest}", flush=True)
        snapshot_download(repo, revision=rev, local_dir=dest)
    bad = 0
    for s in info.siblings:
        lfs = s.lfs.sha256 if s.lfs is not None else None
        err = check_file(dest / s.rfilename, s.size, lfs)
        if err:
            bad += 1
            print(f"  {s.rfilename}: {err}", flush=True)
    print(f"{repo}: {len(info.siblings) - bad}/{len(info.siblings)} files ok", flush=True)
    return bad == 0


def parts(cfg, check_only):
    dest = pathlib.Path(cfg["parts_path"])
    if not check_only:
        from huggingface_hub import hf_hub_download
        repo, rev = cfg["parts_repo"], cfg["parts_revision"]
        if len(rev) != 40:
            print("parts_revision is not a full commit hash: set it in configs/example.json or pass -HfRevision",
                  flush=True)
            return False
        print(f"downloading {repo}@{rev[:12]} to {dest}", flush=True)
        # Check the runtime version before fetching the multi-GB model files.
        hf_hub_download(repo, "manifest.json", revision=rev, local_dir=dest)
    manifest = dest / "manifest.json"
    if not manifest.is_file():
        print(f"{manifest} not found", flush=True)
        return False
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data.get("ryzen_ai_version") != "1.9.0" or data.get("reading") != "one-way":
        print("parts are not the Ryzen AI 1.9.0 one-way release; use its full commit with -HfRevision, or rebuild the parts", flush=True)
        return False
    files = data["files"]
    if not {"language-npu/model.onnx", "language-npu/genai_config.json", "vision-npu/replaced.onnx"} <= files.keys():
        print("parts manifest is missing a required 1.9.0 runtime file", flush=True)
        return False
    if not check_only:
        from huggingface_hub import snapshot_download
        snapshot_download(repo, revision=rev, local_dir=dest,
                          allow_patterns=list(files) + data.get("documents", []) + ["manifest.json"])
    bad = 0
    for name, meta in files.items():
        err = check_file(dest / name, meta["size"], meta["sha256"])
        if err:
            bad += 1
            print(f"  {name}: {err}", flush=True)
    print(f"parts: {len(files) - bad}/{len(files)} files ok", flush=True)
    return bad == 0


def vision_source(cfg, dest: pathlib.Path, check_only):
    if not check_only and check_file(dest, None, cfg["vision_source_sha256"]):
        from huggingface_hub import hf_hub_download
        print(f"downloading {cfg['vision_source_repo']}/{cfg['vision_source_file']} to {dest}", flush=True)
        got = hf_hub_download(cfg["vision_source_repo"], cfg["vision_source_file"],
                              revision=cfg["vision_source_revision"], local_dir=dest.parent)
        got = pathlib.Path(got)
        if got.resolve() != dest.resolve():
            got.replace(dest)
    err = check_file(dest, None, cfg["vision_source_sha256"])
    print(f"vision source: {err or 'ok'}", flush=True)
    return err is None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--skip-model", action="store_true")
    ap.add_argument("--skip-parts", action="store_true")
    ap.add_argument("--vision-source", default=None)
    a = ap.parse_args()
    cfg = json.loads(pathlib.Path(a.config).read_text(encoding="utf-8-sig"))
    ok = True
    if a.vision_source:
        ok &= vision_source(cfg, pathlib.Path(a.vision_source), a.check_only)
    else:
        if not a.skip_model:
            ok &= model(cfg, a.check_only)
        if not a.skip_parts:
            ok &= parts(cfg, a.check_only)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
