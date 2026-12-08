"""Create the language session once with relative model/cache paths (requires the NPU): the runtime writes the
dd_metastate_* files that later sessions read. The folder then holds no path of the machine it was made on."""
import argparse
import os
import pathlib
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--deployment", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
    import lm_worker
    deployment = pathlib.Path(a.deployment).resolve()
    folder = pathlib.Path(a.folder).resolve()
    os.chdir(folder)
    session = lm_worker.npu_session(pathlib.Path("."), deployment, 8, 4096)
    print("language session providers:", session.get_providers())
    files = list(folder.glob("dd_metastate_*"))
    if not files or not any(p.suffix == ".state" for p in files):
        raise RuntimeError("language session did not create dd_metastate files")
    if not any(p.suffix == ".fconst" for p in files):
        raise RuntimeError("language session did not write its compiled constants")
    # The fused one-token node now reads dd_metastate's compiled .fconst; the cache/*.const files it was built from
    # (2.8 GB in more than 1,300 files) are no longer read, as for the vision encoder.
    removed = 0
    for p in (folder / "cache").glob("*.const"):
        p.unlink()
        removed += 1
    print("language dd_metastate files:", len(files), "- cache constants removed:", removed, flush=True)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import vision_convert
    vision_convert.leave()      # the 1.9.0 runtime can fail while it is unloaded, after its work is done


if __name__ == "__main__":
    main()
