"""The NPU conversion of the exported folder (export_oga.py): Ryzen AI 1.8.0's model_generate --npu (eager), with the
Qwen3.5 steps (model_type=qwen3.5) and the runtime's 4,096 tokens, started with the 1.8.0 environment's folders on PATH
(model_generate starts onnx_utils from its Scripts folder) and with rai_patch on PYTHONPATH (see
rai_patch/sitecustomize.py). It runs in a temporary folder that is removed afterwards: the conversion leaves a 2.3 GB
<uuid>.data of an intermediate model in its current folder.

  python tools/convert/npu_convert.py --env <ryzen-ai-1.8.0 env folder> --input <export folder> --output <folder>
"""
from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, help="the ryzen-ai-1.8.0 conda environment folder")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-seq", type=int, default=4096)
    a = ap.parse_args()
    env_dir = pathlib.Path(a.env)
    tool = env_dir / "Scripts" / "model_generate.exe"
    if not tool.is_file():
        ap.error(f"{tool} not found")
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([str(env_dir), str(env_dir / "Library" / "bin"), str(env_dir / "Scripts"),
                                   env.get("PATH", "")])
    env["PYTHONPATH"] = str(HERE / "rai_patch")
    env["PYTHONUTF8"] = "1"
    cmd = [str(tool), "--npu", "--input", str(pathlib.Path(a.input).resolve()),
           "--output", str(pathlib.Path(a.output).resolve()),
           "--extra_options", "model_type=qwen3.5", f"max_seq_len={a.max_seq}", "-v"]
    print(" ".join(cmd), flush=True)
    work = pathlib.Path(tempfile.mkdtemp(prefix="h2o-npu-convert-"))
    try:
        code = subprocess.run(cmd, env=env, cwd=work).returncode
    finally:
        shutil.rmtree(work, ignore_errors=True)
    sys.exit(code)


if __name__ == "__main__":
    main()
