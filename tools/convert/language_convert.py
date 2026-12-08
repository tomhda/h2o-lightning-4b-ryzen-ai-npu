"""Ryzen AI 1.9.0 token-fusion conversion, with patches confined to child processes."""
from __future__ import annotations
import argparse
import json
import os
import pathlib
import subprocess
import tempfile

HERE = pathlib.Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", required=True, help="Ryzen AI 1.9.0 venv Scripts/python.exe")
    ap.add_argument("--deployment", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    python = pathlib.Path(a.python).resolve()
    tool = python.parent / "model_generate.exe"
    out = pathlib.Path(a.output).resolve()
    # model_generate selects Qwen3.5's kernels from these directory names.
    import re
    if not any(re.search(r"qwen3[._]?5", p, re.I) for p in out.parts[-4:]):
        ap.error("the output's last four path components must contain qwen3_5")
    if not tool.is_file():
        ap.error(f"{tool} not found")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=str(HERE / "rai_patch190"))
    env["PATH"] = os.pathsep.join([str(python.parent), a.deployment, env.get("PATH", "")])
    env["RYZEN_AI_INSTALLATION_PATH"] = str(pathlib.Path(a.deployment).resolve().parent)
    cmd = [str(tool), "--npu", "--token_fusion", "--input", str(pathlib.Path(a.input).resolve()),
           "--output", str(out), "--extra_options", "max_seq_len=4096", "-v"]
    with tempfile.TemporaryDirectory(prefix="h2o-language-convert-") as work:
        subprocess.run(cmd, env=env, cwd=work, check=True)
    # The CLI can return zero after an internal conversion error.
    import onnx
    model = onnx.load(str(out / "model.onnx"), load_external_data=False)
    def nodes(g):
        for n in g.node:
            yield n
            for attr in n.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    yield from nodes(attr.g)
    ops = {n.op_type for n in nodes(model.graph) if n.domain == "com.ryzenai"}
    if not {"DynamicDispatch", "MatMulNBitsBf"} <= ops:
        raise RuntimeError(f"expected token fusion and eager NPU operators, got {sorted(ops)}")
    config = json.loads((out / "genai_config.json").read_text(encoding="utf-8"))
    options = config["model"]["decoder"]["session_options"]["provider_options"]
    if not any(str(p.get("RyzenAI", {}).get("fusion_opt_io_bind_kv_cache")) == "1" for p in options):
        raise RuntimeError("conversion did not enable shared state buffers")
    if not {"hidden_states", "logits"} <= {v.name for v in model.graph.output}:
        raise RuntimeError("missing hidden_states or logits")
    print("language conversion: token fusion, eager NPU ops, shared buffers and outputs ok", flush=True)


if __name__ == "__main__":
    main()
