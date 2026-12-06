"""The NPU conversion of the vision encoder: Ryzen AI 1.8.0's `onnx_utils optimize vit --model-type qwen3` (the
partition strategy qwen3_vision.yaml: the matmuls, attention, convolution, adds and layer norms as the NPU's SD
operators, the patches padded to 1,024 / 4,096 / 8,192 and the output cut back), started with the 1.8.0 environment's
folders on PATH, in a temporary folder (removed afterwards).

The input is the ONNX of Qwen3.5-4B's vision encoder from AMD's Qwen3.5_4B_rai_1.9.0_npu (vision.onnx, exported with
torch 2.10); all 297 of its vision weights are bit-identical to h2o-lightning-4b's, so it is h2o-lightning-4b's
vision encoder.

After the conversion, one fix to the part left on the CPU (fix_pos_interpolation): the position embedding is
interpolated between the 48 x 48 learned positions, and the fraction between two of them is computed as
x - float(int(x)); the conversion's graph clean-up drops the int / float round trip as if it changed nothing and leaves
x - x, so every fraction is 0 and each patch takes the position at the lower corner. That alone moved the encoder's
output to a cosine of about 0.86-0.90 against the CPU; the fix puts the round trip back.

Then the padding (add_copy_padding): the NPU part takes 1,024 / 4,096 / 8,192 patches and pads with zero patches, with
no attention mask, so every real patch also attends to the padding (cosine 0.75-0.83 for 4,400-6,400 patches padded to
8,192). A graph input pad_index (vision_pad.copy_index) and a Gather in front of each of the 4 DynamicPad nodes (pixels,
position embedding, rotary cos / sin) pad with copies of the image's own 2x2 windows instead: a copy computes exactly
like its original, so only the copied windows' weight in the softmax changes (0.93-0.97 on the same screens).

Last (write_metastate), the NPU session is created once from inside the folder with relative paths: the runtime
writes the dd_metastate_* files that the session reads from then on, and the conversion's cache/node_conv3d_*.const
files, no longer read, are removed.

  python tools/convert/vision_convert.py --env <ryzen-ai-1.8.0 env folder> --input vision.onnx --output <folder>
      [--deployment <Ryzen AI>/deployment]
  python tools/convert/vision_convert.py --fix-only <folder>/replaced.onnx      (both fixes alone, on a converted model)
  python tools/convert/vision_convert.py --metastate <folder> <deployment>      (the last step alone)
"""
from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile


def fix_pos_interpolation(model: pathlib.Path) -> int:
    """every Sub(x, x) whose x is also cast to an integer: the second x becomes float(int(x)) again; the weights stay
    in the external data file next to the model; returns the number of nodes fixed"""
    import onnx
    from onnx import TensorProto, helper
    m = onnx.load(str(model), load_external_data=False)
    g = m.graph
    int_casts = {}
    for n in g.node:
        if n.op_type == "Cast" and n.domain in ("", "ai.onnx"):
            to = next(helper.get_attribute_value(a) for a in n.attribute if a.name == "to")
            if to in (TensorProto.INT32, TensorProto.INT64):
                int_casts.setdefault(n.input[0], n.output[0])
    fixed, new_nodes = 0, []
    for n in g.node:
        if n.op_type == "Sub" and len(n.input) == 2 and n.input[0] == n.input[1]:
            x = n.input[0]
            if x not in int_casts:
                raise RuntimeError(f"Sub({x}, {x}) without an integer cast of {x}")
            back = f"{int_casts[x]}_as_float_fix"
            new_nodes.append(helper.make_node("Cast", [int_casts[x]], [back], to=TensorProto.FLOAT,
                                              name=f"{n.name or x}_cast_back_fix"))
            n.input[1] = back
            fixed += 1
    if new_nodes:
        # each new Cast goes right before the Sub that reads it (the graph stays in topological order)
        order = list(g.node)
        for c in new_nodes:
            i = next(k for k, n in enumerate(order) if c.output[0] in n.input)
            order.insert(i, c)
        del g.node[:]
        g.node.extend(order)
        onnx.save(m, str(model))
    return fixed


def add_copy_padding(model: pathlib.Path) -> int:
    """a graph input pad_index (int64 [padded patches], vision_pad.copy_index) and a Gather(x, pad_index) in front of
    every DynamicPad, so the patches reach the NPU already padded with copies of whole windows instead of zeros; the
    output is still cut back to the real patches (its length comes from pixel_values as fed); returns the Gathers
    added (0 if the model has pad_index already)"""
    import onnx
    from onnx import TensorProto, helper
    m = onnx.load(str(model), load_external_data=False)
    g = m.graph
    if any(i.name == "pad_index" for i in g.input):
        return 0
    g.input.append(helper.make_tensor_value_info("pad_index", TensorProto.INT64, ["padded_patches"]))
    order, added = [], 0
    for n in g.node:
        if n.op_type == "DynamicPad":
            src = n.input[0]
            out = f"{src}_copy_padded"
            order.append(helper.make_node("Gather", [src, "pad_index"], [out], axis=0, name=f"{src}_copy_pad"))
            n.input[0] = out
            added += 1
        order.append(n)
    del g.node[:]
    g.node.extend(order)
    onnx.save(m, str(model))
    return added


def write_metastate(folder: pathlib.Path, deployment: pathlib.Path) -> int:
    """creates the NPU session on <folder>/replaced.onnx once, with the working folder set to <folder> and the model and
    cache given as relative paths (an absolute folder would be written into the dd_metastate files); the runtime writes
    the dd_metastate_* files next to replaced.onnx, and the cache/node_conv3d_*.const files they were built from are
    removed; returns the number of dd_metastate files"""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
    import lm_worker
    folder = folder.resolve()
    here = os.getcwd()
    os.chdir(folder)
    try:
        sess = lm_worker.vision_npu_session(pathlib.Path("replaced.onnx"), deployment, 4)
        del sess
    finally:
        os.chdir(here)
    states = sorted(folder.glob("dd_metastate_*"))
    names = {p.name for p in states}
    need = ["dd_metastate_Llm_Vision_node_conv3d.fconst", "dd_metastate_Llm_Vision_node_conv3d.state"] + [
        f"dd_metastate_Llm_Vision_node_conv3d_num_patches_{n}_.{e}" for n in (1024, 4096, 8192)
        for e in ("ctrlpkt", "meta", "super")]
    missing = [n for n in need if n not in names]
    if missing:
        raise RuntimeError(f"the session did not write {missing}")
    for p in (folder / "cache").glob("node_conv3d_*.const"):
        p.unlink()
    return len(states)


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--metastate":
        print("dd_metastate files written:", write_metastate(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])))
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--fix-only":
        print("position interpolation fixed in", fix_pos_interpolation(pathlib.Path(sys.argv[2])), "places")
        print("copy padding: Gathers added", add_copy_padding(pathlib.Path(sys.argv[2])))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, help="the ryzen-ai-1.8.0 conda environment folder")
    ap.add_argument("--input", required=True, help="vision.onnx of amd/Qwen3.5_4B_rai_1.9.0_npu")
    ap.add_argument("--output", required=True)
    ap.add_argument("--deployment", default=r"C:\Program Files\RyzenAI\1.8.0\deployment")
    a = ap.parse_args()
    env_dir = pathlib.Path(a.env)
    tool = env_dir / "Scripts" / "onnx_utils.exe"
    if not tool.is_file():
        ap.error(f"{tool} not found")
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([str(env_dir), str(env_dir / "Library" / "bin"), str(env_dir / "Scripts"),
                                   env.get("PATH", "")])
    env["PYTHONUTF8"] = "1"
    out = pathlib.Path(a.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(tool), "optimize", "--input-model", str(pathlib.Path(a.input).resolve()),
           "--output-model", str(out / "replaced.onnx"), "vit", "--model-type", "qwen3"]
    print(" ".join(cmd), flush=True)
    work = pathlib.Path(tempfile.mkdtemp(prefix="h2o-vision-convert-"))
    try:
        code = subprocess.run(cmd, env=env, cwd=work).returncode
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if code == 0:       # in the 1.8.0 environment's python, which has onnx and the NPU provider
        code = subprocess.run([str(env_dir / "python.exe"), __file__, "--fix-only", str(out / "replaced.onnx")],
                              env=env).returncode
    if code == 0:
        code = subprocess.run([str(env_dir / "python.exe"), __file__, "--metastate", str(out), a.deployment],
                              env=env).returncode
    sys.exit(code)


if __name__ == "__main__":
    main()
