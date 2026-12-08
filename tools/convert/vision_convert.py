"""Convert the vision encoder with Ryzen AI 1.9.0 and create its cache using relative paths.
The position interpolation, patch-copy padding and float32 rotary frequencies follow the reference model.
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
    added (0 if the model has pad_index already). The patch axis is the place of num_patches in the DynamicPad's
    input_shape attribute (1.9.0 pads the position embedding as [1, num_patches, 1024]; the other inputs, and all of
    1.8.0's, have the patches first)"""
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
            shape = next((helper.get_attribute_value(a) for a in n.attribute if a.name == "input_shape"), b"")
            dims = shape.decode().split(",") if shape else []
            axis = dims.index("num_patches") if "num_patches" in dims else 0
            order.append(helper.make_node("Gather", [src, "pad_index"], [out], axis=axis, name=f"{src}_copy_pad"))
            n.input[0] = out
            added += 1
        order.append(n)
    del g.node[:]
    g.node.extend(order)
    onnx.save(m, str(model))
    return added


ROTARY_THETA = 10000.0


def fix_inv_freq(model: pathlib.Path, out: pathlib.Path | None = None) -> float:
    """AMD's vision.onnx stores visual.rotary_pos_emb.inv_freq (16 values, float32) as the bf16 rounding of
    1 / theta^(2i/32); the reference computes it in float32 (found in pplx-npu, 12-06). Writes the values the
    reference's torch computes (the same expression, float32) and saves to `out` (default: the model) through a new
    file, so a hardlinked copy of the model is not changed; returns the largest relative change"""
    import numpy as np
    import onnx
    import torch
    from onnx import numpy_helper
    m = onnx.load(str(model), load_external_data=False)
    t = next(t for t in m.graph.initializer if t.name == "visual.rotary_pos_emb.inv_freq")
    if t.data_location == onnx.TensorProto.EXTERNAL:
        raise RuntimeError("inv_freq is in the external data file")
    old = numpy_helper.to_array(t)
    dim = 2 * old.size
    # transformers' Qwen3_5VisionRotaryEmbedding: 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    new = (1.0 / (ROTARY_THETA ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))).numpy().astype(np.float32)
    t.CopyFrom(numpy_helper.from_array(new, t.name))
    out = out or model
    tmp = out.with_name(out.name + ".tmp")
    onnx.save(m, str(tmp))
    os.replace(tmp, out)
    return float(np.max(np.abs(old.astype(np.float64) - new) / new))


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
    if not states or not any(p.suffix == ".state" for p in states) or not any(p.suffix == ".meta" for p in states):
        raise RuntimeError("the vision session did not write dd_metastate state and meta files")
    if not any(p.suffix == ".fconst" for p in states):
        raise RuntimeError("the vision session did not write its compiled constants")
    # The fused vision node now reads dd_metastate's compiled .fconst, as in the previous public conversion.
    # Language constants are different: they must remain when its first session is left to the user.
    for p in (folder / "cache").glob("*.const"):
        p.unlink()
    return len(states)


def leave():
    """End this process without unloading the Ryzen AI 1.9.0 runtime: after a session has done its work the runtime can
    fail while its DLLs are detached (exit 0xC0000409), on a normal exit and on os._exit alike. TerminateProcess skips
    the detach. Call it only after the results are written and checked."""
    import ctypes
    sys.stdout.flush()
    sys.stderr.flush()
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    kernel32.TerminateProcess(kernel32.GetCurrentProcess(), 0)


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--metastate":
        print("dd_metastate files written:", write_metastate(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])),
              flush=True)
        leave()
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", required=True, help="Ryzen AI 1.9.0 venv Scripts/python.exe")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--deployment", required=True)
    a = ap.parse_args()
    python = pathlib.Path(a.python).resolve()
    tool = python.parent / "onnx_utils.exe"
    if not tool.is_file():
        ap.error(f"{tool} not found")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=str(HERE / "rai_patch190"))
    env["PATH"] = os.pathsep.join([str(python.parent), a.deployment, env.get("PATH", "")])
    env["RYZEN_AI_INSTALLATION_PATH"] = str(pathlib.Path(a.deployment).resolve().parent)
    out = pathlib.Path(a.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(tool), "optimize", "--input-model", str(pathlib.Path(a.input).resolve()),
           "--output-model", str(out / "replaced.onnx"), "vit", "--model-type", "qwen3.5", "--arch", "aie2p"]
    with tempfile.TemporaryDirectory(prefix="h2o-vision-convert-") as work:
        subprocess.run(cmd, env=env, cwd=work, check=True)
    model = out / "replaced.onnx"
    if not model.is_file():
        raise RuntimeError("onnx_utils did not produce replaced.onnx")
    print("position interpolation fixed in", fix_pos_interpolation(model), "places")
    print("copy padding: Gathers added", add_copy_padding(model))
    print("rotary inv_freq relative change", fix_inv_freq(model))
    subprocess.run([str(python), "-B", __file__, "--metastate", str(out), a.deployment], env=env, check=True)

if __name__ == "__main__":
    main()
