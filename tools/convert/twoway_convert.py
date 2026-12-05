"""Two-way reads for an exported language model (the CPU int4 export or the NPU conversion), in place:

- a graph input `bidirectional` (bool [1]); each of the 8 full-attention layers' GroupQueryAttention goes into an If on
  it: false runs the GroupQueryAttention as it was (causal; one-way reads give the same values as before), true runs
  the attention without the causal mask, as the official engine's two-way reads (vllm_xargs attention_mode "bidirectional":
  only the full-attention layers lose the mask, the Gated DeltaNet layers stay causal). The two-way attention is
  computed in float32 from the same rotated q / k and v (the GroupQueryAttention's inputs): kv head h // 4 for query
  head h, the scale of the node, softmax over the past and all of this read's positions; the present key / value are
  the past ones followed by this read's, as the GroupQueryAttention gives them
- outputs residual.10 / .16 / .21 / .26: the hidden state entering those layers (the residual sum the layer's
  input_layernorm SkipSimplifiedLayerNormalization gives as its output 3) at the last position, float16 [batch, 1, H],
  for the shim's residual capture (VLLM_H2O_RESIDUAL_LAYERS=10,16,21,26 in the two-way start)

The graph is saved over <folder>/model.onnx with its weights left where they are (external data, the NPU's model.bin);
the original is kept as <folder>/model_oneway.onnx (and used as the input if it is there, so a second run starts from
the original again).

  python tools/convert/twoway_convert.py <model folder>        (any environment with onnx)
"""
from __future__ import annotations

import pathlib
import shutil
import sys

import onnx
from onnx import TensorProto, helper, numpy_helper
import numpy as np

RES_LAYERS = [10, 16, 21, 26]
FLAG = "bidirectional"


def _const(g, name, values):
    if not any(i.name == name for i in g.initializer):
        g.initializer.append(numpy_helper.from_array(np.array(values, np.int64), name))
    return name


def two_way_branch(g, n, num_heads, kv_heads, scale, p):
    """the nodes of the then-branch for GroupQueryAttention node n (names prefixed p); returns (nodes, outputs)"""
    q, k, v, past_k, past_v = n.input[:5]
    head = None
    for vi in list(g.value_info) + list(g.input):
        if vi.name == past_k:
            head = vi.type.tensor_type.shape.dim[3].dim_value
    if not head:
        raise RuntimeError(f"no head size for {past_k}")
    group = num_heads // kv_heads
    s_q = _const(g, f"tw_shape_q_{num_heads}_{head}", [0, 0, num_heads, head])
    s_kv = _const(g, f"tw_shape_kv_{kv_heads}_{head}", [0, 0, kv_heads, head])
    s_grp = _const(g, f"tw_shape_grp_{kv_heads}_{head}", [0, kv_heads, -1, head])
    s_heads = _const(g, f"tw_shape_heads_{num_heads}_{head}", [0, num_heads, -1, head])
    s_out = _const(g, f"tw_shape_out_{num_heads * head}", [0, 0, num_heads * head])
    sc = f"tw_scale_{p}"
    g.initializer.append(numpy_helper.from_array(np.array(scale, np.float32), sc))
    N = lambda op, ins, outs, **kw: helper.make_node(op, ins, outs, name=f"{p}/{outs[0].split('/')[-1]}", **kw)  # noqa: E731
    nodes = [
        N("Cast", [q], [f"{p}/q32"], to=TensorProto.FLOAT),
        N("Reshape", [f"{p}/q32", s_q], [f"{p}/q4"]),
        N("Transpose", [f"{p}/q4"], [f"{p}/qt"], perm=[0, 2, 1, 3]),                 # [B, Nq, S, D]
        N("Mul", [f"{p}/qt", sc], [f"{p}/qs"]),
        N("Reshape", [f"{p}/qs", s_grp], [f"{p}/qg"]),                               # [B, Nkv, group * S, D]
        N("Reshape", [k, s_kv], [f"{p}/k4"]),
        N("Transpose", [f"{p}/k4"], [f"{p}/kt"], perm=[0, 2, 1, 3]),                 # [B, Nkv, S, D]
        N("Concat", [past_k, f"{p}/kt"], [f"{p}/present_k"], axis=2),
        N("Reshape", [v, s_kv], [f"{p}/v4"]),
        N("Transpose", [f"{p}/v4"], [f"{p}/vt"], perm=[0, 2, 1, 3]),
        N("Concat", [past_v, f"{p}/vt"], [f"{p}/present_v"], axis=2),
        N("Cast", [f"{p}/present_k"], [f"{p}/k32"], to=TensorProto.FLOAT),
        N("Transpose", [f"{p}/k32"], [f"{p}/kT"], perm=[0, 1, 3, 2]),                # [B, Nkv, D, T]
        N("MatMul", [f"{p}/qg", f"{p}/kT"], [f"{p}/scores"]),                       # [B, Nkv, group * S, T]
        N("Softmax", [f"{p}/scores"], [f"{p}/probs"], axis=-1),
        N("Cast", [f"{p}/present_v"], [f"{p}/v32"], to=TensorProto.FLOAT),
        N("MatMul", [f"{p}/probs", f"{p}/v32"], [f"{p}/o"]),                        # [B, Nkv, group * S, D]
        N("Reshape", [f"{p}/o", s_heads], [f"{p}/oh"]),                              # [B, Nq, S, D]
        N("Transpose", [f"{p}/oh"], [f"{p}/ot"], perm=[0, 2, 1, 3]),
        N("Reshape", [f"{p}/ot", s_out], [f"{p}/o3"]),
        N("Cast", [f"{p}/o3"], [f"{p}/out"], to=TensorProto.FLOAT16),
    ]
    assert group * kv_heads == num_heads
    return nodes, [f"{p}/out", f"{p}/present_k", f"{p}/present_v"]


def convert(folder: pathlib.Path):
    model, orig = folder / "model.onnx", folder / "model_oneway.onnx"
    if not orig.exists():
        shutil.copy2(model, orig)
    m = onnx.load(str(orig), load_external_data=False)
    g = m.graph
    if any(i.name == FLAG for i in g.input):
        raise RuntimeError(f"{orig} already has {FLAG}")
    g.input.append(helper.make_tensor_value_info(FLAG, TensorProto.BOOL, [1]))
    types = {vi.name: vi.type.tensor_type.elem_type for vi in list(g.value_info) + list(g.input) + list(g.output)}
    new_nodes, swapped = [], 0
    for n in g.node:
        if n.op_type != "GroupQueryAttention":
            new_nodes.append(n)
            continue
        a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
        layer = n.name.split("/")[2]                                          # /model/layers.3/attn/...
        p = f"/model/{layer}/attn/two_way"
        then_nodes, then_outs = two_way_branch(g, n, a["num_heads"], a["kv_num_heads"], a["scale"], p)
        gqa = onnx.NodeProto()
        gqa.CopyFrom(n)
        else_outs = [f"/model/{layer}/attn/one_way/{o.split('/')[-1]}" for o in n.output]
        del gqa.output[:]
        gqa.output.extend(else_outs)
        out_types = [types.get(o, TensorProto.FLOAT16) for o in n.output]
        then_g = helper.make_graph(then_nodes, f"{p}/then", [],
                                   [helper.make_tensor_value_info(o, t, None) for o, t in zip(then_outs, out_types)])
        else_g = helper.make_graph([gqa], f"{p}/else", [],
                                   [helper.make_tensor_value_info(o, t, None) for o, t in zip(else_outs, out_types)])
        new_nodes.append(helper.make_node("If", [FLAG], list(n.output), name=f"/model/{layer}/attn/If",
                                          then_branch=then_g, else_branch=else_g))
        swapped += 1
    if swapped != 8:
        raise RuntimeError(f"expected 8 GroupQueryAttention nodes, found {swapped}")
    # the residual entering layers 10 / 16 / 21 / 26 at the last position
    starts, ends, axes = (_const(g, "res_starts", [-1]), _const(g, "res_ends", [np.iinfo(np.int64).max]),
                          _const(g, "res_axes", [1]))
    by_name = {nd.name: nd for nd in new_nodes}
    for L in RES_LAYERS:
        ln = by_name[f"/model/layers.{L}/input_layernorm/SkipLayerNorm"]
        if len(ln.output) < 4 or not ln.output[3]:
            raise RuntimeError(f"layer {L}'s input_layernorm has no residual output")
        out = f"residual.{L}"
        new_nodes.append(helper.make_node("Slice", [ln.output[3], starts, ends, axes], [out], name=f"/model/{out}/Slice"))
        g.output.append(helper.make_tensor_value_info(out, types.get(ln.output[3], TensorProto.FLOAT16),
                                                      ["batch_size", 1, None]))
    del g.node[:]
    g.node.extend(new_nodes)
    onnx.save(m, str(model))
    return swapped


def main():
    folder = pathlib.Path(sys.argv[1])
    print(f"{folder}: {convert(folder)} attentions switchable, residual outputs {RES_LAYERS}")


if __name__ == "__main__":
    main()
