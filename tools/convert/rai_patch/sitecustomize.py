"""Loaded at the start of every Python process that has this folder on PYTHONPATH; tools/convert/npu_convert.py sets it only
for model_generate and the onnx_utils it starts. The installed Ryzen AI 1.8.0 package is not changed. What it does for
h2o-lightning-4b (Qwen3.5), each explained where it is done below:
1. the shape inference of CausalConvWithState and LinearAttention, without which the conversion stops;
2. the MatMulNBits with a fused Sigmoid / Softplus only for blocks of 128 (the runtime has those kernels for 128 only);
3. MatMulNBits with N below 64 left on the CPU (the NPU result for N 32 is wrong);
4. LinearAttention left on the CPU (the NPU op gives NaN);
5. no SSMLP / NPU SkipSimplifiedLayerNormalization (wrong from the second position on / does not load);
6. no NPU SimplifiedLayerNormalization (wrong on a read that continues from past state).
Each of 4 to 6 has an environment variable that keeps AMD's choice, to check a later release.

Ryzen AI 1.8.0's onnx_utils infers the shapes of a model with one module per operator type
(ryzenai_onnx_utils.shape_inference.<op_type>, found with importlib) and has none for the two operators of Qwen3.5's
Gated DeltaNet layers, com.microsoft CausalConvWithState and LinearAttention. Its shape inference then stops at the first
CausalConvWithState ("No shape inference script found"), and the pass llm.add_fp16_casts fails on the Cast that ONNX
Runtime put after LinearAttention, which has no type ("InsertedPrecisionFreeCast_.../LinearAttention/output_0 not found
in graph"). This registers the two modules in sys.modules, where importlib finds them; the installed package is not
changed.

The shapes, as the operators define them (onnxruntime contrib ops):
- CausalConvWithState(input [B, C, S], weight [C, 1, K], bias [C], past_state [B, C, K-1]) ->
  output: as input; present_state: as past_state ([B, C, K-1] from the weight when there is no past state)
- LinearAttention(query [B, S, Hq*Dk], key [B, S, Hq*Dk], value [B, S, Hkv*Dv], past_state [B, Hkv, Dk, Dv], decay,
  beta) -> output: as value; present_state: as past_state ([B, Hkv, Dk, Dv] from the attributes when there is none)
"""
import sys
import types


def _vi(name, dtype, shape):
    import onnx
    return onnx.helper.make_tensor_value_info(name, dtype, list(shape))


def _causal_conv_with_state(node, extractor):
    from ryzenai_onnx_utils import matcher as M
    x = node.input[0]
    extractor.vimap[node.output[0]] = _vi(node.output[0], M.get_dtype(x, extractor), M.get_shape(x, extractor))
    if len(node.output) > 1 and node.output[1]:
        if len(node.input) > 3 and node.input[3]:
            past = node.input[3]
            dtype, shape = M.get_dtype(past, extractor), M.get_shape(past, extractor)
        else:
            b, c = M.get_shape(x, extractor)[:2]
            k = M.get_shape(node.input[1], extractor)[-1]
            dtype, shape = M.get_dtype(x, extractor), (b, c, k - 1)
        extractor.vimap[node.output[1]] = _vi(node.output[1], dtype, shape)


def _linear_attention(node, extractor):
    import onnx
    from ryzenai_onnx_utils import matcher as M
    q, k, v = node.input[0], node.input[1], node.input[2]
    extractor.vimap[node.output[0]] = _vi(node.output[0], M.get_dtype(q, extractor), M.get_shape(v, extractor))
    if len(node.output) > 1 and node.output[1]:
        if len(node.input) > 3 and node.input[3]:
            past = node.input[3]
            dtype, shape = M.get_dtype(past, extractor), M.get_shape(past, extractor)
        else:
            hq = onnx.helper.get_node_attr_value(node, "q_num_heads")
            hkv = onnx.helper.get_node_attr_value(node, "kv_num_heads")
            b = M.get_shape(q, extractor)[0]
            dk = M.get_shape(k, extractor)[-1] // hq
            dv = M.get_shape(v, extractor)[-1] // hkv
            dtype, shape = M.get_dtype(q, extractor), (b, hkv, dk, dv)
        extractor.vimap[node.output[1]] = _vi(node.output[1], dtype, shape)


for _op, _fn in (("CausalConvWithState", _causal_conv_with_state), ("LinearAttention", _linear_attention)):
    _name = f"ryzenai_onnx_utils.shape_inference.{_op}"
    if _name not in sys.modules:
        _m = types.ModuleType(_name)
        _m.infer_outputs = _fn
        sys.modules[_name] = _m


# The eager pass llm.eager.matmulnbits puts a Sigmoid or Softplus that follows a MatMulNBits into the NPU MatMulNBits
# (in Qwen3.5: in_proj_b -> Sigmoid, in_proj_a -> Softplus). The runtime has those kernels (mladfsig / mladfsp in
# dyn_bins.zip) for blocks of 128 only, and fails at session creation for another block size ("Target Shape (K: 2560,
# N: 640, Gs: 32) ... not supported"); the plain NPU MatMulNBits has the shape for blocks of 32. So the two patterns with
# an activation are kept for blocks of 128 only; other MatMulNBits are taken by the plain pattern, and the Sigmoid or
# Softplus stays an ONNX op after it.
def _fuse_activation_for_block128_only():
    try:
        from ryzenai_onnx_utils import matcher as M
        from ryzenai_onnx_utils.passes.llm.eager import matmulnbits as P
    except Exception:  # noqa: BLE001  (another environment: nothing to patch)
        return

    def only_block128(fn):
        def replacement(extractor, pass_id, subgraph, params):
            if M.get_attribute(subgraph[0], "block_size", 0) != 128:
                return subgraph, [], None
            return fn(extractor, pass_id, subgraph, params)
        return replacement

    # The plain NPU MatMulNBits is wrong for N = 32 (in_proj_a / in_proj_b: K 2560, N 32, blocks of 32, run as N 640):
    # its output differs from the CPU op from the first position on (cosine about 0.5 or below per position), while the
    # padded wider ones (in_proj_qkv N 8192 run as 14336, out_proj, MLP) match. So a MatMulNBits with N below 64 stays
    # the onnxruntime CPU op; at 2560 x 32 it costs little.
    def not_small_n(fn):
        def replacement(extractor, pass_id, subgraph, params):
            if M.get_attribute(subgraph[0], "N", 0) < 64:
                return subgraph, [], None
            return fn(extractor, pass_id, subgraph, params)
        return replacement

    if len(P.REPLACEMENT) == 3 and not getattr(P, "_h2o_patched", False):
        P.REPLACEMENT[0] = only_block128(P.REPLACEMENT[0])
        P.REPLACEMENT[1] = only_block128(P.REPLACEMENT[1])
        P.REPLACEMENT[2] = not_small_n(P.REPLACEMENT[2])
        P._h2o_patched = True


_fuse_activation_for_block128_only()


# The NPU LinearAttention (com.ryzenai, from the pass llm.eager.linear_attention) returns NaN for a head whose decay is
# strongly negative: h2o-lightning-4b's layer 1, head 17 (decay down to -58.75 per token) gives NaN from the first
# position on a random input, and the shim's start-up probe (a 255-option question) gets an invalid log-probability; the
# inputs of that LinearAttention are all finite and the CPU op gives finite results on the same input. So the
# LinearAttention (and the fusion that feeds the NPU one) stays the onnxruntime CPU op; the matmuls, norms and MLPs
# around it are still converted. H2O_RAI_NPU_LINEAR_ATTENTION=1 keeps AMD's choice (to check a later release).
def _linear_attention_on_cpu():
    import os
    if os.environ.get("H2O_RAI_NPU_LINEAR_ATTENTION") == "1":
        return
    try:
        from ryzenai_onnx_utils.strategy_builder.llm.models import qwen3_5 as Q
    except Exception:  # noqa: BLE001
        return
    Q.Qwen3_5.eager_excluded_passes = set(Q.Qwen3_5.eager_excluded_passes) | {
        "llm.eager.linear_attention", "llm.eager.causal_conv_state_split_rmsnorm"}


_linear_attention_on_cpu()


# The NPU SSMLP (llm.eager.ssmlp: the post-attention SkipSimplifiedLayerNormalization, the MLP and the next layer's
# SkipSimplifiedLayerNormalization in one op) is right for the first position of a read and wrong from the second on:
# on a real 33-token prompt, layer 0's out_proj output matches the CPU model at every position (cosine 0.9997) and the
# SSMLP outputs (layer 1's input_layernorm outputs 0 and 3) match at position 0 (0.9998) but not at position 1 (0.61,
# 0.78). So that fusion is left out and the MLP's MatMulNBits are converted one by one. The NPU
# SkipSimplifiedLayerNormalization that llm.eager.sslrn then makes keeps its weight in fp16 and the model does not load
# ("Type 'tensor(float16)' of input parameter (model.layers.0.post_attention_layernorm.weight) of operator
# (SkipSimplifiedLayerNormalizationBf) ... is invalid"), so that pass is left out too and the skip norms stay the
# onnxruntime CPU op. H2O_RAI_NPU_SSMLP=1 keeps AMD's choice.
def _no_ssmlp():
    import os
    if os.environ.get("H2O_RAI_NPU_SSMLP") == "1":
        return
    try:
        from ryzenai_onnx_utils.strategy_builder.llm.models import qwen3_5 as Q
    except Exception:  # noqa: BLE001
        return
    Q.Qwen3_5.eager_excluded_passes = set(Q.Qwen3_5.eager_excluded_passes) | {"llm.eager.ssmlp", "llm.eager.sslrn"}


_no_ssmlp()


# The NPU SimplifiedLayerNormalization (SLRN, from llm.eager.simplifiedlayernorm; in Qwen3.5 the per-head norms: the
# gated norm after each LinearAttention, 32 heads of 128, and q_norm) is right on a read without past state and wrong on
# a read that continues from one: on 192 random positions read as 128 then 64, layer 0's gated norm matches numpy at
# every position of the full read and of the first part (cosine 0.99999) and at none of the second part (0.95; per head
# the scale is off by 0.47 to 2.0 on the odd heads), while its input matches the full read exactly. One-way reads
# continue from the kept prefix, so the pass is left out and these norms stay the onnxruntime CPU op.
# H2O_RAI_NPU_SLRN=1 keeps AMD's choice.
def _no_npu_slrn():
    import os
    if os.environ.get("H2O_RAI_NPU_SLRN") == "1":
        return
    try:
        from ryzenai_onnx_utils.strategy_builder.llm.models import qwen3_5 as Q
    except Exception:  # noqa: BLE001
        return
    Q.Qwen3_5.eager_excluded_passes = set(Q.Qwen3_5.eager_excluded_passes) | {"llm.eager.simplifiedlayernorm"}


_no_npu_slrn()
