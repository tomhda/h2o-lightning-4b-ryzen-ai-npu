"""Loaded at the start of every Python process that has this folder on PYTHONPATH (set only for Ryzen AI 1.9.0's
model_generate and the onnx_utils it starts, for h2o-lightning-4b). The installed Ryzen AI 1.9.0 package is not changed.

1. The ONNX Runtime 1.30 CPU kernels of CausalConvWithState and LpNormalization take float32 only, so the ORT
   optimisation model_generate runs first wraps every one of them in Casts (InsertedPrecisionFreeCast_*: 4 inputs and 2
   outputs of each CausalConvWithState, the input and output of each LpNormalization). onnx_utils absorbs such Casts into
   the operators listed in passes/llm/op_indices.py (llm.absorb_transformation_ops; LinearAttention is listed), but these
   two are not, so the Cast between CausalConvWithState and its Split stays and the Gated DeltaNet conv fusions
   (llm.eager.causal_conv_state_split_rmsnorm, llm.fusion.token.causal_conv_state_split_rmsnorm) match nothing; the
   token fusion then stops ("Expected one pattern, got 0" in llm.dd_graph.llm_token_to_dd: the CPU conv splits the
   NPU region). Here the two operators are added to the lists. An operator that stays on the CPU gets its Casts back in
   llm.unabsorb_transformation_ops, so its computation is unchanged.
   The conv fusions take the conv weight (input 1) and bias (input 2) as float32 constants (the eager one reshapes the
   weight and declares the result float32; AMD's Qwen3.5_4B_rai_1.9.0_npu has both in float32). The export stores them
   in float16 with a Cast to float32 in front, so where such a Cast on a constant is absorbed, the constant itself is
   converted to float32 (the value the Cast gave), instead of leaving the float16 constant behind it.
2. The token fusion (llm.dd_graph.llm_token_to_dd) puts all 32 layers, the final norm and the head in one
   DynamicDispatch node; its outputs come from matcher.find_outputs_by_nodes, which drops every tensor that a node of
   the region also reads. The final norm's output is read by the head inside the region and is also the graph output
   hidden_states (the export's include_hidden_states, the float32 head applied by the client), so it was dropped and
   the Cast to hidden_states read a tensor nothing produced (onnxruntime: "Nodes in a graph must be topologically
   sorted"). AMD's model has no hidden_states output. Here a tensor of the region that a node outside it reads is kept
   as an output too.
3. By default the strategy builder prunes the whole last layer of the prompt read to one position (prune_logits True:
   o_proj, the last SSMLP and lm_head get prune_enable), since onnxruntime-genai only takes the last position's
   logits. The hidden_states output comes from that last SSMLP, and was wrong at every position, the last included
   (cosine 0.80 to the CPU's; the states the read leaves were right). Here the default becomes "lmhead", the builder's
   own mode that prunes lm_head only and keeps the last layer at every position (an explicit --prune-logits /
   --no-prune-logits is left as given).
4. The vision encoder (onnx_utils optimize vit --model-type qwen3.5 --arch aie2p, from vision_convert.py --rai190): the
   ORT optimisation of its preprocessing (model_preprocessing/qwen3_vision.optimize, ORT 1.30) fuses each MLP's bias
   Add and Gelu (approximate tanh) into com.microsoft BiasGelu, the erf Gelu. The NPU gemm replacement
   (qwen35_vision_stx.matmul_add_to_sd_gemm) takes MatMul + Add + Gelu or MatMul + FastGelu and not BiasGelu, so the 25
   Gelus stayed on the CPU, the NPU nodes did not become one DynamicDispatch node, and the model did not load
   ("com.ryzenai:SDConv is not a registered function"); AMD's Qwen3.5_4B_rai_1.9.0_npu has the Gelu inside the gemm.
   Here that ORT session runs with BiasGeluFusion disabled, so the Add and the tanh Gelu reach the gemm replacement.
"""


def _absorb_conv_and_lpnorm_casts():
    try:
        from ryzenai_onnx_utils.passes.llm import op_indices as O
    except Exception:  # noqa: BLE001  (another environment: nothing to patch)
        return
    for table, extra in ((O.INPUT_INDICES_ABSORB_CASTS, {"CausalConvWithState": [0, 1, 2, 3], "LpNormalization": [0]}),
                         (O.OUTPUT_INDICES_ABSORB_CASTS, {"CausalConvWithState": [0, 1], "LpNormalization": [0]})):
        for op, indices in extra.items():
            table.setdefault(op, indices)

    import onnx
    from ryzenai_onnx_utils import matcher as M
    from ryzenai_onnx_utils.passes.llm import absorb_transformation_ops as A
    if getattr(A, "_h2o_patched", False):
        return
    original = A.absorb_cast

    def absorb_cast(cast_node, node, extractor, is_input):
        absorbed, from_dtype = original(cast_node, node, extractor, is_input)
        source = cast_node.input[0]
        if (absorbed and is_input and node.op_type == "CausalConvWithState"
                and any(node.input[i] == source for i in (1, 2)) and M.is_initializer_or_const(source, extractor)):
            to = M.get_attribute(cast_node, "to")
            value = M.get_initializer_or_const(source, extractor)
            M.replace_tensors([onnx.numpy_helper.from_array(
                value.astype(onnx.helper.tensor_dtype_to_np_dtype(to)), name=source)], extractor)
        return absorbed, from_dtype

    A.absorb_cast = absorb_cast
    A._h2o_patched = True


_absorb_conv_and_lpnorm_casts()


def _keep_outputs_read_outside():
    try:
        from ryzenai_onnx_utils import matcher as M
    except Exception:  # noqa: BLE001
        return
    if getattr(M, "_h2o_patched", False):
        return
    original = M.find_outputs_by_nodes

    def find_outputs_by_nodes(nodes, graph=None, include_global_outputs=False, extra_outputs=None):
        nodes = list(nodes)
        found = original(nodes, graph, include_global_outputs, extra_outputs)
        if graph is None:
            return found
        def key(n):     # protobuf may hand out a new wrapper for the same node, so not id()
            return n.name, tuple(n.output)

        # only nodes whose results reach a graph output count: the passes leave Casts nobody reads any more (removed
        # at the end), and the tensors they read must not become outputs of the region
        producer = {o: n for n in graph.node for o in n.output if o}
        live, stack = set(), [o.name for o in graph.output]
        while stack:
            n = producer.get(stack.pop())
            if n is None or key(n) in live:
                continue
            live.add(key(n))
            stack.extend(i for i in n.input if i)
        inside = {key(n) for n in nodes}
        read_outside = {i for n in graph.node if key(n) not in inside and key(n) in live for i in n.input}
        missing = [o for n in nodes for o in n.output if o and o in read_outside and o not in found]
        if not missing:
            return found
        wanted = set(found) | set(missing)
        ordered = []
        for n in nodes:
            for o in n.output:
                if o in wanted and o not in ordered:
                    ordered.append(o)
        return ordered

    M.find_outputs_by_nodes = find_outputs_by_nodes
    M._h2o_patched = True


_keep_outputs_read_outside()


def _prune_lm_head_only():
    try:
        from ryzenai_onnx_utils.strategy_builder.llm import builder as B
    except Exception:  # noqa: BLE001
        return
    cls = B.LlmModelBase
    if getattr(cls, "_h2o_patched", False):
        return
    original = cls._prune_logits

    def _prune_logits(self, default_val, offloaded_operators=None):
        if default_val is True and getattr(self.args, "prune_logits", None) is None:
            default_val = "lmhead"
        return original(self, default_val, offloaded_operators)

    cls._prune_logits = _prune_logits
    cls._h2o_patched = True


_prune_lm_head_only()


def _no_bias_gelu_in_vision_preprocess():
    try:
        from ryzenai_onnx_utils.model_preprocessing import qwen3_vision as Q
    except Exception:  # noqa: BLE001
        return
    if getattr(Q, "_h2o_patched", False):
        return
    import types
    real = Q.rt
    proxy = types.ModuleType(real.__name__)
    proxy.__dict__.update({k: v for k, v in vars(real).items() if not k.startswith("__")})

    def InferenceSession(*args, **kwargs):  # noqa: N802  (onnxruntime's name)
        kwargs.setdefault("disabled_optimizers", ["BiasGeluFusion"])
        return real.InferenceSession(*args, **kwargs)

    proxy.InferenceSession = InferenceSession
    Q.rt = proxy
    Q._h2o_patched = True


_no_bias_gelu_in_vision_preprocess()
