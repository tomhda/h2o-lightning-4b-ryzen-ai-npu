"""Export Qwen3.5 with a user-supplied ONNX Runtime GenAI 0.14 models folder.
The wrapper preserves float32 norm and decay constants, maps transformers' rope names and keeps k_quant's head
at four bits. It changes no installed package. --config-only builds the configuration without loading weights.
"""
from __future__ import annotations
import argparse
import contextlib
import functools
import json
import importlib.util
import pathlib
import re
import sys
import tempfile
import time


# At block 128, 16,384 groups are 8 MiB in float32. The CPU routine's dozen-plus scratch arrays then take
# roughly 0.1-0.2 GiB instead of tens of GiB for the whole head; its required float64 output is allocated once.
K_QUANT_GROUPS_PER_CHUNK = 16_384


def _chunked_k_quant_cpu(original, groups_per_chunk=K_QUANT_GROUPS_PER_CHUNK):
    """Keep ORT's per-group arithmetic and result dtypes, bounding only the number of live groups."""
    import numpy as np

    if groups_per_chunk <= 0:
        raise ValueError("groups_per_chunk must be positive")

    @functools.wraps(original)
    def quant_tensor_k_quant_cpu(data, num_bits=4, group_size=32):
        data = np.asarray(data)
        if group_size <= 0 or data.size % group_size or data.size <= groups_per_chunk * group_size:
            return original(data, num_bits, group_size)
        groups = data.size // group_size
        # rtn_quantize passes weight.T. Reshaping that entire strided view would copy the full head (2.37 GiB).
        # flat slices copy only one chunk in C order; a contiguous input can use views without that copy.
        rows = data.reshape(-1, group_size) if data.flags.c_contiguous else None
        result = None
        for start in range(0, groups, groups_per_chunk):
            stop = min(start + groups_per_chunk, groups)
            chunk = (rows[start:stop] if rows is not None
                     else data.flat[start * group_size:stop * group_size].reshape(-1, group_size))
            parts = original(chunk, num_bits, group_size)
            if result is None:
                result = tuple(np.empty((groups, *part.shape[1:]), dtype=part.dtype) for part in parts)
            for dest, part in zip(result, parts):
                dest[start:stop] = part
            # Do not retain a previous chunk, or accumulate outputs for a full-size concatenate copy.
            del chunk, parts, part
        return result

    return quant_tensor_k_quant_cpu


@contextlib.contextmanager
def _cpu_k_quant_chunks(groups_per_chunk=K_QUANT_GROUPS_PER_CHUNK):
    from onnxruntime.quantization.neural_compressor import weight_only

    original = weight_only.quant_tensor_k_quant_cpu
    weight_only.quant_tensor_k_quant_cpu = _chunked_k_quant_cpu(original, groups_per_chunk)
    try:
        # The unchanged CUDA routine resolves this module global when CuPy/CUDA is unavailable.
        yield
    finally:
        weight_only.quant_tensor_k_quant_cpu = original


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--builder", help="ONNX Runtime GenAI 0.14 models folder; default: installed 0.14.1")
    ap.add_argument("--config-only", action="store_true")
    ap.add_argument("--int4-head", action="store_true")
    ap.add_argument("--extra", nargs="*", default=["include_hidden_states=true", "int4_block_size=128"])
    a = ap.parse_args()
    if a.builder:
        builder = pathlib.Path(a.builder).resolve()
    else:
        from importlib.metadata import version
        if version("onnxruntime-genai") != "0.14.1":
            ap.error("install environments/convert.txt or supply --builder with a tested 0.14 models folder")
        builder = pathlib.Path(importlib.util.find_spec("onnxruntime_genai").origin).parent / "models"
    if not (builder / "builder.py").is_file():
        ap.error(f"no builder.py in {builder}")
    sys.path.insert(0, str(builder))
    import builder as B
    import torch
    from safetensors import safe_open
    from builders import base as _base
    INT4_HEAD = a.int4_head
    _from_pretrained = B.AutoConfig.from_pretrained
    def _old_rope_names(cfg):
        for c in (cfg, getattr(cfg, "text_config", None)):
            if c is None:
                continue
            rp = getattr(c, "rope_parameters", None)
            if rp and not getattr(c, "rope_scaling", None):
                c.rope_scaling = dict(rp)
            if rp:
                for k in ("rope_theta", "partial_rotary_factor"):
                    if k in rp and getattr(c, k, None) is None:
                        setattr(c, k, rp[k])
        return cfg


    class _AutoConfig:
        @staticmethod
        def from_pretrained(*a, **k):
            return _old_rope_names(_from_pretrained(*a, **k))


    B.AutoConfig = _AutoConfig

    FLOAT32_PARAMS = re.compile(
        r"model\.language_model\.(norm\.weight|layers\.\d+\.(input_layernorm|post_attention_layernorm)\.weight"
        r"|layers\.\d+\.self_attn\.[qk]_norm\.weight|layers\.\d+\.linear_attn\.(A_log|norm\.weight))")
    _load_weights = _base.Model.load_weights


    def _load_weights_float32_constants(self, input_path):
        # read the constants before the model is loaded: opening the safetensors files again while the loaded model maps
        # them crashes (access violation in torch's storage) on Windows
        folder = pathlib.Path(input_path)
        index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
        wanted = {}
        for key, file in index.items():
            if FLOAT32_PARAMS.fullmatch(key):
                wanted.setdefault(file, []).append(key)
        values = {}
        for file, keys in wanted.items():
            with safe_open(str(folder / file), framework="pt", device="cpu") as f:
                for key in keys:
                    values[key] = f.get_tensor(key).to(torch.float32).clone()
        model = _load_weights(self, input_path)
        params = dict(model.named_parameters())
        done = 0
        for key, value in values.items():
            name = next((n for n in (key, key.replace("model.language_model.", "model.", 1)) if n in params), None)
            if name is None:
                raise RuntimeError(f"no loaded parameter for {key}")
            if value.shape != params[name].shape:
                raise RuntimeError(f"shape differs for {key}: {tuple(value.shape)} vs {tuple(params[name].shape)}")
            params[name].data = value
            done += 1
        expected = 2 * 32 + 2 * 8 + 1 + 2 * 24
        if done != expected:
            raise RuntimeError(f"put back {done} float32 parameters, expected {expected}")
        print(f"float32 constants: put back {done} parameters from the checkpoint", flush=True)
        return model


    _base.Model.load_weights = _load_weights_float32_constants

    # The 0.14 builder promotes k_quant's head to 8 bits unconditionally. Its tied-embedding path already uses
    # int8_lm_head=False for k_quant, so removing this override also matches its Q4G{block_size} weight reference.
    if INT4_HEAD:
        _make_algo_config = getattr(_base.Model, "make_algo_config", None) or _base.Model.make_int4_algo_config

        def _make_algo_config_int4_head(self, quant_method):
            config = _make_algo_config(self, quant_method)
            if quant_method == "k_quant":
                config.customized_weight_config.pop("/lm_head/MatMul", None)
            return config

        if hasattr(_base.Model, "make_algo_config"):
            _base.Model.make_algo_config = _make_algo_config_int4_head
        else:
            _base.Model.make_int4_algo_config = _make_algo_config_int4_head


    extra = B.parse_extra_options(a.extra, "dml")
    if a.int4_head and extra.get("int4_algo_config") != "k_quant":
        ap.error("--int4-head requires --extra int4_algo_config=k_quant")
    if a.config_only:
        extra["config_only"] = True
    t = time.perf_counter()
    cpu_chunks = (_cpu_k_quant_chunks() if extra.get("int4_algo_config") == "k_quant" and not a.config_only
                  else contextlib.nullcontext())
    if extra.get("int4_algo_config") == "k_quant" and not a.config_only:
        print(f"k_quant CPU fallback: at most {K_QUANT_GROUPS_PER_CHUNK} groups per chunk", flush=True)
    with tempfile.TemporaryDirectory(prefix="h2o-export-") as cache, cpu_chunks:
        B.create_model("", a.model, a.out, "int4", "dml", cache, **extra)
    if not a.config_only:
        import onnx
        graph = onnx.load(str(pathlib.Path(a.out) / "model.onnx"), load_external_data=False).graph
        matmuls = [n for n in graph.node if n.op_type == "MatMulNBits"]
        attrs = [{v.name: onnx.helper.get_attribute_value(v) for v in n.attribute} for n in matmuls]
        if len(matmuls) != 249 or any(v.get("bits") != 4 or v.get("block_size") != 128 for v in attrs):
            raise RuntimeError("expected 249 four-bit MatMulNBits nodes with block size 128, including lm_head")
        print("export graph: 249 MatMulNBits, bits=4, block_size=128", flush=True)
    print(f"export done in {time.perf_counter() - t:.0f}s -> {a.out}", flush=True)

if __name__ == "__main__":
    main()
