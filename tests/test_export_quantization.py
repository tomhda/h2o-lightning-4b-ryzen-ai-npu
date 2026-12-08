"""CPU-only checks against ORT's actual k_quant implementation, including its no-CuPy call path."""
import contextlib
import io
import pathlib
import sys
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnxruntime.quantization import matmul_nbits_quantizer as quantizer
from onnxruntime.quantization.neural_compressor import weight_only

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools" / "convert"))
import export_oga


class KQuantChunkTest(unittest.TestCase):
    def assert_bits_equal(self, actual, expected):
        self.assertEqual(len(actual), 3)
        for a, b in zip(actual, expected):
            self.assertEqual(a.shape, b.shape)
            self.assertEqual(a.dtype, b.dtype)
            # Compare bytes, including signed zero and any NaN payloads, without full-size tobytes copies.
            for start in range(0, len(a), 4096):
                np.testing.assert_array_equal(a[start:start + 4096].view(np.uint8),
                                              b[start:start + 4096].view(np.uint8))

    def check_tensor(self, data, group_size, num_bits=4, groups_per_chunk=export_oga.K_QUANT_GROUPS_PER_CHUNK):
        original = weight_only.quant_tensor_k_quant_cpu
        with np.errstate(divide="ignore", invalid="ignore"):
            expected = original(data, num_bits, group_size)
            with patch.object(weight_only, "quant_tensor_k_quant_cpu", wraps=original) as called:
                chunked = export_oga._chunked_k_quant_cpu(called, groups_per_chunk)
                with patch.object(np, "reshape", wraps=np.reshape) as reshaped:
                    actual = chunked(data, num_bits=num_bits, group_size=group_size)
                    self.assertTrue(all(c.args[0].size <= groups_per_chunk * group_size
                                        for c in reshaped.call_args_list))
                sizes = [c.args[0].size // group_size for c in called.call_args_list]
        self.assertEqual(sum(sizes), data.size // group_size)
        self.assertLessEqual(max(sizes), groups_per_chunk)
        self.assert_bits_equal(actual, expected)

    def test_default_chunk_limit_and_constant_groups(self):
        n = export_oga.K_QUANT_GROUPS_PER_CHUNK * 3 + 17
        data = np.random.default_rng(190).standard_normal((n, 128), dtype=np.float32)
        # Exercise zero-range groups on both sides of chunk boundaries, plus the final partial chunk.
        for at, value in [(0, 0), (16383, 3.5), (16384, -2), (32768, -0.0), (n - 1, 9)]:
            data[at] = value
        before = data.copy()
        self.check_tensor(data, 128)
        np.testing.assert_array_equal(data, before)

    def test_transposed_head_layout_does_not_reshape_the_whole_input(self):
        # The real head has K=2,560, with 20 groups per output row. Use the same strides and four chunks.
        n = export_oga.K_QUANT_GROUPS_PER_CHUNK * 3 // 20 + 7
        data = np.random.default_rng(191).standard_normal((2560, n), dtype=np.float32).T
        data[0] = 0
        self.assertFalse(data.flags.c_contiguous)
        self.check_tensor(data, 128)

    def test_dtypes_group_sizes_and_strided_tensor(self):
        rng = np.random.default_rng(192)
        for dtype, group_size, bits in [(np.float16, 32, 4), (np.float64, 128, 8)]:
            with self.subTest(dtype=dtype, group_size=group_size, bits=bits):
                data = rng.standard_normal((13, 7, group_size * 2)).astype(dtype)[:, :, ::2]
                data[0] = 1
                self.check_tensor(data, group_size, bits, groups_per_chunk=23)

    def test_small_and_empty_inputs_keep_original_results(self):
        original = weight_only.quant_tensor_k_quant_cpu
        chunked = export_oga._chunked_k_quant_cpu(original)
        for n in (0, 1, 19):
            data = np.ones((n, 128), dtype=np.float32)
            with np.errstate(divide="ignore", invalid="ignore"):
                self.assert_bits_equal(chunked(data, group_size=128), original(data, group_size=128))

    def test_quantizer_reaches_chunked_cpu_via_unchanged_cuda_fallback(self):
        original_cpu = weight_only.quant_tensor_k_quant_cpu
        original_cuda = weight_only.quant_tensor_k_quant_cuda
        weight = np.random.default_rng(193).standard_normal((256, 97), dtype=np.float32)
        weight[:, 0] = 0

        def run_quantizer():
            model = onnx.helper.make_model(onnx.helper.make_graph(
                [onnx.helper.make_node("MatMul", ["x", "w"], ["y"], name="projection")], "test",
                [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 256])],
                [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 97])],
                [onnx.numpy_helper.from_array(weight, name="w")]),
                opset_imports=[onnx.helper.make_opsetid("", 21)])
            q = quantizer.MatMulNBitsQuantizer(model, block_size=128,
                                              algo_config=quantizer.KQuantWeightOnlyQuantConfig())
            q.process()
            return q.model.model.SerializeToString(deterministic=True)

        # Force ImportError even on a test host with CuPy installed; no GPU or NPU is used.
        with patch.dict(sys.modules, {"cupy": None}), np.errstate(divide="ignore", invalid="ignore"), \
                contextlib.redirect_stdout(io.StringIO()):
            expected = run_quantizer()
            with patch.object(weight_only, "quant_tensor_k_quant_cpu", wraps=original_cpu) as called:
                with export_oga._cpu_k_quant_chunks(groups_per_chunk=53):
                    replacement = weight_only.quant_tensor_k_quant_cpu
                    self.assertIs(weight_only.quant_tensor_k_quant_cuda, original_cuda)
                    self.assertIs(original_cuda.__globals__["quant_tensor_k_quant_cpu"], replacement)
                    self.assertIs(weight_only.rtn_quantize.__globals__["quant_tensor_k_quant_cuda"], original_cuda)
                    actual = run_quantizer()
                self.assertIs(weight_only.quant_tensor_k_quant_cpu, called)
                self.assertEqual([c.args[0].shape[0] for c in called.call_args_list], [53, 53, 53, 35])
        self.assertEqual(actual, expected)  # includes packed weights, scales, zero points and graph attributes
        self.assertIs(weight_only.quant_tensor_k_quant_cpu, original_cpu)

    def test_patch_is_restored_on_error(self):
        original = weight_only.quant_tensor_k_quant_cpu
        with self.assertRaisesRegex(RuntimeError, "stop"):
            with export_oga._cpu_k_quant_chunks():
                raise RuntimeError("stop")
        self.assertIs(weight_only.quant_tensor_k_quant_cpu, original)


if __name__ == "__main__":
    unittest.main()
