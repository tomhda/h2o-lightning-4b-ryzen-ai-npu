"""CPU-only contract tests for the shared-state runner and the public one-way interface."""
import pathlib
import io
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import lm_worker


class Value:
    def __init__(self, array):
        self.array = array

    def data_ptr(self):
        return self.array.ctypes.data

    def tensor_size_in_bytes(self):
        return self.array.nbytes

    def data_type(self):
        return "tensor(float)"

    def numpy(self):
        return self.array

    @staticmethod
    def ortvalue_from_numpy_with_onnx_type(buf, elem):
        return Value(buf)

    @staticmethod
    def ortvalue_from_shape_and_type(shape, elem, memory_info=None):
        return Value(np.zeros(shape, dtype=lm_worker.STORAGE[elem]))


class Binding:
    def __init__(self):
        self.inputs, self.outputs = {}, {}

    def bind_ortvalue_input(self, name, value):
        self.inputs[name] = value

    def bind_ortvalue_output(self, name, value):
        self.outputs[name] = value

    def bind_output(self, name):
        self.outputs[name] = None

    def get_outputs(self):
        return list(self.outputs.values())


class Session:
    def get_inputs(self):
        return [types.SimpleNamespace(name=n, type=t, shape=s) for n, t, s in [
            ("inputs_embeds", "tensor(float16)", [1, "sequence_length", 2]),
            ("position_ids", "tensor(int64)", [3, 1, "sequence_length"]),
            ("attention_mask", "tensor(int64)", [1, "total_sequence_length"]),
            ("past_key_values.0.key", "tensor(float)", [1, 1, "past_sequence_length", 2]),
            ("past_key_values.1.conv", "tensor(float)", [1, 2, 3]),
            ("past_key_values.1.recurrent", "tensor(float)", [1, 2, 2]),
        ]]

    def get_outputs(self):
        return [types.SimpleNamespace(name=n) for n in ["hidden_states", "logits", "present.0.key",
                                                       "present.1.conv", "present.1.recurrent"]]

    def io_binding(self):
        return Binding()

    def run_with_iobinding(self, b):
        emb = b.inputs["inputs_embeds"].array
        total = b.inputs["attention_mask"].array.shape[1]
        for name, value in b.inputs.items():
            if name.startswith("past_key_values."):
                assert b.outputs["present." + name.split(".", 1)[1]] is value
                if name.endswith(".key"):
                    value.array[:, :, total - emb.shape[1]:total] = emb[:, None]
                else:
                    value.array += float(emb.sum())
        state = b.inputs["past_key_values.1.recurrent"].array.sum()
        b.outputs["hidden_states"] = Value(np.full((1, emb.shape[1], 2), state, np.float32))
        if "logits" in b.outputs:
            b.outputs["logits"] = Value(np.array([[[state, 0, -state]]], np.float32))


class SharedStateTest(unittest.TestCase):
    def setUp(self):
        with patch.dict(sys.modules, onnxruntime=types.SimpleNamespace(OrtValue=Value)):
            self.lm = lm_worker.LM(Session(), shared_len=16)

    def run_read(self, n=2, **kw):
        return self.lm.run(np.ones((1, n, 2), np.float16), np.zeros((3, 1, n), np.int64), **kw)[0]

    def test_kept_image_is_unchanged_between_questions(self):
        self.run_read(4, keep_name="image")
        original = {p: v.array.copy() for p, v in self.lm.kept["image"]["values"].items()}
        first = self.run_read(2, past_name="image", logits=True)
        self.run_read(3, past_name="image")
        second = self.run_read(2, past_name="image", logits=True)
        np.testing.assert_array_equal(first, second)
        for p, expected in original.items():
            current = self.lm.kept["image"]["values"][p].array
            np.testing.assert_array_equal(current[:, :, :4] if p.endswith(".key") else current,
                                          expected[:, :, :4] if p.endswith(".key") else expected)
        self.assertEqual(self.lm.logits.shape, (3,))

    def test_generation_updates_own_buffers_and_drops_them(self):
        self.run_read(3, keep_name="box", generation=True)
        before = self.lm.generating["box"]["values"]["past_key_values.1.conv"]
        self.run_read(1, past_name="box", keep_name="box", generation=True)
        self.assertIs(before, self.lm.generating["box"]["values"]["past_key_values.1.conv"])
        self.assertEqual(self.lm.generating["box"]["len"], 4)
        self.assertFalse(self.lm.kept)
        self.lm.drop("box", generation=True)
        self.assertFalse(self.lm.generating)

    def test_lru_and_context_limit(self):
        for n in range(5):
            self.run_read(2, keep_name=str(n))
        self.assertEqual(list(self.lm.kept), ["1", "2", "3", "4"])
        with self.assertRaisesRegex(RuntimeError, "buffers hold"):
            self.run_read(15, past_name="4")

    def test_wire_roundtrip(self):
        a = np.arange(12, dtype=np.float16).reshape(3, 4)
        h, arrays = lm_worker.wire.unpack(lm_worker.wire.pack({"op": "run"}, {"x": a}))
        self.assertEqual(h, {"op": "run"})
        np.testing.assert_array_equal(a, arrays["x"])


class EngineTest(unittest.TestCase):
    def test_one_way_refusal_and_shared_embedding_table(self):
        import torch
        import torch_engine
        import npu_engine
        for mode in ("two-way", "bidirectional", "twoway"):
            with self.assertRaisesRegex(torch_engine.Refuse, "rai-1.8.0"):
                torch_engine.TorchEngine._check_reading({"vllm_xargs": {"attention_mode": mode}})
        e = npu_engine.OnnxEngine.__new__(npu_engine.OnnxEngine)
        original = torch.arange(40, dtype=torch.float32).view(10, 4).to(torch.bfloat16)
        e.table = original.float()
        ids = torch.tensor([[2, 5]])
        self.assertTrue(torch.equal(e._embed(ids), original[ids]))


class PathCheckTest(unittest.TestCase):
    def test_binary_fragments_and_embedded_paths(self):
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
        import check_paths
        self.assertFalse(check_paths.scan(io.BytesIO(b"\xcby:\\u8\\6yv\xa8"), []))
        self.assertTrue(check_paths.scan(io.BytesIO(r"D:\build-machine\model\cache".encode("utf-16le")), []))
        user_path = "C:" + chr(92) + "Users" + chr(92) + "利用者" + chr(92) + "model"
        self.assertTrue(check_paths.scan(io.BytesIO(user_path.encode("utf-8")), []))
        self.assertTrue(check_paths.scan(io.BytesIO(b"D:\\build\\x"), [], text=True))


if __name__ == "__main__":
    unittest.main()
