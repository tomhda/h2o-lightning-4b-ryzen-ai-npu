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
    def test_one_way_refusal(self):
        import torch_engine
        for mode in ("two-way", "bidirectional", "twoway"):
            with self.assertRaisesRegex(torch_engine.Refuse, "rai-1.8.0"):
                torch_engine.TorchEngine._check_reading({"vllm_xargs": {"attention_mode": mode}})


class BoxPrefixTest(unittest.TestCase):
    """Run the NPU engine's generator and worker together with the CPU session above."""

    def setUp(self):
        import torch
        import npu_engine
        import torch_engine

        with patch.dict(sys.modules, onnxruntime=types.SimpleNamespace(OrtValue=Value)):
            self.worker = lm_worker.LM(Session(), shared_len=256)
        self.positions = []
        self.table = torch.arange(20).view(10, 2).to(torch.bfloat16)
        self.ids = torch.ones((1, 80), dtype=torch.int64)
        self.ids[0, 69] = 9  # the 64-token cut falls inside the image
        self.mm = {"image_grid_thw": torch.tensor([[1, 16, 16]])}

        def init(engine, **kw):
            engine.head_w = self.table
            engine.vision_compute = None
            engine.vision_end_id = 9

        def run(emb, pos, past=None, keep=None, generation=False):
            self.assertTrue(generation)
            self.positions.append(pos[0, 0].tolist())
            h, _ = self.worker.run(emb.float().numpy(), pos.numpy(), past, keep, generation)
            return torch.from_numpy(h)

        def call(request):
            self.assertEqual(request["op"], "drop")
            self.worker.drop(request["name"], request["generation"])

        client = types.SimpleNamespace(info={"logits": True, "max_seq": 256}, run=run, call=call)
        with patch.object(torch_engine.TorchEngine, "__init__", init):
            self.engine = npu_engine.OnnxEngine(client)
        self.engine._inputs = lambda ids, mm: (
            self.engine._embed(ids), torch.arange(ids.shape[1]).view(1, 1, -1).expand(3, 1, -1))

    def prompt(self, digest="image"):
        runner = self.engine.generation_steps(self.ids, self.mm, [digest])
        try:
            return next(runner)
        finally:
            runner.close()

    def test_bf16_table_and_constrained_head_match_the_float32_table(self):
        import torch
        from box_grammar import distribution_from_hidden
        self.assertIs(self.engine.head_w, self.table)
        self.assertEqual(self.engine._embed(self.ids).dtype, torch.bfloat16)
        self.assertTrue(torch.equal(self.engine._embed(self.ids), self.table.float()[self.ids].bfloat16()))
        grammar = types.SimpleNamespace(allowed=lambda state: [1, 3, 7])
        args = (torch.tensor([0.375, -0.125]), grammar, None, len(self.table))
        old = distribution_from_hidden(self.table.float(), *args)
        new = distribution_from_hidden(self.engine.head_w, *args)
        self.assertTrue(torch.equal(old, new))

    def test_questions_branch_from_one_prefix_and_leave_the_read_cache_alone(self):
        for i in range(4):
            self.worker.run(np.ones((1, 2, 2)), np.zeros((3, 1, 2)), keep_name=str(i))
        first = self.prompt()
        key = self.engine._box_prefix
        base = self.worker.generating[key]
        saved = {p: v.array.copy() for p, v in base["values"].items()}
        self.ids[0, -1] = 2
        runner = self.engine.generation_steps(self.ids, self.mm, ["image"])
        self.assertFalse(first.equal(next(runner)))
        runner.send(3)
        runner.close()
        self.assertEqual(self.positions, [list(range(64)), list(range(64, 80)), list(range(64, 80)), [80]])
        self.assertEqual(list(self.worker.generating), [key])
        self.assertEqual(base["len"], 64)
        for p, expected in saved.items():
            np.testing.assert_array_equal(self.worker.generating[key]["values"][p].array, expected)
        self.ids[0, -1] = 1
        self.assertTrue(first.equal(self.prompt()))
        self.assertEqual(list(self.worker.kept), ["0", "1", "2", "3"])

    def test_image_grid_and_system_tokens_each_replace_the_only_box_prefix(self):
        self.prompt()
        self.prompt("other")
        self.mm["image_grid_thw"][0, 1] = 18
        self.prompt("other")
        self.ids[0, 0] = 4
        self.prompt("other")
        self.assertEqual([len(p) for p in self.positions], [64, 16] * 4)
        self.assertEqual(list(self.worker.generating), [self.engine._box_prefix])

    def test_no_split_for_disabled_cache_missing_image_or_short_suffix(self):
        self.engine.box_prefix_cache = False
        self.prompt()
        self.engine.box_prefix_cache = True
        self.mm.clear()
        self.prompt()
        self.mm["image_grid_thw"] = None  # these prompts must not even look at the grid
        self.ids = self.ids[:, :65]
        self.ids[0, 63] = 9
        self.prompt()
        self.ids = self.ids[:, :32]
        self.ids[0, 16] = 9
        self.prompt()
        self.assertEqual([len(p) for p in self.positions], [80, 80, 65, 32])
        self.assertFalse(self.worker.generating)

    def test_failed_replacement_and_failed_decode_do_not_leave_stale_branches(self):
        self.prompt()
        with patch.object(self.worker.sess, "run_with_iobinding", side_effect=RuntimeError("prefix")):
            with self.assertRaisesRegex(RuntimeError, "prefix"):
                self.prompt("other")
        self.assertIsNone(self.engine._box_prefix)
        self.assertFalse(self.worker.generating)
        runner = self.engine.generation_steps(self.ids, self.mm, ["other"])
        first = next(runner)
        with patch.object(self.worker.sess, "run_with_iobinding", side_effect=RuntimeError("decode")):
            with self.assertRaisesRegex(RuntimeError, "decode"):
                runner.send(3)
        self.assertEqual(list(self.worker.generating), [self.engine._box_prefix])
        self.assertTrue(first.equal(self.prompt("other")))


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
