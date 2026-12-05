"""The converted language model (tools/convert: export_oga.py, then model_generate for the NPU) in its own process, so it
runs in the Ryzen AI 1.8.0 environment (its onnxruntime 1.27 with the RyzenAILight provider) while the shim, the
tokenizer and the embeddings stay in the engine environment (transformers 5.19). --device cpu runs the CPU int4 model
on the CPU provider of any onnxruntime that has the Qwen3.5 operators.

The two environments have different numpy versions, so nothing is pickled: a message is a JSON header followed by raw
little-endian array bytes (wire.pack / wire.unpack below, shared with the client in npu_engine.py).

Requests (header "op"):
- run: inputs_embeds float16 [1, S, H], position_ids int64 [3, 1, S]; "past": the name of kept state to continue from
  (or null: an empty cache), "keep": a name to keep this read's state under (or null), "two_way": read with the
  full-attention layers unmasked (only a model from twoway_convert.py, which has the input `bidirectional`). Returns the
  final norm's output at the last position (float32 [H]), with twoway_convert.py's model also the residual entering
  layers 10 / 16 / 21 / 26 at the last position (float32 [4, H], "residual"), and the seconds.
  "generation": use the separate decode-state store, leaving the four image prefixes untouched. "all_hidden":
  return hidden at every input position (debug checks only), rather than just the last position.
  With --decode-model, a generation's one-token reads go to a second session, on the CPU provider, of the exported
  model (the CPU int4 folder): the prompt read stays on this session, and its state is handed to the CPU session in
  that session's input types right after it (the seconds include the hand-over). On the NPU a one-token read costs
  about 0.75 s (some 320 NPU calls of about 2 ms each), on the CPU int4 about 0.1 s.
- vision (only with --vision): pixel_values float32 [patches, 1536] and image_grid_thw int64 [1, 3] of one image.
  Returns its merged features (float32 [patches / 4, 2560]) and the seconds.
- drop: forget the kept state with that name ("generation": the separate decode store).
- info: the session's inputs, outputs and providers (and the vision session's, with the most patches it takes:
  8,192 on the NPU, the largest of the converted model's sizes). close.

  python src/lm_worker.py --model <folder> --device npu|cpu [--deployment "C:/Program Files/RyzenAI/1.8.0/deployment"]
      [--vision <replaced.onnx or vision.onnx> [--vision-device npu|cpu]] [--decode-model <CPU int4 folder>]
It listens on 127.0.0.1 (a free port, printed as "PORT <n>") with the authkey from H2O_LM_AUTHKEY.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import struct
import sys
import time

import numpy as np


# ---------------------------------------------------------------------- wire
class wire:
    @staticmethod
    def pack(header: dict, arrays: dict | None = None) -> bytes:
        arrays = arrays or {}
        meta, blobs = [], []
        for name, a in arrays.items():
            a = np.ascontiguousarray(a)
            meta.append([name, a.dtype.newbyteorder("<").str, list(a.shape)])
            blobs.append(a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes())
        head = json.dumps(dict(header, arrays=meta)).encode()
        return struct.pack("<I", len(head)) + head + b"".join(blobs)

    @staticmethod
    def unpack(buf: bytes):
        n = struct.unpack_from("<I", buf, 0)[0]
        header = json.loads(buf[4:4 + n])
        off, arrays = 4 + n, {}
        for name, dt, shape in header.pop("arrays"):
            dt = np.dtype(dt)
            size = int(np.prod(shape)) * dt.itemsize
            arrays[name] = np.frombuffer(buf, dt, int(np.prod(shape)), off).reshape(shape)
            off += size
        return header, arrays


# ---------------------------------------------------------------------- sessions
_NPU = {}


def npu_devices(deployment: pathlib.Path):
    """(the RyzenAILight provider's NPU devices, its dll), registered once per process"""
    import onnxruntime as ort
    if "devices" not in _NPU:
        dll = deployment / "onnxruntime_providers_ryzenai.dll"
        if not dll.is_file():
            raise FileNotFoundError(f"{dll} not found")
        os.add_dll_directory(str(deployment))
        os.environ["PATH"] = str(deployment) + os.pathsep + os.environ["PATH"]
        ort.register_execution_provider_library("RyzenAILightExecutionProvider", str(dll))
        devices = [d for d in ort.get_ep_devices()
                   if d.ep_name == "RyzenAILightExecutionProvider" and d.device.type == ort.OrtHardwareDeviceType.NPU]
        if not devices:
            raise RuntimeError("Ryzen AI NPU execution provider unavailable")
        _NPU.update(devices=devices, dll=dll)
    return _NPU["devices"], _NPU["dll"]


def npu_session(model: pathlib.Path, deployment: pathlib.Path, threads: int, max_seq: int):
    """as d1-2b-ryzen-ai-npu/d1npu2/sessions.py: the RyzenAILight provider on the NPU device, the session options from
    genai_config.json, the transaction bins in <model>/cache"""
    import onnxruntime as ort
    devices, dll = npu_devices(deployment)
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    # the RyzenAI options (hybrid_opt_*, external_data_file): 1.8.0's model_generate writes them under
    # provider_options [{"RyzenAI": {...}}], d1-2B's genai_config has them directly in session_options; both are read,
    # and given to the provider and as session config entries
    session_options = json.loads((model / "genai_config.json").read_text(encoding="utf-8"))["model"]["decoder"][
        "session_options"]
    rai = {}
    for po in session_options.get("provider_options") or []:
        rai.update(po.get("RyzenAI") or {})
    config = {k: v for k, v in session_options.items() if k not in ("provider_options", "custom_ops_library", "log_id")}
    config.update(rai)
    config["hybrid_opt_max_seq_length"] = str(max_seq)
    if "external_data_file" in config:
        config["external_data_file"] = str(model / config["external_data_file"])
    so.add_provider_for_devices(devices, {k: str(v) for k, v in config.items() if k in rai or k.startswith("hybrid_opt")
                                          or k == "external_data_file"})
    for k, v in config.items():
        so.add_session_config_entry(k, str(v))
    for k in ("session.intra_op.allow_spinning", "session.inter_op.allow_spinning"):
        so.add_session_config_entry(k, "0")
    so.add_session_config_entry("dd_cache", str(model / "cache"))
    so.register_custom_ops_library(str(dll))
    return ort.InferenceSession(str(model / "model.onnx"), so)


def cpu_session(model: pathlib.Path, threads: int):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(model / "model.onnx"), so, providers=["CPUExecutionProvider"])


def cpu_session_file(model: pathlib.Path, threads: int):
    """a session on the CPU provider for an ONNX file (the vision encoder before the NPU conversion)"""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])


# ---------------------------------------------------------------------- the model
# onnx element types; bfloat16 is held as uint16 bits (numpy has no bfloat16, and the NPU conversion stores the Gated
# DeltaNet state as bfloat16)
ELEM = {"tensor(float)": 1, "tensor(float16)": 10, "tensor(bfloat16)": 16, "tensor(int64)": 7}
STORAGE = {1: np.float32, 10: np.float16, 16: np.uint16, 7: np.int64}


def vision_npu_session(model: pathlib.Path, deployment: pathlib.Path, threads: int):
    """the vision encoder from vision_convert.py (<folder>/replaced.onnx) with the options of AMD's vision models
    (genai_config.json's vision session: model_name LLM_VISION), the transaction bins in <folder>/cache"""
    import onnxruntime as ort
    devices, dll = npu_devices(deployment)
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    opts = {"model_name": "LLM_VISION"}
    so.add_provider_for_devices(devices, opts)
    for k, v in opts.items():
        so.add_session_config_entry(k, v)
    so.add_session_config_entry("dd_cache", str(model.parent / "cache"))
    so.register_custom_ops_library(str(dll))
    return ort.InferenceSession(str(model), so)


class Vision:
    """one image per run: pixel_values [patches, 1536], image_grid_thw [1, 3] -> image_features [patches / 4, 2560]"""

    def __init__(self, sess, max_patches):
        self.sess, self.max_patches = sess, max_patches
        # a model with pad_index (vision_convert.add_copy_padding) is padded with copies of the image's own windows
        self.copy_pad = any(i.name == "pad_index" for i in sess.get_inputs())

    def run(self, pixel_values, grid):
        t = time.perf_counter()
        pixel_values = np.ascontiguousarray(pixel_values, np.float32)
        feeds = {"pixel_values": pixel_values, "image_grid_thw": np.ascontiguousarray(grid, np.int64)}
        if self.copy_pad:
            here = str(pathlib.Path(__file__).resolve().parent)
            if here not in sys.path:
                sys.path.insert(0, here)
            import vision_pad
            feeds["pad_index"] = vision_pad.copy_index(pixel_values.shape[0])
        out = self.sess.run(None, feeds)[0]
        return np.asarray(out, np.float32), time.perf_counter() - t


def as_type(a: np.ndarray, elem: int) -> np.ndarray:
    """a (float) as the storage of onnx element type elem"""
    if elem == 16:
        u = np.ascontiguousarray(a, np.float32).view(np.uint32)
        return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)       # round to nearest even
    return np.array(a, STORAGE[elem])      # a copy: the wire's arrays are read-only views of the message


def to_float(v) -> np.ndarray:
    """an OrtValue on the CPU as float32"""
    if v.data_type() != "tensor(bfloat16)":
        return v.numpy().astype(np.float32)
    import ctypes
    n = int(np.prod(v.shape()))
    u = np.ctypeslib.as_array((ctypes.c_uint16 * n).from_address(v.data_ptr())).copy()
    return (u.astype(np.uint32) << 16).view(np.float32).reshape(v.shape())


class LM:
    """past and present states stay OrtValues: a run's present states are fed back as they are"""

    def __init__(self, sess, keep=4, decode=None):
        import onnxruntime as ort
        self.ort = ort
        self.sess = sess
        self.inputs = {i.name: i for i in sess.get_inputs()}
        self.outputs = [o.name for o in sess.get_outputs()]
        self.past_names = [n for n in self.inputs if n.startswith("past_key_values.")]
        self.present_of = {n: "present." + n[len("past_key_values."):] for n in self.past_names}
        for p, q in self.present_of.items():
            if q not in self.outputs:
                raise RuntimeError(f"no output {q} for input {p}")
        if "hidden_states" not in self.outputs:
            raise RuntimeError(f"the model has no hidden_states output: {self.outputs}")
        # the logits are not fetched: the head is applied in float32 by the client
        self.two_way = "bidirectional" in self.inputs                     # twoway_convert.py
        self.residual = sorted((o for o in self.outputs if o.startswith("residual.")), key=lambda o: int(o.split(".")[1]))
        self.fetch = ["hidden_states"] + list(self.present_of.values()) + self.residual
        self.kept = collections.OrderedDict()
        self.generating = {}
        self.keep = keep
        self.max_seq = None
        # --decode-model: an LM on a CPU session of the exported model, for a generation's one-token reads
        self.decode = decode
        if decode is not None:
            missing = set(self.past_names) ^ set(decode.past_names)
            if missing:
                raise RuntimeError(f"the decode model's states differ from this model's: {sorted(missing)}")

    def hand_over(self, outs, total):
        """this run's present states as the decode LM's past inputs (OrtValues of its input types; the full-attention
        keys and values cut to the total length, should the cache give them longer)"""
        state = {}
        for p, q in self.present_of.items():
            a = to_float(outs[q])
            if p.endswith((".key", ".value")) and a.shape[2] > total:
                a = a[:, :, :total]
            state[p], _ = self.decode.value(p, a)      # the OrtValue holds its array
        return state

    def drop(self, name, generation=False):
        (self.generating if generation else self.kept).pop(name, None)
        if generation and self.decode is not None:
            self.decode.generating.pop(name, None)

    def value(self, name, a):
        """(OrtValue for input name from float/int array a, the array it wraps: keep it alive while the value is used)"""
        elem = ELEM[self.inputs[name].type]
        buf = as_type(a, elem)
        return self.ort.OrtValue.ortvalue_from_numpy_with_onnx_type(buf, elem), buf

    def empty(self, name):
        i = self.inputs[name]
        shape = [1 if d == "batch_size" else 0 if isinstance(d, str) else d for d in i.shape]
        return self.value(name, np.zeros(shape, np.float32))

    def past_len(self, past):
        for n in self.past_names:
            if n.endswith(".key"):
                return past[n].shape()[2]
        return 0

    def run(self, emb, pos, past_name=None, keep_name=None, two_way=False, generation=False, all_hidden=False):
        if two_way and not self.two_way:
            raise RuntimeError("this model reads one-way only (no input bidirectional: run twoway_convert.py)")
        if generation and past_name and self.decode is not None:
            return self.decode.run(emb, pos, past_name, keep_name, two_way, True, all_hidden)
        hold = []
        store = self.generating if generation else self.kept
        if past_name:
            past = store[past_name]
            if not generation:
                self.kept.move_to_end(past_name)
        else:
            past = {}
            for n in self.past_names:
                past[n], buf = self.empty(n)
                hold.append(buf)
        s = emb.shape[1]
        total = self.past_len(past) + s
        feeds = dict(past)
        for name, a in (("inputs_embeds", emb), ("position_ids", pos), ("attention_mask", np.ones((1, total), np.int64))):
            feeds[name], buf = self.value(name, a)
            hold.append(buf)
        if self.two_way:
            flag = np.array([bool(two_way)])
            feeds["bidirectional"] = self.ort.OrtValue.ortvalue_from_numpy(flag)
            hold.append(flag)
        t = time.perf_counter()
        outs = dict(zip(self.fetch, self.sess.run_with_ort_values(self.fetch, feeds)))
        if keep_name and generation and self.decode is not None:
            h0 = time.perf_counter()
            self.decode.generating[keep_name] = self.hand_over(outs, total)
            print(f"hand-over to the decode session {time.perf_counter() - h0:.3f}s ({total} positions)",
                  file=sys.stderr, flush=True)
            keep_name = None
        dt = time.perf_counter() - t
        if keep_name:
            store[keep_name] = {p: outs[q] for p, q in self.present_of.items()}
            if not generation:
                while len(self.kept) > self.keep:
                    self.kept.popitem(last=False)
        res = np.stack([to_float(outs[r])[0, -1] for r in self.residual]) if self.residual else None
        hidden = to_float(outs['hidden_states'])
        return (hidden[0] if all_hidden else hidden[0, -1]), res, dt


def serve(lm, vision=None):
    from multiprocessing.connection import Listener
    key = os.environ.get("H2O_LM_AUTHKEY", "").encode()
    if not key:
        raise RuntimeError("set H2O_LM_AUTHKEY")
    with Listener(("127.0.0.1", 0), authkey=key) as listener:
        print(f"PORT {listener.address[1]}", flush=True)
        with listener.accept() as conn:
            while True:
                header, arrays = wire.unpack(conn.recv_bytes())
                op = header["op"]
                try:
                    if op == "run":
                        h, res, dt = lm.run(arrays["inputs_embeds"], arrays["position_ids"], header.get("past"),
                                            header.get("keep"), bool(header.get("two_way")),
                                            bool(header.get('generation')), bool(header.get('all_hidden')))
                        out = {"hidden": h} if res is None else {"hidden": h, "residual": res}
                        conn.send_bytes(wire.pack({"ok": True, "seconds": dt}, out))
                    elif op == "vision":
                        if vision is None:
                            raise RuntimeError("no vision encoder: start the worker with --vision")
                        f, dt = vision.run(arrays["pixel_values"], arrays["image_grid_thw"])
                        conn.send_bytes(wire.pack({"ok": True, "seconds": dt}, {"features": f}))
                    elif op == "drop":
                        lm.drop(header["name"], bool(header.get('generation')))
                        conn.send_bytes(wire.pack({"ok": True}))
                    elif op == "info":
                        conn.send_bytes(wire.pack({"ok": True, "providers": lm.sess.get_providers(),
                                                   "inputs": [[i.name, i.type, i.shape] for i in lm.inputs.values()],
                                                   "outputs": lm.outputs, "two_way": lm.two_way,
                                                   "residual": lm.residual, "max_seq": lm.max_seq,
                                                   "decode": None if lm.decode is None else {
                                                       "providers": lm.decode.sess.get_providers()},
                                                   "vision": None if vision is None else {
                                                       "providers": vision.sess.get_providers(),
                                                       "max_patches": vision.max_patches}}))
                    elif op == "close":
                        conn.send_bytes(wire.pack({"ok": True}))
                        return
                    else:
                        conn.send_bytes(wire.pack({"ok": False, "error": f"unknown op {op}"}))
                except Exception as e:  # noqa: BLE001  (the client raises it)
                    import traceback
                    conn.send_bytes(wire.pack({"ok": False, "error": f"{type(e).__name__}: {e}",
                                               "trace": traceback.format_exc()}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", choices=["npu", "cpu"], required=True)
    ap.add_argument("--deployment", default=r"C:\Program Files\RyzenAI\1.8.0\deployment")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--vision", default=None, help="the vision encoder (replaced.onnx for the NPU, vision.onnx for the CPU)")
    ap.add_argument("--vision-device", choices=["npu", "cpu"], default=None, help="default: --device")
    ap.add_argument("--vision-max-patches", type=int, default=8192,
                    help="the most patches the NPU vision encoder takes (its largest size); none on the CPU")
    ap.add_argument("--decode-model", default=None,
                    help="a generation's one-token reads on the CPU provider with this exported folder (CPU int4)")
    a = ap.parse_args()
    model = pathlib.Path(a.model)
    t = time.perf_counter()
    sess = (npu_session(model, pathlib.Path(a.deployment), a.threads, a.max_seq) if a.device == "npu"
            else cpu_session(model, a.threads))
    print(f"session ready in {time.perf_counter() - t:.1f}s, providers {sess.get_providers()}", file=sys.stderr,
          flush=True)
    vision = None
    if a.vision:
        vdev = a.vision_device or a.device
        t = time.perf_counter()
        vpath = pathlib.Path(a.vision)
        vsess = (vision_npu_session(vpath, pathlib.Path(a.deployment), a.threads) if vdev == "npu"
                 else cpu_session_file(vpath, a.threads))
        vision = Vision(vsess, a.vision_max_patches if vdev == "npu" else None)
        print(f"vision session ready in {time.perf_counter() - t:.1f}s, providers {vsess.get_providers()}",
              file=sys.stderr, flush=True)
    decode = None
    if a.decode_model:
        t = time.perf_counter()
        decode = LM(cpu_session(pathlib.Path(a.decode_model), a.threads))
        print(f"decode session ready in {time.perf_counter() - t:.1f}s, providers {decode.sess.get_providers()}",
              file=sys.stderr, flush=True)
    lm = LM(sess, decode=decode)
    lm.max_seq = a.max_seq if a.device == "npu" else None      # the most tokens one read takes on the NPU
    serve(lm, vision)


if __name__ == "__main__":
    main()
