"""Ryzen AI 1.9.0 language and vision sessions in a separate worker process.
State stays in NPU memory, with past and present bound to the same buffers. Prompt reads return the last-position
int4 logits; box generation returns hidden states for the CPU's constrained float32 head. Messages use JSON headers
and raw array bytes so the engine and worker can use different numpy versions. The worker listens on a free loopback
port, announced as PORT <n>, authenticated with H2O_LM_AUTHKEY.
"""
from __future__ import annotations

import argparse
import collections
import ctypes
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
    # RyzenAI options (hybrid_opt_*, external_data_file) are written under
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

    def __init__(self, sess, shared_len, keep=4):
        import onnxruntime as ort
        self.ort = ort
        self.sess = sess
        self.inputs = {i.name: i for i in sess.get_inputs()}
        self.outputs = [o.name for o in sess.get_outputs()]
        # 0.14's export names every state past_key_values.<layer>.<kind>; 0.18's (Ryzen AI 1.9.0) names the Gated DeltaNet
        # states past.<layer>.conv / past.<layer>.recurrent; both return them as present.<layer>.<kind>
        self.past_names = [n for n in self.inputs if n.startswith(("past_key_values.", "past."))]
        self.present_of = {n: "present." + n.split(".", 1)[1] for n in self.past_names}
        for p, q in self.present_of.items():
            if q not in self.outputs:
                raise RuntimeError(f"no output {q} for input {p}")
        if "hidden_states" not in self.outputs:
            raise RuntimeError(f"the model has no hidden_states output: {self.outputs}")
        # the logits are fetched only when a read asks for them (run's logits, the shared-buffer reads): otherwise the
        # head is applied in float32 by the client
        self.logits = None          # the last such read's logits, float32 [vocabulary]
        if "logits" not in self.outputs:
            raise RuntimeError("the Ryzen AI 1.9.0 model must output logits")
        self.kept = collections.OrderedDict()
        self.generating = {}
        self.keep = keep
        self.max_seq = shared_len
        self.shared_len = shared_len
        self.kv_names = {n for n in self.past_names if n.endswith((".key", ".value"))}
        self._work = self._scratch = None
        self.memory_info = None     # the provider's memory (set by main for the shared-buffer reads)

    def drop(self, name, generation=False):
        (self.generating if generation else self.kept).pop(name, None)

    def value(self, name, a):
        """(OrtValue for input name from float/int array a, the array it wraps: keep it alive while the value is used)"""
        elem = ELEM[self.inputs[name].type]
        buf = as_type(a, elem)
        return self.ort.OrtValue.ortvalue_from_numpy_with_onnx_type(buf, elem), buf

    def run(self, emb, pos, past_name=None, keep_name=None, generation=False, logits=False):
        return self.run_shared(emb, pos, past_name, keep_name, generation, logits)

    def alloc(self, name):
        """an OrtValue for input name in the provider's memory (RyzenMM), the keys / values shared_len positions
        long (not cleared)"""
        i = self.inputs[name]
        shape = [1 if d == "batch_size" else self.shared_len if isinstance(d, str) else d for d in i.shape]
        return self.ort.OrtValue.ortvalue_from_shape_and_type(shape, ELEM[i.type], memory_info=self.memory_info)

    def run_shared(self, emb, pos, past_name, keep_name, generation, logits=False):
        """A read for Ryzen AI 1.9.0's token fusion: every state (keys / values, Gated DeltaNet conv and recurrent
        states) in the provider's memory (RyzenMM), bound as both past and present, as onnxruntime-genai does with
        past_present_share_buffer; the one-token node refuses anything else ("Bad Argument"), the full-attention op
        (GQO) refuses separate past and present keys / values.
        The keys / values are written after the kept positions, so a kept state is its buffers and its length, and a
        read that continues from it without keeping its own state leaves the kept positions as they were. The Gated
        DeltaNet states are updated in place, so they are copied into a working set before such a read (some 25 MB);
        a state kept under the name it continues from (a generation's steps) is updated in place. A state kept under
        another name than the one it continues from gets copies of the key / value buffers."""
        store = self.generating if generation else self.kept
        linear_names = [p for p in self.past_names if p not in self.kv_names]
        if self._work is None:      # the Gated DeltaNet states of a read that is not kept / continues another state
            self._work = {p: self.alloc(p) for p in linear_names}
        if self._scratch is None:   # the keys / values of a read without past that is not kept
            self._scratch = {p: self.alloc(p) for p in self.kv_names}
        values = {}
        if past_name:
            state = store[past_name]
            if not generation:
                self.kept.move_to_end(past_name)
            length = state["len"]
            values.update({p: state["values"][p] for p in self.kv_names})
            if keep_name == past_name:
                values.update({p: state["values"][p] for p in linear_names})
            else:
                for p in linear_names:
                    src = state["values"][p]
                    ctypes.memmove(self._work[p].data_ptr(), src.data_ptr(), src.tensor_size_in_bytes())
                    values[p] = self._work[p]
                if keep_name:
                    for p in self.kv_names:
                        v = self.alloc(p)
                        ctypes.memmove(v.data_ptr(), values[p].data_ptr(), v.tensor_size_in_bytes())
                        values[p] = v
        else:
            length = 0
            for p in linear_names:
                ctypes.memset(self._work[p].data_ptr(), 0, self._work[p].tensor_size_in_bytes())
                values[p] = self._work[p]
            values.update({p: self.alloc(p) if keep_name else self._scratch[p] for p in self.kv_names})
        s = emb.shape[1]
        total = length + s
        if total > self.shared_len:
            raise RuntimeError(f"{total} positions: the key / value buffers hold {self.shared_len}")
        binding = self.sess.io_binding()
        hold = []
        for name, a in (("inputs_embeds", emb), ("position_ids", pos), ("attention_mask", np.ones((1, total), np.int64))):
            v, buf = self.value(name, a)
            hold.append(buf)
            binding.bind_ortvalue_input(name, v)
        binding.bind_output("hidden_states")
        if logits:
            binding.bind_output("logits")
        for p in self.past_names:
            binding.bind_ortvalue_input(p, values[p])
            binding.bind_ortvalue_output(self.present_of[p], values[p])
        t = time.perf_counter()
        self.sess.run_with_iobinding(binding)
        dt = time.perf_counter() - t
        outs = binding.get_outputs()       # in the order bound
        hidden = to_float(outs[0])
        if logits:
            self.logits = to_float(outs[1]).reshape(-1)
        if keep_name:
            if keep_name != past_name:
                for p in linear_names:      # the working set becomes the kept state's
                    values[p] = self._work[p]
                self._work = None
            store[keep_name] = {"len": total, "values": values}
            if not generation:
                while len(self.kept) > self.keep:
                    self.kept.popitem(last=False)
        return hidden[0, -1], dt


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
                        h, dt = lm.run(arrays["inputs_embeds"], arrays["position_ids"], header.get("past"),
                                       header.get("keep"), bool(header.get("generation")), bool(header.get("logits")))
                        out = {"hidden": h}
                        if header.get('logits'):
                            out["logits"] = lm.logits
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
                                                   "outputs": lm.outputs,
                                                   "logits": bool(lm.shared_len and "logits" in lm.outputs),
                                                   "max_seq": lm.max_seq,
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
    ap.add_argument("--deployment", default=r"C:\Program Files\RyzenAI\1.9.0\deployment")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--vision", default=None, help="the NPU vision encoder (replaced.onnx)")
    ap.add_argument("--vision-max-patches", type=int, default=8192,
                    help="the most patches the NPU vision encoder takes (its largest size)")
    a = ap.parse_args()
    model = pathlib.Path(a.model)
    t = time.perf_counter()
    sess = npu_session(model, pathlib.Path(a.deployment), a.threads, a.max_seq)
    print(f"session ready in {time.perf_counter() - t:.1f}s, providers {sess.get_providers()}", file=sys.stderr,
          flush=True)
    vision = None
    if a.vision:
        t = time.perf_counter()
        vpath = pathlib.Path(a.vision)
        vsess = vision_npu_session(vpath, pathlib.Path(a.deployment), a.threads)
        vision = Vision(vsess, a.vision_max_patches)
        print(f"vision session ready in {time.perf_counter() - t:.1f}s, providers {vsess.get_providers()}",
              file=sys.stderr, flush=True)
    config = json.loads((model / "genai_config.json").read_text(encoding="utf-8"))
    rai = {}
    for po in config["model"]["decoder"]["session_options"].get("provider_options") or []:
        rai.update(po.get("RyzenAI") or {})
    if str(rai.get("fusion_opt_io_bind_kv_cache")) != "1":
        raise RuntimeError("expected Ryzen AI 1.9.0 token fusion with shared state buffers")
    shared_len = int(config["search"]["max_length"])
    if shared_len != a.max_seq:
        raise RuntimeError(f"converted context {shared_len} differs from --max-seq {a.max_seq}")
    print(f"keys / values in shared buffers of {shared_len} positions", file=sys.stderr, flush=True)
    lm = LM(sess, shared_len=shared_len)
    import onnxruntime as ort
    devices, _ = npu_devices(pathlib.Path(a.deployment))
    lm.memory_info = devices[0].memory_info(ort.OrtDeviceMemoryType.DEFAULT)
    serve(lm, vision)


if __name__ == "__main__":
    main()
