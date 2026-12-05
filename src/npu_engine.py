"""torch_engine.TorchEngine with the language model's reads moved to the converted ONNX models, run by lm_worker.py in
its own process (in the Ryzen AI 1.8.0 environment, on the NPU).

What stays in this process, as in TorchEngine: the served tokenizer and chat template, the image processor, the input
embeddings (bf16; with the image features put in the image slots, as the model's forward does), the M-RoPE positions
(get_rope_index with images; 0..n-1 in each of the 3 rows without), and the output head in float32 on the final norm's
output. The 32 decoder layers and the final norm are the ONNX model's; it takes the embeddings in float16 and returns
the final norm's output at the last position. The torch decoder layers are dropped after loading.

Images: with LMClient(vision=...), the image features come from the NPU vision encoder in the worker, one image per
call; an image with more patches than the NPU model takes (8,192) is computed by the torch encoder here, and counted
in vision_fallbacks.

Two-way reads (the model's input `bidirectional`, twoway_convert.py) read the whole prompt in one forward and return
the residual entering layers 10 / 16 / 21 / 26 at the last position for the shim's residual capture. One-way reads
with images are split as in TorchEngine (the part up to the last image's end, cut at a multiple of 64, is read once
and its state kept in the worker; each question reads the rest on that state).

Box (generation): LMClient(decode_model=<CPU int4 folder>) reads a generation's prompt on the NPU and its one-token
reads on the CPU int4 model in the worker (lm_worker.py --decode-model): one such read takes about 0.75 s on the NPU
and about 0.1 s on the CPU.

A prompt longer than the NPU session's limit (lm_worker.py --max-seq, 4,096 tokens) is refused in vLLM's wording.
"""
from __future__ import annotations

import gc
import json
import os
import pathlib
import secrets
import subprocess
import sys
import threading
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch_engine as RE  # noqa: E402
from lm_worker import wire  # noqa: E402


class LMClient:
    """starts lm_worker.py with the given python (the Ryzen AI 1.8.0 environment's for the NPU) and talks to it"""

    def __init__(self, model, device, python=None, threads=4, log=None, vision=None, vision_device=None,
                 decode_model=None, max_seq=None, deployment=None):
        from multiprocessing.connection import Client
        if device == "npu" and not python:
            raise ValueError("the NPU worker needs the Ryzen AI 1.8.0 environment's python.exe")
        python = pathlib.Path(python or sys.executable)
        key = secrets.token_hex(16)
        env = dict(os.environ, H2O_LM_AUTHKEY=key, PYTHONIOENCODING="utf-8")
        for k in ("OMP_NUM_THREADS",):   # the shim sets it to 1 for its numpy; the worker is its own process
            env.pop(k, None)
        self.log = open(log, "a", encoding="utf-8") if log else subprocess.DEVNULL
        t = time.perf_counter()
        cmd = [str(python), str(HERE / "lm_worker.py"), "--model", str(model), "--device", device,
               "--threads", str(threads)]
        if vision:
            cmd += ["--vision", str(vision), "--vision-device", vision_device or device]
        if decode_model:        # a generation's one-token reads on the CPU int4 (lm_worker.py --decode-model)
            cmd += ["--decode-model", str(decode_model)]
        if max_seq:             # the most tokens one NPU read takes (lm_worker.py --max-seq, default 4,096)
            cmd += ["--max-seq", str(max_seq)]
        if deployment:          # Ryzen AI's deployment folder (onnxruntime_providers_ryzenai.dll)
            cmd += ["--deployment", str(deployment)]
        self.proc = subprocess.Popen(cmd,
                                     stdout=subprocess.PIPE, stderr=self.log, text=True, env=env)
        line = self.proc.stdout.readline()
        if not line.startswith("PORT "):
            raise RuntimeError(f"the worker did not start (exit {self.proc.poll()}); see {log}")
        self.conn = Client(("127.0.0.1", int(line.split()[1])), authkey=key.encode())
        self.start_seconds = time.perf_counter() - t
        self.info = self.call({"op": "info"})[0]
        self.seconds = 0.0
        self.vision_seconds = 0.0

    def call(self, header, arrays=None):
        self.conn.send_bytes(wire.pack(header, arrays))
        h, a = wire.unpack(self.conn.recv_bytes())
        if not h.get("ok"):
            raise RuntimeError(f"worker: {h.get('error')}\n{h.get('trace', '')}")
        return h, a

    def run(self, emb, pos, past=None, keep=None, two_way=False, generation=False, all_hidden=False):
        """(the final norm's output at the last position float32 [H], the residual float32 [4, H] or None)"""
        h, a = self.call({"op": "run", "past": past, "keep": keep, "two_way": bool(two_way),
                          "generation": generation, "all_hidden": all_hidden},
                         {"inputs_embeds": emb.to(torch.float16).numpy(), "position_ids": pos.to(torch.int64).numpy()})
        self.seconds += h["seconds"]
        res = a.get("residual")
        return torch.from_numpy(a["hidden"].copy()), None if res is None else torch.from_numpy(res.copy())

    def vision(self, pixel_values, grid):
        """the merged features of one image (float32 [patches / 4, 2560])"""
        h, a = self.call({"op": "vision"}, {"pixel_values": pixel_values.float().numpy(),
                                            "image_grid_thw": grid.to(torch.int64).numpy()})
        self.vision_seconds += h["seconds"]
        return torch.from_numpy(a["features"].copy())

    def close(self):
        try:
            self.call({"op": "close"})
        except Exception:  # noqa: BLE001
            pass
        self.proc.wait(timeout=60)


class OnnxEngine(RE.TorchEngine):
    def __init__(self, lm: LMClient, threads=8, log_path=None, split_one_way=True, drop_torch_layers=True, **kw):
        super().__init__(threads=threads, log_path=log_path, split_one_way=split_one_way, verify_split=False, **kw)
        self.lm = lm
        self.max_read = lm.info.get("max_seq")     # the NPU session's limit (lm_worker.py --max-seq): longer is refused
        self.vision_fallbacks = 0
        self.torch_vision = self.vision_compute
        if lm.info.get("vision"):
            self.vision_compute = self._vision_onnx
        if drop_torch_layers:
            self.model.model.language_model.layers = torch.nn.ModuleList()
            gc.collect()

    def _vision_onnx(self, pixel_values, image_grid_thw, **kw):
        """get_image_features from the worker's vision encoder, image by image (the ONNX model takes one); an image
        with more patches than it takes goes to the torch encoder"""
        from transformers.modeling_outputs import BaseModelOutputWithPooling
        limit = self.lm.info["vision"].get("max_patches")
        outs, off = [], 0
        for i, n in enumerate(image_grid_thw.prod(-1).tolist()):
            pv, g = pixel_values[off:off + n], image_grid_thw[i:i + 1]
            off += n
            if limit and n > limit:
                self.vision_fallbacks += 1
                outs.append(self.torch_vision(pv, g, return_dict=True).pooler_output[0])
            else:
                outs.append(self.lm.vision(pv, g).to(torch.bfloat16))
        return BaseModelOutputWithPooling(pooler_output=tuple(outs))

    def _inputs(self, ids, mm):
        """(input embeddings bf16 [1, n, H], M-RoPE positions [3, 1, n]) as the model's forward makes them"""
        inner = self.model.model
        n = ids.shape[1]
        with torch.inference_mode():
            emb = inner.get_input_embeddings()(ids)
            if not mm:
                return emb, torch.arange(n).view(1, 1, n).expand(3, 1, n)
            grid = mm["image_grid_thw"]
            pos, _ = inner.get_rope_index(ids, mm_token_type_ids=mm["mm_token_type_ids"], image_grid_thw=grid,
                                          attention_mask=torch.ones_like(ids))
            feats = inner.get_image_features(mm["pixel_values"], grid, return_dict=True)
            image_embeds = torch.cat(feats.pooler_output, dim=0).to(emb.device, emb.dtype)
            image_mask, _ = inner.get_placeholder_mask(ids, inputs_embeds=emb, image_features=image_embeds)
            return emb.masked_scatter(image_mask, image_embeds), pos

    def _readout_hidden(self, h, res):
        logits = torch.empty(self.vocab, dtype=torch.float32)
        step = 32768
        for i in range(0, self.vocab, step):
            logits[i:i + step] = self.head_w[i:i + step].float() @ h
        resid = b"" if res is None else res.to(torch.float16).numpy().tobytes()     # [4, H] as TorchEngine's
        return torch.log_softmax(logits, -1), logits, resid

    def forward(self, ids, mm, two_way):
        if two_way and not self.lm.info.get("two_way"):
            raise RE.Refuse(400, "this model reads one-way only (run twoway_convert.py on it)")
        emb, pos = self._inputs(ids, mm)
        return self._readout_hidden(*self.lm.run(emb, pos, two_way=two_way))

    def forward_split(self, ids, mm, p, digests):
        p = p // RE.CHUNK * RE.CHUNK
        grid = mm["image_grid_thw"]
        key = RE._sha(ids[:, :p].numpy().astype("<i8").tobytes() + json.dumps([digests, grid.tolist()]).encode())
        emb, pos = self._inputs(ids, mm)
        hit = key in self.prefix_cache
        if hit:
            self.prefix_cache.move_to_end(key)
        else:
            t = time.perf_counter()
            self.lm.run(emb[:, :p], pos[:, :, :p], keep=key)
            self.prefix_seconds += time.perf_counter() - t
            self.prefix_cache[key] = True
            while len(self.prefix_cache) > 4:      # the worker keeps the same last 4
                old, _ = self.prefix_cache.popitem(last=False)
                self.lm.call({"op": "drop", "name": old})
        return self._readout_hidden(*self.lm.run(emb[:, p:], pos[:, :, p:], past=key)), hit, p

    def generation_steps(self, ids, mm):
        """Yields final hidden states like TorchEngine.generation_steps; the state has its own worker store and never
        enters the image-prefix LRU."""
        name = secrets.token_hex(16)
        try:
            emb, pos = self._inputs(ids, mm)
            maximum = int(pos.max())
            h, res = self.lm.run(emb, pos, keep=name, generation=True)
            hidden = h.float()
            at = 0
            with torch.inference_mode():
                while True:
                    token_id = yield hidden
                    at += 1
                    emb = self.model.model.get_input_embeddings()(torch.tensor([[token_id]]))
                    pos = torch.full((3, 1, 1), maximum + at, dtype=torch.int64)
                    h, res = self.lm.run(emb, pos, past=name, keep=name, generation=True)
                    hidden = h.float()
        finally:
            self.lm.call({'op': 'drop', 'name': name, 'generation': True})
