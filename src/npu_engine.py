"""The public TorchEngine with language and vision computation in the Ryzen AI 1.9.0 worker.
One-way reads use the model's last-position int4 logits. Embeddings and the constrained box head share the original
BF16 table. All box token reads run on the NPU. Images above 8,192 patches use the official CPU vision encoder.
Box generation keeps one image prefix separate from the four-entry LRU for ordinary reads.
"""
from __future__ import annotations

import os
import pathlib
import secrets
import subprocess
import sys
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch_engine as RE  # noqa: E402
from lm_worker import wire  # noqa: E402


class LMClient:
    """starts lm_worker.py with the given python and talks to it"""

    def __init__(self, model, python, threads=4, log=None, vision=None, max_seq=None, deployment=None):
        from multiprocessing.connection import Client
        python = pathlib.Path(python)
        key = secrets.token_hex(16)
        env = dict(os.environ, H2O_LM_AUTHKEY=key, PYTHONIOENCODING="utf-8")
        for k in ("OMP_NUM_THREADS",):   # the shim sets it to 1 for its numpy; the worker is its own process
            env.pop(k, None)
        self.log = open(log, "a", encoding="utf-8") if log else subprocess.DEVNULL
        t = time.perf_counter()
        cmd = [str(python), str(HERE / "lm_worker.py"), "--model", str(model),
               "--threads", str(threads)]
        if vision:
            cmd += ["--vision", str(vision)]
        if max_seq:             # the most tokens one NPU read takes (lm_worker.py --max-seq, default 4,096)
            cmd += ["--max-seq", str(max_seq)]
        if deployment:          # the Ryzen AI deployment folder (lm_worker.py --deployment, default 1.9.0's)
            cmd += ["--deployment", str(deployment)]
        self.proc = subprocess.Popen(cmd,
                                     stdout=subprocess.PIPE, stderr=self.log, text=True, env=env)
        # Ryzen AI 1.9.0's runtime prints to stdout while the session is made: lines before the port go to the log
        line = self.proc.stdout.readline()
        while line and not line.startswith("PORT "):
            if self.log is not subprocess.DEVNULL:
                self.log.write("stdout: " + line)
                self.log.flush()
            line = self.proc.stdout.readline()
        if not line.startswith("PORT "):
            raise RuntimeError(f"the worker did not start (exit {self.proc.poll()}); see {log}")
        # Keep draining native runtime stdout after startup so its pipe cannot fill during serving.
        import threading
        def drain_stdout():
            for message in self.proc.stdout:
                if self.log is not subprocess.DEVNULL:
                    self.log.write("stdout: " + message)
                    self.log.flush()
        self.stdout_thread = threading.Thread(target=drain_stdout, daemon=True)
        self.stdout_thread.start()
        self.conn = Client(("127.0.0.1", int(line.split()[1])), authkey=key.encode())
        self.start_seconds = time.perf_counter() - t
        self.info = self.call({"op": "info"})[0]
        self.seconds = 0.0
        self.vision_seconds = 0.0
        self.logits = None      # the model's own logits of the last read that asked for them (run's logits)

    def call(self, header, arrays=None):
        self.conn.send_bytes(wire.pack(header, arrays))
        h, a = wire.unpack(self.conn.recv_bytes())
        if not h.get("ok"):
            raise RuntimeError(f"worker: {h.get('error')}\n{h.get('trace', '')}")
        return h, a

    def run(self, emb, pos, past=None, keep=None, generation=False, logits=False):
        """The final hidden state, with optional last-position logits in self.logits."""
        h, a = self.call({"op": "run", "past": past, "keep": keep,
                          "generation": generation, "logits": bool(logits)},
                         {"inputs_embeds": emb.to(torch.float16).numpy(), "position_ids": pos.to(torch.int64).numpy()})
        self.seconds += h["seconds"]
        if logits:
            self.logits = torch.from_numpy(a["logits"].copy())
        return torch.from_numpy(a["hidden"].copy())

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
        self.stdout_thread.join(timeout=1)
        if self.log is not subprocess.DEVNULL:
            self.log.close()


class OnnxEngine(RE.TorchEngine):
    def __init__(self, lm: LMClient, threads=8, log_path=None, box_prefix_cache=True, **kw):
        super().__init__(threads=threads, log_path=log_path, text_layers=False, **kw)
        self.lm = lm
        if not lm.info.get("logits"):
            raise RuntimeError("the Ryzen AI 1.9.0 worker must return last-position logits")
        self.max_read = lm.info.get("max_seq")     # the NPU session's limit (lm_worker.py --max-seq): longer is refused
        self.vision_fallbacks = 0
        self.torch_vision = self.vision_compute
        if lm.info.get("vision"):
            self.vision_compute = self._vision_onnx
        self.box_prefix_cache = box_prefix_cache
        self._box_prefix = None

    def _embed(self, ids):
        # The output head and embeddings are tied. Only permitted box rows are upcast, in box_grammar.
        return self.head_w[ids]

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
            emb = self._embed(ids)
            if not mm:
                return emb, torch.arange(n).view(1, 1, n).expand(3, 1, n)
            grid = mm["image_grid_thw"]
            pos, _ = inner.get_rope_index(ids, mm_token_type_ids=mm["mm_token_type_ids"], image_grid_thw=grid,
                                          attention_mask=torch.ones_like(ids))
            feats = inner.get_image_features(mm["pixel_values"], grid, return_dict=True)
            image_embeds = torch.cat(feats.pooler_output, dim=0).to(emb.device, emb.dtype)
            image_mask, _ = inner.get_placeholder_mask(ids, inputs_embeds=emb, image_features=image_embeds)
            return emb.masked_scatter(image_mask, image_embeds), pos

    def _readout_logits(self):
        logits = self.lm.logits.float()
        return torch.log_softmax(logits, -1), logits

    def forward(self, ids, mm):
        emb, pos = self._inputs(ids, mm)
        self.lm.run(emb, pos, logits=True)
        return self._readout_logits()

    def forward_split(self, ids, mm, p, digests):
        p = p // RE.CHUNK * RE.CHUNK
        key = RE.prefix_key(ids, mm, p, digests)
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
        self.lm.run(emb[:, p:], pos[:, :, p:], past=key, logits=True)
        return self._readout_logits(), hit, p

    def _box_prompt(self, ids, mm, digests, emb, pos, name):
        """Branch each box from the last matching image prefix, under the engine lock."""
        p = self.split_point(ids, mm) // RE.CHUNK * RE.CHUNK if self.box_prefix_cache and digests else 0
        # A one-token suffix would select the fused decode graph instead of prompt processing.
        if not p or ids.shape[1] - p < 2:
            return self.lm.run(emb, pos, keep=name, generation=True)

        key = RE.prefix_key(ids, mm, p, digests)
        if key != self._box_prefix:
            if self._box_prefix is not None:
                self.lm.call({"op": "drop", "name": self._box_prefix, "generation": True})
                self._box_prefix = None
            self.lm.run(emb[:, :p], pos[:, :, :p], keep=key, generation=True)
            self._box_prefix = key
        # With distinct past and keep names the worker copies both KV and DeltaNet state.
        return self.lm.run(emb[:, p:], pos[:, :, p:], past=key, keep=name, generation=True)

    def generation_steps(self, ids, mm, digests=()):
        """Yield final hidden states and release the private branch even on early close."""
        name = secrets.token_hex(16)
        try:
            emb, pos = self._inputs(ids, mm)
            maximum = int(pos.max())
            h = self._box_prompt(ids, mm, digests, emb, pos, name)
            hidden = h.float()
            at = 0
            with torch.inference_mode():
                while True:
                    token_id = yield hidden
                    at += 1
                    emb = self._embed(torch.tensor([[token_id]]))
                    pos = torch.full((3, 1, 1), maximum + at, dtype=torch.int64)
                    h = self.lm.run(emb, pos, past=name, keep=name, generation=True)
                    hidden = h.float()
        finally:
            self.lm.call({'op': 'drop', 'name': name, 'generation': True})
