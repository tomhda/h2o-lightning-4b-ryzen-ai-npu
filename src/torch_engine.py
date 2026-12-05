"""The engine behind the official h2o-lightning-4b shim, in place of vLLM: transformers on the CPU.

TorchEngine.handle answers the calls the shim makes to vLLM (GET /v1/models, POST /tokenize, /detokenize,
/v1/chat/completions, /v1/completions) with one forward of Qwen3_5ForConditionalGeneration on the CPU, set up as the
model's serve.sh sets up its engine. npu_engine.OnnxEngine keeps everything here except the decoder layers, which it
runs on the NPU.

- the served tokenizer and chat template: <model>/tokenizer (vllm serve --tokenizer), chat_template_kwargs from the body
- weights in bfloat16, the output head in float32 (--hf-overrides '{"head_dtype":"float32"}'; the head is tied to the
  embeddings, so the bf16 embedding matrix is upcast exactly)
- vllm_xargs attention_mode "bidirectional": the full-attention layers read the whole prompt without the causal mask;
  the Gated DeltaNet layers stay causal (the h2oai/vllm build changes only the attention backends' causal flag)
- images: data URIs decoded and converted to RGB, processed by the checkpoint's own Qwen3VLProcessor with
  mm_processor_kwargs max_pixels as size.longest_edge (shortest_edge from preprocessor_config.json)
- structured_outputs {"choice": letters}: log-softmax over the letters only (the logits mask), every letter returned
- logprob_token_ids: the exact log-softmax over the whole vocabulary at those ids, as "token_id:<id>"
- residual_features (with residual=True, as VLLM_H2O_RESIDUAL_LAYERS=10,16,21,26 VLLM_H2O_RESIDUAL_ALWAYS=1): the
  hidden state entering layers 10, 16, 21 and 26 at the last prompt token, float16, base64, layers in that order

Generation accepts only the two official Box JSON schemas, using box_grammar.py and a one-way cached decode.
Other schemas and unstructured multi-token generation retain the guided-decoding refusal.

A one-way read with images is done in two parts: the prompt up to the end of the last image (the same in every question
about those images: the shim puts the images ahead of the state and the question), cut at a multiple of the Gated
DeltaNet's 64-token chunk, is read once and its cache kept, and each question reads only the rest on a copy of that
cache, with the M-RoPE positions of the whole prompt. One-way the
part before cannot depend on what follows, so this is the same read; a two-way read is always one forward of the whole
prompt (every position reads the question). verify_split=True also does every split read in one forward, returns that
one and logs the difference.

Every engine read is appended to a JSONL log: the path, two-way flag, prompt length and sha256 of the prompt ids, the
image digests and pixel budget, the returned log-probabilities, the residual's sha256, the seconds and whether it came
from the cache, and for a split read where it split and whether the first part was already read.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import pathlib
import threading
import time
from collections import OrderedDict

import torch

MODEL_NAME = "h2oai/h2o-lightning-4b"
MAX_MODEL_LEN = 131072
RES_LAYERS = [10, 16, 21, 26]
CHUNK = 64          # torch_chunk_gated_delta_rule's chunk_size (the model calls it with the default)
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
GUIDED_REFUSAL = ("structured outputs with response_format json_schema (guided decoding) are available on this engine "
                  "only for the box schemas")


class Refuse(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status, self.body = status, {"error": {"message": message, "code": status}}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _decode_image(url: str):
    from PIL import Image
    if not url.startswith("data:"):
        raise Refuse(400, f"only data URIs are served here, got {url[:40]!r}")
    raw = base64.b64decode(url.split(",", 1)[1])
    return Image.open(io.BytesIO(raw)).convert("RGB"), _sha(raw)


class TorchEngine:
    def __init__(self, model_dir, threads=8, log_path=None, cache_size=48, split_one_way=True,
                 verify_split=False, text_layers=True):
        """text_layers=False (npu_engine.py, whose decoder layers are the ONNX model's): the model is built without its
        32 decoder layers, so only the embeddings, the final norm and the vision encoder are read from the weights"""
        from transformers import AutoConfig, AutoProcessor, AutoTokenizer, Qwen3_5ForConditionalGeneration
        import transformers.models.qwen3_5.modeling_qwen3_5 as qmod
        torch.set_num_threads(threads)
        self.model_dir = pathlib.Path(model_dir)
        self.max_model_len = MAX_MODEL_LEN       # /v1/models and the refusal of a longer prompt
        self.max_read = None                     # npu_engine: the most tokens one NPU read takes (a longer prompt is refused)
        self.tok = AutoTokenizer.from_pretrained(self.model_dir / "tokenizer")
        self.proc = AutoProcessor.from_pretrained(self.model_dir, tokenizer=self.tok)
        t = time.perf_counter()
        from transformers.utils import logging as hf_logging
        config = AutoConfig.from_pretrained(self.model_dir)
        verbosity = hf_logging.get_verbosity()
        if not text_layers:
            config.text_config.num_hidden_layers = 0
            config.text_config.layer_types = []
            hf_logging.set_verbosity_error()     # its load report would list every decoder weight as unexpected
        try:
            self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
                self.model_dir, config=config, dtype=torch.bfloat16, attn_implementation="sdpa")
        finally:
            hf_logging.set_verbosity(verbosity)
        self.model.eval()
        self.load_seconds = time.perf_counter() - t
        self.qmod = qmod
        lm = self.model.model.language_model
        types = lm.config.layer_types
        self.full_attn = [layer.self_attn for i, layer in enumerate(lm.layers) if types[i] == "full_attention"]
        self.n_layers = len(lm.layers)
        self.head_w = self.model.lm_head.weight.detach()           # bf16 [vocab, hidden], tied to the embeddings
        self.vocab = self.head_w.shape[0]
        self.letter_ids = {}
        for L in LETTERS:
            ids = self.tok.convert_tokens_to_ids(L)
            if not isinstance(ids, int) or ids < 0:
                raise RuntimeError(f"no single token for letter {L}")
            self.letter_ids[L] = ids
        self._captured = {}
        if text_layers:
            for L in RES_LAYERS:
                lm.layers[L].register_forward_pre_hook(self._pre_hook(L), with_kwargs=True)
        lm.norm.register_forward_hook(self._norm_hook)
        # the vision encoder's output for one image at one size is the same in every read (it never depends on the
        # prompt or on two-way), so it is computed once and reused, keyed on the processed pixels and the grid
        inner = self.model.model
        orig_features = inner.get_image_features
        # what computes them on a cache miss: the torch vision encoder here; npu_engine.py puts the ONNX one in
        self.vision_compute = orig_features
        self.vision_cache: OrderedDict = OrderedDict()
        self.vision_seconds = 0.0

        def image_features(pixel_values, image_grid_thw=None, **kw):
            key = _sha(pixel_values.float().numpy().tobytes() + image_grid_thw.numpy().astype("<i8").tobytes())
            hit = self.vision_cache.get(key)
            if hit is not None:
                self.vision_cache.move_to_end(key)
                return hit
            t0 = time.perf_counter()
            out = self.vision_compute(pixel_values, image_grid_thw, **kw)
            self.vision_seconds += time.perf_counter() - t0
            self.vision_cache[key] = out
            while len(self.vision_cache) > 4:
                self.vision_cache.popitem(last=False)
            return out
        inner.get_image_features = image_features
        self.lock = threading.Lock()
        self.cache: OrderedDict = OrderedDict()
        self.cache_size = cache_size
        self.log_path = pathlib.Path(log_path) if log_path else None
        self.reads = 0
        self.compute_seconds = 0.0
        self.generations = 0
        self.generated_tokens = 0
        self.generation_seconds = 0.0
        # one-way reads with images: the part up to the last image's end, read once per image set and size
        self.vision_end_id = self.tok.convert_tokens_to_ids("<|vision_end|>")
        self.split_one_way = split_one_way
        self.verify_split = verify_split
        self.prefix_cache: OrderedDict = OrderedDict()
        self.prefix_seconds = 0.0

    # ------------------------------------------------------------------ capture
    def _pre_hook(self, L):
        def hook(module, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            self._captured[L] = h[0, -1, :].detach().clone()
        return hook

    def _norm_hook(self, module, args, out):
        self._captured["final"] = out[0, -1, :].detach().clone()

    # ------------------------------------------------------------------ two-way
    class _TwoWay:
        def __init__(self, eng, on):
            self.e, self.on = eng, on

        def __enter__(self):
            if self.on:
                self.orig = self.e.qmod.create_causal_mask
                self.e.qmod.create_causal_mask = lambda **kw: None
                for a in self.e.full_attn:
                    a.is_causal = False

        def __exit__(self, *exc):
            if self.on:
                self.e.qmod.create_causal_mask = self.orig
                for a in self.e.full_attn:
                    a.is_causal = True

    # ------------------------------------------------------------------ prompts
    def render(self, messages, chat_template_kwargs, max_pixels):
        """(prompt text, PIL images, image digests): the chat template as vLLM applies it, images as their slots."""
        msgs, images, digests = [], [], []
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                parts = []
                for p in c:
                    if p.get("type") == "image_url":
                        img, d = _decode_image(p["image_url"]["url"])
                        images.append(img); digests.append(d)
                        parts.append({"type": "image"})
                    elif p.get("type") == "text":
                        parts.append({"type": "text", "text": p["text"]})
                    else:
                        raise Refuse(400, f"unsupported content part {p.get('type')!r}")
                msgs.append({"role": m["role"], "content": parts})
            else:
                msgs.append({"role": m["role"], "content": c})
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            **(chat_template_kwargs or {}))
        return text, images, digests

    def encode(self, text, images, max_pixels):
        """(input_ids [1, n], processor tensors) with every image pad expanded, as vLLM's HF processor call."""
        if not images:
            ids = self.tok(text, add_special_tokens=False).input_ids
            return torch.tensor([ids]), {}
        size = dict(self.proc.image_processor.size)
        if max_pixels:
            size["longest_edge"] = int(max_pixels)
        out = self.proc(text=[text], images=images, return_tensors="pt", images_kwargs={"size": size})
        return out["input_ids"], {"pixel_values": out["pixel_values"], "image_grid_thw": out["image_grid_thw"],
                                  "mm_token_type_ids": out["mm_token_type_ids"]}   # M-RoPE's image positions

    # ------------------------------------------------------------------ the forward
    def _readout(self):
        """(log-softmax over the vocabulary in float32 at the last prompt token, logits, residual float16 bytes) from
        what the hooks captured in the last forward."""
        h = self._captured["final"].float()
        logits = torch.empty(self.vocab, dtype=torch.float32)
        step = 32768
        for i in range(0, self.vocab, step):
            logits[i:i + step] = self.head_w[i:i + step].float() @ h
        resid = torch.stack([self._captured[L] for L in RES_LAYERS], 0).to(torch.float16).numpy().tobytes()
        return torch.log_softmax(logits, -1), logits, resid

    def forward(self, ids, mm, two_way):
        """the whole prompt in one forward"""
        self._captured.clear()
        with torch.inference_mode(), self._TwoWay(self, two_way):
            self.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=1, **mm)
        return self._readout()

    def split_point(self, ids, mm, two_way):
        """where a one-way read with images splits: just after the last image's end token (0: no split)"""
        if two_way or not mm or not self.split_one_way:
            return 0
        at = (ids[0] == self.vision_end_id).nonzero()
        if len(at) == 0:
            return 0
        p = int(at[-1]) + 1
        return p if CHUNK <= p < ids.shape[1] else 0

    def forward_split(self, ids, mm, p, digests):
        """one-way: the prompt before p from its kept cache (read now if new), the rest on a copy of it. p is rounded
        down to a multiple of the Gated DeltaNet chunk (64), so both parts cut the sequence into the same chunks as one
        forward does; the cut may then fall inside the image, so the input embeddings (the image's features put in its
        slots, as the model's forward does) are made for the whole prompt and each part takes its own. The M-RoPE
        positions are those of the whole prompt. Returns the readout, whether the first part was kept and where it was cut."""
        p = p // CHUNK * CHUNK
        grid = mm["image_grid_thw"]
        key = _sha(ids[:, :p].numpy().astype("<i8").tobytes() + json.dumps([digests, grid.tolist()]).encode())
        mask = torch.ones_like(ids)
        inner = self.model.model
        with torch.inference_mode():
            pos, _ = inner.get_rope_index(ids, mm_token_type_ids=mm["mm_token_type_ids"], image_grid_thw=grid,
                                          attention_mask=mask)
            emb = inner.get_input_embeddings()(ids)
            feats = inner.get_image_features(mm["pixel_values"], grid, return_dict=True)
            image_embeds = torch.cat(feats.pooler_output, dim=0).to(emb.device, emb.dtype)
            image_mask, _ = inner.get_placeholder_mask(ids, inputs_embeds=emb, image_features=image_embeds)
            emb = emb.masked_scatter(image_mask, image_embeds)
            kept = self.prefix_cache.get(key)
            hit = kept is not None
            if hit:
                self.prefix_cache.move_to_end(key)
            else:
                t = time.perf_counter()
                out = self.model(inputs_embeds=emb[:, :p], attention_mask=mask[:, :p], position_ids=pos[:, :, :p],
                                 use_cache=True, logits_to_keep=1)
                kept = out.past_key_values
                self.prefix_seconds += time.perf_counter() - t
                self.prefix_cache[key] = kept
                while len(self.prefix_cache) > 4:
                    self.prefix_cache.popitem(last=False)
            self._captured.clear()
            # the cache is updated in place by the forward, so each question reads on its own copy
            self.model(inputs_embeds=emb[:, p:], attention_mask=mask, position_ids=pos[:, :, p:],
                       past_key_values=copy.deepcopy(kept), use_cache=True, logits_to_keep=1)
        return self._readout(), hit, p

    def read(self, ids, mm, two_way, digests, max_pixels):
        """(log-softmax, logits, residual, cached, seconds, split info); split info is None for a read in one forward,
        else {"at": p, "prefix_kept": bool} (and with verify_split the one-forward read's values are returned and
        "other" holds the split read's (log-softmax, logits))"""
        # keyed on the image grid the processor chose, not the budget asked for: an image already under both budgets
        # is processed the same at either, so its re-read is the same read
        grid = mm["image_grid_thw"].tolist() if mm else None
        key = _sha(ids.numpy().astype("<i8").tobytes() + json.dumps([two_way, digests, grid]).encode())
        hit = self.cache.get(key)
        if hit is not None:
            self.cache.move_to_end(key)
            return hit + (True, 0.0, None)
        t = time.perf_counter()
        p = self.split_point(ids, mm, two_way)
        split = None
        if p:
            (lsm, logits, resid), kept, at = self.forward_split(ids, mm, p, digests)
            split = {"at": at, "prefix_kept": kept}
            if self.verify_split:
                split["other"] = (lsm, logits)
                lsm, logits, resid = self.forward(ids, mm, two_way)
        else:
            lsm, logits, resid = self.forward(ids, mm, two_way)
        dt = time.perf_counter() - t
        self.reads += 1
        self.compute_seconds += dt
        self.cache[key] = (lsm, logits, resid)
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return lsm, logits, resid, False, dt, split

    # ------------------------------------------------------------------ the API
    def handle(self, method, path, body, residual):
        if method == "GET":
            if path.startswith("/v1/models"):
                return {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "max_model_len": self.max_model_len}]}
            raise Refuse(404, f"GET {path}")
        if path == "/tokenize":
            if "messages" in body:
                mp = (body.get("mm_processor_kwargs") or {}).get("max_pixels", 0)
                text, images, _ = self.render(body["messages"], body.get("chat_template_kwargs"), mp)
                ids, _ = self.encode(text, images, mp)
                ids = ids[0].tolist()
            else:
                ids = self.tok(body["prompt"], add_special_tokens=bool(body.get("add_special_tokens", False))).input_ids
            return {"tokens": ids, "count": len(ids), "max_model_len": self.max_model_len}
        if path == "/detokenize":
            return {"prompt": self.tok.decode(body["tokens"])}
        if path == "/v1/chat/completions":
            return self.chat(body, residual)
        if path == "/v1/completions":
            return self.completion(body)
        raise Refuse(404, f"POST {path}")

    def check_length(self, n, extra):
        """refuse a prompt of n tokens (plus extra to generate) in vLLM's wording, which the shim answers with a 422"""
        if n + extra > self.max_model_len:
            raise Refuse(400, f"This model's maximum context length is {self.max_model_len} tokens; the prompt has {n}")
        if self.max_read and n > self.max_read:
            raise Refuse(400, f"This model's maximum context length on this NPU is {self.max_read} tokens a read; "
                              f"the prompt has {n}")

    @staticmethod
    def _two_way(body):
        mode = str((body.get("vllm_xargs") or {}).get("attention_mode") or "causal").strip().lower().replace("-", "_")
        return mode in ("two_way", "twoway", "bidirectional")

    def chat(self, body, residual):
        if body.get("response_format") or int(body.get("max_tokens", 1)) > 1:
            from box_grammar import grammar_for
            rf = body.get("response_format") or {}
            if not isinstance(rf, dict) or not isinstance(rf.get('json_schema', {}), dict):
                raise Refuse(400, GUIDED_REFUSAL)
            schema = (rf.get("json_schema") or {}).get("schema")
            grammar = grammar_for(schema, self.tok, self.vocab) if rf.get("type") == "json_schema" else None
            if grammar is None:
                raise Refuse(400, GUIDED_REFUSAL)
            return self.generate(body, grammar)
        mp = (body.get("mm_processor_kwargs") or {}).get("max_pixels", 0)
        text, images, digests = self.render(body["messages"], body.get("chat_template_kwargs"), mp)
        ids, mm = self.encode(text, images, mp)
        n = ids.shape[1]
        self.check_length(n, 1)
        two_way = self._two_way(body)
        lsm, logits, resid, cached, dt, split = self.read(ids, mm, two_way, digests, mp)
        top, chosen, kind = self.answer(body, lsm, logits)
        out = {"id": "ref", "object": "chat.completion", "model": MODEL_NAME,
               "choices": [{"index": 0, "message": {"role": "assistant", "content": chosen["token"]},
                            "logprobs": {"content": [{"token": chosen["token"], "logprob": chosen["logprob"],
                                                      "top_logprobs": top}]},
                            "finish_reason": "length"}],
               "usage": {"prompt_tokens": n, "completion_tokens": 1, "total_tokens": n + 1}}
        if residual:
            out["residual_features"] = {"layers": RES_LAYERS, "pooling": ["last"], "dtype": "float16",
                                        "dim": int(self.head_w.shape[1]), "data": base64.b64encode(resid).decode()}
        rec = {"path": "chat", "kind": kind, "two_way": two_way, "n": n,
               "ids_sha": _sha(ids.numpy().astype("<i8").tobytes()), "images": digests, "max_pixels": mp, "top": top,
               "resid_sha": _sha(resid) if residual else None, "cached": cached, "seconds": round(dt, 3)}
        if split:
            rec["split"] = {"at": split["at"], "prefix_kept": split["prefix_kept"]}
            if "other" in split:
                rec["split"]["verify"] = self.compare(top, chosen, self.answer(body, *split["other"]))
        self.log(rec)
        return out

    def generation_steps(self, ids, mm):
        """Coroutine: yield the final hidden state (float32) at the prompt's end, then accept one token id and yield its
        cached one-way hidden state. The caller applies the head to the permitted rows only."""
        inner = self.model.model
        n = ids.shape[1]
        with torch.inference_mode():
            pos, _ = inner.get_rope_index(ids, attention_mask=torch.ones_like(ids),
                                          **{k: v for k, v in mm.items() if k in ('image_grid_thw', 'mm_token_type_ids')})
            maximum = int(pos.max())
            self._captured.clear()
            out = self.model(input_ids=ids, attention_mask=torch.ones_like(ids), position_ids=pos,
                             use_cache=True, logits_to_keep=1, **mm)
            past = out.past_key_values
            hidden = self._captured["final"].float()
            at = 0
            while True:
                token_id = yield hidden
                at += 1
                self._captured.clear()
                out = self.model(input_ids=torch.tensor([[token_id]]),
                                 attention_mask=torch.ones((1, n + at), dtype=torch.int64),
                                 position_ids=torch.full((3, 1, 1), maximum + at, dtype=torch.int64),
                                 past_key_values=past, use_cache=True, logits_to_keep=1)
                past = out.past_key_values
                hidden = self._captured["final"].float()

    def generate(self, body, grammar):
        """One complete greedy box generation, under LocalVLLM's request-wide engine lock."""
        from box_grammar import STOP_IDS, distribution_from_hidden
        limit = int(body.get('max_tokens', 1))
        k = int(body.get('top_logprobs') or 0)
        if limit < 1 or k < 0:
            raise Refuse(400, 'max_tokens must be positive and top_logprobs nonnegative')
        mp = (body.get('mm_processor_kwargs') or {}).get('max_pixels', 0)
        text, images, digests = self.render(body['messages'], body.get('chat_template_kwargs'), mp)
        ids, mm = self.encode(text, images, mp)
        n = ids.shape[1]
        self.check_length(n, limit)
        state, chosen_ids, steps, content = grammar.initial, [], [], []
        finish = 'length'
        runner = self.generation_steps(ids, mm)
        t = time.perf_counter()
        try:
            hidden = next(runner)
            prompt_seconds = time.perf_counter() - t
            g0 = time.perf_counter()
            for at in range(limit):
                lsm = distribution_from_hidden(self.head_w, hidden, grammar, state, self.vocab)
                chosen = int(lsm.argmax())
                vals, idx = lsm.topk(min(k, len(grammar.allowed(state))))
                top = [{'token_id': int(i), 'token': self.tok.decode([int(i)]), 'logprob': float(v)}
                       for v, i in zip(vals, idx)]
                token = self.tok.decode([chosen])
                steps.append({'token_id': chosen, 'token': token, 'logprob': float(lsm[chosen]), 'top_logprobs': top})
                chosen_ids.append(chosen)
                state = grammar.advance(state, chosen)
                if chosen in STOP_IDS:
                    finish = 'stop'
                    break
                content.append(token)
                if at + 1 < limit:
                    hidden = runner.send(chosen)
            generate_seconds = time.perf_counter() - g0
        finally:
            runner.close()
        self.generations += 1
        self.generated_tokens += len(chosen_ids)
        self.generation_seconds += generate_seconds
        choice = {'index': 0, 'message': {'role': 'assistant', 'content': ''.join(content)}, 'finish_reason': finish}
        if body.get('logprobs'):
            # Preserve the selected token boundaries, including the stop token.
            choice['logprobs'] = {'content': [{'token': s['token'], 'logprob': s['logprob'],
                                              'top_logprobs': [{'token': a['token'], 'logprob': a['logprob']}
                                                               for a in s['top_logprobs']]} for s in steps]}
        self.log({'path': 'generate', 'kind': grammar.key, 'two_way': False, 'n': n,
                  'ids_sha': _sha(ids.numpy().astype('<i8').tobytes()), 'images': digests, 'max_pixels': mp,
                  'token_ids': chosen_ids, 'steps': steps, 'finish_reason': finish, 'cached': False,
                  'logprobs_requested': bool(body.get('logprobs')), 'top_logprobs_requested': k,
                  'prompt_seconds': prompt_seconds, 'generation_seconds': generate_seconds,
                  'seconds': prompt_seconds + generate_seconds})
        return {'id': 'ref', 'object': 'chat.completion', 'model': MODEL_NAME, 'choices': [choice],
                'usage': {'prompt_tokens': n, 'completion_tokens': len(chosen_ids), 'total_tokens': n + len(chosen_ids)}}

    def answer(self, body, lsm, logits):
        """(top log-probabilities as vLLM returns them, the chosen token, kind) for this request"""
        so = body.get("structured_outputs") or {}
        if "logprob_token_ids" in body:
            want = [int(i) for i in body["logprob_token_ids"]]
            top = [{"token": f"token_id:{i}", "logprob": float(lsm[i])} for i in want]
            chosen = {"token": f"token_id:{int(lsm.argmax())}", "logprob": float(lsm.max())}
            kind = "ids"
        elif "choice" in so:
            letters = list(so["choice"])
            lid = torch.tensor([self.letter_ids[L] for L in letters])
            masked = torch.log_softmax(logits[lid], -1)
            top = sorted(({"token": L, "logprob": float(v)} for L, v in zip(letters, masked)),
                         key=lambda d: -d["logprob"])
            chosen = top[0]
            kind = "letters"
        else:
            k = int(body.get("top_logprobs") or 0)
            vals, idx = lsm.topk(max(k, 1))
            top = [{"token": self.tok.decode([int(i)]), "logprob": float(v)} for v, i in zip(vals, idx)]
            chosen = top[0]
            kind = "top"
        return top, chosen, kind

    @staticmethod
    def compare(top, chosen, other):
        """the split read against the one-forward read, over the tokens returned: the largest difference in
        log-probability and in probability, and whether the chosen token is the same"""
        import math
        o_top, o_chosen, _ = other
        a = {d["token"]: d["logprob"] for d in top}
        b = {d["token"]: d["logprob"] for d in o_top}
        common = [t for t in a if t in b]
        return {"tokens": len(common), "same_set": set(a) == set(b), "same_chosen": chosen["token"] == o_chosen["token"],
                "max_dlogprob": max((abs(a[t] - b[t]) for t in common), default=None),
                "max_dprob": max((abs(math.exp(a[t]) - math.exp(b[t])) for t in common), default=None)}

    def completion(self, body):
        ids = torch.tensor([[int(i) for i in body["prompt"]]])
        self.check_length(ids.shape[1], 1)
        two_way = self._two_way(body)
        lsm, logits, resid, cached, dt, _ = self.read(ids, {}, two_way, [], 0)
        want = [int(i) for i in body["logprob_token_ids"]]
        top = {f"token_id:{i}": float(lsm[i]) for i in want}
        self.log({"path": "completion", "kind": "ids", "two_way": two_way, "n": ids.shape[1],
                  "ids_sha": _sha(ids.numpy().astype("<i8").tobytes()), "top": top, "cached": cached, "seconds": round(dt, 3)})
        return {"choices": [{"index": 0, "text": "", "logprobs": {"top_logprobs": [top]}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": ids.shape[1], "completion_tokens": 1}}

    def log(self, rec):
        if self.log_path is None:
            return
        rec = dict(rec, t=round(time.time(), 3))
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
