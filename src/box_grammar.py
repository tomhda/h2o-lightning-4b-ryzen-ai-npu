"""Byte-level grammar for the two official box schemas, without a grammar runtime.

Use grammar_for(schema, tokenizer, head_rows), then allowed(state) / advance(state, id). With whitespace including CR,
the permitted token sets match xgrammar 0.2.9 in all 4,026 states of bbox_2d and all 4,025 states of box_2d.
"""
from __future__ import annotations

from collections import deque
import json

import torch

STOP_IDS = (248044, 248046)


def schema_for(key):
    return {"type": "object", "properties": {key: {"type": "array", "items": {
        "type": "integer", "minimum": 0, "maximum": 1000}, "minItems": 4, "maxItems": 4}},
        "required": [key], "additionalProperties": False}


def byte_decoder():
    """Inverse of the GPT-2 byte alphabet used by this byte-level BPE tokenizer."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + sum(c >= 256 for c in cs))
    return {chr(c): b for b, c in zip(bs, cs)}


class BoxGrammar:
    """A state is (piece index, literal offset or integer prefix); None rejects a byte string."""

    initial = (0, "")

    def __init__(self, key, tokenizer, head_rows=248320, include_cr=True):
        self.key, self.tok, self.head_rows = key, tokenizer, head_rows
        self.whitespace = " \t\n\r" if include_cr else " \t\n"
        self.pieces = ['{', '"' + key + '"', ':', '[', None, ',', None, ',', None, ',', None, ']', '}']
        alphabet = set(('{}[]":,' + key + '0123456789' + self.whitespace).encode())
        dec, special = byte_decoder(), set(tokenizer.all_special_ids)
        self.tokens = {}
        for token, i in tokenizer.get_vocab().items():
            if i in special or not 0 <= i < head_rows or not token:
                continue
            try:
                b = bytes(dec[ch] for ch in token)
            except KeyError:
                continue
            if b and set(b) <= alphabet:
                self.tokens[i] = b
        self._allowed = {}

    @property
    def complete(self):
        return (len(self.pieces), "")

    def step(self, state, char):
        p, s = state
        if p == len(self.pieces):
            return None
        piece = self.pieces[p]
        if piece is None:
            if '0' <= char <= '9':
                v = s + char
                return (p, v) if (not s or s != '0') and len(v) <= 4 and int(v) <= 1000 else None
            if not s:
                return state if char in self.whitespace else None
            # A number is complete. Whitespace commits it, so a digit cannot restart it.
            return self.step((p + 1, ""), char)
        if not s and p > 0 and char in self.whitespace:
            return state
        at = len(s)
        if char != piece[at]:
            return None
        return (p + 1, "") if at + 1 == len(piece) else (p, s + char)

    def feed(self, state, data):
        if isinstance(data, str):
            data = data.encode('ascii')
        for b in data:
            state = self.step(state, chr(b))
            if state is None:
                return None
        return state

    def allowed(self, state):
        if state not in self._allowed:
            self._allowed[state] = (list(STOP_IDS) if state == self.complete else
                                    sorted(i for i, b in self.tokens.items() if self.feed(state, b) is not None))
        return self._allowed[state]

    def advance(self, state, token_id):
        if token_id in STOP_IDS:
            return state if state == self.complete else None
        data = self.tokens.get(token_id)
        return self.feed(state, data) if data else None

    def states(self):
        """Every reachable character state and a shortest witness (whitespace loops need no repetition)."""
        seen = {self.initial}
        todo = deque([(self.initial, b'')])
        chars = sorted(set(('{}[]":,' + self.key + '0123456789' + self.whitespace).encode()))
        while todo:
            state, witness = todo.popleft()
            yield state, witness
            for c in chars:
                nxt = self.step(state, chr(c))
                if nxt is not None and nxt not in seen:
                    seen.add(nxt)
                    todo.append((nxt, witness + bytes([c])))


def grammar_for(schema, tokenizer, head_rows=248320, include_cr=True):
    for key in ('bbox_2d', 'box_2d'):
        # JSON equality must not accept booleans as integer bounds.
        if json.dumps(schema, sort_keys=True) == json.dumps(schema_for(key), sort_keys=True):
            return BoxGrammar(key, tokenizer, head_rows, include_cr)
    return None


def distribution_from_hidden(head_w, hidden, grammar, state, vocab):
    """distribution() for the final hidden state, computing the float32 head only on the permitted rows.

    Masked rows are -inf either way, so the log-softmax is the same over the permitted ids (rounding aside: checked
    on saved decode steps, same argmax and top-20 order, |d logprob| < 5e-7) and the head costs ~1 ms, not ~0.23 s.
    """
    allowed = grammar.allowed(state)
    if not allowed:
        raise RuntimeError(f'box grammar has no continuation: {state!r}')
    rows = torch.tensor(allowed, dtype=torch.int64)
    scores = head_w[rows].float() @ hidden.float()
    if not torch.isfinite(scores).all():
        raise RuntimeError('non-finite logits on permitted box tokens')
    out = torch.full((vocab,), -torch.inf, dtype=torch.float32)
    out[rows] = torch.log_softmax(scores, -1)
    return out


def distribution(logits, grammar, state):
    """Log-softmax after masking; a full-size vector makes token-id indexing explicit."""
    allowed = grammar.allowed(state)
    if not allowed:
        raise RuntimeError(f'box grammar has no continuation: {state!r}')
    masked = torch.full_like(logits, -torch.inf, dtype=torch.float32)
    masked[allowed] = logits[allowed].float()
    if not torch.isfinite(masked[allowed]).all():
        raise RuntimeError('non-finite logits on permitted box tokens')
    return torch.log_softmax(masked, -1)
