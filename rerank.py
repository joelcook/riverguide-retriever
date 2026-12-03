"""Qwen3-Reranker-0.6B as a relevance judge: P(the passage answers the query).

Used by build_data.py to drop generated queries their own chunk doesn't answer and mined
negatives that are really other right answers, by real_questions.py to re-sort a retriever's top
pages, and by retriever_service.py to re-sort production's (a fine-tune of it, models/production-
rerank, in the retriever's own process: beside production's Qwen the GPU has no room for a second
process's model). Prompt format from the model card.
"""
from __future__ import annotations

import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_SPECIAL_TOK_RE = re.compile(r"<\|[^|>]+\|>")
MAX_RERANK_QUERY_CHARS = 512


def _clean_rerank_text(text: str, *, max_chars: int | None = None) -> str:
    cleaned = _SPECIAL_TOK_RE.sub(" ", str(text or ""))
    return cleaned[:max_chars] if max_chars is not None else cleaned

MODEL = "Qwen/Qwen3-Reranker-0.6B"
INSTRUCT = "Given a college student's search query, judge whether this College web page passage answers it"
PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the '
          'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class Judge:
    def __init__(self, max_length: int = 640, device: str = "cuda", model: str = MODEL):
        self.tok = AutoTokenizer.from_pretrained(model, padding_side="left")
        self.device = device
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=dtype).to(device).eval()
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")
        self.prefix = self.tok.encode(PREFIX, add_special_tokens=False)
        self.suffix = self.tok.encode(SUFFIX, add_special_tokens=False)
        self.max_length = max_length

    @torch.no_grad()
    def score(self, pairs: list[tuple[str, str]], batch: int = 16, wait: bool = True) -> list[float]:
        """P(yes) per pair. Out of GPU memory, a batch job waits for it (wait); a live search raises at once."""
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]))
        out = [0.0] * len(pairs)
        room = self.max_length - len(self.prefix) - len(self.suffix)
        for s in range(0, len(order), batch):
            idx = order[s : s + batch]
            texts = [
                f"<Instruct>: {INSTRUCT}\n<Query>: {_clean_rerank_text(pairs[i][0], max_chars=MAX_RERANK_QUERY_CHARS)}\n<Document>: {_clean_rerank_text(pairs[i][1])}"
                for i in idx
            ]
            enc = self.tok(texts, add_special_tokens=False, truncation=True, max_length=room, split_special_tokens=True)
            ids = [self.prefix + x + self.suffix for x in enc["input_ids"]]
            enc = self.tok.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(self.device)
            for attempt in range(20):  # the canary may load Qwen mid-run; wait for the GPU, don't die
                try:
                    logits = self.model(**enc, logits_to_keep=1).logits[:, -1, :]
                    break
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if not wait:
                        raise
                    time.sleep(30)
            else:
                raise RuntimeError("GPU stayed full for 10 minutes")
            p = torch.softmax(torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float(), dim=1)[:, 1]
            for j, i in enumerate(idx):
                out[i] = p[j].item()
        return out
