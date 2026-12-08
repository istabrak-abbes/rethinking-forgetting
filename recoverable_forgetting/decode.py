"""Model wrapper and decoders.

One primitive underlies the whole measurement: a *scored sequence* -- the
teacher-forced top-K logit rows over a continuation plus the gold-token index
inside each row.  From it we compute, analytically for any temperature T:

  * the recovery objective  (1/|tau|) sum_t log pi_T(o_t|s_t)   -- temperature.py
  * a continuation's temperature-scaled sequence log-likelihood  -- ``seq_loglik``

Closed-set multiple-choice accuracy at temperature T is then
``softmax_c(seq_loglik_c(T))``; generative accuracy is a Monte-Carlo estimate
from sampled completions scored by a verifier.

torch/transformers are imported lazily so the pure measurement code
(temperature.py, metrics.py) and its tests run without a GPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .temperature import avg_loglik


@dataclass
class ScoredSequence:
    """Top-K logit rows over a continuation, gold index per row, n tokens."""
    rows: List[np.ndarray]       # each is float32[K] of retained logits
    gold_ids: List[int]          # gold token's index *within* its row
    n_tokens: int
    exact_rank: Optional[int] = None  # full-vocab rank of the gold sequence
                                      # (max per-token rank); uncapped by top-K

    def seq_loglik(self, T: float) -> float:
        """Temperature-scaled sequence log-likelihood (sum over tokens)."""
        if self.n_tokens == 0:
            return 0.0
        return avg_loglik(self.rows, self.gold_ids, T) * self.n_tokens

    def avg_loglik(self, T: float) -> float:
        return avg_loglik(self.rows, self.gold_ids, T)

    def gold_rank(self) -> int:
        """Vocab rank of the gold continuation under top-k decoding: the worst
        (max) per-token rank, since reaching the exact sequence needs every
        token within the budget. Rank is temperature-invariant. Uses the exact
        full-vocab rank when available (uncapped); else the top-K estimate
        (a gold token outside the retained top-K returns K+1)."""
        if self.exact_rank is not None:
            return self.exact_rank
        worst = 1
        for row, gid in zip(self.rows, self.gold_ids):
            worst = max(worst, int((row > row[gid]).sum()) + 1)
        return worst


def mc_probability(choices: Sequence[ScoredSequence], T: float) -> np.ndarray:
    """Closed-set P_T(choice) = softmax over candidates of seq_loglik_c(T).

    Temperature enters correctly at the token level (inside ``seq_loglik``),
    not as a crude sequence-level rescale.
    """
    ll = np.array([c.seq_loglik(T) for c in choices], float)
    ll -= ll.max()
    p = np.exp(ll)
    return p / p.sum()


class ModelWrapper:
    """Thin wrapper over a HF causal LM exposing the primitives we need.

    Kept deliberately small and stateless w.r.t. probes so it can be swapped
    for a different backend (vLLM, a controlled toy model, ...) as long as it
    provides ``score`` and ``generate``.
    """

    def __init__(
        self,
        model_name: str,
        dtype: str = "bfloat16",
        attn_impl: str = "sdpa",
        device: str = "cuda",
        topk: int = 2048,
        model=None,
        tokenizer=None,
    ):
        import torch  # lazy
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.topk = topk
        self.device = device
        self._torch = torch

        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.tokenizer = tokenizer

        if model is None:
            torch_dtype = getattr(torch, dtype)
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch_dtype,
                attn_implementation=attn_impl,
            ).to(device)
        model.eval()
        self.model = model

    # -- prompt construction ------------------------------------------------
    def build_prompt(self, text: str, system: Optional[str] = None,
                     enable_thinking: bool = False) -> str:
        """Apply the chat template if the tokenizer has one, else raw text.

        ``enable_thinking=False`` suppresses Qwen3-style ``<think>`` blocks so a
        letter/short answer scored right after the prompt is well-defined.
        """
        if getattr(self.tokenizer, "chat_template", None):
            msgs = []
            if system:
                msgs.append({"role": "system", "content": system})
            msgs.append({"role": "user", "content": text})
            try:
                return self.tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:  # tokenizer without the enable_thinking kwarg
                return self.tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
        return text

    # -- core scoring -------------------------------------------------------
    def score(self, prompt: str, continuation: str) -> ScoredSequence:
        """Teacher-force ``continuation`` after ``prompt``; return ScoredSequence.

        Returns top-K logit rows at each continuation position with the gold
        token guaranteed to be present (so the temperature log-partition is
        valid).
        """
        torch = self._torch
        prompt_ids = self.tokenizer(prompt, return_tensors="pt").input_ids
        cont_ids = self.tokenizer(
            continuation, return_tensors="pt", add_special_tokens=False
        ).input_ids
        input_ids = torch.cat([prompt_ids, cont_ids], dim=1).to(self.device)

        with torch.no_grad():
            logits = self.model(input_ids).logits[0]  # [seq, vocab]

        # Position predicting continuation token j is at index (len_prompt-1+j).
        p_len = prompt_ids.shape[1]
        c_len = cont_ids.shape[1]
        rows: List[np.ndarray] = []
        gold_ids: List[int] = []
        k = min(self.topk, logits.shape[-1])
        worst_rank = 1
        for j in range(c_len):
            row = logits[p_len - 1 + j].float()
            gold = int(cont_ids[0, j])
            # exact full-vocab rank of the gold token (uncapped by top-K)
            worst_rank = max(worst_rank, int((row > row[gold]).sum().item()) + 1)
            topv, topi = torch.topk(row, k)
            topi_list = topi.tolist()
            if gold not in topi_list:  # ensure gold is in the retained set
                topv = torch.cat([topv, row[gold].view(1)])
                topi_list = topi_list + [gold]
            local = topi_list.index(gold)
            rows.append(topv.cpu().numpy().astype(np.float32))
            gold_ids.append(local)
        return ScoredSequence(rows=rows, gold_ids=gold_ids, n_tokens=c_len,
                              exact_rank=worst_rank)

    # -- generation ---------------------------------------------------------
    def generate(
        self,
        prompt: str,
        temperature: float,
        n: int,
        max_new_tokens: int = 256,
        top_p: float = 1.0,
    ) -> List[str]:
        """Sample ``n`` completions at ``temperature``/``top_p`` (greedy if T~0).

        ``n`` sequences are drawn in micro-batches of ``gen_batch_size`` so the
        transient KV cache stays bounded regardless of ``n`` (long few-shot
        prompts x large ``n`` otherwise OOM a single forward), and the CUDA
        cache is released between chunks to avoid fragmentation creep.
        """
        torch = self._torch
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        # Some causal-LM tokenizers (notably the custom allenai/OLMo-1B
        # tokenizer) emit segment IDs even though the model's forward/generate
        # interface does not accept them. They carry no information for these
        # decoder-only prompts, and Transformers rejects unused generation
        # kwargs before the first forward pass.
        enc.pop("token_type_ids", None)
        do_sample = temperature > 1e-4
        total = n if do_sample else 1
        bs = max(1, int(getattr(self, "gen_batch_size", 8)))
        texts: List[str] = []
        plen = enc.input_ids.shape[1]
        for i in range(0, total, bs):
            k = min(bs, total - i)
            kwargs = dict(
                max_new_tokens=max_new_tokens,
                num_return_sequences=k,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            if do_sample:
                kwargs.update(do_sample=True, temperature=float(temperature), top_p=float(top_p))
            else:
                kwargs.update(do_sample=False)
            with torch.no_grad():
                out = self.model.generate(**enc, **kwargs)
            gen = out[:, plen:]
            texts.extend(self.tokenizer.batch_decode(gen, skip_special_tokens=True))
            del out, gen
        if self.device != "cpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return texts


class AdapterDisabledWrapper(ModelWrapper):
    """A view of a PEFT model with the adapter disabled -- i.e. the *base*
    policy.  Lets the base and fine-tuned models share one set of weights in
    memory: ``score``/``generate`` here run inside ``disable_adapter()``.
    """

    def __init__(self, wrapper: "ModelWrapper"):
        # share everything; do not re-load
        self.__dict__.update(wrapper.__dict__)
        self._base = wrapper

    def _ctx(self):
        from contextlib import nullcontext

        if hasattr(self.model, "disable_adapter"):
            return self.model.disable_adapter()
        return nullcontext()

    def score(self, prompt: str, continuation: str) -> ScoredSequence:
        with self._ctx():
            return super().score(prompt, continuation)

    def generate(self, prompt, temperature, n, max_new_tokens=256, top_p=1.0):
        with self._ctx():
            return super().generate(prompt, temperature, n, max_new_tokens, top_p=top_p)
