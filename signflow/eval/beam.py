"""CTC prefix beam search with a length penalty (paper Sec VI.B.2).

The paper decodes greedily during training and validation, and with beam
search at inference: "a variable beam size ranging from 0 to 10. A length
penalty, following the approach in [27], was applied with alpha values
ranging from 0 to 2. The optimal combination of alpha and beam size was
determined by evaluating the model on the development set and subsequently
on the test set."

The paper used TensorFlow's ctc_beam_search_decoder. This is the same
algorithm (prefix beam search: every hypothesis is a gloss sequence, and the
probabilities of all frame paths that collapse to it are summed), written in
plain Python/NumPy so no TensorFlow install is needed.

Length penalty. Reference [27] in the paper is cited only by number; we use
the widely used GNMT form lp(Y) = ((5 + |Y|) / 6) ** alpha and rank the final
beam by log p(Y|X) / lp(Y) (OURS: the paper does not print the formula).
alpha = 0 gives plain beam search. Beam size 1 is greedy prefix search; the
paper's "0" has no meaning for a beam, so our grid starts at 1.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

NEG_INF = -float("inf")


def _logsumexp(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    m = a if a > b else b
    return m + float(np.log1p(np.exp(-abs(a - b))))


def length_penalty(length: int, alpha: float) -> float:
    return ((5.0 + length) / 6.0) ** alpha


def ctc_prefix_beam_search(log_probs: np.ndarray, beam_size: int = 10, blank: int = 0,
                           prune_top_k: int | None = 20) -> List[Tuple[Tuple[int, ...], float]]:
    """log_probs: T x C log-softmax outputs of one video (no padding).

    Returns up to beam_size (prefix, log p(prefix | X)) pairs, best first.
    prune_top_k: only extend with the k most likely classes per frame
    (a speed-up; None uses every class)."""
    lp = np.asarray(log_probs, dtype=np.float64)
    T, C = lp.shape
    # prefix -> (log p ending in blank, log p ending in non-blank)
    beams: Dict[Tuple[int, ...], Tuple[float, float]] = {(): (0.0, NEG_INF)}
    for t in range(T):
        row = lp[t]
        if prune_top_k is not None and prune_top_k < C:
            cand = np.argpartition(-row, prune_top_k)[:prune_top_k]
            if blank not in cand:
                cand = np.append(cand, blank)
        else:
            cand = np.arange(C)
        nxt: Dict[Tuple[int, ...], List[float]] = {}

        def add(prefix, pb, pnb):
            cur = nxt.get(prefix)
            if cur is None:
                nxt[prefix] = [pb, pnb]
            else:
                cur[0] = _logsumexp(cur[0], pb)
                cur[1] = _logsumexp(cur[1], pnb)

        for prefix, (pb, pnb) in beams.items():
            total = _logsumexp(pb, pnb)
            last = prefix[-1] if prefix else None
            for c in cand.tolist():
                p = float(row[c])
                if c == blank:
                    add(prefix, total + p, NEG_INF)
                elif c == last:
                    # repeat without a blank in between stays the same gloss
                    add(prefix, NEG_INF, pnb + p)
                    # a new copy of the gloss needs a blank before it
                    add(prefix + (c,), NEG_INF, pb + p)
                else:
                    add(prefix + (c,), NEG_INF, total + p)
        scored = sorted(nxt.items(), key=lambda kv: _logsumexp(*kv[1]), reverse=True)
        beams = {k: (v[0], v[1]) for k, v in scored[:beam_size] if _logsumexp(*v) > NEG_INF}
    out = [(k, _logsumexp(*v)) for k, v in beams.items()]
    out = [kv for kv in out if kv[1] > NEG_INF]  # drop prefixes no path can produce
    out.sort(key=lambda kv: kv[1], reverse=True)
    return out


def beam_decode(log_probs: np.ndarray, beam_size: int = 10, alpha: float = 0.0,
                blank: int = 0) -> List[int]:
    """Best gloss id sequence after the length penalty."""
    hyps = ctc_prefix_beam_search(log_probs, beam_size, blank)
    best = max(hyps, key=lambda kv: kv[1] / length_penalty(len(kv[0]), alpha))
    return list(best[0])


def beam_decode_batch(log_probs: Sequence[np.ndarray], beam_size: int, alpha: float,
                      blank: int = 0) -> List[List[int]]:
    return [beam_decode(lp, beam_size, alpha, blank) for lp in log_probs]
