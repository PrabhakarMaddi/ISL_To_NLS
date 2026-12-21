"""CTC decoding. Greedy during training and validation (Sec VI.B.2)."""

from __future__ import annotations

from typing import List

import torch


def ctc_greedy_decode(log_probs: torch.Tensor, lengths: torch.Tensor, blank: int = 0) -> List[List[int]]:
    """log_probs: B x T x C. Best class per frame, merge repeats, drop blanks."""
    best = log_probs.argmax(-1).cpu()
    out = []
    for b, L in enumerate(lengths.tolist()):
        seq, prev = [], None
        for t in best[b, :L].tolist():
            if t != prev and t != blank:
                seq.append(t)
            prev = t
        out.append(seq)
    return out
