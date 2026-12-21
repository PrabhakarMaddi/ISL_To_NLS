"""WER and detection rate (paper Sec VI.A, eq. 2 and 3)."""

from __future__ import annotations

from collections import Counter
from typing import List, Sequence, Tuple


def edit_ops(ref: Sequence, hyp: Sequence) -> Tuple[int, int, int]:
    """(substitutions, deletions, insertions) of the minimum edit alignment."""
    n, m = len(ref), len(hyp)
    # dp[i][j] = (cost, S, D, I)
    dp = [[(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                continue
            c, s, d, ins = dp[i - 1][j - 1]
            best = (c + 1, s + 1, d, ins)
            c, s, d, ins = dp[i - 1][j]
            best = min(best, (c + 1, s, d + 1, ins))
            c, s, d, ins = dp[i][j - 1]
            best = min(best, (c + 1, s, d, ins + 1))
            dp[i][j] = best
    _, s, d, ins = dp[n][m]
    return s, d, ins


def corpus_wer(refs: List[Sequence], hyps: List[Sequence]) -> dict:
    """WER = (S + D + I) / reference words, summed over the corpus (eq. 2)."""
    S = D = I = N = 0
    for r, h in zip(refs, hyps):
        s, d, i = edit_ops(r, h)
        S, D, I, N = S + s, D + d, I + i, N + len(r)
    if N == 0:
        raise ValueError("No reference words")
    return {"wer": (S + D + I) / N, "sub": S / N, "del": D / N, "ins": I / N, "ref_words": N}


def detection_rate(refs: List[Sequence], hyps: List[Sequence]) -> float:
    """Words correctly recognised / reference words, ignoring order (eq. 3).
    A word counts as many times as it appears in both (multiset overlap)."""
    hit = N = 0
    for r, h in zip(refs, hyps):
        hit += sum((Counter(r) & Counter(h)).values())
        N += len(r)
    return hit / N
