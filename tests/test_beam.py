import itertools

import numpy as np
import torch

from signflow.eval.beam import beam_decode, ctc_prefix_beam_search, length_penalty
from signflow.eval.decode import ctc_greedy_decode


def _collapse(path, blank=0):
    out, prev = [], None
    for c in path:
        if c != prev and c != blank:
            out.append(c)
        prev = c
    return tuple(out)


def _brute_force(lp):
    """Sum the probability of every frame path per collapsed sequence."""
    T, C = lp.shape
    probs = {}
    for path in itertools.product(range(C), repeat=T):
        p = float(np.exp(sum(lp[t, c] for t, c in enumerate(path))))
        k = _collapse(path)
        probs[k] = probs.get(k, 0.0) + p
    return probs


def _random_lp(T, C, seed):
    x = np.random.default_rng(seed).normal(size=(T, C)) * 2
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def test_full_beam_matches_brute_force_probabilities():
    for seed in range(5):
        lp = _random_lp(5, 3, seed)
        exact = _brute_force(lp)
        hyps = ctc_prefix_beam_search(lp, beam_size=1000, prune_top_k=None)
        assert hyps[0][0] == max(exact, key=exact.get)
        for prefix, score in hyps:
            assert np.isclose(np.exp(score), exact[prefix], rtol=1e-6)


def test_repeated_gloss_needs_blank():
    # frames: A A blank A  ->  "A A"; frames A A A -> "A"
    C = 3
    def onehot(seq):
        lp = np.full((len(seq), C), -50.0)
        for t, c in enumerate(seq):
            lp[t, c] = 0.0
        return lp
    assert beam_decode(onehot([1, 1, 0, 1]), 5) == [1, 1]
    assert beam_decode(onehot([1, 1, 1]), 5) == [1]
    assert beam_decode(onehot([0, 0, 0]), 5) == []


def test_peaked_outputs_agree_with_greedy():
    rng = np.random.default_rng(0)
    T, C = 30, 8
    best = rng.integers(0, C, size=T)
    lp = np.full((T, C), -8.0)
    lp[np.arange(T), best] = -0.01
    greedy = ctc_greedy_decode(torch.from_numpy(lp).unsqueeze(0), torch.tensor([T]))[0]
    assert beam_decode(lp, 10) == greedy


def test_length_penalty_favours_longer_output():
    assert length_penalty(3, 0.0) == 1.0
    assert length_penalty(4, 1.0) > length_penalty(2, 1.0)
    # two hypotheses with log p -2.0 (1 gloss) and -2.2 (3 glosses):
    # alpha 0 keeps the short one, a large alpha prefers the long one
    s1, s3 = -2.0, -2.2
    assert s1 / length_penalty(1, 0) > s3 / length_penalty(3, 0)
    assert s1 / length_penalty(1, 2) < s3 / length_penalty(3, 2)
