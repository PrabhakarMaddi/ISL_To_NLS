"""Signer-independent train / dev / test splits.

"Signer-independent" means no person in dev or test appears in training.
Because every signer performs (almost) the same ~100 sentences, the test set
contains seen sentences signed by an unseen person. That matches the paper's
"Test set 1" setting (all glosses in vocabulary, new signers; Sec VII.A,
p.10), not its out-of-vocabulary "Test set 2".
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import pandas as pd


def validate_signer_lists(train: Sequence[int], dev: Sequence[int], test: Sequence[int],
                          all_signers: Iterable[int]) -> None:
    sets = {"train": set(train), "dev": set(dev), "test": set(test)}
    for a in sets:
        for b in sets:
            if a < b and sets[a] & sets[b]:
                raise ValueError(f"Signers {sorted(sets[a] & sets[b])} are in both {a} and {b}")
    unknown = (sets["train"] | sets["dev"] | sets["test"]) - set(all_signers)
    if unknown:
        raise ValueError(f"Unknown signer ids in split: {sorted(unknown)}")
    if not sets["train"] or not sets["test"]:
        raise ValueError("train and test must each contain at least one signer")


def assign_split(manifest: pd.DataFrame, train: Sequence[int], dev: Sequence[int],
                 test: Sequence[int]) -> pd.Series:
    """Return a 'train'/'dev'/'test'/'excluded' label per manifest row.

    Rows are excluded when they have no reliable signer or are flagged
    unusable (see manifest column `usable`).
    """
    lut: Dict[int, str] = {}
    for s in train:
        lut[int(s)] = "train"
    for s in dev:
        lut[int(s)] = "dev"
    for s in test:
        lut[int(s)] = "test"

    def label(row) -> str:
        if not bool(row["usable"]) or pd.isna(row["signer"]):
            return "excluded"
        return lut.get(int(row["signer"]), "excluded")

    return manifest.apply(label, axis=1)


def loso_folds(signers: Sequence[int]) -> List[Dict[str, List[int]]]:
    """Leave-one-signer-out: fold k tests on signer k, develops on the next
    signer, trains on the rest."""
    s = sorted(int(x) for x in signers)
    folds = []
    for i, test in enumerate(s):
        dev = s[(i + 1) % len(s)]
        train = [x for x in s if x not in (test, dev)]
        folds.append({"fold": i, "train": train, "dev": [dev], "test": [test]})
    return folds


def check_split_leakage(manifest: pd.DataFrame, split_col: str = "split") -> None:
    """Raise if any signer shows up in more than one of train/dev/test."""
    used = manifest[manifest[split_col].isin(["train", "dev", "test"])]
    per_signer = used.groupby("signer")[split_col].nunique()
    bad = per_signer[per_signer > 1]
    if len(bad):
        raise AssertionError(f"Signer leakage across splits: {bad.to_dict()}")
