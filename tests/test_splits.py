import pandas as pd
import pytest

from signflow.data import splits as sp


def test_validate_rejects_overlap():
    with pytest.raises(ValueError):
        sp.validate_signer_lists([1, 2], [2], [3], range(1, 4))
    with pytest.raises(ValueError):
        sp.validate_signer_lists([1], [2], [9], range(1, 4))


def test_assign_and_leakage():
    m = pd.DataFrame({"signer": [1, 2, 3, None, 1], "usable": [True, True, True, True, False]})
    m["split"] = sp.assign_split(m, [1], [2], [3])
    assert m["split"].tolist() == ["train", "dev", "test", "excluded", "excluded"]
    sp.check_split_leakage(m)
    bad = m.copy()
    bad.loc[0, "split"] = "test"
    bad.loc[4, ["split", "signer"]] = ["train", 1]
    with pytest.raises(AssertionError):
        sp.check_split_leakage(bad)


def test_loso_folds_are_disjoint():
    folds = sp.loso_folds(range(1, 8))
    assert len(folds) == 7
    for f in folds:
        sp.validate_signer_lists(f["train"], f["dev"], f["test"], range(1, 8))
        assert len(f["train"]) == 5
    assert sorted(f["test"][0] for f in folds) == list(range(1, 8))
