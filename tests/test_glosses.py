import pytest

from signflow.config import GlossConfig
from signflow.data import glosses as G


def test_normalize_rules():
    cfg = GlossConfig()
    assert G.normalize_gloss("DONOT ABUSE HIM", cfg) == ["DO", "NOT", "ABUSE", "HIM"]
    assert G.normalize_gloss("I DONT AGREE", cfg) == ["I", "DO", "NOT", "AGREE"]
    assert G.normalize_gloss("HE GO  INTO  ROOM", cfg) == ["HE", "GO", "INTO", "ROOM"]
    assert G.normalize_gloss("I FINE. THANK YOU SIR", cfg) == ["I", "FINE", "THANK", "YOU", "SIR"]
    assert G.normalize_gloss("YOU DO ANYTHING, I DO NOT CARE", cfg)[2] == "ANYTHING"
    assert G.normalize_gloss("I (AGE)", cfg) == ["I", "<AGE>"]
    assert G.normalize_gloss("MY NAME XXXXXXXX", cfg) == ["MY", "NAME", "<NAME>"]
    assert G.normalize_gloss("CONGRATULATIIONS", cfg) == ["CONGRATULATIONS"]


def test_vocab_roundtrip_and_blank():
    v = G.Vocabulary(["YOU", "I", "HUNGRY", "I"])
    assert v.itos[0] == "<blank>" and v.blank_index == 0
    assert v.num_glosses == 3
    ids = v.encode(["I", "HUNGRY"])
    assert 0 not in ids
    assert v.decode(ids) == ["I", "HUNGRY"]
    assert G.Vocabulary.from_json(v.to_json()).itos == v.itos
    with pytest.raises(KeyError):
        v.encode(["UNKNOWN"])


def test_vocab_rejects_blank_token():
    with pytest.raises(ValueError):
        G.Vocabulary(["<blank>", "I"])


def test_ctc_min_input_length():
    assert G.ctc_min_input_length(["A", "B", "C"]) == 3
    assert G.ctc_min_input_length(["A", "A", "B"]) == 4  # blank needed between repeats
    assert G.ctc_min_input_length([]) == 0


def test_duplicate_sentence_rejected():
    with pytest.raises(ValueError):
        G.gloss_table_by_sentence([("hi", "HI"), ("Hi ", "HI")], GlossConfig())


def test_real_csv_header_check(tmp_path):
    p = tmp_path / "g.csv"
    p.write_text("foo,bar\nx,y\n")
    with pytest.raises(ValueError):
        G.load_gloss_csv(p)
