from signflow.utils.common import natural_key, new_run_dir, normalize_sentence_key


def test_natural_key_orders_numbers():
    names = ["f (10).jpg", "f (2).jpg", "f (1).jpg"]
    assert sorted(names, key=natural_key) == ["f (1).jpg", "f (2).jpg", "f (10).jpg"]


def test_normalize_sentence_key():
    assert normalize_sentence_key("  He is  going into the room ") == "he is going into the room"


def test_new_run_dir_never_reuses(tmp_path):
    a = new_run_dir(tmp_path, "x")
    b = new_run_dir(tmp_path, "x")
    assert a != b and a.exists() and b.exists()
