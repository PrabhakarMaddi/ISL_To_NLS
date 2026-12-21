from signflow.config import DatasetConfig
from signflow.data import inventory as inv


def test_scan(fake_corpus):
    cfg = DatasetConfig()
    videos = inv.scan_videos(fake_corpus, cfg)
    assert len(videos) == 9
    assert {v.sentence_key for v in videos} == {"i am hungry", "do not worry",
                                                "which college school are you from"}
    seqs = inv.scan_frame_sequences(fake_corpus, cfg)
    assert len(seqs) == 9
    s = seqs[0]
    assert all(not f.lower().endswith("thumbs.db") for f in s.frames)
    nums = [int(f.rsplit("(", 1)[1].split(")")[0]) for f in s.frames]
    assert nums == sorted(nums)  # natural order, not 1, 10, 2 ...
    assert inv.count_ignored_files(fake_corpus, cfg) == 9
    assert inv.scan_word_images(fake_corpus, cfg) == {"HUNGRY": ["Frames_Word_Level/HUNGRY/HUNGRY (1).jpg"]}


def test_probe(fake_corpus):
    v = inv.scan_videos(fake_corpus, DatasetConfig())[0]
    p = inv.probe_video(fake_corpus / v.relpath, v.relpath)
    assert p.ok and p.width == 64 and p.height == 48 and abs(p.fps - 25) < 0.01


def test_probe_bad_file(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    assert not inv.probe_video(bad).ok
