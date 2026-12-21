import numpy as np

from signflow.config import DatasetConfig, SignerMatchConfig
from signflow.data import inventory as inv
from signflow.data import signer_match as sm


def test_min_cost_assignment_exact():
    c = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 5.0]])
    assert sorted(sm.min_cost_assignment(c)) == [(0, 1), (1, 0)]
    # more rows than columns: every column gets one row
    assert sorted(sm.min_cost_assignment(c.T)) == [(0, 1), (1, 0)]


def test_matching_recovers_signers(fake_corpus, tmp_path):
    dcfg, mcfg = DatasetConfig(), SignerMatchConfig(num_workers=1)
    videos = inv.scan_videos(fake_corpus, dcfg)
    seqs = inv.scan_frame_sequences(fake_corpus, dcfg)
    sigs = sm.compute_video_signatures(fake_corpus, [v.relpath for v in videos], mcfg, tmp_path / "cache")
    assert all(s.ok and s.decoded_frames == 30 for s in sigs.values())
    # second call must come from the cache and give identical thumbnails
    again = sm.compute_video_signatures(fake_corpus, [v.relpath for v in videos], mcfg, tmp_path / "cache")
    for k in sigs:
        assert np.array_equal(sigs[k].gray, again[k].gray)
    vbs, fbs = {}, {}
    for v in videos:
        vbs.setdefault(v.sentence_key, []).append(v.relpath)
    for s in seqs:
        fbs.setdefault(s.sentence_key, []).append(sm.folder_signature(fake_corpus, s.sentence_key, s.folder,
                                                                      s.frames, mcfg))
    matches, checks = sm.match_videos_to_signers(vbs, fbs, sigs, mcfg)
    assert all(c["consistent"] for c in checks)
    # conftest writes signers in order 3, 1, 2 with increasing clip numbers
    order = [3, 1, 2]
    for m in matches:
        n = int(m.relpath.rsplit("clip_", 1)[1].split(".")[0])
        assert m.method == "frames"
        assert m.signer == order[(n - 1) % 3], m
        assert m.cost < mcfg.max_match_cost


def test_folder_signature_cache(fake_corpus, tmp_path):
    from signflow.data import inventory as inv
    s = inv.scan_frame_sequences(fake_corpus, DatasetConfig())[0]
    a = sm.folder_signature(fake_corpus, s.sentence_key, s.folder, s.frames, SignerMatchConfig(), tmp_path)
    b = sm.folder_signature(fake_corpus, s.sentence_key, s.folder, s.frames, SignerMatchConfig(), tmp_path)
    assert np.array_equal(a.gray, b.gray) and (a.width, a.height) == (b.width, b.height) == (64, 48)


def test_video_without_folder_gets_signer_by_appearance(fake_corpus, tmp_path):
    dcfg, mcfg = DatasetConfig(), SignerMatchConfig(num_workers=1, identity_k=1, identity_min_votes=1)
    videos = inv.scan_videos(fake_corpus, dcfg)
    seqs = inv.scan_frame_sequences(fake_corpus, dcfg)
    sigs = sm.compute_video_signatures(fake_corpus, [v.relpath for v in videos], mcfg, None)
    vbs, fbs = {}, {}
    for v in videos:
        vbs.setdefault(v.sentence_key, []).append(v.relpath)
    dropped = ("i am hungry", "1")
    for s in seqs:
        if (s.sentence_key, s.folder) == dropped:
            continue
        fbs.setdefault(s.sentence_key, []).append(sm.folder_signature(fake_corpus, s.sentence_key, s.folder,
                                                                      s.frames, mcfg))
    matches, _ = sm.match_videos_to_signers(vbs, fbs, sigs, mcfg)
    fallback = [m for m in matches if m.method == "appearance"]
    assert len(fallback) == 1 and fallback[0].sentence_key == "i am hungry" and fallback[0].signer == 1
