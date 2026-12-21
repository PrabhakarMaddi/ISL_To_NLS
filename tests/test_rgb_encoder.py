"""Phase 5: the MC3_18 frame encoder."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from signflow.config import RGBConfig  # noqa: E402
from signflow.models.rgb import FEATURE_DIM, RGBEncoder  # noqa: E402


def _enc(**kw):
    return RGBEncoder(RGBConfig(weights="none", **kw))


def test_one_vector_per_frame():
    e = _enc().eval()
    with torch.no_grad():
        out = e(torch.randn(2, 3, 9, 112, 112))
    assert out.shape == (2, 9, FEATURE_DIM)


def test_batch_features_do_not_depend_on_padding():
    e = _enc().eval()
    clips = [torch.randn(3, n, 112, 112) for n in (12, 7)]
    lengths = torch.tensor([12, 7])

    def padded(T):
        v = torch.zeros(2, 3, T, 112, 112)
        for i, c in enumerate(clips):
            v[i, :, : c.shape[1]] = c
        return v

    with torch.no_grad():
        a = e.encode_batch(padded(12), lengths)  # pad to the longest clip
        b = e.encode_batch(padded(20), lengths)  # pad further, like the fixed 250
        alone = e(clips[1].unsqueeze(0))[0]
    torch.testing.assert_close(b[:, :12], a, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(a[1, :7], alone, atol=1e-5, rtol=1e-5)
    assert (a[1, 7:] == 0).all() and (b[:, 12:] == 0).all()
    with pytest.raises(ValueError):
        e.encode_batch(padded(12), torch.tensor([13, 7]))


def test_freeze_stops_gradients_and_batchnorm_updates():
    e = _enc(freeze=True)
    e.train()
    assert not e.training and not any(p.requires_grad for p in e.parameters())
    before = e.stem[1].running_mean.clone()
    e(torch.randn(1, 3, 4, 112, 112))
    torch.testing.assert_close(e.stem[1].running_mean, before)


def test_weights_file_round_trip(tmp_path):
    src = _enc()
    path = tmp_path / "enc.pt"
    torch.save({"rgb_encoder": src.state_dict()}, path)
    dst = RGBEncoder(RGBConfig(weights=str(path)))
    for k, v in src.state_dict().items():
        torch.testing.assert_close(dst.state_dict()[k], v)
    with pytest.raises(FileNotFoundError):
        RGBEncoder(RGBConfig(weights=str(tmp_path / "missing.pt")))


def test_rejects_wrong_layout():
    with pytest.raises(ValueError):
        _enc()(torch.randn(1, 9, 3, 112, 112))
