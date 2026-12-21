"""The paper feeds sampled frames to mc3_18 and gives the Transformer one
512-d vector per frame. That needs mc3_18 to keep the time axis (no temporal
down-sampling) when the classifier head is removed. We check it here."""

import pytest

torch = pytest.importorskip("torch")
tv = pytest.importorskip("torchvision")


def test_mc3_18_keeps_time_axis():
    from torchvision.models.video import mc3_18

    m = mc3_18(weights=None).eval()
    x = torch.randn(1, 3, 13, 112, 112)
    with torch.no_grad():
        h = m.stem(x)
        for layer in (m.layer1, m.layer2, m.layer3, m.layer4):
            h = layer(h)
    assert h.shape == (1, 512, 13, 7, 7)
