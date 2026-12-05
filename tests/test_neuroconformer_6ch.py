"""Unit tests for SixChannelNeuroConformerDecoder (no zero-padding, exact anti-symmetry, selective weight reuse)."""

import sys
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.neuro_conformer_6ch import SixChannelNeuroConformerDecoder, load_compatible_weights_from_8ch


def test_6ch_forward_and_antisymmetry():
    torch.manual_seed(44)
    m = SixChannelNeuroConformerDecoder(eeg_channels=12, audio_bands=17).eval()
    x = torch.randn(2, 12, 320)
    a = torch.randn(2, 17, 320)
    b = torch.randn(2, 17, 320)
    with torch.no_grad():
        d_ab, _, _ = m(x, a, b)
        d_ba, _, _ = m(x, b, a)
    assert d_ab.shape == (2,)
    assert torch.allclose(d_ab, -d_ba, atol=1e-6)
    assert m.model.eeg_encoder.proj[0].weight.shape == (64, 144, 3)


def test_selective_8ch_weight_transfer():
    ckpt = REPO_ROOT / "checkpoints" / "hybrid_neuro_conformer_seed44.pt"
    if not ckpt.exists():
        return
    m = SixChannelNeuroConformerDecoder(eeg_channels=12, audio_bands=17)
    loaded, skipped = load_compatible_weights_from_8ch(m, ckpt)
    assert loaded == 178 and skipped == 1, f"Expected 178 compatible tensors and 1 skipped (proj.0.weight), got loaded={loaded}, skipped={skipped}"


if __name__ == "__main__":
    test_6ch_forward_and_antisymmetry()
    test_selective_8ch_weight_transfer()
    print("ALL_6CH_NEUROCONFORMER_TESTS_PASSED")
