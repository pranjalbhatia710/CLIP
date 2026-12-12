import warnings

import pytest
import torch

import clip
from clip.model import CLIP


@pytest.mark.parametrize("jit", [False, True])
def test_load_local_state_dict(tmp_path, jit):
    state = CLIP(
        embed_dim=8,
        image_resolution=8, vision_layers=1, vision_width=64, vision_patch_size=4,
        context_length=4, vocab_size=16, transformer_width=64,
        transformer_heads=1, transformer_layers=1,
    ).state_dict()
    # Both values survive the loader's FP16 conversion exactly.
    state["text_projection"][0, 0] = 0.5
    state["visual.proj"][0, 0] = -0.25
    path = str(tmp_path / "checkpoint.pt")
    torch.save(state, path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        model, _ = clip.load(path, device="cpu", jit=jit)

    assert any("Loading as a state dict" in str(w.message) for w in caught) == jit
    assert not model.training
    assert model.text_projection.device.type == "cpu"
    assert model.text_projection[0, 0].item() == 0.5
    assert model.visual.proj[0, 0].item() == -0.25
