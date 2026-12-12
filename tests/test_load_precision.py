from unittest.mock import patch

import pytest
import torch

import clip
from clip.model import CLIP, build_model


def _tiny_model():
    return CLIP(
        embed_dim=8,
        image_resolution=8, vision_layers=1, vision_width=64, vision_patch_size=4,
        context_length=4, vocab_size=16, transformer_width=64,
        transformer_heads=1, transformer_layers=1,
    )


@pytest.mark.parametrize("device", ["cpu", torch.device("cpu"), "cpu:0", torch.device("cpu:0")])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_load_cpu_preserves_checkpoint_weights(tmp_path, device, dtype):
    state = _tiny_model().to(dtype).state_dict()
    # Exactly representable in float32, but rounds to 1 in float16.
    state["text_projection"][0, 0] = 1 + 2**-13
    path = str(tmp_path / "checkpoint.pt")
    torch.save(state, path)

    # Reject the archive without consuming the file before torch.load.
    with patch("torch.jit.load", side_effect=RuntimeError("not a JIT archive")):
        model, _ = clip.load(path, device=device, jit=False)

    loaded = model.state_dict()
    assert loaded["text_projection"][0, 0].item() == state["text_projection"][0, 0].item()
    for key, value in state.items():
        assert loaded[key].dtype == torch.float32, key
        assert torch.equal(loaded[key], value.float()), key


def test_build_model_defaults_to_mixed_precision():
    model = build_model(_tiny_model().state_dict())
    assert model.visual.conv1.weight.dtype == torch.float16
    assert model.text_projection.dtype == torch.float16
    assert model.token_embedding.weight.dtype == torch.float32
