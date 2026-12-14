"""The pulse autoencoder decodes the program from a bottleneck, and its outputs stay in the unit box."""
import torch
import torch.nn as nn

from ml.profile_ae import PulseAutoencoder


def test_program_comes_out_of_the_bottleneck():
    model = PulseAutoencoder(20, 21, hidden=16)
    spectrum = torch.randn(4, 20)
    raw = model.raw(spectrum)
    assert raw.shape == (4, 21)
    out = model(spectrum)
    assert out.shape == (4, 21)
    assert out.min() >= 0.0 and out.max() <= 1.0
    wide = PulseAutoencoder(500, 501, hidden=16)
    assert wide.raw(torch.zeros(2, 500)).shape == (2, 501)
    odd = PulseAutoencoder(7, 8, hidden=16)
    assert odd.raw(torch.zeros(1, 7)).shape == (1, 8)


def test_last_layer_bias_is_clamped_to_the_unit_interval():
    model = PulseAutoencoder(20, 21, hidden=16)
    nn.init.zeros_(model.profile.weight)
    nn.init.zeros_(model.duration.weight)
    nn.init.constant_(model.profile.bias, 10.0)
    nn.init.constant_(model.duration.bias, 10.0)
    high = model(torch.zeros(2, 20))
    assert torch.allclose(high, torch.ones_like(high))
    nn.init.constant_(model.profile.bias, -10.0)
    nn.init.constant_(model.duration.bias, -10.0)
    low = model(torch.zeros(2, 20))
    assert torch.allclose(low, torch.zeros_like(low))


def test_profile_and_duration_both_receive_gradients():
    torch.manual_seed(0)
    model = PulseAutoencoder(16, 17, hidden=16)
    spectrum = torch.randn(8, 16)
    target = torch.rand(8, 17)
    loss = torch.nn.functional.mse_loss(model.raw(spectrum), target)
    loss.backward()
    assert model.profile.weight.grad.abs().sum() > 0
    assert model.duration.weight.grad.abs().sum() > 0
