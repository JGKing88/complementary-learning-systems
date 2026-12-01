"""The thresholded ideal code as an agent encoder checkpoint."""
import math

import numpy as np
import pytest
import torch

from analysis.hopfield_probe import ideal_threshold as it
from encoder_training.eval_unique_radius import grid_code_batch
from hopfield_nav.encoder_io import load_encoder

LAMBDAS = [11, 12, 13]
NPOS = 11 * 12 * 13


def codes(xy):
    return torch.from_numpy(grid_code_batch(LAMBDAS, xy[:, 0], xy[:, 1], 0.25))


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("enc") / "encoder_final.pt")
    it.save_checkpoint(path, it.model_config(r=6.0, theta=0.64, n_freq=128))
    return path


def test_round_trip_matches_closed_form(checkpoint):
    enc, cfg, gain = load_encoder(checkpoint, "cpu", 100.0)
    assert cfg.encoder_type == "ideal_threshold" and cfg.out_dim == 256
    assert gain == 100.0
    xy = np.random.default_rng(0).integers(0, NPOS, (200, 2))
    out = enc(codes(xy)).double().numpy()

    n = enc.freqs.numpy()
    angle = 2 * np.pi * np.mod(xy @ n.T, NPOS) / NPOS
    z = np.concatenate([np.cos(angle), np.sin(angle)], axis=1) / math.sqrt(128)
    u = math.sqrt(256) * z @ it.haar_rotation(256, 0).T
    y = np.maximum(u - 0.64, 0.0) - it.mean_rate(0.64)
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    assert np.abs(out - y).max() < 1e-6
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)


def test_active_share_and_mean(checkpoint):
    enc, _, _ = load_encoder(checkpoint, "cpu")
    xy = np.random.default_rng(1).integers(0, NPOS, (4000, 2))
    u = enc.drive(codes(xy)).numpy()
    assert abs((u > enc.theta).mean() - it.upper_tail(0.64)) < 0.01
    # Mean rate removed: far places are close to orthogonal.
    out = enc(codes(xy)).double().numpy()
    far = (out[:2000] * out[2000:]).sum(1)
    assert abs(far.mean()) < 0.01


def test_save_refuses_to_overwrite(checkpoint):
    with pytest.raises(FileExistsError):
        it.save_checkpoint(checkpoint, it.model_config(r=9.0, theta=0.64, n_freq=128))
