"""The learn-E4 additions: target kernel, centred rank output, sigma-pi model, distill trainer."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from encoder_training.config import EncoderModelConfig
from encoder_training.models import SigmaPiNet, create_encoder
from encoder_training.threshold_kernel import (
    KernelTable, mean_rate, threshold_similarity, wrapped_dist,
)

REPO = Path(__file__).resolve().parents[2]


def test_threshold_kernel_equals_the_papers():
    path = REPO / "paper" / "embedding" / "emb.py"
    if not path.exists():
        pytest.skip("paper/embedding/emb.py not present")
    spec = importlib.util.spec_from_file_location("emb_for_test", path)
    emb = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(emb)
    finally:
        sys.path.pop(0)
    rho = np.linspace(0, 1, 201)
    for theta in (0.0, 0.64, 1.2816):
        np.testing.assert_allclose(threshold_similarity(rho, theta),
                                   emb.ThresholdMap(theta).pearson(rho), atol=1e-12)


def test_kernel_table_half_width_and_endpoints():
    kt = KernelTable("threshold:r=7.5,theta=0.64")
    assert abs(kt.half_width() / 7.5 - 0.9472) < 1e-3          # c(theta) at 26% active
    v = kt(torch.tensor([0.0, 100.0, 1e4]))
    assert abs(float(v[0]) - 1.0) < 1e-6 and abs(float(v[1])) < 1e-9 and abs(float(v[2])) < 1e-9
    g = KernelTable("gauss:r=10")
    assert abs(float(g(torch.tensor([10.0]))) - np.exp(-0.5)) < 1e-3
    with pytest.raises(ValueError):
        KernelTable("threshold:r=7.5")


def test_threshold_kernel_matches_a_sampled_code():
    """Thresholding correlated normal fields gives the tabulated mean-removed cosine."""
    g = np.random.default_rng(0)
    theta, n = 0.64, 400_000
    for rho in (0.2, 0.6, 0.9):
        u = g.standard_normal(n)
        v = rho * u + np.sqrt(1 - rho ** 2) * g.standard_normal(n)
        a = np.maximum(u - theta, 0) - mean_rate(theta)
        b = np.maximum(v - theta, 0) - mean_rate(theta)
        emp = (a * b).mean() / np.sqrt((a * a).mean() * (b * b).mean())
        assert abs(emp - threshold_similarity(np.array([rho]), theta)[0]) < 0.01


def test_wrapped_dist_crosses_the_seam():
    c = torch.tensor([[0.0, 0.0], [1715.0, 0.0], [3.0, 1712.0]])
    d = wrapped_dist(c, 1716.0)
    assert abs(float(d[0, 1]) - 1.0) < 1e-6
    assert abs(float(d[0, 2]) - 5.0) < 1e-6
    assert abs(float(wrapped_dist(c, None)[0, 1]) - 1715.0) < 1e-3


def _enc(**kw):
    cfg = EncoderModelConfig(lambdas=[11, 12, 13], out_dim=256, hidden_dim=64,
                             num_hidden_layers=2, gain=1.0, **kw)
    return create_encoder(cfg, "cpu"), cfg


def test_centred_rank_output_has_zero_mean_and_the_right_share():
    torch.manual_seed(0)
    x = torch.rand(64, 434)
    for form in ("relu_rank", "relu_rank_homeo"):
        enc, _ = _enc(output_nonlinearity=form, sparse_active=0.262, output_center=True)
        enc.eval()
        z = enc(x)
        assert torch.allclose(z.norm(dim=-1), torch.ones(64), atol=1e-5)
        assert z.mean(-1).abs().max() < 1e-6
        active = (z > z.min(-1, keepdim=True).values + 1e-6).float().mean(-1)
        assert (active - 0.262).abs().max() < 0.01
        raw, _ = _enc(output_nonlinearity=form, sparse_active=0.262)
        raw.eval()
        assert (raw(x) >= 0).all()


def test_homeostasis_counts_active_units_when_centred():
    """Centred, inactive units sit at a negative floor; the rule must count above it."""
    enc, _ = _enc(output_nonlinearity="relu_rank_homeo", sparse_active=0.262, output_center=True)
    enc.homeo_warmup = 0
    enc.train()
    enc(torch.rand(512, 434))
    k_active = int((enc.rank_profile > 0).sum())
    expect = enc.homeo_eta * (k_active / 256 - 0.262)
    assert abs(float(enc.homeo_bias.mean()) - expect) < 1e-7


def test_sigma_pi_round_trips_through_the_agent_loader(tmp_path):
    from hopfield_nav.encoder_io import load_encoder
    torch.manual_seed(0)
    enc, cfg = _enc(encoder_type="sigma_pi", output_nonlinearity="relu_rank",
                    sparse_active=0.262, output_center=True)
    assert isinstance(enc.net, SigmaPiNet)
    x = torch.rand(16, 434)
    enc.eval()
    z = enc(x)
    assert z.shape == (16, 256)
    path = tmp_path / "enc.pt"
    torch.save({"state_dict": enc.state_dict(), "model_config": asdict(cfg),
                "train_config": {"fwhm_ratio": 0.25}, "gain": 1.0}, path)
    enc2, cfg2, _ = load_encoder(str(path), device="cpu")
    assert cfg2.encoder_type == "sigma_pi" and cfg2.output_center
    enc2.eval()
    assert torch.allclose(enc2(x), z, atol=1e-6)


def test_sigma_pi_factors_are_per_module_tables():
    """Each factor is a lookup over its own module's states and the unit multiplies them:
    with one-hot inputs, a unit reading state 0 of every module fires only there."""
    net = SigmaPiNet([3, 4, 5], hidden=1, out_dim=1)
    with torch.no_grad():
        for lin in net.factors:
            lin.weight.zero_(); lin.bias.zero_()
        # module m's factor = 1 at phase 0 (one-hot index 0), 0 elsewhere
        for lin in net.factors:
            lin.weight[0, 0] = 1.0
        net.mix.weight.fill_(1.0); net.mix.bias.zero_()
    x = torch.zeros(2, 9 + 16 + 25)
    x[0, [0, 9, 25]] = 1.0          # every module at phase 0
    x[1, [1, 9, 25]] = 1.0          # module 3 moved
    out = net(x)
    assert abs(float(out[0, 0]) - 1.0) < 1e-6 and abs(float(out[1, 0])) < 1e-6


def test_complex_sigma_pi_unit_is_a_plane_wave():
    """With each module's factor set to its harmonic table, one complex unit is
    exp(i sum_m 2 pi j_m . s_m / lambda_m): its real part is the plane wave's cosine."""
    lambdas = [3, 4, 5]
    harm = [(1, 2), (3, 1), (2, 4)]
    net = SigmaPiNet(lambdas, hidden=1, out_dim=2, complex_units=True)
    with torch.no_grad():
        for lin, lam, (jx, jy) in zip(net.factors, lambdas, harm):
            sx, sy = np.meshgrid(np.arange(lam), np.arange(lam), indexing="ij")
            ph = 2 * np.pi * (jx * sx + jy * sy).ravel() / lam
            lin.weight[0] = torch.tensor(np.cos(ph), dtype=torch.float32)
            lin.weight[1] = torch.tensor(np.sin(ph), dtype=torch.float32)
            lin.bias.zero_()
        net.mix.weight.copy_(torch.eye(2)); net.mix.bias.zero_()
    g = np.random.default_rng(0)
    rows, want = [], []
    for _ in range(20):
        x, total = [], 0.0
        for lam, (jx, jy) in zip(lambdas, harm):
            s = g.integers(0, lam, 2)
            oh = np.zeros(lam * lam); oh[s[0] * lam + s[1]] = 1.0
            x.append(oh)
            total += 2 * np.pi * (jx * s[0] + jy * s[1]) / lam
        rows.append(np.concatenate(x)); want.append([np.cos(total), np.sin(total)])
    with torch.no_grad():
        out = net(torch.tensor(np.array(rows), dtype=torch.float32)).numpy()
    np.testing.assert_allclose(out, np.array(want), atol=1e-5)


def test_train_with_the_target_kernel_runs(tmp_path):
    """A few steps of train.py with --graded_kernel and the centred rank output."""
    cmd = [sys.executable, "-m", "encoder_training.train",
           "--npos_list", "20,20,20,20", "--epochs", "2", "--batch_size", "256",
           "--out_dim", "64", "--hidden_dim", "32", "--num_hidden_layers", "2",
           "--output_nonlinearity", "relu_rank_homeo", "--sparse_active", "0.262",
           "--output_center", "--radius", "4", "--attract_lambda", "0.5",
           "--rate_lambda", "0.5", "--graded_kernel", "threshold:r=7.5,theta=0.64",
           "--no_unique_radius", "--lazy_codes", "--eval_every", "0", "--device", "cpu",
           "--save_dir", str(tmp_path), "--run_name", "smoke", "--gain_start", "1",
           "--gain_end", "1"]
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "Target kernel threshold:r=7.5,theta=0.64: half-width 7.10" in r.stdout
    assert (tmp_path / "smoke" / "encoder_final.pt").exists()


def test_distill_trainer_runs(tmp_path):
    teacher = Path("/orcd/pool/003/jackking/cls_runs/encoders/ideal_threshold/"
                   "E4_r7.5_t0.64_n1024/encoder_final.pt")
    if not teacher.exists():
        pytest.skip("E4 checkpoint not on this machine")
    cmd = [sys.executable, "-m", "encoder_training.train_distill", "--teacher", str(teacher),
           "--npos_list", "20,20", "--steps", "20", "--batch_size", "128", "--eval_every", "20",
           "--n_eval", "256", "--hidden_dim", "32", "--num_hidden_layers", "2",
           "--output_center", "--device", "cpu", "--save_dir", str(tmp_path),
           "--run_name", "smoke"]
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "eval 20: R2 train" in r.stdout
    assert (tmp_path / "smoke" / "encoder_final.pt").exists()
