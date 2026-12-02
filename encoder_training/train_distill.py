"""Fit an encoder directly to a teacher code: the representational control of the learn-E4 line.

    python -m encoder_training.train_distill --teacher <ideal_threshold ckpt> \
        --encoder_type mlp --hidden_dim 256 --num_hidden_layers 4 --out_dim 1024 \
        --output_nonlinearity relu_rank --sparse_active 0.262 --output_center \
        --fwhm_ratio 0.25 --npos_list sm50 --steps 72000 --seed 43 \
        --save_dir DIR --run_name NAME

The teacher is an ``ideal_threshold`` encoder (E4 by default). Its units before the threshold,
``u = sqrt(N) Q z``, are unit-variance fields; the student's pre-activations, standardised per
code across units as its rank output does, are regressed onto them by MSE. A student that fits
``u`` emits the teacher's code exactly, because both then threshold the same numbers.

Training positions are the contrastive recipe's patches (``--npos_list``, default sm50: 118
patches of 50 cells, 10% of the scaffold). Evaluation uses positions in no training patch:
R^2 of the pre-activations, the cosine between student and teacher codes, and the student's
similarity against distance next to the teacher's. It is a control, not the claim: it asks
whether the network can represent and generalise the code at all, which no pair loss can beat.

Writes ``DIR/NAME/encoder_final.pt`` in train.py's checkpoint format (``train_config`` carries
``fwhm_ratio`` for the probe and the agent), ``train.log`` lines, and ``distill_eval.json``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

from .config import EncoderModelConfig
from .data import build_patch_codes, sample_nonoverlapping_patches
from .eval_unique_radius import grid_code_batch
from .models import create_encoder

DEFAULT_TEACHER = ("/orcd/pool/003/jackking/cls_runs/encoders/ideal_threshold/"
                   "E4_r7.5_t0.64_n1024/encoder_final.pt")
L = 1716


def load_teacher(path: str, device):
    from hopfield_nav.encoder_io import load_encoder
    enc, cfg, _gain = load_encoder(path, device=str(device))
    if cfg.encoder_type != "ideal_threshold":
        raise ValueError(f"teacher must be ideal_threshold, got {cfg.encoder_type}")
    return enc.eval(), cfg


def standardise(z: torch.Tensor) -> torch.Tensor:
    return (z - z.mean(-1, keepdim=True)) / z.std(-1, keepdim=True, unbiased=False).clamp_min(1e-6)


def heldout_positions(n: int, y0s, x0s, sizes, rng) -> tuple[np.ndarray, np.ndarray]:
    """``n`` scaffold positions (y, x) inside no training patch."""
    inside = np.zeros((L, L), bool)
    for y0, x0, s in zip(y0s, x0s, sizes):
        inside[y0:y0 + s, x0:x0 + s] = True
    ys, xs = [], []
    while sum(len(a) for a in ys) < n:
        y, x = rng.integers(0, L, 4 * n), rng.integers(0, L, 4 * n)
        keep = ~inside[y, x]
        ys.append(y[keep]); xs.append(x[keep])
    return np.concatenate(ys)[:n], np.concatenate(xs)[:n]


@torch.no_grad()
def evaluate(student, teacher, lambdas, fwhm, ys, xs, device, chunk=4096) -> dict:
    """Pre-activation R^2 and code cosine at (ys, xs); kernels from offsets around them."""
    student.eval()
    u_all, s_all, zs_all, zt_all = [], [], [], []
    for i in range(0, len(ys), chunk):
        c = torch.from_numpy(grid_code_batch(lambdas, ys[i:i + chunk], xs[i:i + chunk], fwhm)).to(device)
        u_all.append(standardise(teacher.drive(c.double()).float()))
        s_all.append(standardise(student.net(c)))
        zs_all.append(student(c)); zt_all.append(teacher(c).float())
    u, s = torch.cat(u_all), torch.cat(s_all)
    zs, zt = torch.cat(zs_all), torch.cat(zt_all)
    r2 = 1.0 - ((s - u) ** 2).sum() / ((u - u.mean(0)) ** 2).sum()
    out = {"r2": float(r2), "code_cos_mean": float((zs * zt).sum(-1).mean()),
           "code_cos_p10": float((zs * zt).sum(-1).quantile(0.1))}

    # similarity against distance: each reference against an offset along a random direction
    rng = np.random.default_rng(1)
    n_ref = min(2000, len(ys))
    d_bins = np.arange(0, 41, 2)
    rows = []
    for d in d_bins:
        ang = rng.uniform(0, 2 * np.pi, n_ref)
        y2 = (ys[:n_ref] + np.rint(d * np.sin(ang)).astype(int)) % L
        x2 = (xs[:n_ref] + np.rint(d * np.cos(ang)).astype(int)) % L
        c2 = torch.from_numpy(grid_code_batch(lambdas, y2, x2, fwhm)).to(device)
        ks = float((zs[:n_ref] * student(c2)).sum(-1).mean())
        kt = float((zt[:n_ref] * teacher(c2).float()).sum(-1).mean())
        rows.append({"d": int(d), "student": ks, "teacher": kt})
    out["kernel"] = rows
    # far field: random pairs of held-out positions (mostly hundreds of cells apart)
    perm = torch.randperm(len(zs), generator=torch.Generator().manual_seed(2))
    far_s = (zs * zs[perm]).sum(-1)
    far_t = (zt * zt[perm]).sum(-1)
    out["far"] = {"student_mean": float(far_s.mean()), "student_p99": float(far_s.quantile(0.99)),
                  "teacher_mean": float(far_t.mean()), "teacher_p99": float(far_t.quantile(0.99))}
    student.train()
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--teacher", default=DEFAULT_TEACHER)
    p.add_argument("--encoder_type", default="mlp", choices=["mlp", "sigma_pi", "sigma_pi_complex"])
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--num_hidden_layers", type=int, default=4)
    p.add_argument("--out_dim", type=int, default=1024)
    p.add_argument("--output_nonlinearity", default="relu_rank")
    p.add_argument("--sparse_active", type=float, default=0.262)
    p.add_argument("--output_center", action="store_true")
    p.add_argument("--fwhm_ratio", type=float, default=0.25)
    p.add_argument("--npos_list", default="sm50", help="a sweep_ecp SIZE_MIXES name or sizes")
    p.add_argument("--steps", type=int, default=72000)
    p.add_argument("--batch_size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr_final_frac", type=float, default=0.05,
                   help="cosine decay to this fraction of lr (1 = constant)")
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--eval_every", type=int, default=6000)
    p.add_argument("--n_eval", type=int, default=20000)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--run_name", required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    run_dir = os.path.join(a.save_dir, a.run_name)
    os.makedirs(run_dir, exist_ok=True)

    teacher, tcfg = load_teacher(a.teacher, device)
    lambdas = list(tcfg.lambdas)
    if a.out_dim != tcfg.out_dim:
        raise ValueError(f"out_dim {a.out_dim} must equal the teacher's {tcfg.out_dim}")

    from .sweep_ecp import SIZE_MIXES
    mix = SIZE_MIXES.get(a.npos_list, a.npos_list)
    sizes_req = [int(s) for s in mix.split(",")]
    y0s, x0s, sizes = sample_nonoverlapping_patches(L, L, sizes_req, None)
    Phi, coords, _env = build_patch_codes(lambdas, y0s, x0s, sizes, device, a.fwhm_ratio)
    N = Phi.shape[0]
    print(f"{len(sizes)} patches, {N} points ({N / L ** 2:.2%} of the scaffold), "
          f"fwhm {a.fwhm_ratio}", flush=True)
    with torch.no_grad():
        U = torch.cat([standardise(teacher.drive(Phi[i:i + 8192].double()).float())
                       for i in range(0, N, 8192)])

    mcfg = EncoderModelConfig(
        encoder_type=a.encoder_type, lambdas=lambdas, out_dim=a.out_dim,
        hidden_dim=a.hidden_dim, num_hidden_layers=a.num_hidden_layers,
        output_nonlinearity=a.output_nonlinearity, gain=1.0,
        sparse_active=a.sparse_active, output_center=a.output_center)
    student = create_encoder(mcfg, str(device))
    print(f"student {a.encoder_type}: {sum(q.numel() for q in student.parameters())} params",
          flush=True)
    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: a.lr_final_frac + (1 - a.lr_final_frac) * 0.5 * (1 + math.cos(math.pi * t / a.steps)))

    rng = np.random.default_rng(a.seed + 1000)
    hy, hx = heldout_positions(a.n_eval, y0s, x0s, sizes, rng)
    tr = rng.choice(N, size=min(a.n_eval, N), replace=False)
    ty = coords[tr, 0].long().cpu().numpy(); tx = coords[tr, 1].long().cpu().numpy()

    log = open(os.path.join(run_dir, "train.log"), "a")
    t0 = time.time()
    evals = []
    for step in range(1, a.steps + 1):
        idx = torch.randint(0, N, (a.batch_size,), device=device)
        loss = F.mse_loss(standardise(student.net(Phi[idx])), U[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 1000 == 0:
            line = f"step {step} loss {loss.item():.5f} lr {sched.get_last_lr()[0]:.2e} t {time.time() - t0:.0f}s"
            print(line, flush=True); log.write(line + "\n"); log.flush()
        if step % a.eval_every == 0 or step == a.steps:
            ev = {"step": step,
                  "train": evaluate(student, teacher, lambdas, a.fwhm_ratio, ty, tx, device),
                  "heldout": evaluate(student, teacher, lambdas, a.fwhm_ratio, hy, hx, device)}
            evals.append(ev)
            h, t = ev["heldout"], ev["train"]
            line = (f"eval {step}: R2 train {t['r2']:.4f} heldout {h['r2']:.4f}  code cos "
                    f"heldout {h['code_cos_mean']:.4f}  far p99 {h['far']['student_p99']:.3f} "
                    f"(teacher {h['far']['teacher_p99']:.3f})")
            print(line, flush=True); log.write(line + "\n"); log.flush()

    train_config = {"fwhm_ratio": a.fwhm_ratio, "distill": vars(a), "teacher": a.teacher,
                    "model": asdict(mcfg)}
    torch.save({"state_dict": student.state_dict(), "model_config": asdict(mcfg),
                "train_config": train_config, "y0s": y0s, "x0s": x0s, "sizes": sizes,
                "gain": 1.0}, os.path.join(run_dir, "encoder_final.pt"))
    with open(os.path.join(run_dir, "distill_eval.json"), "w") as f:
        json.dump(evals, f, indent=1)
    print(f"done {time.time() - t0:.0f}s -> {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
