"""Written by Wassim Bensalem."""

import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import MRzeroCore as mr0
import numpy as np
import pypulseq as pp
import torch
import torch.nn as nn
import torchkbnufft as tkbn
from torch.utils.checkpoint import checkpoint
from tqdm import tqdm


def _find_repo_root(start: Path) -> Path:
    cur = start.resolve()
    for d in [cur, *cur.parents]:
        if (d / "Modules").is_dir():
            return d
    raise RuntimeError(f"Could not find a folder containing 'Modules' from {cur}")


REPO_ROOT = _find_repo_root(Path.cwd())
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Drop any cached Modules* modules so a kernel restart is only needed for
# *new* modules, not for edits to existing ones - re-running this cell
# always re-imports the current Modules/ code.
for _m in [m for m in list(sys.modules) if m == "Modules" or m.startswith("Modules.")]:
    del sys.modules[_m]

from Modules import PARAMS, build_sim_data
from Modules.bssfp_params import NAMES, T2STAR, TISSUES
from Modules.DeepADMM import _admm_iter
from Modules.kwic_frames import build_kwic
from Modules.NumSolvers import conjugate_gradient
from Modules.Plan import KbNufft, KbNufftAdjoint
from Modules.recon_ops import (
    K3,
    A_ops,
    ChannelOperator,
    IdentityOperator,
    LinearOperator,
    _sub,
    get_partition,
    mag_series,
    recon_cg,
    recon_nufft,
    signed_series,
)
from Modules.Regularizer import Regularizer

# DL-MIRAGE physics term: juart's differentiable block-Hankel nuclear norm -
# the same frame-axis low-rank prior the MIRAGE notebooks use convexly, now as
# a differentiable training loss (juart/examples/zero-shot-learning.ipynb sec 5)
JUART_SRC = REPO_ROOT.parent / "juart" / "src"
if str(JUART_SRC) not in sys.path:
    sys.path.insert(0, str(JUART_SRC))
from juart.conopt.functional.hankel import block_hankel_forward
from juart.loss.terms import hankel_norm

torch.set_default_device("cuda")
device = torch.device("cuda")

seq_name = "bssfp_kooshball3D_signal_n64_R384_S25.seq"  # <-- choose sequence
seq_file = REPO_ROOT / "Sequences" / "Sequence files" / seq_name
mr_seq = mr0.Sequence.import_file(str(seq_file))  # <-- import the sequence
signal_name = "bssfp_kooshball3D_signal.pt"  # <-- choose signal
signal_file = REPO_ROOT / "Simulation & Visualization" / "Signals" / signal_name
signal = torch.load(signal_file)
data, masks, brain_mask, coil_den, coil_c64 = build_sim_data(
    raw_path=str(REPO_ROOT / "Data" / "subject04_crisp_v.rawb"),  # <-- <repo>/Data/
    p=PARAMS,
    device=torch.device("cpu"),
    permute_order=(2, 1, 0),
)

coil_den = coil_den.to(device)
coil_c64 = coil_c64.to(device)
# Bind the grid / readout names the cells below already use (same values as the
# sequence notebook, straight from the shared protocol params):
n = PARAMS.n
FOV = PARAMS.FOV
N_x = PARAMS.N_x
N_readout = PARAMS.N_readout
N_segments = PARAMS.N_segments
N_channels = PARAMS.N_channels
n_adc = PARAMS.n_adc
TR_echo = PARAMS.TR_echo
TI_START = PARAMS.TI_START
P_echo = PARAMS.P_echo

N_center = 8  # echoes for the k-space center
N_max = 55  # outermost Fibonacci ring (= time window at the periphery)
frame_advance = 4  # echo-index advance per frame (8 * 12.65 ms = ~101 ms)
kwic = build_kwic(mr_seq, PARAMS, device, N_center, N_max, frame_advance)
kwic_idx, kwic_w, kwic_k = kwic["kwic_idx"], kwic["kwic_w"], kwic["kwic_k"]
ti_frames, n_frames = kwic["ti_frames"], kwic["n_frames"]

import Modules.recon_ops as ro

ro.__dict__.update({"kwic_idx": kwic_idx, "kwic_w": kwic_w, "kwic_k": kwic_k})

p = PARAMS
torch.manual_seed(0)
np.random.seed(0)
F_ALL = len(kwic_idx)
dat, nKf = {}, {}
for f in range(F_ALL):
    dat[f] = (
        (signal[:, kwic_idx[f]] * kwic_w[f][None, :])
        .contiguous()
        .view(torch.float32)
        .ravel()
    )
    nKf[f] = kwic_k[f].shape[1]
    assert nKf[f] == kwic_idx[f].numel(), (
        f"frame {f}: stale kwic arrays; re-run the frames cell"
    )
print(f"[3D] K/frame (per coil): min={min(nKf.values())} max={max(nKf.values())}")

# subset-k NUFFT with ONE shared plan pair (operator objects are cheap)
nufft3 = KbNufft(im_size=(p.n, p.n, p.n)).to(device)
adj3 = KbNufftAdjoint(im_size=(p.n, p.n, p.n)).to(device)

B_FRAMES, U_ITERS, CG_ITERS = 8, 15, 10
N_STEPS, K_PART, LR, RHO, SEED = 300, 10, 5e-4, 1e-5, 0
# DL-MIRAGE: nuclear norm of the block Hankel of the frame series, scale-free
# (divided by the warm-start stack's Hankel spectral norm). juart's production
# default is 0.03; the notebook demo ran 0.005 against an L2 data term - your
# data term is relative-L1, so start mid-range and watch the `hk=` indicator.
USE_HANKEL = True
W_HANKEL = 0.03
I_op = IdentityOperator((p.n, p.n, p.n))
C_op = ChannelOperator(coil_c64, (p.n, p.n, p.n))

import Modules.recon_ops as ro

ro.__dict__.update(globals())

_Q, _At, _Al, _Av = A_ops(0, 0)
_x0 = torch.zeros(2 * n**3, dtype=torch.float32, device=device)
assert (_Q @ _x0).numel() == 2 * n**3, "Q@x size mismatch"
print(
    f"[3D] A_ops(0,0) ok: Q@x={(_Q @ _x0).numel()} (=2 n^3), "
    f"A_tr@x={(_At @ _x0).numel()}, A_lo@x={(_Al @ _x0).numel()}"
)
del _Q, _At, _Al, _Av, _x0

model = Regularizer(
    (n, n, n, F_ALL),
    regularizer="ResNet",
    features=32,
    num_of_resblocks=6,
    kernel_size=(3, 3, 3),
    scale_factor=1,
    device=device,
    dtype=torch.complex64,
)
model.regularizer.layer1.convlayer.weight.data.zero_()
print(
    f"[3D] ResNet F={F_ALL}: {sum(pp.numel() for pp in model.parameters()):,} params (layer4 zeroed)"
)

A_full = {f: K3(kwic_k[f]) @ C_op for f in range(F_ALL)}
x_st, z_st = [None] * F_ALL, [None] * F_ALL
t1 = time.time()
with torch.no_grad():
    for f in range(F_ALL):
        # NEW warm start: plain CG, 20 iterations, zero start, all samples
        A_f = A_full[f]
        inv = 1.0 / (N_channels * nKf[f])
        x = conjugate_gradient(
            (A_f.H @ A_f) * inv,
            (A_f.H @ dat[f]) * inv,
            torch.zeros(2 * n**3, dtype=torch.float32, device=device),
            20,
            True,
        )
        x_st[f] = x.contiguous()
        z_st[f] = x_st[f].clone()  # z starts equal to x (needed for the residual net)
_xc = float(torch.view_as_complex(x_st[0].reshape(-1, 2)).reshape(n, n, n).abs().mean())
print(
    f"[3D] CG-20 warm start done ({time.time() - t1:.0f} s), x0[0] mean-amp={_xc:.3g}"
)
print(f"[3D] GPU {torch.cuda.memory_allocated() / 2**30:.2f} GB")

if USE_HANKEL:
    # scale anchor (juart's hankel_loss convention: nuclear norm divided by the
    # reference's Hankel SPECTRAL norm -> O(1)-ish scale-free term). Fixed at
    # the warm-start stack: the anchor is a scale reference, not a target, so
    # it need not track the solution.
    with torch.no_grad():
        _ref_stack = torch.stack(
            [
                torch.view_as_complex(x_st[f].reshape(-1, 2)).reshape(n, n, n)
                for f in range(F_ALL)
            ]
        ).permute(1, 2, 3, 0)  # (n, n, n, F_ALL)
        # shape arg = the SERIES shape of the last two axes. With n_ti=1 the
        # block Hankel degenerates to the classical 1-D Hankel of the frame
        # series, H[p, q] = v[p + q] (docs/methods.md), of size (F//2+1) x (F-F//2)
        _ref_hankel = block_hankel_forward(_ref_stack[:, :, :, None, :], (1, F_ALL))
        HANK_REF = float(
            torch.linalg.vector_norm(_ref_hankel, dim=(-2, -1), ord=2).sum()
        )
    print(f"[3D] hankel scale anchor HANK_REF = {HANK_REF:.4g}")

SMOKE = False  # 5 steps -> then set False for the full run
RESUME = None  # e.g. "zs3d_hankel_ckpt_275.pt"; set None for a fresh run (SMOKE must be False)
model.train()
opt = torch.optim.Adam(model.parameters(), LR)
params = list(model.parameters())
history, t0, best_val, best_step, start = [], time.time(), float("inf"), -1, 0
if RESUME and not SMOKE:
    _st = torch.load(RESUME, map_location=device, weights_only=False)
    model.load_state_dict(_st["model"])
    opt.load_state_dict(_st["opt"])
    x_st, z_st = _st["x_st"], _st["z_st"]
    history, best_val, best_step, start = (
        _st["history"],
        _st["best_val"],
        _st["best_step"],
        _st["step"],
    )
    print(f"[3D] resumed from {RESUME} at step {start}")

B_FRAMES, U_ITERS, CG_ITERS = 8, 15, 10
N_STEPS, K_PART, LR, RHO, SEED = 300, 10, 5e-4, 1e-5, 0

import Modules.DeepADMM as da

da.__dict__.update(globals())

ELBOW = False  # auto-stop off: on the old rotating-batch val it fired on noise
VAL_FRAMES, VAL_K = list(range(48, 56)), 3  # FIXED val set -> low-variance L-curve
val_ops, val_data = [], []
for f in VAL_FRAMES:
    _tr, _va, _lo = get_partition(f, VAL_K)
    val_ops.append(A_ops(f, VAL_K)[3])  # Av on the fixed partition
    val_data.append(_sub(dat[f], _va, nKf[f]))

N_run = 5 if SMOKE else N_STEPS
for step in range(start, N_run):
    k = step % K_PART
    rng_s = np.random.default_rng(SEED * 100003 + step)
    batch = [int(v) for v in rng_s.choice(F_ALL, B_FRAMES, replace=False)]
    h = batch[step % B_FRAMES]
    bidx = {f: i for i, f in enumerate(batch)}
    ops = [A_ops(f, k) for f in batch]  # per-frame (per-frame k)
    b_f, dlo = [], []
    for i, f in enumerate(batch):
        tr, va, lo = get_partition(f, k)
        inv = 1.0 / (N_channels * nKf[f])
        b_f.append((ops[i][1].H @ _sub(dat[f], tr, nKf[f])) * inv)
        dlo.append(_sub(dat[f], lo, nKf[f]))

    opt.zero_grad()
    xs, zs = [x_st[f] for f in batch], [z_st[f] for f in batch]
    for _ in range(U_ITERS):
        xs, zs = checkpoint(
            _admm_iter, xs, zs, ops, batch, h, bidx, b_f, use_reentrant=False
        )
    data_loss = sum(
        torch.linalg.norm(ops[i][2] @ xs[i] - dlo[i], 1) / torch.linalg.norm(dlo[i], 1)
        for i in range(len(batch))
    ) / len(batch)
    hank_term = None
    if USE_HANKEL:
        # full F_ALL stack: the batch frames' iterates differentiable, the other
        # frames frozen context (detached). The Hankel must span the whole
        # series - a 96-frame block is 49x48; 8 frames would be 5x4, which
        # constrains nothing.
        stack = torch.empty(n, n, n, F_ALL, dtype=torch.complex64, device=device)
        for f in range(F_ALL):
            v = xs[bidx[f]] if f in bidx else x_st[f]
            stack[:, :, :, f] = torch.view_as_complex(v.reshape(-1, 2)).reshape(n, n, n)
        hank_term = hankel_norm(stack[:, :, :, None, :]) / HANK_REF  # (n,n,n,1,F)
        loss = data_loss + W_HANKEL * hank_term
    else:
        loss = data_loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 10.0)
    opt.step()
    with torch.no_grad():
        zr = max(
            float(zs[i].norm() / xs[i].norm().clamp(min=1e-12))
            for i in range(len(batch))
        )
    for i, f in enumerate(batch):
        x_st[f], z_st[f] = xs[i].detach(), zs[i].detach()
    with torch.no_grad():  # FIXED val set (low-variance L-curve)
        val = sum(
            float(
                torch.linalg.norm(val_ops[i] @ x_st[VAL_FRAMES[i]] - val_data[i], 1)
                / torch.linalg.norm(val_data[i], 1)
            )
            for i in range(len(VAL_FRAMES))
        ) / len(VAL_FRAMES)
    history.append((step, float(data_loss), float(val), h))
    hk = float(W_HANKEL * hank_term) if USE_HANKEL else 0.0
    print(
        f"[3D] step {step:3d} k={k} h={h:2d} loss={float(loss):.4f} (data {float(data_loss):.4f}, "
        f"hk {hk:.4f}) val={float(val):.4f} z/x={zr:5.2f} ({(time.time() - t0) / 60:.1f} min)"
    )
    if SMOKE:
        continue
    if ELBOW and len(history) >= 5 and step >= 50:  # L-curve elbow (same rule as 2D)
        roll = float(np.mean([r[2] for r in history[-5:]]))
        if roll < best_val:
            best_val, best_step = roll, step - 4
        # progress gate: only allow stopping if the curve actually fell vs its
        # warmup level (prevents firing on flat noise)
        if (
            best_val < 0.85 * float(history[4][2])
            and roll > 1.03 * best_val
            and step - best_step > 25
        ):
            print(f"[3D] elbow at ~{best_step} -> stopping")
            break
    if (step + 1) % 25 == 0:
        torch.save(
            {
                "step": step + 1,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "x_st": x_st,
                "z_st": z_st,
                "history": history,
                "best_val": best_val,
                "best_step": best_step,
            },
            f"zs3d_hankel_ckpt_{step + 1}.pt",
        )  # distinct prefix: train_noprior's zs3d_ckpt_*
        s_, l_, v_, _h = zip(*history)
        plt.figure(figsize=(8, 3))
        plt.plot(s_, l_, lw=0.7, alpha=0.5, label="loss")
        plt.plot(s_, v_, lw=0.7, alpha=0.5, label="val")
        plt.xlabel("step")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.title("3D ZS-SSL L-curve")
        plt.show()

if not SMOKE:
    with torch.no_grad():  # final sweep: full k-space, no mask
        for _ in range(U_ITERS):
            for f in range(F_ALL):
                A_f = A_full[f]
                inv = 1.0 / (N_channels * nKf[f])
                x_st[f] = conjugate_gradient(
                    (A_f.H @ A_f) * inv + RHO * I_op,
                    (A_f.H @ dat[f]) * inv + RHO * z_st[f],
                    x_st[f],
                    10,
                    True,
                )
            zin = torch.stack(
                [
                    torch.view_as_complex(x_st[f].reshape(-1, 2)).reshape(n, n, n)
                    for f in range(F_ALL)
                ]
            )
            y = model(
                torch.view_as_real(zin.permute(1, 2, 3, 0).reshape(-1)).reshape(-1)
            )
            zall = (
                torch.view_as_complex(y.reshape(-1, 2))
                .reshape(n, n, n, F_ALL)
                .permute(3, 0, 1, 2)
            )
            z_st = [
                torch.view_as_real(zall[f].reshape(-1)).reshape(-1)
                for f in range(F_ALL)
            ]
    zs3d = {
        f: torch.view_as_complex(x_st[f].reshape(-1, 2)).reshape(n, n, n)
        for f in range(F_ALL)
    }
    torch.save(
        zs3d, "zs3d_hankel_frames.pt"
    )  # distinct from train_noprior's zs3d_frames.pt
