"""
Written by Wassim Bensalem
"""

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

import Modules.data_parallelism as distributed
from Modules import PARAMS, build_sim_data
from Modules.bssfp_params import NAMES, T2STAR, TISSUES
from Modules.DeepADMM import _admm_iter, _x_update, _z_update  # OOM: split ADMM step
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

# DIST: `python train2_multigpu.py` runs on one GPU, `torchrun --nproc_per_node=N
# train2_multigpu.py` on N. Nothing below hardcodes N.
ctx = distributed.setup()  # DIST: binds this rank to its GPU, sets the default device
device = ctx.device
print(
    f"[dist] rank {ctx.rank}/{ctx.world_size} on {device} "  # CHECK: one line per rank
    f"({torch.cuda.get_device_name(device)}, "
    f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')})",
    flush=True,
)

seq_name = "bssfp_kooshball3D_signal_n128_R384_S25.seq"  # <-- choose sequence
seq_file = REPO_ROOT / "Sequences" / "Sequence files" / seq_name
mr_seq = mr0.Sequence.import_file(str(seq_file))  # <-- import the sequence
signal_name = "bssfp_kooshball3D_n128_signal.pt"  # <-- choose signal
signal_file = REPO_ROOT / "Simulation & Visualization" / "Signals" / signal_name
signal = torch.load(signal_file, map_location=device)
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
N_STEPS, K_PART, LR, RHO, SEED = (
    1000,
    10,
    5e-5,
    1e-5,
    0,
)  # COSINE: 300 -> 1000 total steps
LR_MIN = LR * 0.01  # COSINE: floor of the decay (5e-7)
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
    Checkpoints=True,
)  # MEMORY: checkpoint each residual block (activations /~6)
model.regularizer.layer4.convlayer.weight.data.zero_()  # CHANGED: zero the LAST layer -> identity at init
distributed.broadcast_model(model)  # DIST: identical weights on every rank
print(
    f"[3D] ResNet F={F_ALL}: {sum(pp.numel() for pp in model.parameters()):,} params (layer4 zeroed)"
)

A_full = {f: K3(kwic_k[f]) @ C_op for f in range(F_ALL)}
x_st, z_st = [None] * F_ALL, [None] * F_ALL
t1 = time.time()
with torch.no_grad():
    for f in range(F_ALL):
        if (
            distributed.owner_of(f) != ctx.rank
        ):  # DIST: each rank warm-starts 1/world of the frames
            continue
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
    x_st = distributed.all_gather_sharded(x_st)  # DIST: share the warm starts
    z_st = list(x_st)  # MEMORY: alias, no clone (z_st is only read)
_xc = float(torch.view_as_complex(x_st[0].reshape(-1, 2)).reshape(n, n, n).abs().mean())
print(
    f"[3D] CG-20 warm start done ({time.time() - t1:.0f} s), x0[0] mean-amp={_xc:.3g}"
)
x_init = list(
    x_st
)  # MEMORY: alias, no clone (x_st is never overwritten during training)
print(f"[3D] GPU {torch.cuda.memory_allocated() / 2**30:.2f} GB")

SMOKE = False  # 5 steps -> then set False for the full run
RESUME = "zs3d_ckpt_300.pt"  # resume the 75-step run; set None for a fresh run (SMOKE must be False)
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
N_STEPS, K_PART, LR, RHO, SEED = (
    1000,
    10,
    5e-5,
    1e-5,
    0,
)  # COSINE: must match the first definition (this one wins)
LR_MIN = LR * 0.01  # COSINE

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
    full_batch = [
        int(v) for v in rng_s.choice(F_ALL, B_FRAMES, replace=False)
    ]  # same on every rank
    h_step = full_batch[step % B_FRAMES]  # DIST: ONE masked frame per step, as on 1 GPU
    batch = distributed.shard(
        full_batch
    )  # DIST: this rank's frames (uneven split is fine)
    h = (
        h_step if h_step in batch else -1
    )  # DIST: only its owner masks it (-1 = no mask)
    bidx = {f: i for i, f in enumerate(batch)}
    if step == start:  # CHECK: which frames each rank got
        print(
            f"[dist] rank {ctx.rank}: frames {batch} of {full_batch}, h={h}, "
            f"{torch.cuda.memory_allocated(device) / 2**30:.1f} GB before unroll",
            flush=True,
        )
    ops = [A_ops(f, k) for f in batch]  # per-frame (per-frame k)
    b_f, dlo = [], []
    for i, f in enumerate(batch):
        tr, va, lo = get_partition(f, k)
        inv = 1.0 / (N_channels * nKf[f])
        b_f.append((ops[i][1].H @ _sub(dat[f], tr, nKf[f])) * inv)
        dlo.append(_sub(dat[f], lo, nKf[f]))

    opt.zero_grad()
    # REMOVED: xs, zs = [x_st[f] for f in batch], [z_st[f] for f in batch]
    xs = [
        torch.zeros_like(x_init[f]) for f in batch
    ]  # NEW: start from the TRAIN data only
    zs = [torch.zeros_like(x_init[f]) for f in batch]  # NEW
    for _ in range(U_ITERS):
        # OOM: checkpoint the CG solve and the network separately, so their graphs are never
        # recomputed together in backward (same loss and gradients as checkpointing _admm_iter)
        xs = checkpoint(_x_update, xs, zs, ops, b_f, use_reentrant=False)
        zs = checkpoint(_z_update, xs, batch, h, bidx, use_reentrant=False)
    loss = (
        sum(
            torch.linalg.norm(ops[i][2] @ xs[i] - dlo[i], 1)
            / torch.linalg.norm(dlo[i], 1)
            for i in range(len(batch))
        )
        / B_FRAMES
    )  # DIST: / global batch, so the ranks' losses add up
    loss.backward()
    distributed.sum_gradients(params)  # DIST: summed grads = full-batch gradient
    loss_all = distributed.sum_scalar(loss)  # DIST: full-batch loss on every rank
    if step - start < 2:  # CHECK: peak per rank, not only rank 0
        print(
            f"[dist] rank {ctx.rank}: step {step} peak "
            f"{torch.cuda.max_memory_allocated(device) / 2**30:.1f} GB",
            flush=True,
        )
    torch.nn.utils.clip_grad_norm_(params, 10.0)
    # COSINE: closed-form LR from the step number -> resuming needs no scheduler state
    lr_now = LR_MIN + 0.5 * (LR - LR_MIN) * (1 + np.cos(np.pi * step / N_STEPS))
    for g in opt.param_groups:
        g["lr"] = lr_now
    opt.step()
    with torch.no_grad():
        zr = max(
            float(zs[i].norm() / xs[i].norm().clamp(min=1e-12))
            for i in range(len(batch))
        )
    zr = distributed.max_scalar(zr)  # DIST: max over all frames of the step
    # REMOVED: for i, f in enumerate(batch):
    # REMOVED:     x_st[f], z_st[f] = xs[i].detach(), zs[i].detach()
    # REMOVED: with torch.no_grad():                              # FIXED val set (low-variance L-curve)
    # REMOVED:     val = sum(float(torch.linalg.norm(val_ops[i] @ x_st[VAL_FRAMES[i]] - val_data[i], 1) /
    # REMOVED:              torch.linalg.norm(val_data[i], 1)) for i in range(len(VAL_FRAMES))) / len(VAL_FRAMES)
    if step % 5 == 0 or step == N_run - 1:  # NEW: real held-out val,
        with torch.no_grad():  # NEW: runs the network
            my_val = distributed.shard(
                range(len(VAL_FRAMES))
            )  # DIST: 8 val frames split
            VF = [VAL_FRAMES[j] for j in my_val]
            vops = [A_ops(f, VAL_K) for f in VF]
            vb = []  # NEW
            for i, f in enumerate(VF):
                tr, _, _ = get_partition(f, VAL_K)  # NEW
                vb.append(
                    (vops[i][1].H @ _sub(dat[f], tr, nKf[f])) / (N_channels * nKf[f])
                )  # NEW
            vx = [torch.zeros_like(x_init[f]) for f in VF]
            vz = [v.clone() for v in vx]  # NEW
            vbidx = {f: i for i, f in enumerate(VF)}
            for _ in range(U_ITERS):
                vx, vz = _admm_iter(vx, vz, vops, VF, -1, vbidx, vb)  # h=-1 -> no mask
            vsum = sum(
                torch.linalg.norm(vops[i][3] @ vx[i] - val_data[j], 1)
                / torch.linalg.norm(val_data[j], 1)
                for i, j in enumerate(my_val)
            )
            val = distributed.sum_scalar(vsum) / len(VAL_FRAMES)  # DIST
            del (
                vops,
                vb,
                vx,
                vz,
                vsum,
            )  # OOM: free ~1 GB of val operators before the next step
    history.append((step, loss_all, float(val), h_step))
    if ctx.is_main:  # DIST: only rank 0 prints / saves
        print(
            f"[3D] step {step:3d} k={k} h={h_step:2d} loss={loss_all:.4f} val={float(val):.4f} "
            f"lr={lr_now:.1e} "  # COSINE
            f"z/x={zr:5.2f} ({(time.time() - t0) / 60:.1f} min) "
            f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB",
            flush=True,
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
    if (step + 1) % 25 == 0 and ctx.is_main:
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
            f"zs3d_ckpt_{step + 1}.pt",
        )
        s_, l_, v_, _h = zip(*history)
        plt.figure(figsize=(8, 3))
        plt.plot(s_, l_, lw=0.7, alpha=0.5, label="loss")
        plt.plot(s_, v_, lw=0.7, alpha=0.5, label="val")
        plt.xlabel("step")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.title("3D ZS-SSL L-curve")
        plt.show()

if not SMOKE and ctx.is_main:  # DIST: final sweep on rank 0 only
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
    torch.save(zs3d, "zs3d_n128_frames_rev.pt")

distributed.cleanup()  # DIST
