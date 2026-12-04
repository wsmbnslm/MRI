**Written by Wassim Bensalem.**

# Toeplitz normal operator for the 3D ZS-SSL DeepADMM training

This note covers the speed-up that took a `train_noprior.py` training step from **~31 min to ~0.4
min** (about 78×) without changing what the step computes. It has two parts:

1. `ToeplitzNormal`, an FFT-based operator that replaces the NUFFT pair in `Q = AᴴA`
   (`Modules/recon_ops.py`).

______________________________________________________________________

## 1. The problem

### Where the time went

Each training step runs `U_ITERS = 15` unrolled ADMM iterations over `B_FRAMES = 8` frames. Each of
those runs `CG_ITERS` conjugate-gradient iterations on

```
(Q + ρI) x = b_f + ρ z,        Q = Cᴴ Kᴴ K C / (N_channels · nK_f)
```

where `C` is the 8-coil SENSE operator and `K` (`K3`) is the coil-batched 3D NUFFT on the frame's
train-partition k-positions.

The step time in the logs grows linearly with `CG_ITERS`:

| run | CG_ITERS | min / step |
| -- | -- | -- |
| `train2 (1).log`, `train2b.log` | 2 | 6.2 |
| `train2c.log` | 10 | ~31 |
| `train2d.log` (+ Hankel term) | 10 | ~29.5 |
| smoke run with the fixed ResNet | 10 | ~31 |

The fit is `t ≈ 3.1 min × CG_ITERS` with essentially no intercept. So the network, the Hankel term,
data handling and so on are negligible, and **almost all of the step time is `Q`**.

### Why `Q` was so expensive

- The old CG computed `g = Q @ x − b` *and* `Q @ p` in every iteration, which is **2 `Q`
  applications per iteration** (20 for `CG_ITERS = 10`).
- Each `Q` is one forward plus one adjoint NUFFT over 8 coils. The table-interpolation NUFFT in
  `Plan.py` uses `numpoints = 6` in 3D, so it loops in Python over **6³ = 216 kernel offsets** per
  transform. Each offset launches several small kernels to compute coefficients and indices, gather
  or `index_add_`, and multiply. That makes it bound by kernel-launch overhead and memory latency
  rather than compute.
- Per step that's 15 × 8 × 20 = 2,400 `Q` applications forward. With gradient checkpointing
  (recompute) plus backward, it comes to roughly 7,000 NUFFT pairs.

______________________________________________________________________

## 2. Theory: why AᴴA is a convolution

For a fixed set of k-space positions `{k_j}`, the single-coil NUFFT and its adjoint are

```
(K x)_j   = Σ_s  x[s] · e^{-i 2π k_j·s}
(Kᴴ y)[r] = Σ_j  y_j · e^{+i 2π k_j·r}
```

Their composition is

```
(KᴴK x)[r] = Σ_s x[s] · Σ_j e^{i 2π k_j·(r − s)}  =  Σ_s h[r − s] · x[s]
```

with the **point-spread function** `h[d] = Σ_j e^{i 2π k_j·d}`. The operator only depends on the
offset `r − s`, so `KᴴK` is a (block-)Toeplitz matrix, which is a linear convolution with `h`. This
is the standard Toeplitz-embedding result for non-Cartesian MRI (Wajer & Pruessmann, ISMRM 2001;
Fessler et al., IEEE TSP 2005).

Two consequences make it cheap:

1. **Offsets are bounded.** For an `n³` image, `d ∈ [−(n−1), n−1]³`. A linear convolution with that
   support can be computed exactly as a **circular** convolution on a `(2n)³` grid: zero-pad the
   image, multiply by `ĥ = FFT(h)` in the Fourier domain, inverse FFT, and crop back to `n³`.
2. **The same `h` serves every coil.** All coils share the same k-positions, so the full normal
   operator is
   ```
   Q x = inv · Σ_c  conj(S_c) · crop( IFFT( ĥ · FFT( pad(S_c · x) ) ) )
   ```
   This is one batched FFT pair over 8 coils on a 128³ grid, with no interpolation.

`h` depends on the k-positions, so it is recomputed for each (frame, partition). That costs **one**
NUFFT pair, which is then reused for every `Q` application in the step (about 900 per frame).

### Getting `h` without depending on NUFFT conventions

The exact sign, shift and scaling conventions of `Plan.py`, `FourierTransform.py` and `K3` (the
negated k, `n_shift = n//2`, `norm = sqrt(n³)`) don't need to be reproduced analytically. The kernel
is *measured* by pushing deltas through the existing operator:

- Applying `KᴴK` to a delta at corner `c ∈ {0, n−1}³` returns `h[r − c]` for `r ∈ [0, n−1]³`.
- The 8 corners cover all 8 sign octants of the offset `d`, so together they give every
  `h[d], d ∈ [−(n−1), n−1]³`. Axis overlaps are consistent.
- `K3` is coil-batched with `N_channels = 8`, so the 8 deltas go into the 8 coil slots and **one**
  `K3ᴴ K3` call returns all of them.
- Each response is written into the circulant layout `H[(r − c) mod 2n]`, and `ĥ = fftn(H)`.

Because `h` comes from the actual operator, the Toeplitz `Q` inherits its conventions and scaling
automatically.

______________________________________________________________________

## 3. The replacement code

### `Modules/recon_ops.py`: new class, placed after `class K3`

```python
class ToeplitzNormal(LinearOperator):
    'Q = C^H K^H K C * inv via FFT on the 2n grid (exact Toeplitz form of K3^H K3)'
    def __init__(self, K, C, inv):
        n, nC = p.n, p.N_channels
        assert nC >= 8, "kernel probe uses one coil slot per corner (needs >= 8)"
        corners = [(a, b, c) for a in (0, n-1) for b in (0, n-1) for c in (0, n-1)]
        delta = torch.zeros(nC, n, n, n, dtype=torch.complex64, device=device)
        for i, (a, b, c) in enumerate(corners):
            delta[i, a, b, c] = 1
        with torch.no_grad():
            resp = K.H @ (K @ torch.view_as_real(delta.reshape(-1)).reshape(-1))
        resp = torch.view_as_complex(resp.reshape(-1, 2)).reshape(nC, n, n, n)
        H = torch.zeros(2*n, 2*n, 2*n, dtype=torch.complex64, device=device)
        r = torch.arange(n, device=device)
        for i, (a, b, c) in enumerate(corners):
            H[((r-a) % (2*n))[:, None, None], ((r-b) % (2*n))[None, :, None],
              ((r-c) % (2*n))[None, None, :]] = resp[i]
        self.Hhat = torch.fft.fftn(H)
        self.coils = C.coil_sensitivities.reshape(nC, n, n, n)
        self.inv, self.n = inv, n
        self.shape = (2 * n**3, 2 * n**3)
        self.dtype, self.device = torch.float32, device
    def _matvec(self, x):
        n = self.n
        xc = torch.view_as_complex(x.reshape(-1, 2)).reshape(1, n, n, n)
        y = torch.fft.fftn(self.coils * xc, s=(2*n, 2*n, 2*n), dim=(-3, -2, -1))
        y = torch.fft.ifftn(y * self.Hhat, dim=(-3, -2, -1))[:, :n, :n, :n]
        y = (self.coils.conj() * y).sum(0)
        return torch.view_as_real(y.reshape(-1)).reshape(-1) * self.inv
    _rmatvec = _matvec   # Hermitian
```

### `Modules/recon_ops.py`: `A_ops` returns the Toeplitz `Q`

```python
    K_tr = K3(kk[:, tr])
    At = K_tr @ C_op
    ...
    return ToeplitzNormal(K_tr, C_op, inv), At, Al, Av
```

`At`, `Al` and `Av` are unchanged. `At.H` still builds the right-hand side `b_f`, and `Al`/`Av`
still compute the loss and val k-space predictions with the real NUFFT.

### `Modules/NumSolvers.py`: `conjugate_gradient` with one `Q` per iteration

```python
    g = Q @ x - b
    p = g
    gg = g @ g
    for iteration in tqdm(range(maxiter), disable=disable_progressbar):
        Qp = Q @ p
        a = gg / (p @ Qp)
        x = x - a * p
        g = g - a * Qp
        gg_new = g @ g
        p = g + (gg_new / gg) * p
        gg = gg_new
    return x
```

This is the textbook residual recursion `g ← g − α Qp`. In exact arithmetic it's identical to
recomputing `g = Qx − b` each iteration. The signature, warm start `x` and progress bar stay the
same.

### Optional: warm start and final sweep

The CG-20 warm start (~18 min) and the final full-k sweep in `train_noprior.py` still use the NUFFT
pair. Replacing `(A_f.H @ A_f) * inv` with `ro.ToeplitzNormal(K3(kwic_k[f]), C_op, inv)` in those
two places speeds them up the same way.

______________________________________________________________________

## 4. Tests

All CPU tests use copies of the repo's own `Plan.py`, `FourierTransform.py` and network modules,
with the same code paths as `K3`/`ChannelOperator`/`A_ops`. Grid 16³, 8 coils, 3,000 random k-points
in \[−0.5, 0.5)³, and random complex coil maps.

| test | what it checks | result |
| -- | -- | -- |
| Toeplitz vs NUFFT pair | `‖Q_toep x − Q_nufft x‖ / ‖Q_nufft x‖` on 3 random `x` | **3.8e-6** (float32 level) |
| Speed per `Q` application, CPU, n = 16 | NUFFT pair vs Toeplitz | 152 ms vs 2.4 ms (**64×**); second run 178 vs 2.3 ms (**77×**) |
| Lean CG vs original CG | `‖x_new − x_old‖ / ‖x_old‖`, 10 iterations, `Q_toep + ρI` | **1.9e-7** |
| `Q` applications per CG call | 10 iterations | **20 → 11** |
| Autograd through Toeplitz + lean CG | gradient finite and present | yes |
| Full unrolled pipeline gradient | small replica (16³, 12 frames, 6 unrolls, CG 5, Toeplitz `Q`, lean CG, fixed ResNet, temporal mask), autograd vs central finite difference along a random parameter direction | **−0.5532 vs −0.5564** (0.6 %) |
| Replica training, lr 5e-4, 30 steps | the whole loop learns | image error 0.460 → 0.290; val 0.155 → 0.109 |

## 5. Metrics on the real run (A100, 64³, 96 frames, CG_ITERS = 10)

**Step time:** ~31 min/step → **~0.4 min/step** (≈ 78×). This combines Toeplitz `Q` and the lean CG.
A 300-step run drops from about 6.5 days to about 2 hours.

**Same computation:** the first steps of the smoke run (same seed and batches) match before and
after:

| step | before (NUFFT + old CG) | after (Toeplitz + lean CG) |
| -- | -- | -- |
| 0 | 0.2034 | 0.2031 |
| 1 | 0.2536 | 0.2535 |
| 2 | 0.2123 | 0.2118 |

z/x matched too (1.00 / 1.19 / 1.11 vs 1.00 / 1.19 / 1.09). The small differences are float32
summation order, amplified through 15 unrolls.

**Note on the divergence seen right after this change:** the run with the faster code blew up (loss
242 by step 35). That was **not** caused by the Toeplitz operator. `val` is computed only from the
stored state `x_st`, which never touches the model, and it grew whenever a val frame was revisited.
The cause was the write-back of unrolled outputs into `x_st` compounding across steps. It was fixed
separately: every unroll starts from zero, `x_st` is never written, and there is a real held-out
val. The learning rate was then lowered.

______________________________________________________________________

## 6. Limits and assumptions

- **Fixed k-positions per operator.** `ĥ` is valid for one (frame, partition) trajectory. `A_ops`
  builds it for each call, at the cost of one NUFFT pair.
- **≥ 8 coil slots.** The kernel probe puts one corner delta in each coil slot. With fewer than 8
  coils it would need two `K3ᴴK3` calls; the `assert` guards this.
- **Memory.** Each `ĥ` is (2n)³ complex64 = 16.8 MB at n = 64. The FFT buffers are 8 coils × 128³ ≈
  134 MB per application. This fits comfortably in 40 GB with checkpointing.
- **Accuracy.** The Toeplitz `Q` reproduces the *table-interpolated* `KᴴK` to float32 precision (it
  is measured from it), so it inherits the NUFFT's own approximation error and adds none of its own.
- **Only the normal operator changes.** Forward predictions for the loss and val partitions still
  use the NUFFT, which is cheap: one call per frame per step.
