"""
Written by Wassim Bensalem.
PD / T1 / T2 maps from the reconstructed IR-bSSFP (IR-TrueFISP) KWIC frames.

Three estimators share one frame model:

* ``fit_ehses`` + ``ehses_maps`` - the Ehses et al. closed form (MRM 69:71, 2013,
  Eqs. 1-4; Schmitt et al., MRM 51:661, 2004): one apparent rate R1* per voxel,
  profiled on a log grid with the two complex amplitudes eliminated in closed form,
  then T1 / T2 / M0 from the amplitude ratio.
* ``ehses_lut`` + ``ehses_lut_correct`` - the closed form's apparent (T1, T2)
  mapped to true values through a lookup table simulated with the dictionary
  below (Ehses' own slice-profile correction idea). At this protocol's 12.65 ms
  echo spacing and 60 deg the plain closed form underestimates T2 by ~25-30 %;
  the table removes that. The recommended maps.
* ``fit_dictionary`` - the exact Bloch recursion of THIS protocol (hard pulses,
  the real echo timing, all inversion segments with their incomplete recovery,
  optional T2' isochromats) as a (T1, T2) dictionary, PD profiled per voxel.

What is specific to this pipeline and handled here (the 2D juart notebooks do not
need it):

1. Radius-dependent KWIC windows. ``build_kwic`` gives every readout sample a
   Fibonacci window (8 echoes at the k-space centre up to 55 at the edge). The
   fit models each frame as the centre ring's exact echo mix ``w[f, k]`` (the
   echoes the 8-echo window collects, clipped edge frames included): the voxel
   contrast is set by the k-space centre. Measured on a synthetic 3D phantom
   with fully sampled KWIC rings this is within ~2 % of the truth for the
   dictionary, while pooling all samples (dominated by the 55-echo edge) biases
   T1 by -40 %, and splitting the frames into ring bands with per-ring
   amplitudes breaks on the non-local band-pass kernels.
2. No alpha/2 preparation pulse. Without it only ``cos(alpha/2)`` of the inverted
   magnetization lies on the steady-state axis, so the fitted transient is
   ``cos(alpha/2) * M0 sin(alpha/2)``, not Ehses' ``S0 = M0 sin(alpha/2)``.
   Plugging the raw amplitude into Eq. 2 biases T1 low by ``cos(alpha/2)``
   (-13 % at 60 deg).
3. Incomplete recovery between segments. 25 segments with TD = 2 s: from the
   second segment on the inversion starts from ``Mz < M0`` (CSF T1 = 4 s keeps
   only ~40 % of its recovery). The frames average all segments, so the inverted
   magnetization is a known mix, solved here with a short fixed-point iteration
   together with the free T1 recovery during the first TI.

Time origin of the fit is the first excitation of the train (``t = TI - TI[0]``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pypulseq as pp
import torch

FIB = (8, 13, 21, 34, 55, 89, 144, 233, 377, 610)


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EchoTiming:
    """Echo timing of one inversion segment, read off the built sequence.

    Attributes
    ----------
    ti
        Inversion centre to excitation centre of every echo, (N_readout,) [s].
    te
        Excitation centre to the ADC k-space centre [s].
    td
        Last excitation centre of a segment to the next inversion centre [s].
    flip
        Readout flip angle [rad].
    rf_phase
        RF phase of every echo, (N_readout,) [rad] (the ADC follows it).
    n_segments
        Number of inversion segments (all averaged into every frame).
    """

    ti: np.ndarray
    te: float
    td: float
    flip: float
    rf_phase: np.ndarray
    n_segments: int

    @property
    def esp(self) -> float:
        """Median echo spacing (excitation to excitation) [s]."""
        return float(np.median(np.diff(self.ti)))

    @property
    def t(self) -> np.ndarray:
        """Time since the first excitation of the train, (N_readout,) [s]."""
        return self.ti - self.ti[0]


def echo_timing_from_seq(
    seq_file: str | Path,
    n_readout: int,
) -> EchoTiming:
    """Read the per-echo timing of the IR-bSSFP train from a pypulseq ``.seq``.

    RF events with a flip angle above 120 deg are inversions; the others are
    readout excitations, each followed by one ADC. All segments must share the
    same echo timing (asserted to 1 us).

    Parameters
    ----------
    seq_file
        The ``.seq`` file the signal was simulated / acquired with.
    n_readout
        Echoes per inversion segment.

    Returns
    -------
    EchoTiming
        The segment timing.
    """
    seq = pp.Sequence()
    seq.read(str(seq_file))
    t0 = 0.0
    inv_t, exc_t, exc_ph, exc_flip, adc_t = [], [], [], [], []
    for i in range(1, len(seq.block_events) + 1):
        block = seq.get_block(i)
        if block.rf is not None:
            rf = block.rf
            flip = abs(np.trapezoid(rf.signal, rf.t)) * 2 * np.pi
            centre = t0 + rf.delay + rf.center
            if flip > math.radians(120.0):
                inv_t.append(centre)
            else:
                exc_t.append(centre)
                exc_ph.append(rf.phase_offset)
                exc_flip.append(flip)
        if block.adc is not None:
            adc = block.adc
            adc_t.append(t0 + adc.delay + adc.num_samples * adc.dwell / 2)
        t0 += seq.block_durations[i]
    inv_t, exc_t, adc_t = np.array(inv_t), np.array(exc_t), np.array(adc_t)
    n_seg = len(inv_t)
    assert len(exc_t) == n_seg * n_readout == len(adc_t), (
        f"{n_seg} inversions, {len(exc_t)} excitations, {len(adc_t)} ADCs "
        f"(expected {n_readout} per segment)"
    )
    exc = exc_t.reshape(n_seg, n_readout)
    ti = exc - inv_t[:, None]
    assert np.abs(ti - ti[0]).max() < 1e-6, "segments do not share the echo timing"
    td = inv_t[1:] - exc[:-1, -1]
    assert n_seg == 1 or np.ptp(td) < 1e-6, "segments do not share the recovery gap"
    return EchoTiming(
        ti=ti[0],
        te=float(np.median(adc_t - exc_t)),
        td=float(td[0]) if n_seg > 1 else float("inf"),
        flip=float(np.median(exc_flip)),
        rf_phase=np.asarray(exc_ph[:n_readout], dtype=np.float64),
        n_segments=n_seg,
    )


def echo_timing_from_params(p: object) -> EchoTiming:
    """Approximate timing from ``BSSFPParams`` (fallback without the ``.seq``).

    Parameters
    ----------
    p
        The protocol parameters (``Modules.PARAMS``).

    Returns
    -------
    EchoTiming
        Echo spacing ``TR_echo + TI_inter``, recovery gap ``TD + TR_echo``.
    """
    esp = p.TR_echo + p.TI_inter
    k = np.arange(p.N_readout)
    return EchoTiming(
        ti=p.TI_START + k * esp,
        te=p.TE,
        td=p.TD + p.TR_echo,
        flip=math.radians(p.alpha_deg),
        rf_phase=np.mod(k * math.radians(p.rf_spoiling_inc), 2 * np.pi),
        n_segments=p.N_segments,
    )


# ---------------------------------------------------------------------------
# KWIC frame mixing
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FrameMixing:
    """How every frame mixes the echo series, per KWIC ring.

    Attributes
    ----------
    widths
        Ring window widths (echoes), (B,), centre ring first.
    W
        Echo weights per ring and frame, (B, F, N_readout); rows sum to 1.
    W_uniform
        Echo weights with all samples pooled, (F, N_readout).
    radius
        |k| of every readout sample in cycles/voxel (Nyquist = 0.5), (N_x,).
    ring
        Window width of every readout sample (0 = never sampled), (N_x,).
    """

    widths: np.ndarray
    W: np.ndarray
    W_uniform: np.ndarray
    radius: np.ndarray
    ring: np.ndarray


def kwic_mixing(
    kwic: dict,
    p: object,
) -> FrameMixing:
    """Exact per-ring echo weights of every KWIC frame, from ``build_kwic`` output.

    Parameters
    ----------
    kwic
        The dict ``build_kwic`` returns (``kwic_idx``, ``kwic_k``).
    p
        The protocol parameters (``N_x``, ``N_readout``).

    Returns
    -------
    FrameMixing
        The ring widths, per-ring weights and the radius/ring of every sample.
    """
    idx = [np.asarray(i.detach().cpu()) for i in kwic["kwic_idx"]]
    n_f, n_x, n_r = len(idx), p.N_x, p.N_readout
    # ring width of every readout sample = distinct echoes it collects in a
    # frame whose window is not clipped (the middle frame)
    mid = idx[n_f // 2]
    ring = np.zeros(n_x, dtype=np.int64)
    radius = np.zeros(n_x)
    k_mid = np.asarray(kwic["kwic_k"][n_f // 2].detach().cpu())  # (3, K)
    ii_mid = mid % n_x
    for j in range(n_x):
        sel = ii_mid == j
        if sel.any():
            ring[j] = np.unique((mid[sel] // n_x) % n_r).size
            radius[j] = float(np.linalg.norm(k_mid[:, sel][:, 0]))
    widths = np.unique(ring[ring > 0])
    W = np.zeros((widths.size, n_f, n_r))
    W_uniform = np.zeros((n_f, n_r))
    for f, fl in enumerate(idx):
        e, ii = (fl // n_x) % n_r, fl % n_x
        W_uniform[f] = np.bincount(e, minlength=n_r)
        for b, w in enumerate(widths):
            W[b, f] = np.bincount(e[ring[ii] == w], minlength=n_r)
    W /= W.sum(-1, keepdims=True)
    W_uniform /= W_uniform.sum(-1, keepdims=True)
    return FrameMixing(widths, W, W_uniform, radius, ring)


def frame_matrix(
    frames: torch.Tensor | dict,
    vox: torch.Tensor,
) -> torch.Tensor:
    """Gather the frame series of the fitted voxels.

    Parameters
    ----------
    frames
        (F, n, n, n) complex tensor, or the ``{f: (n, n, n)}`` dict train.py saves.
    vox
        Flat indices of the voxels to fit, (V,).

    Returns
    -------
    torch.Tensor
        Frame series, (F, V) complex64 on the CPU.
    """
    out = torch.empty((len(frames), vox.numel()), dtype=torch.complex64, device="cpu")
    for f in range(len(frames)):
        x = frames[f].reshape(-1)
        out[f] = x[vox.to(x.device)].to("cpu", torch.complex64)
    return out


# ---------------------------------------------------------------------------
# Ehses closed form
# ---------------------------------------------------------------------------
def fit_ehses(
    X: torch.Tensor,
    w: np.ndarray,
    t: np.ndarray,
    device: torch.device,
    r1s_range: tuple[float, float] = (0.2, 40.0),
    n_grid: int = 256,
    batch: int = 262144,
) -> dict[str, torch.Tensor]:
    """Per-voxel fit of ``s(t) = A + C exp(-t R1*)``, mixed into the frames.

    The frame series is modelled as ``A + C (w @ exp(-t R1*))`` (rows of ``w`` sum
    to 1). R1* is profiled on a log grid with the complex ``(A, C)`` eliminated by
    a 2x2 normal-equation solve (the per-voxel image phase is absorbed, so the fit
    runs through the IR null), refined by a parabola through the three best grid
    points, and ``(A, C)`` are re-solved at the refined rate.

    Parameters
    ----------
    X
        Frame series, (F, V) complex (CPU or device).
    w
        Echo weights of every frame, (F, K).
    t
        Echo times since the first excitation, (K,) [s].
    device
        Where the fit runs.
    r1s_range
        Search range of the apparent rate R1* = 1/T1* [1/s].
    n_grid
        Log-grid points over ``r1s_range``.
    batch
        Voxels per batch (memory ~ 16 * batch * n_grid bytes).

    Returns
    -------
    dict of torch.Tensor
        ``r1s`` (V,), ``A`` and ``C`` (V,) complex, ``res`` (V,) relative residual
        norm, all on the CPU.
    """
    n_f, v = X.shape
    wt = torch.as_tensor(w, device=device, dtype=torch.float64)
    tt = torch.as_tensor(t, device=device, dtype=torch.float64)
    log_r = torch.linspace(
        math.log(r1s_range[0]),
        math.log(r1s_range[1]),
        n_grid,
        device=device,
        dtype=torch.float64,
    )
    E = wt @ torch.exp(-tt[:, None] * log_r.exp()[None, :])  # (F, G)
    n12, n22 = E.sum(0), (E * E).sum(0)  # (G,)
    det = n_f * n22 - n12**2
    E_c = E.to(torch.complex64)
    step = log_r[1] - log_r[0]
    out = {k: [] for k in ("r1s", "A", "C", "res")}
    for s in range(0, v, batch):
        x = X[:, s : s + batch].to(device)  # (F, b)
        s1 = x.sum(0).to(torch.complex128)  # (b,)
        xx = (x.abs() ** 2).sum(0).double()  # (b,)
        s2 = (x.T @ E_c).to(torch.complex128)  # (b, G)
        expl = (
            n22 * (s1.abs() ** 2)[:, None]
            - 2 * n12 * (s1.conj()[:, None] * s2).real
            + n_f * s2.abs() ** 2
        ) / det
        cost = xx[:, None] - expl  # (b, G)
        i = cost.argmin(1).clamp(1, n_grid - 2)
        c_m, c_0, c_p = (cost.gather(1, (i + d)[:, None])[:, 0] for d in (-1, 0, 1))
        curv = c_m - 2 * c_0 + c_p
        shift = torch.where(curv > 0, 0.5 * (c_m - c_p) / curv, torch.zeros_like(curv))
        r1s = torch.exp(log_r[i] + shift.clamp(-1, 1) * step)  # (b,)
        # amplitudes at the refined rate
        Ev = wt @ torch.exp(-tt[:, None] * r1s[None, :])  # (F, b)
        e1, e2 = Ev.sum(0), (Ev * Ev).sum(0)
        dv = n_f * e2 - e1**2
        xd = x.to(torch.complex128)
        s2v = (xd * Ev).sum(0)
        a = (e2 * s1 - e1 * s2v) / dv
        c = (n_f * s2v - e1 * s1) / dv
        res = ((xd - a - c * Ev).abs() ** 2).sum(0) / xx.clamp_min(1e-30)
        out["r1s"].append(r1s.cpu())
        out["A"].append(a.cpu())
        out["C"].append(c.cpu())
        out["res"].append(res.sqrt().cpu())
    return {k: torch.cat(vs) for k, vs in out.items()}


def ehses_maps(
    A: torch.Tensor,
    C: torch.Tensor,
    r1s: torch.Tensor,
    timing: EchoTiming,
    flip: float | torch.Tensor | None = None,
    alpha_half_prep: bool = False,
    n_iter: int = 8,
) -> dict[str, torch.Tensor]:
    """Ehses Eqs. 2-4 with the corrections this protocol needs.

    The fitted curve ``s(t) = Sst - (S0' + Sst) exp(-t R1*)`` starts at the first
    excitation. With the inverted longitudinal magnetization ``-zeta M0`` there,
    ``S0' = kappa zeta M0 sin(alpha/2)``, ``kappa = cos(alpha/2)`` without an
    alpha/2 preparation (1 with one). ``zeta`` holds the T1 recovery over the
    first TI and the segment-averaged pre-inversion magnetization, which depends
    on T1 - so T1 / M0 / zeta are solved by fixed-point iteration. Then (Ehses
    Eq. 2 with ``S0 = M0 sin(alpha/2)``, Eq. 3 written via the rates)::

        R1 = R1* Sst / (S0 cos(alpha/2))
        R2 = (R1* - R1 cos^2(alpha/2)) / sin^2(alpha/2)
        M0 = S0 / sin(alpha/2)

    Parameters
    ----------
    A, C
        Fitted complex amplitudes, (V,).
    r1s
        Apparent rate R1*, (V,) [1/s].
    timing
        The echo timing.
    flip
        Flip angle [rad], scalar or per voxel (B1 map); default ``timing.flip``.
    alpha_half_prep
        True if the train starts with an alpha/2 preparation pulse.
    n_iter
        Fixed-point iterations for the incomplete-recovery correction.

    Returns
    -------
    dict of torch.Tensor
        ``T1``, ``T2`` [s], ``M0`` (recon units, at TE), ``T1s`` [s], ``Sst``,
        ``S0`` (the corrected Ehses S0), ``zeta``.
    """
    dev = A.device  # everything follows the fitted amplitudes
    A, C = A.to(torch.complex128), C.to(dev, torch.complex128)
    r1s = r1s.to(dev, torch.float64)
    alpha = torch.as_tensor(
        timing.flip if flip is None else flip, dtype=torch.float64, device=dev
    )
    ch, sh = torch.cos(alpha / 2), torch.sin(alpha / 2)
    kappa = torch.ones_like(ch) if alpha_half_prep else ch
    # phase reference: A - C = (S0' + 2 Sst) e^{i psi}, the largest amplitude
    ph = torch.exp(-1j * torch.angle(A - C))
    sst = (A * ph).real
    s0p = -(C * ph).real - sst  # transient at the first excitation, signed
    ti0, t_end = float(timing.ti[0]), float(timing.t[-1])
    n_seg, td = timing.n_segments, timing.td
    s_end = sst - (s0p + sst) * torch.exp(-t_end * r1s)  # signal at train end
    zeta = torch.ones_like(sst)
    for _ in range(n_iter):
        s0 = s0p / (kappa * zeta)
        r1 = r1s * sst / (s0 * ch)
        m0 = s0 / sh
        e_ti = torch.exp(-ti0 * r1.clamp_min(0))
        if n_seg > 1 and math.isfinite(td):
            mz_end = s_end * ch / (sh * m0)  # Mz/M0 after the last echo
            eta_ss = 1 - (1 - mz_end) * torch.exp(-td * r1.clamp_min(0))
            eta = (1 + (n_seg - 1) * eta_ss) / n_seg
        else:
            eta = torch.ones_like(sst)
        zeta = eta * e_ti - (1 - e_ti)
    s0 = s0p / (kappa * zeta)
    r1 = r1s * sst / (s0 * ch)
    r2 = (r1s - r1 * ch**2) / sh**2
    bad = ~((r1 > 0) & (r2 > 0) & torch.isfinite(r1) & torch.isfinite(r2))
    nan = torch.tensor(float("nan"), dtype=torch.float64, device=dev)
    return {
        "T1": torch.where(bad, nan, 1 / r1),
        "T2": torch.where(bad, nan, 1 / r2),
        "M0": s0 / sh,
        "T1s": 1 / r1s,
        "Sst": sst,
        "S0": s0,
        "zeta": zeta,
    }


# ---------------------------------------------------------------------------
# Exact recursion dictionary
# ---------------------------------------------------------------------------
def lorentzian_offsets(
    t2_dash: float,
    n_spins: int = 64,
) -> torch.Tensor:
    """Deterministic Lorentzian off-resonance quantiles (T2' dephasing).

    The same spin distribution ``Modules.fast_iso`` (and MRzeroCore) uses:
    ``tan(0.999 pi u) / T2'`` for ``u`` evenly spaced in [-0.5, 0.5].

    Parameters
    ----------
    t2_dash
        Reversible dephasing time T2' [s].
    n_spins
        Isochromats per voxel.

    Returns
    -------
    torch.Tensor
        Off-resonance of every isochromat, (n_spins,) [rad/s].
    """
    u = torch.linspace(-0.5, 0.5, n_spins, dtype=torch.float64, device="cpu")
    return torch.tan(math.pi * 0.999 * u) / t2_dash


def bssfp_dictionary(
    t1: torch.Tensor,
    t2: torch.Tensor,
    timing: EchoTiming,
    flip: float | None = None,
    offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    """Segment-averaged echo signal of the protocol (M0 = 1, on resonance).

    Hard pulses ``Rz(phi) Rx(alpha) Rz(-phi)`` at the excitation centres, perfect
    180 deg inversions, T1/T2 relaxation between events, signal ``Mxy e^{-i phi}``
    at TE, all ``n_segments`` segments played from equilibrium (the
    inter-segment recovery is exact).

    Parameters
    ----------
    t1, t2
        Atom relaxation times, (N,) [s] (their device is used).
    timing
        The echo timing.
    flip
        Flip angle [rad]; default ``timing.flip``.
    offsets
        Intravoxel off-resonance isochromats [rad/s] (e.g. ``lorentzian_offsets``);
        the atom is their mean signal. Default: one on-resonant isochromat.

    Returns
    -------
    torch.Tensor
        Echo signals, (N, N_readout) complex128.
    """
    dev = t1.device
    n_atoms = t1.numel()
    if offsets is None:
        offsets = torch.zeros(1, dtype=torch.float64, device=dev)
    n_spins = offsets.numel()
    om = offsets.to(dev, torch.float64).repeat(n_atoms)  # (N*S,)
    t1 = t1.double().repeat_interleave(n_spins)
    t2 = t2.double().repeat_interleave(n_spins)
    alpha = timing.flip if flip is None else flip
    ca, sa = math.cos(alpha), math.sin(alpha)
    k = len(timing.ti)
    gaps = np.diff(timing.ti)
    te = timing.te

    def relax(mx, my, mz, dt):
        e1, e2 = torch.exp(-dt / t1), torch.exp(-dt / t2)
        if n_spins > 1:
            c, s = torch.cos(om * dt), torch.sin(om * dt)
            mx, my = mx * c - my * s, mx * s + my * c
        return mx * e2, my * e2, 1 - (1 - mz) * e1

    mx = torch.zeros_like(t1)
    my = torch.zeros_like(t1)
    mz = torch.ones_like(t1)
    sig = torch.zeros((n_atoms, k), dtype=torch.complex128, device=dev)
    for _ in range(timing.n_segments):
        my, mz = -my, -mz  # inversion about x
        mx, my, mz = relax(mx, my, mz, timing.ti[0])
        for j in range(k):
            ph = float(timing.rf_phase[j])
            cp, sp = math.cos(ph), math.sin(ph)
            # Rz(ph) Rx(a) Rz(-ph), as in Modules.fast_iso._flip
            o12 = (1 - ca) * sp * cp
            nx = (sp * sp * ca + cp * cp) * mx + o12 * my + sa * sp * mz
            ny = o12 * mx + (sp * sp + ca * cp * cp) * my - sa * cp * mz
            nz = -sa * sp * mx + sa * cp * my + ca * mz
            mx, my, mz = relax(nx, ny, nz, te)
            mxy = torch.complex(mx, my).view(n_atoms, n_spins).mean(1)
            sig[:, j] += mxy * complex(math.cos(ph), -math.sin(ph))
            dt = (gaps[j] if j < k - 1 else timing.td) - te
            if math.isfinite(dt):
                mx, my, mz = relax(mx, my, mz, dt)
    return sig / timing.n_segments


def dictionary_grid(
    t1_range: tuple[float, float] = (0.1, 6.0),
    t2_range: tuple[float, float] = (0.01, 2.0),
    n_t1: int = 200,
    n_t2: int = 120,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Log-spaced axes of the rectangular (T1, T2) atom grid.

    Returns
    -------
    tuple of torch.Tensor
        ``t1_axis`` (n_t1,), ``t2_axis`` (n_t2,) [s]; the atoms are their
        ``meshgrid(..., indexing="ij")``, flattened T1-major.
    """
    g1 = torch.logspace(*np.log10(t1_range), n_t1, dtype=torch.float64, device="cpu")
    g2 = torch.logspace(*np.log10(t2_range), n_t2, dtype=torch.float64, device="cpu")
    return g1, g2


def dictionary_frames(
    atoms: torch.Tensor,
    w: np.ndarray,
) -> torch.Tensor:
    """Mix dictionary echo signals into the frame domain: ``D = atoms @ w.T``.

    Parameters
    ----------
    atoms
        Echo signals, (N, K) complex.
    w
        Echo weights of every frame, (F, K).

    Returns
    -------
    torch.Tensor
        Frame-domain atoms, (N, F) complex64 (on the atoms' device).
    """
    wt = torch.as_tensor(w, device=atoms.device, dtype=torch.complex128)
    return (atoms.to(torch.complex128) @ wt.T).to(torch.complex64)


def fit_dictionary(
    X: torch.Tensor,
    D: torch.Tensor,
    t1_axis: torch.Tensor,
    t2_axis: torch.Tensor,
    device: torch.device,
    batch: int = 8192,
) -> dict[str, torch.Tensor]:
    """Dictionary match with the complex PD profiled per voxel: ``X = rho D[n]``.

    The best atom is refined by a parabola through its neighbours along each log
    axis of the rectangular grid (sub-grid T1 / T2); PD is taken at the best atom.

    Parameters
    ----------
    X
        Frame series, (F, V) complex.
    D
        Frame-domain atoms, (n_t1 * n_t2, F) complex (``dictionary_frames`` of
        ``bssfp_dictionary`` on the ``meshgrid(t1_axis, t2_axis, indexing="ij")``).
    t1_axis, t2_axis
        The log-spaced grid axes (``dictionary_grid``).
    device
        Where the match runs.
    batch
        Voxels per batch (memory ~ 16 * batch * n_atoms bytes).

    Returns
    -------
    dict of torch.Tensor
        ``T1``, ``T2`` (V,) [s], ``rho`` (V,) complex PD, ``res`` (V,) relative
        residual norm, on the CPU.
    """
    n1, n2 = t1_axis.numel(), t2_axis.numel()
    D = D.to(device, torch.complex64)
    dn = (D.abs() ** 2).sum(1).double()  # (N,)
    Dh = D.conj().T.contiguous()  # (F, N)
    l1, l2 = t1_axis.log().to(device), t2_axis.log().to(device)
    out = {k: [] for k in ("T1", "T2", "rho", "res")}

    def parabola(c_m, c_0, c_p):
        curv = c_m - 2 * c_0 + c_p
        sh = torch.where(curv > 0, 0.5 * (c_m - c_p) / curv, torch.zeros_like(curv))
        return sh.clamp(-1, 1)

    for s in range(0, X.shape[1], batch):
        x = X[:, s : s + batch].to(device)
        nb = x.shape[1]
        xx = (x.abs() ** 2).sum(0).double()  # (b,)
        c = (x.T @ Dh).to(torch.complex128)  # (b, N)
        cost = xx[:, None] - c.abs() ** 2 / dn  # (b, N)
        best = cost.argmin(1)
        ar = torch.arange(nb, device=device)
        rho = c[ar, best] / dn[best]
        res = cost[ar, best].clamp_min(0) / xx.clamp_min(1e-30)
        cg = cost.view(nb, n1, n2)
        i1, i2 = best // n2, best % n2
        j1, j2 = i1.clamp(1, n1 - 2), i2.clamp(1, n2 - 2)
        sh1 = parabola(cg[ar, j1 - 1, i2], cg[ar, j1, i2], cg[ar, j1 + 1, i2])
        sh2 = parabola(cg[ar, i1, j2 - 1], cg[ar, i1, j2], cg[ar, i1, j2 + 1])
        sh1 = torch.where(j1 == i1, sh1, torch.zeros_like(sh1))  # grid edge: no shift
        sh2 = torch.where(j2 == i2, sh2, torch.zeros_like(sh2))
        out["T1"].append(torch.exp(l1[i1] + sh1 * (l1[1] - l1[0])).cpu())
        out["T2"].append(torch.exp(l2[i2] + sh2 * (l2[1] - l2[0])).cpu())
        out["rho"].append(rho.cpu())
        out["res"].append(res.sqrt().cpu())
    return {k: torch.cat(vs) for k, vs in out.items()}


def ehses_lut(
    D: torch.Tensor,
    t1_atoms: torch.Tensor,
    t2_atoms: torch.Tensor,
    w: np.ndarray,
    timing: EchoTiming,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Lookup table from the closed form's apparent (T1, T2) to the true ones.

    Ehses et al. correct the closed form's slice-profile bias with a simulated
    lookup table; the same idea removes its finite-TR / T2' model error here:
    every dictionary atom is fitted exactly like a voxel, giving the apparent
    (T1, T2) the closed form reports for that true (T1, T2).

    Parameters
    ----------
    D
        Frame-domain atoms, (N, F) (``dictionary_frames``).
    t1_atoms, t2_atoms
        True T1 / T2 of every atom, (N,) [s].
    w
        Echo weights of every frame, (F, K).
    timing
        The echo timing.
    device
        Where the fit runs.

    Returns
    -------
    dict of torch.Tensor
        ``app`` (M, 2) log apparent (T1, T2) of the valid atoms, ``true`` (M, 2)
        their log true (T1, T2), ``pd_gain`` (M,) true M0 / apparent M0.
    """
    fit = fit_ehses(D.T.contiguous(), w, timing.t, device)
    m = ehses_maps(fit["A"], fit["C"], fit["r1s"], timing)
    ok = torch.isfinite(m["T1"]) & torch.isfinite(m["T2"]) & (m["M0"] > 0)
    app = torch.stack([m["T1"][ok].log(), m["T2"][ok].log()], 1)
    true = torch.stack([t1_atoms.cpu()[ok].log(), t2_atoms.cpu()[ok].log()], 1)
    return {"app": app, "true": true, "pd_gain": 1 / m["M0"][ok]}


def ehses_lut_correct(
    t1: torch.Tensor,
    t2: torch.Tensor,
    m0: torch.Tensor,
    lut: dict[str, torch.Tensor],
    device: torch.device,
    k: int = 4,
    batch: int = 65536,
) -> dict[str, torch.Tensor]:
    """Map apparent closed-form (T1, T2, M0) to true values via ``ehses_lut``.

    Inverse-distance weighted mean of the ``k`` nearest table entries in
    (log T1, log T2).

    Returns
    -------
    dict of torch.Tensor
        Corrected ``T1``, ``T2`` [s] and ``M0`` (V,); NaN where the input is NaN.
    """
    app, true = lut["app"].to(device), lut["true"].to(device)
    gain = lut["pd_gain"].to(device).log()
    q = torch.stack([t1.double().cpu().log(), t2.double().cpu().log()], 1)
    valid = torch.isfinite(q).all(1)
    out = torch.full((len(q), 3), float("nan"), dtype=torch.float64, device="cpu")
    qv = q[valid]
    res = []
    for s in range(0, len(qv), batch):
        d, i = torch.cdist(qv[s : s + batch].to(device), app).topk(k, largest=False)
        wgt = 1 / d.clamp_min(1e-9)
        wgt = wgt / wgt.sum(1, keepdim=True)
        val = torch.cat([true[i], gain[i][..., None]], -1)  # (b, k, 3)
        res.append((wgt[..., None] * val).sum(1).cpu())
    if res:
        out[valid] = torch.cat(res)
    return {
        "T1": out[:, 0].exp(),
        "T2": out[:, 1].exp(),
        "M0": m0.double().cpu() * out[:, 2].exp(),
    }
