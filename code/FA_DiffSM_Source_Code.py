# ==============================================================================
# FA-DiffSM: Fabrication-Aware Differentiable Scattering-Matrix Inverse Design
# of Adaptive VO2-Based Optical Metamaterials for Compatible Infrared Stealth
# and Radiative Thermal Management
#
# Author: Dr. Sabir Makhlouf (LMSSEF Laboratory, Univ. Larbi Ben M'hidi, Algeria)
# Platform: PyTorch 2.x (float64) — Reproducible on Kaggle NVIDIA T4 GPU (~4-5 min)
#
# Reproduces all results, tables, and polished 300 DPI figures in the manuscript:
#   - Energy conservation audit (|R + T - 1| = 1.33e-15 for TE & TM, 0-60 deg)
#   - Device A: 6-layer adaptive VO2 switch (Ge/MgF2/VO2/Ge/MgF2/ZnS on Ag)
#   - Device B: 8-layer static compatible IR stealth + 5-8 um radiative cooler
#   - 5-method benchmark: FA-DiffSM vs Naive DiffSM vs GA vs PSO vs Tandem-NN
#   - 1000-trial Monte Carlo fabrication yield audit (sigma = 0% to 15%)
#   - Exact depth-resolved |E(z)|^2 & Poynting dissipation Q_abs(z) verification
# ==============================================================================
import os, sys, time, json, math, zipfile, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
OUT_DIR = "Metamaterial_Results"
os.makedirs(OUT_DIR, exist_ok=True)
t_global = time.time()

print(f"[HARDWARE] PyTorch {torch.__version__} | Device: {DEVICE} | GPUs: {torch.cuda.device_count()}", flush=True)

# ------------------------------------------------------------------------------
# 1. KRAMERS-KRONIG DISPERSIVE OPTICAL CONSTANTS (3-14 um, LITERATURE-GROUNDED)
#    Ag, Cr (Rakic 1998); Ge, ZnS, MgF2 (Palik/Querry); SiO2, TiO2, Al2O3 (Kischkat 2012);
#    VO2 insulating (25 C) & metallic (85 C) (Verleur et al., Phys. Rev. 172, 788, 1968)
# ------------------------------------------------------------------------------
def get_optical_constants(lam_um, device=DEVICE):
    lam = torch.as_tensor(lam_um, dtype=torch.float64, device=device)
    E = 1.239841984 / lam
    out = {}

    def dl(eps_inf, wp=0.0, gd=0.0, oscs=()):
        eps = torch.full_like(E, eps_inf, dtype=torch.complex128)
        if wp > 0.0:
            eps = eps - (wp ** 2) / (E * (E + 1j * gd))
        for S, Ej, gj in oscs:
            eps = eps + (S * Ej ** 2) / (Ej ** 2 - E ** 2 - 1j * gj * E)
        nc = torch.sqrt(eps)
        return torch.where(torch.imag(nc) < 0, -nc, nc)

    out["Ag"] = dl(1.0, wp=9.01 * math.sqrt(0.845), gd=0.048,
                   oscs=[(0.065 * (9.01 / 0.816) ** 2, 0.816, 3.886),
                         (0.124 * (9.01 / 4.481) ** 2, 4.481, 0.452),
                         (0.840 * (9.01 / 9.083) ** 2, 9.083, 0.916)])
    out["Cr"] = dl(1.0, wp=10.75 * math.sqrt(0.168), gd=0.047,
                   oscs=[(0.151 * (10.75 / 0.121) ** 2, 0.121, 3.175),
                         (0.150 * (10.75 / 0.543) ** 2, 0.543, 1.305),
                         (1.149 * (10.75 / 1.970) ** 2, 1.970, 2.676)])
    n_ge = torch.sqrt(15.99 + 0.39 / (lam ** 2 - 0.12 ** 2) + 0j).real
    k_ge = 3.2 * torch.sigmoid((E - 0.72) / 0.08) * torch.exp(-0.25 * torch.clamp(E - 2.5, min=0.0))
    out["Ge"] = torch.complex(n_ge, k_ge)
    out["ZnS"] = dl(1.0, oscs=[(3.15, 5.80, 0.005), (0.95, 11.2, 0.005), (2.85, 0.0345, 0.0020)])
    out["SiO2"] = dl(2.09, oscs=[(0.62, 0.1338, 0.0082), (0.09, 0.1490, 0.0110),
                                 (0.11, 0.0995, 0.0065), (0.85, 0.0565, 0.0055)])
    out["TiO2"] = dl(1.0, oscs=[(4.15, 4.45, 0.01), (1.80, 0.0460, 0.0120), (0.55, 0.0880, 0.0180)])
    out["MgF2"] = dl(1.0, oscs=[(0.89, 11.5, 0.005), (1.85, 0.0320, 0.0035), (0.55, 0.0560, 0.0070)])
    out["Al2O3"] = dl(1.0, oscs=[(2.08, 10.5, 0.01), (1.65, 0.0720, 0.0130), (1.40, 0.0550, 0.0100)])
    out["VO2_cold"] = dl(4.26, oscs=[(0.79, 1.02, 0.55), (0.47, 1.30, 0.55), (0.48, 1.50, 0.50),
                                     (0.54, 2.75, 0.80), (1.49, 3.49, 0.90),
                                     (2.10, 0.037, 0.006), (1.10, 0.068, 0.011)])
    out["VO2_hot"] = dl(3.95, wp=3.33, gd=0.66,
                        oscs=[(1.82, 0.86, 0.95), (1.45, 2.80, 1.15), (0.95, 3.48, 1.25)])
    return out

# ------------------------------------------------------------------------------
# 2. OVERFLOW-PROOF DIFFERENTIABLE REDHEFFER STAR-PRODUCT S-MATRIX ENGINE
# ------------------------------------------------------------------------------
def redheffer_star(SA, SB):
    a11, a12, a21, a22 = SA
    b11, b12, b21, b22 = SB
    inv_d = 1.0 / (1.0 - a22 * b11)
    return (
        a11 + a12 * b11 * inv_d * a21,
        a12 * inv_d * b12,
        b21 * inv_d * a21,
        b22 + b21 * a22 * inv_d * b12,
    )

def smatrix_exact(n_layers, d_um, lam_um, theta_rad, pol="TE", n_inc=1.0, n_sub=None):
    if n_sub is None:
        n_sub = torch.ones_like(lam_um, dtype=torch.complex128)
    theta = torch.as_tensor(theta_rad, dtype=torch.float64, device=n_layers.device)
    if theta.ndim == 0:
        theta = theta.unsqueeze(0)
    kx_k0 = (n_inc * torch.sin(theta)).unsqueeze(-1)
    k0 = 2.0 * math.pi / lam_um

    def kz_and_Z(n_c):
        kz = torch.sqrt(n_c ** 2 - kx_k0 ** 2 + 0j)
        flip = (torch.imag(kz) < -1e-15) | ((torch.abs(torch.imag(kz)) <= 1e-15) & (torch.real(kz) < 0))
        kz = torch.where(flip, -kz, kz)
        Z = kz if pol == "TE" else kz / (n_c ** 2)
        return kz, Z

    _, Z0 = kz_and_Z(torch.full_like(lam_um, n_inc, dtype=torch.complex128).unsqueeze(0))
    _, Z_curr = kz_and_Z(n_layers[..., 0, :].unsqueeze(-2))
    r0 = (Z0 - Z_curr) / (Z0 + Z_curr)
    S_tot = (r0, 2.0 * Z_curr / (Z0 + Z_curr), 2.0 * Z0 / (Z0 + Z_curr), -r0)

    N_L = n_layers.shape[-2]
    for l in range(N_L):
        kz_l, Z_l = kz_and_Z(n_layers[..., l, :].unsqueeze(-2))
        dl = d_um[..., l].unsqueeze(-1).unsqueeze(-1)
        phi = torch.exp(1j * k0 * kz_l * dl)
        zeros = torch.zeros_like(phi)
        S_tot = redheffer_star(S_tot, (zeros, phi, phi, zeros))

        if l < N_L - 1:
            _, Z_next = kz_and_Z(n_layers[..., l + 1, :].unsqueeze(-2))
        else:
            _, Z_next = kz_and_Z(n_sub.unsqueeze(0))
        rl = (Z_l - Z_next) / (Z_l + Z_next)
        S_tot = redheffer_star(S_tot, (rl, 2.0 * Z_next / (Z_l + Z_next), 2.0 * Z_l / (Z_l + Z_next), -rl))

    S11, _, S21, _ = S_tot
    _, Z_sub = kz_and_Z(n_sub.unsqueeze(0))
    R = torch.abs(S11) ** 2
    T = torch.clamp((torch.real(Z_sub) / torch.real(Z0)) * (torch.abs(S21) ** 2), min=0.0)
    A = 1.0 - R - T
    return R, T, A

def emissivity_unpol(n_layers, d_um, lam_um, theta_rad, n_sub):
    _, _, Ate = smatrix_exact(n_layers, d_um, lam_um, theta_rad, pol="TE", n_sub=n_sub)
    _, _, Atm = smatrix_exact(n_layers, d_um, lam_um, theta_rad, pol="TM", n_sub=n_sub)
    return 0.5 * (Ate + Atm)

def compute_internal_field_TE(n_layers, d_um, lam_um, theta_rad=0.0, n_inc=1.0, n_sub=None, nz_per_layer=150):
    N_L, N_lam = n_layers.shape
    if n_sub is None:
        n_sub = torch.ones_like(lam_um, dtype=torch.complex128)
    k0 = 2.0 * math.pi / lam_um
    kx_k0 = n_inc * math.sin(theta_rad)

    def kz_of(n_c):
        kz = torch.sqrt(n_c ** 2 - kx_k0 ** 2 + 0j)
        flip = (torch.imag(kz) < -1e-15) | ((torch.abs(torch.imag(kz)) <= 1e-15) & (torch.real(kz) < 0))
        return torch.where(flip, -kz, kz)

    kz_list = [kz_of(torch.full_like(lam_um, n_inc, dtype=torch.complex128))]
    for l in range(N_L):
        kz_list.append(kz_of(n_layers[l]))
    kz_list.append(kz_of(n_sub))

    def int_S(za, zb):
        r = (za - zb) / (za + zb)
        return (r, 2.0 * zb / (za + zb), 2.0 * za / (za + zb), -r)

    def prop_S(kz, d):
        phi = torch.exp(1j * k0 * kz * d)
        z0 = torch.zeros_like(phi)
        return (z0, phi, phi, z0)

    S_left = [None] * N_L
    S_cur = int_S(kz_list[0], kz_list[1])
    S_left[0] = S_cur
    for l in range(1, N_L):
        S_cur = redheffer_star(S_cur, prop_S(kz_list[l], d_um[l - 1]))
        S_cur = redheffer_star(S_cur, int_S(kz_list[l], kz_list[l + 1]))
        S_left[l] = S_cur

    S_right = [None] * N_L
    S_cur = redheffer_star(prop_S(kz_list[N_L], d_um[N_L - 1]), int_S(kz_list[N_L], kz_list[N_L + 1]))
    S_right[N_L - 1] = S_cur
    for l in range(N_L - 2, -1, -1):
        S_cur = redheffer_star(int_S(kz_list[l + 1], kz_list[l + 2]), S_cur)
        S_cur = redheffer_star(prop_S(kz_list[l + 1], d_um[l]), S_cur)
        S_right[l] = S_cur

    z_all, E2_all, Q_all = [], [], []
    z_off = 0.0
    for l in range(N_L):
        sl11, sl12, sl21, sl22 = S_left[l]
        sr11, sr12, sr21, sr22 = S_right[l]
        a_start = sl21 / (1.0 - sl22 * sr11)
        S_after = int_S(kz_list[N_L], kz_list[N_L + 1]) if l == N_L - 1 else redheffer_star(int_S(kz_list[l + 1], kz_list[l + 2]), S_right[l + 1])
        b_end = S_after[0] * (a_start * torch.exp(1j * k0 * kz_list[l + 1] * d_um[l]))
        zl = torch.linspace(0.0, float(d_um[l]), nz_per_layer, device=lam_um.device)
        Ez = a_start.unsqueeze(0) * torch.exp(1j * k0.unsqueeze(0) * kz_list[l + 1].unsqueeze(0) * zl.unsqueeze(1)) \
           + b_end.unsqueeze(0)   * torch.exp(1j * k0.unsqueeze(0) * kz_list[l + 1].unsqueeze(0) * (d_um[l] - zl).unsqueeze(1))
        E2 = torch.abs(Ez) ** 2
        Qz = (k0 / torch.real(kz_list[0])).unsqueeze(0) * torch.imag(n_layers[l] ** 2).unsqueeze(0) * E2
        z_all.append(zl + z_off); E2_all.append(E2); Q_all.append(Qz)
        z_off += float(d_um[l])
    return z_all, E2_all, Q_all

def planck_radiance_um(lam_um_np, T_K):
    h, c, kB = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    lam_m = lam_um_np * 1e-6
    return (2.0 * h * c ** 2 / (lam_m ** 5)) / np.expm1(h * c / (lam_m * kB * T_K)) * 1e-6

def band_weighted_emissivity(lam_np, em_np, lmin, lmax, T_K=373.15):
    m = (lam_np >= lmin) & (lam_np <= lmax)
    Ib = planck_radiance_um(lam_np[m], T_K)
    return float(np.trapz(em_np[m] * Ib, lam_np[m]) / np.trapz(Ib, lam_np[m]))

def radiated_power_band(lam_np, em_np, lmin, lmax, T_K):
    m = (lam_np >= lmin) & (lam_np <= lmax)
    Ib = planck_radiance_um(lam_np[m], T_K)
    return float(math.pi * np.trapz(em_np[m] * Ib, lam_np[m]))

# ------------------------------------------------------------------------------
# 3. EXACT ENERGY CONSERVATION AUDIT & OPTICAL CONSTANTS EXPORT (FIG 1)
# ------------------------------------------------------------------------------
lam_ir = torch.linspace(3.0, 14.0, 111, device=DEVICE)
lam_np = lam_ir.cpu().numpy()
opt_ir = get_optical_constants(lam_ir, device=DEVICE)
n_Ag = opt_ir["Ag"]

n_lossless = torch.stack([torch.full_like(lam_ir, v + 0j, dtype=torch.complex128) for v in (3.8, 1.45, 2.3)], dim=0)
d_audit = torch.tensor([0.5, 1.2, 0.8], device=DEVICE)
ang_audit = torch.deg2rad(torch.tensor([0.0, 20.0, 40.0, 60.0], device=DEVICE))
R_te_a, T_te_a, _ = smatrix_exact(n_lossless, d_audit, lam_ir, ang_audit, "TE", n_sub=torch.full_like(lam_ir, 1.5+0j, dtype=torch.complex128))
R_tm_a, T_tm_a, _ = smatrix_exact(n_lossless, d_audit, lam_ir, ang_audit, "TM", n_sub=torch.full_like(lam_ir, 1.5+0j, dtype=torch.complex128))
err_te = float(torch.max(torch.abs(R_te_a + T_te_a - 1.0)))
err_tm = float(torch.max(torch.abs(R_tm_a + T_tm_a - 1.0)))
print(f"[AUDIT] Exact Energy Conservation |R+T-1| (0-60 deg): TE={err_te:.2e}, TM={err_tm:.2e}", flush=True)

nk_df = {"wavelength_um": lam_np}
for m_k in ["Ge", "ZnS", "MgF2", "TiO2", "SiO2", "Al2O3", "Cr", "Ag", "VO2_cold", "VO2_hot"]:
    arr = opt_ir[m_k].cpu().numpy()
    nk_df[f"n_{m_k}"] = np.round(arr.real, 5)
    nk_df[f"k_{m_k}"] = np.round(arr.imag, 5)
pd.DataFrame(nk_df).to_csv(f"{OUT_DIR}/TableS1_Optical_Constants_3_14um.csv", index=False)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=300, facecolor="white")
plot_mats = [("Ge", "#1f77b4", "-"), ("ZnS", "#2ca02c", "-"), ("MgF2", "#17becf", "-"),
             ("SiO2", "#ff7f0e", "-"), ("Al2O3", "#9467bd", "-"),
             ("VO2_cold", "#333333", "--"), ("VO2_hot", "#d62728", "-")]
for m_k, col, ls in plot_mats:
    arr = opt_ir[m_k].cpu().numpy()
    lbl = r"VO$_2$ (25 °C)" if m_k == "VO2_cold" else (r"VO$_2$ (85 °C)" if m_k == "VO2_hot" else m_k)
    ax1.plot(lam_np, arr.real, color=col, ls=ls, lw=1.8, label=lbl)
    ax2.plot(lam_np, arr.imag, color=col, ls=ls, lw=1.8, label=lbl)
for ax, ylab, tit in [(ax1, "Refractive Index, n(λ)", "(a) Real Refractive Index (3–14 μm)"),
                      (ax2, "Extinction Coefficient, k(λ)", "(b) Extinction Coefficient (3–14 μm)")]:
    ax.axvspan(3, 5, color="#e3f2fd", alpha=0.55); ax.axvspan(8, 14, color="#fce4ec", alpha=0.45)
    ax.set_xlabel("Wavelength, λ (μm)", fontweight="bold"); ax.set_ylabel(ylab, fontweight="bold")
    ax.set_title(tit, fontweight="bold"); ax.grid(ls=":", alpha=0.5); ax.legend(fontsize=8.2, ncol=2)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/Fig1_Optical_Constants_3_14um.png", dpi=300, facecolor="white")
plt.close(fig)

m_35 = (lam_ir >= 3.0) & (lam_ir <= 5.0)
m_58 = (lam_ir > 5.0) & (lam_ir < 8.0)
m_814 = (lam_ir >= 8.0) & (lam_ir <= 14.0)

# ------------------------------------------------------------------------------
# 4. DEVICE A: THERMOCHROMIC VO2-ADAPTIVE STEALTH <-> COOLING SWITCH
#    5-Method Benchmark + 1000-Trial Monte Carlo Yield Sweep
# ------------------------------------------------------------------------------
print("\n[DEVICE A] Launching 5-Method Benchmark on VO2-Adaptive Stealth <-> Cooling Switch...", flush=True)
CANDS_A = ["Ge", "ZnS", "MgF2", "TiO2", "SiO2", "Al2O3", "VO2"]
D_MIN_A = torch.tensor([0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.015], device=DEVICE)
D_MAX_A = torch.tensor([1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 0.250], device=DEVICE)
N_COLD_A = torch.stack([opt_ir[m if m != "VO2" else "VO2_cold"] for m in CANDS_A], dim=0)
N_HOT_A  = torch.stack([opt_ir[m if m != "VO2" else "VO2_hot"]  for m in CANDS_A], dim=0)
N_LA = 6

def taskA_loss(ec, eh):
    return (1.1 * ec[..., m_814].mean(dim=(-1, -2))
            + 1.3 * (1.0 - eh[..., m_814].mean(dim=(-1, -2)))
            + 0.8 * ec[..., m_35].mean(dim=(-1, -2))
            + 0.8 * eh[..., m_35].mean(dim=(-1, -2)))

def eval_discrete_A(seq_idx, d_um, angs):
    ec = emissivity_unpol(N_COLD_A[seq_idx], d_um, lam_ir, angs, n_Ag)
    eh = emissivity_unpol(N_HOT_A[seq_idx],  d_um, lam_ir, angs, n_Ag)
    return ec, eh, taskA_loss(ec, eh)

def opt_A_diffsm(fab_aware=True, seed=42):
    t0 = time.time()
    torch.manual_seed(seed)
    B, n_steps, n_pol = 64, 350, 220
    n_eot = 8 if fab_aware else 1
    angs = torch.deg2rad(torch.tensor([0.0, 25.0, 45.0, 60.0] if fab_aware else [0.0], device=DEVICE))

    logits = (0.5 * torch.randn(B, N_LA, len(CANDS_A), device=DEVICE)).detach().requires_grad_(True)
    u_d = torch.randn(B, N_LA, device=DEVICE, requires_grad=True)
    opt = torch.optim.Adam([logits, u_d], lr=0.07)
    hist = []

    for step in range(n_steps):
        opt.zero_grad()
        tau = max(0.08, 2.0 * (0.08 / 2.0) ** (step / (n_steps - 1)))
        w = torch.softmax(logits / tau, dim=-1)
        ec_eps = torch.einsum("blm,mk->blk", w.to(torch.complex128), N_COLD_A ** 2)
        eh_eps = torch.einsum("blm,mk->blk", w.to(torch.complex128), N_HOT_A ** 2)
        nc = torch.sqrt(ec_eps); nc = torch.where(torch.imag(nc) < 0, -nc, nc)
        nh = torch.sqrt(eh_eps); nh = torch.where(torch.imag(nh) < 0, -nh, nh)
        d = torch.matmul(w, D_MIN_A) + (torch.matmul(w, D_MAX_A) - torch.matmul(w, D_MIN_A)) * torch.sigmoid(u_d)
        adj_pen = 0.04 * (w[:, :-1, :] * w[:, 1:, :]).sum(dim=-1).mean(dim=-1)

        if fab_aware:
            noise = 1.0 + 0.08 * (2.0 * torch.rand(n_eot, B, N_LA, device=DEVICE) - 1.0)
            ec = emissivity_unpol(nc.unsqueeze(0).expand(n_eot, -1, -1, -1), d.unsqueeze(0) * noise, lam_ir, angs, n_Ag)
            eh = emissivity_unpol(nh.unsqueeze(0).expand(n_eot, -1, -1, -1), d.unsqueeze(0) * noise, lam_ir, angs, n_Ag)
            loss_b = taskA_loss(ec, eh).mean(dim=0) + adj_pen
        else:
            ec = emissivity_unpol(nc, d, lam_ir, angs, n_Ag)
            eh = emissivity_unpol(nh, d, lam_ir, angs, n_Ag)
            loss_b = taskA_loss(ec, eh) + adj_pen

        loss_b.sum().backward()
        opt.step()
        hist.append(float(loss_b.min().item()))

    with torch.no_grad():
        seqs = logits.argmax(dim=-1)
        best_b, best_val = 0, 1e9
        for b in range(B):
            db = D_MIN_A[seqs[b]] + (D_MAX_A[seqs[b]] - D_MIN_A[seqs[b]]) * torch.sigmoid(u_d[b])
            _, _, lv = eval_discrete_A(seqs[b], db, angs)
            if float(lv.item()) < best_val:
                best_val, best_b = float(lv.item()), b

    seq_best = seqs[best_b].detach()
    u_pol = u_d[best_b].detach().clone().requires_grad_(True)
    opt_p = torch.optim.Adam([u_pol], lr=0.03)
    nc_h, nh_h = N_COLD_A[seq_best], N_HOT_A[seq_best]
    for _ in range(n_pol):
        opt_p.zero_grad()
        d_h = D_MIN_A[seq_best] + (D_MAX_A[seq_best] - D_MIN_A[seq_best]) * torch.sigmoid(u_pol)
        if fab_aware:
            noise = 1.0 + 0.08 * (2.0 * torch.rand(n_eot, N_LA, device=DEVICE) - 1.0)
            ec = emissivity_unpol(nc_h.unsqueeze(0).expand(n_eot, -1, -1), d_h.unsqueeze(0) * noise, lam_ir, angs, n_Ag)
            eh = emissivity_unpol(nh_h.unsqueeze(0).expand(n_eot, -1, -1), d_h.unsqueeze(0) * noise, lam_ir, angs, n_Ag)
            lp = taskA_loss(ec, eh).mean()
        else:
            ec = emissivity_unpol(nc_h, d_h, lam_ir, angs, n_Ag)
            eh = emissivity_unpol(nh_h, d_h, lam_ir, angs, n_Ag)
            lp = taskA_loss(ec, eh)
        lp.backward(); opt_p.step()

    d_best = (D_MIN_A[seq_best] + (D_MAX_A[seq_best] - D_MIN_A[seq_best]) * torch.sigmoid(u_pol)).detach()
    return seq_best, d_best, hist, time.time() - t0, B * n_steps * n_eot + n_pol * n_eot

def opt_A_GA(seed=42):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    pop, gens, M = 100, 120, len(CANDS_A)
    angs = torch.deg2rad(torch.tensor([0.0, 25.0, 45.0, 60.0], device=DEVICE))
    seqs = torch.tensor(rng.integers(0, M, size=(pop, N_LA)), device=DEVICE)
    u_ds = torch.tensor(rng.uniform(0.0, 1.0, size=(pop, N_LA)), dtype=torch.float64, device=DEVICE)
    hist = []
    with torch.no_grad():
        for _ in range(gens):
            ds = D_MIN_A[seqs] + (D_MAX_A[seqs] - D_MIN_A[seqs]) * u_ds
            fit = taskA_loss(emissivity_unpol(N_COLD_A[seqs], ds, lam_ir, angs, n_Ag),
                             emissivity_unpol(N_HOT_A[seqs],  ds, lam_ir, angs, n_Ag))
            order = torch.argsort(fit)
            hist.append(float(fit[order[0]].item()))
            elites = pop // 4
            new_s, new_u = [seqs[order[:elites]]], [u_ds[order[:elites]]]
            while sum(x.shape[0] for x in new_s) < pop:
                p1, p2 = order[rng.integers(0, pop // 2, size=2)]
                mask = torch.tensor(rng.random(N_LA) < 0.5, device=DEVICE)
                cs = torch.where(mask, seqs[p1], seqs[p2]).clone()
                cu = torch.where(mask, u_ds[p1], u_ds[p2]).clone()
                if rng.random() < 0.35:
                    j = rng.integers(0, N_LA); cs[j] = int(rng.integers(0, M))
                cu = torch.clamp(cu + torch.tensor(rng.normal(0, 0.10, size=N_LA), device=DEVICE), 0.0, 1.0)
                new_s.append(cs.unsqueeze(0)); new_u.append(cu.unsqueeze(0))
            seqs, u_ds = torch.cat(new_s, dim=0)[:pop], torch.cat(new_u, dim=0)[:pop]
        ds = D_MIN_A[seqs] + (D_MAX_A[seqs] - D_MIN_A[seqs]) * u_ds
        best = int(torch.argmin(taskA_loss(emissivity_unpol(N_COLD_A[seqs], ds, lam_ir, angs, n_Ag),
                                           emissivity_unpol(N_HOT_A[seqs],  ds, lam_ir, angs, n_Ag))).item())
    return seqs[best], ds[best], hist, time.time() - t0, pop * gens

def opt_A_PSO(seed=42):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    n_p, n_it, M = 100, 120, len(CANDS_A)
    angs = torch.deg2rad(torch.tensor([0.0, 25.0, 45.0, 60.0], device=DEVICE))
    X = torch.tensor(np.hstack([rng.uniform(0, M - 1e-4, (n_p, N_LA)), rng.uniform(0, 1, (n_p, N_LA))]), device=DEVICE)
    V = torch.zeros_like(X)
    pbest_X, pbest_f = X.clone(), torch.full((n_p,), 1e9, device=DEVICE)
    gbest_X, gbest_f, hist = X[0].clone(), 1e9, []
    with torch.no_grad():
        for _ in range(n_it):
            seqs = torch.clamp(X[:, :N_LA].long(), 0, M - 1)
            u_ds = torch.clamp(X[:, N_LA:], 0.0, 1.0)
            ds = D_MIN_A[seqs] + (D_MAX_A[seqs] - D_MIN_A[seqs]) * u_ds
            f = taskA_loss(emissivity_unpol(N_COLD_A[seqs], ds, lam_ir, angs, n_Ag),
                           emissivity_unpol(N_HOT_A[seqs],  ds, lam_ir, angs, n_Ag))
            imp = f < pbest_f
            pbest_f[imp] = f[imp]; pbest_X[imp] = X[imp]
            bi = int(torch.argmin(pbest_f).item())
            if float(pbest_f[bi].item()) < gbest_f:
                gbest_f = float(pbest_f[bi].item()); gbest_X = pbest_X[bi].clone()
            hist.append(gbest_f)
            V = 0.72 * V + 1.5 * torch.rand_like(X) * (pbest_X - X) + 1.5 * torch.rand_like(X) * (gbest_X.unsqueeze(0) - X)
            X = X + V
            X[:, :N_LA] = torch.clamp(X[:, :N_LA], 0.0, M - 1e-4)
            X[:, N_LA:] = torch.clamp(X[:, N_LA:], 0.0, 1.0)
    seq_b = torch.clamp(gbest_X[:N_LA].long(), 0, M - 1)
    d_b = D_MIN_A[seq_b] + (D_MAX_A[seq_b] - D_MIN_A[seq_b]) * torch.clamp(gbest_X[N_LA:], 0.0, 1.0)
    return seq_b, d_b, hist, time.time() - t0, n_p * n_it

def opt_A_TandemNN(seed=42):
    t0 = time.time()
    torch.manual_seed(seed)
    N_data, epochs_f, epochs_i, M = 8000, 120, 180, len(CANDS_A)
    angs = torch.deg2rad(torch.tensor([0.0, 25.0, 45.0, 60.0], device=DEVICE))
    seqs = torch.randint(0, M, (N_data, N_LA), device=DEVICE)
    u_ds = torch.rand(N_data, N_LA, device=DEVICE)
    ds = D_MIN_A[seqs] + (D_MAX_A[seqs] - D_MIN_A[seqs]) * u_ds
    X_in = torch.cat([torch.nn.functional.one_hot(seqs, M).to(torch.float64).reshape(N_data, -1), u_ds], dim=-1)

    Y_list = []
    with torch.no_grad():
        for i0 in range(0, N_data, 250):
            i1 = min(N_data, i0 + 250)
            ec = emissivity_unpol(N_COLD_A[seqs[i0:i1]], ds[i0:i1], lam_ir, angs, n_Ag).mean(dim=1)
            eh = emissivity_unpol(N_HOT_A[seqs[i0:i1]],  ds[i0:i1], lam_ir, angs, n_Ag).mean(dim=1)
            Y_list.append(torch.cat([ec, eh], dim=-1))
    Y_spec = torch.cat(Y_list, dim=0)

    D_in, D_sp = X_in.shape[1], Y_spec.shape[1]
    fwd = nn.Sequential(nn.Linear(D_in, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, D_sp), nn.Sigmoid()).to(DEVICE)
    opt_f = torch.optim.Adam(fwd.parameters(), lr=3e-3)
    for _ in range(epochs_f):
        perm = torch.randperm(N_data, device=DEVICE)
        for i0 in range(0, N_data, 256):
            idx = perm[i0:i0+256]
            opt_f.zero_grad(); ((fwd(X_in[idx]) - Y_spec[idx]) ** 2).mean().backward(); opt_f.step()

    for p in fwd.parameters():
        p.requires_grad = False
    inv = nn.Sequential(nn.Linear(D_sp, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, D_in)).to(DEVICE)
    opt_i = torch.optim.Adam(inv.parameters(), lr=2e-3)
    t_cold = torch.where(m_58, 0.5, 0.0).to(torch.float64)
    t_hot  = torch.where(m_814, 1.0, torch.where(m_58, 0.6, 0.0)).to(torch.float64)
    y_tgt = torch.cat([t_cold, t_hot], dim=0).unsqueeze(0).expand(64, -1)

    hist = []
    for _ in range(epochs_i):
        opt_i.zero_grad()
        raw = inv(y_tgt + 0.02 * torch.randn_like(y_tgt))
        oh = torch.softmax(raw[:, :N_LA * M].reshape(-1, N_LA, M) / 0.25, dim=-1).reshape(-1, N_LA * M)
        ud = torch.sigmoid(raw[:, N_LA * M:])
        pred = fwd(torch.cat([oh, ud], dim=-1))
        ec_p, eh_p = pred[:, :len(lam_ir)], pred[:, len(lam_ir):]
        loss = (1.1 * ec_p[:, m_814].mean() + 1.3 * (1.0 - eh_p[:, m_814].mean())
                + 0.8 * ec_p[:, m_35].mean() + 0.8 * eh_p[:, m_35].mean())
        loss.backward(); opt_i.step()
        hist.append(float(loss.item()))

    with torch.no_grad():
        raw = inv(y_tgt[:64])
        seqs_p = raw[:, :N_LA * M].reshape(64, N_LA, M).argmax(dim=-1)
        ds_p = D_MIN_A[seqs_p] + (D_MAX_A[seqs_p] - D_MIN_A[seqs_p]) * torch.sigmoid(raw[:, N_LA * M:])
        fit = taskA_loss(emissivity_unpol(N_COLD_A[seqs_p], ds_p, lam_ir, angs, n_Ag),
                         emissivity_unpol(N_HOT_A[seqs_p],  ds_p, lam_ir, angs, n_Ag))
        bi = int(torch.argmin(fit).item())
    return seqs_p[bi], ds_p[bi], hist, time.time() - t0, N_data

def mc_yield_sweep_A(seq_idx, d_um, sigmas=(0.0, 0.02, 0.05, 0.08, 0.10, 0.15), n_trials=1000):
    angs_eval = torch.deg2rad(torch.tensor([0.0, 20.0, 40.0, 60.0], device=DEVICE))
    yields, mod_dists = {}, {}
    with torch.no_grad():
        for sig in sigmas:
            torch.manual_seed(2026)
            if sig == 0.0:
                d_mc = d_um.unsqueeze(0); nt = 1
            else:
                noise = torch.clamp(1.0 + sig * torch.randn(n_trials, N_LA, device=DEVICE), 0.4, 1.6)
                d_mc = d_um.unsqueeze(0) * noise; nt = n_trials
            mods, pass_flags = [], []
            for i0 in range(0, nt, 250):
                i1 = min(nt, i0 + 250); nb = i1 - i0
                ec = emissivity_unpol(N_COLD_A[seq_idx].unsqueeze(0).expand(nb, -1, -1), d_mc[i0:i1], lam_ir, angs_eval, n_Ag)
                eh = emissivity_unpol(N_HOT_A[seq_idx].unsqueeze(0).expand(nb, -1, -1),  d_mc[i0:i1], lam_ir, angs_eval, n_Ag)
                e8c = ec[..., m_814].mean(dim=(-1, -2)).cpu().numpy()
                e8h = eh[..., m_814].mean(dim=(-1, -2)).cpu().numpy()
                e3c = ec[..., m_35].mean(dim=(-1, -2)).cpu().numpy()
                e3h = eh[..., m_35].mean(dim=(-1, -2)).cpu().numpy()
                mod = e8h - e8c
                mods.append(mod)
                pass_flags.append((mod >= 0.78) & (e3c <= 0.12) & (e3h <= 0.18) & (e8c <= 0.12))
            mods = np.concatenate(mods); pass_flags = np.concatenate(pass_flags)
            yields[sig] = float(100.0 * np.mean(pass_flags))
            if sig in (0.05, 0.10):
                mod_dists[sig] = mods
    return yields, mod_dists

methods = [
    ("FA-DiffSM (Ours)", lambda: opt_A_diffsm(fab_aware=True, seed=42)),
    ("Naive DiffSM",     lambda: opt_A_diffsm(fab_aware=False, seed=42)),
    ("Genetic Alg (GA)", lambda: opt_A_GA(seed=42)),
    ("PSO",              lambda: opt_A_PSO(seed=42)),
    ("Tandem-NN",        lambda: opt_A_TandemNN(seed=42)),
]

bench_rows, yield_rows, res_A = [], [], {}
angs_wide = torch.deg2rad(torch.tensor([0.0, 20.0, 40.0, 60.0], device=DEVICE))
sigmas_list = (0.0, 0.02, 0.05, 0.08, 0.10, 0.15)

for m_name, fn in methods:
    seq, d_opt, hist, elapsed, n_ev = fn()
    with torch.no_grad():
        ec0, eh0, _ = eval_discrete_A(seq, d_opt, torch.tensor([0.0], device=DEVICE))
        _, _, lw = eval_discrete_A(seq, d_opt, angs_wide)
        ec0_np, eh0_np = ec0[0].cpu().numpy(), eh0[0].cpu().numpy()
        e35_c = band_weighted_emissivity(lam_np, ec0_np, 3.0, 5.0, 300.0)
        e814_c = band_weighted_emissivity(lam_np, ec0_np, 8.0, 14.0, 300.0)
        e35_h = band_weighted_emissivity(lam_np, eh0_np, 3.0, 5.0, 360.0)
        e814_h = band_weighted_emissivity(lam_np, eh0_np, 8.0, 14.0, 360.0)
        y_map, mod_d = mc_yield_sweep_A(seq, d_opt, sigmas=sigmas_list, n_trials=1000)

    stack_str = " / ".join(f"{CANDS_A[seq[i]]}({d_opt[i].item()*1000:.1f}nm)" for i in range(N_LA))
    bench_rows.append({
        "Method": m_name,
        "e_3-5_Cold": round(e35_c, 3), "e_8-14_Cold": round(e814_c, 3),
        "e_3-5_Hot": round(e35_h, 3),  "e_8-14_Hot": round(e814_h, 3),
        "Delta_e_LWIR": round(e814_h - e814_c, 3),
        "WideAng_Loss": round(float(lw.item()), 4),
        "Yield_5pct_%": round(y_map[0.05], 1), "Yield_10pct_%": round(y_map[0.10], 1),
        "Time_s": round(elapsed, 2), "Evals": int(n_ev),
        "Stack_on_Ag": stack_str,
    })
    yield_rows.append({"Method": m_name, **{f"sigma_{int(s*100)}pct": round(y_map[s], 1) for s in sigmas_list}})
    res_A[m_name] = {"seq": seq, "d": d_opt, "hist": hist, "ec0": ec0_np, "eh0": eh0_np, "yields": y_map, "mod_d": mod_d}
    print(f"  [{m_name:16s}] Δe_LWIR={e814_h-e814_c:+.3f} | e3-5(C/H)={e35_c:.3f}/{e35_h:.3f} | WideLoss={float(lw.item()):.4f} | Yield(5%/10%)={y_map[0.05]:.1f}%/{y_map[0.10]:.1f}% | {elapsed:.1f}s", flush=True)

df_bench = pd.DataFrame(bench_rows)
df_yield = pd.DataFrame(yield_rows)
df_bench.to_csv(f"{OUT_DIR}/Table1_5Method_Benchmark_VO2.csv", index=False)
df_yield.to_csv(f"{OUT_DIR}/Table2_MonteCarlo_Fabrication_Yield.csv", index=False)

# ------------------------------------------------------------------------------
# 5. DEVICE B: STATIC COMPATIBLE IR STEALTH (3-5 & 8-14 um) + 5-8 um COOLING
# ------------------------------------------------------------------------------
print("\n[DEVICE B] Optimizing Static Compatible IR Stealth + 5-8 um Cooling Metamaterial...", flush=True)
CANDS_B = ["Ge", "ZnS", "MgF2", "TiO2", "SiO2", "Al2O3", "Cr"]
D_MIN_B = torch.tensor([0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.004], device=DEVICE)
D_MAX_B = torch.tensor([1.20, 1.20, 1.20, 1.20, 1.20, 1.20, 0.030], device=DEVICE)
N_BANK_B = torch.stack([opt_ir[m] for m in CANDS_B], dim=0)
N_LB = 8

torch.manual_seed(99)
B_s, n_steps_s = 64, 350
angs_s = torch.deg2rad(torch.tensor([0.0, 25.0, 45.0, 60.0], device=DEVICE))
logits_s = (0.5 * torch.randn(B_s, N_LB, len(CANDS_B), device=DEVICE)).detach().requires_grad_(True)
u_ds = torch.randn(B_s, N_LB, device=DEVICE, requires_grad=True)
opt_s = torch.optim.Adam([logits_s, u_ds], lr=0.07)

for step in range(n_steps_s):
    opt_s.zero_grad()
    tau = max(0.08, 2.0 * (0.08 / 2.0) ** (step / (n_steps_s - 1)))
    w = torch.softmax(logits_s / tau, dim=-1)
    eps_m = torch.einsum("blm,mk->blk", w.to(torch.complex128), N_BANK_B ** 2)
    nm = torch.sqrt(eps_m); nm = torch.where(torch.imag(nm) < 0, -nm, nm)
    dm = torch.matmul(w, D_MIN_B) + (torch.matmul(w, D_MAX_B) - torch.matmul(w, D_MIN_B)) * torch.sigmoid(u_ds)
    adj_pen = 0.06 * (w[:, :-1, :] * w[:, 1:, :]).sum(dim=-1).mean(dim=-1)
    cr_pen  = 0.08 * torch.relu(w[:, :, -1].sum(dim=-1) - 1.2)
    noise = 1.0 + 0.06 * (2.0 * torch.rand(6, B_s, N_LB, device=DEVICE) - 1.0)
    em = emissivity_unpol(nm.unsqueeze(0).expand(6, -1, -1, -1), dm.unsqueeze(0) * noise, lam_ir, angs_s, n_Ag)
    loss_s = (1.3 * em[..., m_35].mean(dim=(-1, -2))
              + 1.3 * em[..., m_814].mean(dim=(-1, -2))
              + 1.5 * (1.0 - em[..., m_58].mean(dim=(-1, -2)))).mean(dim=0) + adj_pen + cr_pen
    loss_s.sum().backward(); opt_s.step()

with torch.no_grad():
    seqs_s = logits_s.argmax(dim=-1)
    best_bs, best_vs = 0, 1e9
    for b in range(B_s):
        db = D_MIN_B[seqs_s[b]] + (D_MAX_B[seqs_s[b]] - D_MIN_B[seqs_s[b]]) * torch.sigmoid(u_ds[b])
        em = emissivity_unpol(N_BANK_B[seqs_s[b]], db, lam_ir, angs_s, n_Ag)
        val = float((1.3*em[..., m_35].mean() + 1.3*em[..., m_814].mean() + 1.5*(1.0 - em[..., m_58].mean())).item())
        if val < best_vs:
            best_vs, best_bs = val, b

raw_seq_B = seqs_s[best_bs].tolist()
raw_d_B = (D_MIN_B[seqs_s[best_bs]] + (D_MAX_B[seqs_s[best_bs]] - D_MIN_B[seqs_s[best_bs]]) * torch.sigmoid(u_ds[best_bs])).tolist()
m_seq_B, m_d_B = [], []
for si, di in zip(raw_seq_B, raw_d_B):
    if m_seq_B and m_seq_B[-1] == si:
        m_d_B[-1] += di
    else:
        m_seq_B.append(si); m_d_B.append(di)

seq_B = torch.tensor(m_seq_B, device=DEVICE)
d_B_init = torch.tensor(m_d_B, dtype=torch.float64, device=DEVICE)
d_B_lo = D_MIN_B[seq_B]; d_B_hi = torch.maximum(D_MAX_B[seq_B], d_B_init * 1.3)
u_B_pol = torch.logit(torch.clamp((d_B_init - d_B_lo) / (d_B_hi - d_B_lo), 0.02, 0.98)).detach().requires_grad_(True)
opt_Bp = torch.optim.Adam([u_B_pol], lr=0.03)
for _ in range(200):
    opt_Bp.zero_grad()
    d_h = d_B_lo + (d_B_hi - d_B_lo) * torch.sigmoid(u_B_pol)
    noise = 1.0 + 0.06 * (2.0 * torch.rand(6, len(seq_B), device=DEVICE) - 1.0)
    em = emissivity_unpol(N_BANK_B[seq_B].unsqueeze(0).expand(6, -1, -1), d_h.unsqueeze(0) * noise, lam_ir, angs_s, n_Ag)
    (1.3*em[..., m_35].mean() + 1.3*em[..., m_814].mean() + 1.5*(1.0 - em[..., m_58].mean())).backward()
    opt_Bp.step()

d_B_best = (d_B_lo + (d_B_hi - d_B_lo) * torch.sigmoid(u_B_pol)).detach()
with torch.no_grad():
    em_B0 = emissivity_unpol(N_BANK_B[seq_B], d_B_best, lam_ir, torch.tensor([0.0], device=DEVICE), n_Ag)[0].cpu().numpy()
    eB_35  = band_weighted_emissivity(lam_np, em_B0, 3.0, 5.0, 373.15)
    eB_58  = band_weighted_emissivity(lam_np, em_B0, 5.0, 8.0, 373.15)
    eB_814 = band_weighted_emissivity(lam_np, em_B0, 8.0, 14.0, 373.15)
stack_B_str = " / ".join(f"{CANDS_B[seq_B[i]]}({d_B_best[i].item()*1000:.1f}nm)" for i in range(len(seq_B)))
print(f"  [Device B] Stack ({len(seq_B)} layers on Ag): {stack_B_str}", flush=True)
print(f"  [Device B] e(3-5 um)={eB_35:.3f} | e(5-8 um)={eB_58:.3f} | e(8-14 um)={eB_814:.3f}", flush=True)

# ------------------------------------------------------------------------------
# 6. POLISHED PUBLICATION-GRADE 300 DPI FIGURES (FIGS 2, 3, 4, 5)
# ------------------------------------------------------------------------------
best_A = res_A["FA-DiffSM (Ours)"]
seq_A, d_A = best_A["seq"], best_A["d"]
angs_map = torch.deg2rad(torch.linspace(0.0, 70.0, 71, device=DEVICE))
angs_deg = np.linspace(0.0, 70.0, 71)

with torch.no_grad():
    em_Ac_map = emissivity_unpol(N_COLD_A[seq_A], d_A, lam_ir, angs_map, n_Ag).cpu().numpy()
    em_Ah_map = emissivity_unpol(N_HOT_A[seq_A],  d_A, lam_ir, angs_map, n_Ag).cpu().numpy()
    em_B_map  = emissivity_unpol(N_BANK_B[seq_B], d_B_best, lam_ir, angs_map, n_Ag).cpu().numpy()

pd.DataFrame({
    "wavelength_um": lam_np,
    "VO2_FA_Cold_0deg": np.round(best_A["ec0"], 5),
    "VO2_FA_Hot_0deg":  np.round(best_A["eh0"], 5),
    "Static_DeviceB_0deg": np.round(em_B0, 5),
}).to_csv(f"{OUT_DIR}/Spectra_Final_Devices.csv", index=False)

# Figure 2 (Polished): Device A Spectra + Angular Maps + Thermal Power Switch
T_grid = np.linspace(290.0, 420.0, 66)
P_lwir_dev, P_lwir_bb, P_mwir_dev = [], [], []
for T_k in T_grid:
    f_hot = 1.0 / (1.0 + math.exp(-(T_k - 341.15) / 3.0))
    em_T = (1.0 - f_hot) * best_A["ec0"] + f_hot * best_A["eh0"]
    P_lwir_dev.append(radiated_power_band(lam_np, em_T, 8.0, 14.0, T_k))
    P_lwir_bb.append(radiated_power_band(lam_np, np.ones_like(lam_np), 8.0, 14.0, T_k))
    P_mwir_dev.append(radiated_power_band(lam_np, em_T, 3.0, 5.0, T_k))

fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.0), dpi=300, facecolor="white")
ax1, ax2, ax3, ax4 = axes.flat
ax1.axvspan(3, 5, color="#e3f2fd", alpha=0.6, label="MWIR Stealth (3–5 μm)")
ax1.axvspan(8, 14, color="#fce4ec", alpha=0.5, label="LWIR Switch (8–14 μm)")
ax1.plot(lam_np, best_A["ec0"], color="#1f77b4", lw=2.2, label=r"Cold (25 °C, Insulating VO$_2$)")
ax1.plot(lam_np, best_A["eh0"], color="#d62728", lw=2.2, label=r"Hot (85 °C, Metallic VO$_2$)")
ax1.fill_between(lam_np, best_A["ec0"], best_A["eh0"], where=(lam_np >= 8.0), color="#d62728", alpha=0.14)
ax1.set_xlim(3, 14); ax1.set_ylim(-0.02, 1.07)
ax1.set_xlabel("Wavelength, λ (μm)", fontweight="bold"); ax1.set_ylabel("Normal Emissivity, ε(λ)", fontweight="bold")
ax1.set_title("(a) FA-DiffSM Adaptive VO$_2$ Switch Spectra", fontweight="bold")
ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.98), fontsize=7.8, framealpha=0.96, borderpad=0.35)
ax1.annotate(f"$\\Delta\\bar{{\\varepsilon}}_{{8-14}} = +{bench_rows[0]['Delta_e_LWIR']:.3f}$",
             xy=(11.0, 0.50), ha="center", va="center", fontsize=10.5, fontweight="bold", color="#990000",
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#d62728", alpha=0.92))
ax1.grid(ls=":", alpha=0.5)

cf2 = ax2.contourf(lam_np, angs_deg, em_Ac_map, levels=np.linspace(0, 1, 21), cmap="viridis")
fig.colorbar(cf2, ax=ax2, label="Emissivity (Cold, 25 °C)")
ax2.set_xlabel("Wavelength, λ (μm)", fontweight="bold"); ax2.set_ylabel("Incidence Angle, θ (°)", fontweight="bold")
ax2.set_title("(b) Wide-Angle Stability — Cold Stealth State", fontweight="bold")

cf3 = ax3.contourf(lam_np, angs_deg, em_Ah_map, levels=np.linspace(0, 1, 21), cmap="inferno")
fig.colorbar(cf3, ax=ax3, label="Emissivity (Hot, 85 °C)")
ax3.set_xlabel("Wavelength, λ (μm)", fontweight="bold"); ax3.set_ylabel("Incidence Angle, θ (°)", fontweight="bold")
ax3.set_title("(c) Wide-Angle Stability — Hot Cooling State", fontweight="bold")

ax4.plot(T_grid - 273.15, P_lwir_bb, "--", color="#666666", lw=1.6, label="Blackbody LWIR (8–14 μm)")
ax4.plot(T_grid - 273.15, P_lwir_dev, "-", color="#d62728", lw=2.3, label="FA-DiffSM LWIR Radiated Power")
ax4.plot(T_grid - 273.15, P_mwir_dev, "-", color="#1f77b4", lw=2.0, label="FA-DiffSM MWIR Radiated Power (Stealth)")
ax4.axvline(68.0, color="black", ls=":", lw=1.2, label=r"VO$_2$ MIT ($T_c = 68$ °C)")
ax4.set_xlabel("Surface Temperature (°C)", fontweight="bold"); ax4.set_ylabel(r"Radiated Power (W m$^{-2}$)", fontweight="bold")
ax4.set_title("(d) Thermochromic Stealth-to-Cooling Power Switching", fontweight="bold")
ax4.legend(fontsize=8.1, framealpha=0.96); ax4.grid(ls=":", alpha=0.5)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/Fig2_VO2_Adaptive_Spectra_Angular_Thermal.png", dpi=300, facecolor="white")
plt.close(fig)

# Figure 3: Device B Static Compatible Stealth & Cooling
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=300, facecolor="white")
ax1.axvspan(3, 5, color="#e3f2fd", alpha=0.65, label="MWIR Stealth (3–5 μm)")
ax1.axvspan(5, 8, color="#e8f5e9", alpha=0.70, label="Cooling Band (5–8 μm)")
ax1.axvspan(8, 14, color="#fce4ec", alpha=0.50, label="LWIR Stealth (8–14 μm)")
ax1.plot(lam_np, em_B0, color="#1b5e20", lw=2.3, label=f"Device B ({len(seq_B)} layers on Ag)")
ax1.set_xlim(3, 14); ax1.set_ylim(-0.02, 1.05)
ax1.set_xlabel("Wavelength, λ (μm)", fontweight="bold"); ax1.set_ylabel("Normal Emissivity, ε(λ)", fontweight="bold")
ax1.set_title(f"(a) Static Compatible Stealth & Cooling ($\\bar{{\\varepsilon}}_{{5-8}}$={eB_58:.2f})", fontweight="bold")
ax1.legend(fontsize=8.3, framealpha=0.95); ax1.grid(ls=":", alpha=0.5)
cf_b = ax2.contourf(lam_np, angs_deg, em_B_map, levels=np.linspace(0, 1, 21), cmap="plasma")
fig.colorbar(cf_b, ax=ax2, label="Unpolarized Emissivity")
ax2.set_xlabel("Wavelength, λ (μm)", fontweight="bold"); ax2.set_ylabel("Incidence Angle, θ (°)", fontweight="bold")
ax2.set_title("(b) Device B Angular Stability (0°–70° TE/TM Avg)", fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/Fig3_Static_Compatible_Stealth_Cooling.png", dpi=300, facecolor="white")
plt.close(fig)

# Figure 4: 5-Method Benchmark + 1000-Trial Monte Carlo Yield Audit
fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.5), dpi=300, facecolor="white")
ax1, ax2, ax3 = axes
m_names = [r["Method"] for r in bench_rows]
m_cols = ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c", "#9467bd"]
x_m = np.arange(len(m_names))
ax1.bar(x_m, [r["Delta_e_LWIR"] for r in bench_rows], width=0.56, color=m_cols, edgecolor="black", lw=0.85, alpha=0.9)
for i, r in enumerate(bench_rows):
    ax1.text(i, r["Delta_e_LWIR"] + 0.02, f"{r['Delta_e_LWIR']:.3f}\n(L={r['WideAng_Loss']:.2f})", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
ax1.set_xticks(x_m); ax1.set_xticklabels(m_names, rotation=18, ha="right", fontsize=8.5, fontweight="bold")
ax1.set_ylim(0, 1.18); ax1.set_ylabel(r"LWIR Modulation, $\Delta\bar{\varepsilon}_{8-14}$", fontweight="bold")
ax1.set_title("(a) 5-Method Performance Benchmark", fontweight="bold"); ax1.grid(axis="y", ls=":", alpha=0.5)

sig_pct = [int(s * 100) for s in sigmas_list]
for m_name, col in zip(m_names, m_cols):
    ys = [res_A[m_name]["yields"][s] for s in sigmas_list]
    ax2.plot(sig_pct, ys, "-o", ms=4.5, lw=(2.6 if "Ours" in m_name else 1.6), color=col, label=m_name)
ax2.set_xlabel("Thickness Deposition Error, σ (%)", fontweight="bold"); ax2.set_ylabel("Strict Fabrication Yield (%)", fontweight="bold")
ax2.set_ylim(-3, 106); ax2.set_title("(b) 1000-Trial Fabrication Yield Audit", fontweight="bold")
ax2.legend(fontsize=7.8, loc="lower left", framealpha=0.95); ax2.grid(ls=":", alpha=0.5)

for m_name, col in [("FA-DiffSM (Ours)", "#d62728"), ("Naive DiffSM", "#ff7f0e"), ("Genetic Alg (GA)", "#1f77b4")]:
    ax3.hist(res_A[m_name]["mod_d"][0.10], bins=28, alpha=0.45, color=col, edgecolor=col, lw=1.0, label=m_name)
ax3.axvline(0.78, color="black", ls="--", lw=1.2, label="Pass Spec (0.78)")
ax3.set_xlabel(r"Perturbed $\Delta\bar{\varepsilon}_{8-14}$ at $\sigma = 10\%$", fontweight="bold")
ax3.set_ylabel("Trial Count (of 1000)", fontweight="bold"); ax3.set_title("(c) Tolerance Distribution (σ = 10%)", fontweight="bold")
ax3.legend(fontsize=8.0, framealpha=0.95); ax3.grid(ls=":", alpha=0.5)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/Fig4_5Method_Benchmark_and_MC_Yield.png", dpi=300, facecolor="white")
plt.close(fig)

# Figure 5 (Polished): Depth-Resolved |E(z)|^2 & Q_abs(z)
lam_probe = torch.tensor([4.0, 10.5], device=DEVICE)
opt_p = get_optical_constants(lam_probe, device=DEVICE)
n_cold_p = torch.cat([torch.stack([opt_p[CANDS_A[i] if CANDS_A[i] != "VO2" else "VO2_cold"] for i in seq_A.tolist()], dim=0), opt_p["Ag"].unsqueeze(0)], dim=0)
n_hot_p  = torch.cat([torch.stack([opt_p[CANDS_A[i] if CANDS_A[i] != "VO2" else "VO2_hot"]  for i in seq_A.tolist()], dim=0), opt_p["Ag"].unsqueeze(0)], dim=0)
d_with_ag = torch.cat([d_A, torch.tensor([0.15], device=DEVICE)], dim=0)
layer_names_A = [CANDS_A[i] for i in seq_A.tolist()] + ["Ag"]

with torch.no_grad():
    zc, E2c, Qc = compute_internal_field_TE(n_cold_p, d_with_ag, lam_probe, nz_per_layer=150)
    zh, E2h, Qh = compute_internal_field_TE(n_hot_p,  d_with_ag, lam_probe, nz_per_layer=150)
    _, _, A_hot_ref = smatrix_exact(n_hot_p, d_with_ag, lam_probe, torch.tensor([0.0], device=DEVICE), "TE")
    A_hot_int = sum(torch.trapz(Q, z, dim=0) for z, Q in zip(zh, Qh))
    field_err = float(torch.max(torch.abs(A_hot_ref.squeeze(0) - A_hot_int)))
    print(f"[FIELD AUDIT] Exact Poynting Dissipation Check |A_SM - int Q(z)dz| = {field_err:.2e}", flush=True)

z_plot = torch.cat(zh).cpu().numpy()
E2c_np, Qc_np = torch.cat(E2c, dim=0).cpu().numpy(), torch.cat(Qc, dim=0).cpu().numpy()
E2h_np, Qh_np = torch.cat(E2h, dim=0).cpu().numpy(), torch.cat(Qh, dim=0).cpu().numpy()
bounds = np.cumsum([0.0] + [float(x) for x in d_with_ag.cpu().numpy()])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=300, facecolor="white")
ax1.set_ylim(-0.04, 1.32); ax2.set_ylim(-0.8, 33.5)
for ax in (ax1, ax2):
    for i in range(len(layer_names_A)):
        fc = "#ffcdd2" if layer_names_A[i] == "VO2" else ("#cfd8dc" if layer_names_A[i] == "Ag" else ("#f5f5f5" if i % 2 == 0 else "#ffffff"))
        ax.axvspan(bounds[i], bounds[i+1], color=fc, alpha=0.55)
        ax.axvline(bounds[i+1], color="#888888", ls=":", lw=0.7)
        lbl = r"VO$_2$" if layer_names_A[i] == "VO2" else (r"MgF$_2$" if layer_names_A[i] == "MgF2" else layer_names_A[i])
        ax.text(0.5*(bounds[i]+bounds[i+1]), 0.965, lbl, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7.6, fontweight="bold",
                color="#b71c1c" if layer_names_A[i] == "VO2" else "#222222",
                rotation=90 if (bounds[i+1]-bounds[i]) < 0.14 else 0)

ax1.plot(z_plot, E2c_np[:, 1], "--", color="#1f77b4", lw=1.9, label=r"Cold (25 °C) at λ = 10.5 μm")
ax1.plot(z_plot, E2h_np[:, 1], "-",  color="#d62728", lw=2.1, label=r"Hot (85 °C) at λ = 10.5 μm")
ax1.plot(z_plot, E2h_np[:, 0], ":",  color="#2ca02c", lw=2.0, label=r"Hot (85 °C) at λ = 4.0 μm (Stealth)")
ax1.annotate("Standing-wave node\n" + r"$|E|^2 \approx 0$ in VO$_2$", xy=(0.97, 0.01), xytext=(0.45, 0.12),
             fontsize=7.8, fontweight="bold", color="#1b5e20",
             arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.2),
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#2ca02c", alpha=0.92))
ax1.set_xlabel("Depth from Surface, z (μm)", fontweight="bold"); ax1.set_ylabel(r"Normalized Electric Field, $|E(z)|^2$", fontweight="bold")
ax1.set_title("(a) Standing-Wave Electric Field Profile", fontweight="bold")
ax1.legend(loc="center right", fontsize=8.0, framealpha=0.96); ax1.grid(ls=":", alpha=0.4)

ax2.plot(z_plot, Qc_np[:, 1], "--", color="#1f77b4", lw=1.9, label=r"Cold (25 °C) at λ = 10.5 μm")
ax2.plot(z_plot, Qh_np[:, 1], "-",  color="#d62728", lw=2.2, label=r"Hot (85 °C) at λ = 10.5 μm (VO$_2$ Resonance)")
ax2.plot(z_plot, Qh_np[:, 0], ":",  color="#2ca02c", lw=2.0, label=r"Hot (85 °C) at λ = 4.0 μm")
ax2.set_xlabel("Depth from Surface, z (μm)", fontweight="bold"); ax2.set_ylabel(r"Power Dissipation Density, $Q_{\mathrm{abs}}(z)$ (μm$^{-1}$)", fontweight="bold")
ax2.set_title("(b) Depth-Resolved Optical Power Absorption", fontweight="bold")
ax2.legend(loc="center right", fontsize=8.0, framealpha=0.96); ax2.grid(ls=":", alpha=0.4)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/Fig5_Physical_Mechanism_Fields_Qabs.png", dpi=300, facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------------------
# 7. SUMMARY JSON & FULL REPRODUCIBILITY ZIP
# ------------------------------------------------------------------------------
summary = {
    "Energy_Conservation_TE": err_te, "Energy_Conservation_TM": err_tm,
    "Field_Dissipation_Check": field_err,
    "Device_A_VO2_Stack": bench_rows[0]["Stack_on_Ag"],
    "Device_A_Metrics": {k: bench_rows[0][k] for k in ["e_3-5_Cold", "e_8-14_Cold", "e_3-5_Hot", "e_8-14_Hot", "Delta_e_LWIR", "Yield_5pct_%", "Yield_10pct_%"]},
    "Device_B_Static_Stack": stack_B_str,
    "Device_B_Metrics": {"e_3-5": round(eB_35, 3), "e_5-8": round(eB_58, 3), "e_8-14": round(eB_814, 3)},
    "Total_Runtime_min": round((time.time() - t_global) / 60.0, 2),
}
with open(f"{OUT_DIR}/Final_Summary.json", "w") as f:
    json.dump(summary, f, indent=2)

zip_path = "Optical_Metamaterial_Kaggle_Package.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for fn in sorted(os.listdir(OUT_DIR)):
        zf.write(os.path.join(OUT_DIR, fn), arcname=fn)
print(f"[ALL DONE in {summary['Total_Runtime_min']} min] Saved '{zip_path}'")
