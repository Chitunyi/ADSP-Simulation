import numpy as np
import matplotlib.pyplot as plt

from params import Params
from constellation import qam_constellation, kurtosis
from pulse import rrc_pulse, compute_g
from acf import monte_carlo_avg_sq_acf
from theory import theoretical_sq_acf, pulse_acf_sq


prm = Params(
    N=128,
    L=10,
    alpha=0.35,
    mod='16QAM',
    M_list=[1, 100, 1000, 10000],
    n_trials=200,
    rrc_span=10,
)

MODULATION = 'OFDM'

constellation = qam_constellation(prm.mod)
kappa = kurtosis(constellation)
print(f"Constellation : {prm.mod}")
print(f"Kurtosis κ    : {kappa:.4f}  (expected ≈ 1.32 for 16-QAM)")

p = rrc_pulse(prm.alpha, prm.L, prm.N, prm.rrc_span)
g = compute_g(p, prm.N, prm.L)

print(f"||p||²        : {np.sum(np.abs(p)**2):.6f}  (should be 1.0)")
print(f"mean(g)       : {np.mean(g):.4f}          (should be ≈ 0.5 for Nyquist)")


N, L, LN = prm.N, prm.L, prm.LN

sym_indices = np.arange(N) * L          
sym_lags    = np.fft.fftshift(np.arange(N) - N // 2)   
sym_lags_centered = np.arange(-N // 2, N // 2)

DISPLAY_HALF = 30
mask = np.abs(sym_lags_centered) <= DISPLAY_HALF
display_lags = sym_lags_centered[mask]

def subsample_sym(arr_LN):
    return np.fft.fftshift(arr_LN[sym_indices])
norm_ref = float(N ** 2)

def to_dB(x):
    return 10 * np.log10(np.maximum(x, 1e-20) / norm_ref)

# ──────────────────────────────────────────
# Sanity-check printout 
# ──────────────────────────────────────────
# print("\n── Normalization check (M=1) ──")
# from acf import monte_carlo_avg_sq_acf as _mc
# _sim_check = _mc(constellation, p, prm, MODULATION, M=1)
# print(f"  sim[lag=0]        = {_sim_check[0]:.2f}")
# print(f"  N² + (κ-1)N/M=1  = {N**2 + (kappa-1)*N/1:.2f}   ← eq.(57)")
# print(f"  norm_ref (N²)     = {norm_ref:.2f}")

# print("\n── Normalization check (M=100) ──")
# from acf import monte_carlo_avg_sq_acf as _mc
# _sim_check = _mc(constellation, p, prm, MODULATION, M=100)
# print(f"  sim[lag=0]        = {_sim_check[0]:.2f}")
# print(f"  N² + (κ-1)N/M=1  = {N**2 + (kappa-1)*N/1:.2f}   ← eq.(57)")
# print(f"  norm_ref (N²)     = {norm_ref:.2f}")

# print("\n── Normalization check (M=1000) ──")
# from acf import monte_carlo_avg_sq_acf as _mc
# _sim_check = _mc(constellation, p, prm, MODULATION, M=1000)
# print(f"  sim[lag=0]        = {_sim_check[0]:.2f}")
# print(f"  N² + (κ-1)N/M=1  = {N**2 + (kappa-1)*N/1:.2f}   ← eq.(57)")
# print(f"  norm_ref (N²)     = {norm_ref:.2f}")


ice_all = pulse_acf_sq(p)                        
ice_sym = subsample_sym(ice_all) * norm_ref      

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

fig, ax = plt.subplots(figsize=(8, 5))

for idx, M in enumerate(prm.M_list):
    print(f"\nRunning Monte-Carlo for M={M} ...")

    sim = monte_carlo_avg_sq_acf(constellation, p, prm, MODULATION, M)
    sim_sym = subsample_sym(sim)
    ax.plot(display_lags, to_dB(sim_sym[mask]),
            linestyle='--', color=colors[idx], label=f'M={M}, Numerical')

    theory_total, _ = theoretical_sq_acf(prm, g, kappa, M, MODULATION)
    theory_sym = subsample_sym(theory_total)
    ax.plot(display_lags, to_dB(theory_sym[mask]),
            linestyle='-', color=colors[idx], label=f'M={M}, Theoretical')

ax.plot(display_lags, to_dB(ice_sym[mask]),
        linestyle=':', color='black', linewidth=1.5,
        label="ACF of the RRC ('Iceberg')")

ax.set_xlabel('Delay Index (symbol periods)', fontsize=12)
ax.set_ylabel('Ambiguity Level (dB)', fontsize=12)
ax.set_title(
    f'Average Squared ACF – OFDM, {prm.mod}, α={prm.alpha} RRC\n'
    f'N={prm.N}, L={prm.L}, n_trials={prm.n_trials}',
    fontsize=11,
)
ax.set_ylim([-100, 10])
ax.legend(fontsize=7, ncol=2, loc="upper left")
ax.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig('result_A.png', dpi=150)
plt.show()
print("\nFigure saved to result_A.png")
