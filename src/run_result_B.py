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
    n_trials=500,   
    rrc_span=10,
)

M_FIXED     = 1
MODULATION  = 'OFDM'
MODS        = ['QPSK', '16QAM', '64QAM']
COLORS      = ['#2ca02c', '#1f77b4', '#ff7f0e']   
DISPLAY_HALF = 30

p = rrc_pulse(prm.alpha, prm.L, prm.N, prm.rrc_span)
g = compute_g(p, prm.N, prm.L)

print(f"||p||²   : {np.sum(np.abs(p)**2):.6f}  (should be 1.0)")
print(f"mean(g)  : {np.mean(g):.4f}          (should be ≈ 0.5 for Nyquist)")

N, L = prm.N, prm.L
sym_indices      = np.arange(N) * L
sym_lags_centered = np.arange(-N // 2, N // 2)
mask             = np.abs(sym_lags_centered) <= DISPLAY_HALF
display_lags     = sym_lags_centered[mask]

def subsample_sym(arr_LN):
    return np.fft.fftshift(arr_LN[sym_indices])

norm_ref = float(N ** 2)

def to_dB(x):
    return 10 * np.log10(np.maximum(x, 1e-20) / norm_ref)

ice_all = pulse_acf_sq(p)
ice_sym = subsample_sym(ice_all) * norm_ref


fig, ax = plt.subplots(figsize=(9, 5))

theory_store = {}   
sim_store    = {}   

for mod, color in zip(MODS, COLORS):
    const = qam_constellation(mod)
    kappa = kurtosis(const)
    print(f"\n[{mod}]  κ = {kappa:.4f}   (κ-2) = {kappa-2:.4f}")

    # Numerical
    sim     = monte_carlo_avg_sq_acf(const, p, prm, MODULATION, M_FIXED)
    sim_store[mod] = sim
    sim_sym = subsample_sym(sim)
    ax.plot(display_lags, to_dB(sim_sym[mask]),
            linestyle='--', color=color, alpha=0.8,
            label=f'{mod} (κ={kappa:.3f}), Numerical')

    # Theoretical
    theory_total, _ = theoretical_sq_acf(prm, g, kappa, M_FIXED, MODULATION)
    theory_store[mod] = theory_total
    theory_sym = subsample_sym(theory_total)
    ax.plot(display_lags, to_dB(theory_sym[mask]),
            linestyle='-', color=color,
            label=f'{mod} (κ={kappa:.3f}), Theoretical')

ax.plot(display_lags, to_dB(ice_sym[mask]),
        linestyle=':', color='black', linewidth=1.5,
        label="ACF of the RRC ('Iceberg')")

ax.set_xlabel('Delay Index (symbol periods)', fontsize=12)
ax.set_ylabel('Ambiguity Level (dB)', fontsize=12)
ax.set_title(
    f'Average Squared ACF – OFDM, M={M_FIXED}, α={prm.alpha} RRC\n'
    f'N={prm.N}, L={prm.L}, n_trials={prm.n_trials}',
    fontsize=11,
)
ax.set_ylim([-80, 10])
ax.legend(fontsize=7, ncol=2, loc="upper left")
ax.grid(True, linestyle='--', alpha=0.4)

plt.tight_layout()
plt.savefig('result_B.png', dpi=150)
plt.show()
print("\nFigure saved to result_B.png")
