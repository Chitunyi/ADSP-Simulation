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
    n_trials=300,
    rrc_span=10,
)

M_LIST      = [1, 100]
MODULATIONS = ['OFDM', 'SC']
DISPLAY_HALF = 30


M_COLORS  = {1: '#1f77b4', 100: '#d62728'}      
MOD_LINES = {'OFDM': '-',  'SC': '--'}           
MOD_LINES_NUM = {'OFDM': ':', 'SC': '-.'}       

const = qam_constellation(prm.mod)
kappa = kurtosis(const)
print(f"Constellation : {prm.mod}  κ = {kappa:.4f}   (κ-2) = {kappa-2:.4f}")

p = rrc_pulse(prm.alpha, prm.L, prm.N, prm.rrc_span)
g = compute_g(p, prm.N, prm.L)
print(f"||p||²        : {np.sum(np.abs(p)**2):.6f}  (should be 1.0)")
print(f"mean(g)       : {np.mean(g):.4f}          (should be ≈ 0.5 for Nyquist)")

N, L, LN = prm.N, prm.L, prm.LN
sym_indices       = np.arange(N) * L
sym_lags_centered = np.arange(-N // 2, N // 2)
mask              = np.abs(sym_lags_centered) <= DISPLAY_HALF
display_lags      = sym_lags_centered[mask]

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

for M in M_LIST:
    color = M_COLORS[M]
    for mod in MODULATIONS:
        print(f"\nRunning M={M}, {mod} ...")

        sim = monte_carlo_avg_sq_acf(const, p, prm, mod, M)
        sim_store[(M, mod)] = sim
        sim_sym = subsample_sym(sim)
        ax.plot(display_lags, to_dB(sim_sym[mask]),
                linestyle=MOD_LINES_NUM[mod], color=color, alpha=0.7, linewidth=1.2,
                label=f'M={M}, {mod}, Numerical')

        theory_total, _ = theoretical_sq_acf(prm, g, kappa, M, mod)
        theory_store[(M, mod)] = theory_total
        theory_sym = subsample_sym(theory_total)
        ax.plot(display_lags, to_dB(theory_sym[mask]),
                linestyle=MOD_LINES[mod], color=color, linewidth=1.8,
                label=f'M={M}, {mod}, Theoretical')

ax.plot(display_lags, to_dB(ice_sym[mask]),
        linestyle=':', color='black', linewidth=1.5,
        label="ACF of the RRC ('Iceberg')")

ax.set_xlabel('Delay Index (symbol periods)', fontsize=12)
ax.set_ylabel('Ambiguity Level (dB)', fontsize=12)
ax.set_title(
    f'OFDM vs SC – {prm.mod} (κ={kappa:.3f}), α={prm.alpha} RRC\n'
    f'N={prm.N}, L={prm.L}, n_trials={prm.n_trials}',
    fontsize=11,
)
ax.set_ylim([-80, 10])
ax.legend(fontsize=7, ncol=2)
ax.grid(True, linestyle='--', alpha=0.4)

plt.tight_layout()
plt.savefig('result_C.png', dpi=150)
plt.show()
print("\nFigure saved to result_C.png")
