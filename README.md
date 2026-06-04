# ISAC Signal ACF Simulation

Monte Carlo simulation of the average squared autocorrelation function (ACF) for ISAC waveforms, reproducing and extending the closed-form results eq. (19) in the report / eq. (52) in the reference paper.

## File Structure

```
src/
├── params.py          # Params dataclass (N, L, alpha, mod, M_list, n_trials, rrc_span)
├── constellation.py   # QAM constellation builder, symbol drawing, kurtosis
├── pulse.py           # RRC pulse generation, compute_g, g_tilde
├── waveform.py        # Modulation (OFDM/SC), upsampling, cyclic convolution
├── acf.py             # Cyclic ACF, coherent integration, Monte Carlo loop
├── theory.py          # Closed-form E[|R̄_k|²] (eq. 52), pulse_acf_sq
├── run_result_A.py    # Result A: sweep M, reproduce paper Fig. 7
├── run_result_B.py    # Result B: compare constellations (QPSK / 16-QAM / 64-QAM)
└── run_result_C.py    # Result C: compare modulation bases (OFDM vs SC)
```

## Requirements

```
numpy
matplotlib
```

No other dependencies. Python 3.8+.

## Running

All scripts are run from inside `src/`:

```bash
cd src
python run_result_A.py   # → result_A.png
python run_result_B.py   # → result_B.png
python run_result_C.py   # → result_C.png
```

Each script prints sanity-check values before plotting and saves the figure as a PNG in the current directory.

## Module Reference

### `params.py` — `Params`

| Field | Default | Description |
|---|---|---|
| `N` | 128 | Symbols per block |
| `L` | 10 | Oversampling factor |
| `alpha` | 0.35 | RRC roll-off |
| `mod` | `'16QAM'` | Constellation (`'QPSK'`, `'16QAM'`, `'64QAM'`) |
| `M_list` | `[1,100,1000, 10000]` | Coherent integration counts to sweep |
| `n_trials` | 200 | Monte Carlo repetitions |
| `rrc_span` | 10 | RRC half-span in symbols |
| `LN` *(property)* | `N*L` | Total samples per block |

### `constellation.py`

- **`qam_constellation(mod)`** — builds a unit-power QAM constellation (zero-mean, E[|s|²]=1)
- **`draw_symbols(constellation, N)`** — draws N i.i.d. uniform symbols
- **`kurtosis(constellation)`** — κ = E[|s|⁴]; reference values: QPSK=1.0, 16-QAM≈1.32, 64-QAM≈1.381

### `pulse.py`

- **`rrc_pulse(alpha, L, N, span)`** — RRC pulse zero-padded to LN, normalized so `‖p‖²=1`
- **`compute_g(p, N, L)`** — squared-spectrum vector g of length N; entries in [0,1]; satisfies the Nyquist folded-spectrum condition `Σ_m g[n+mN] = 1` (sanity check: `mean(g) ≈ 0.5`)
- **`g_tilde(g, k, L)`** — g̃_k = g + (1−g)·exp(−j2πk/L)

### `waveform.py`

- **`generate_signal(symbols, p, L, modulation)`** — full transmit chain: U·s → upsample → cyclic conv with p → x̃ of length LN
  - `'OFDM'`: U = F_N^H (unitary IDFT, x = ifft(s)·√N)
  - `'SC'`: U = I_N (x = s)

### `acf.py`

- **`compute_acf(x_tilde)`** — cyclic ACF via `ifft(|fft(x̃)|²)`, all LN lags at once
- **`coherent_integration(..., M)`** — average of M independent ACFs → R̄
- **`monte_carlo_avg_sq_acf(..., M)`** — estimates E[|R̄_k|²] over `n_trials` repetitions

### `theory.py`

- **`theoretical_sq_acf(prm, g, kappa, M, modulation)`** — closed-form E[|R̄_k|²] for all LN lags; returns `(total, iceberg)` pair
- **`pulse_acf_sq(p)`** — |ACF(p)[k]|² for all lags; the "iceberg" lower bound visible in the plots

## Normalization Convention

All plots normalize to the mainlobe level N²:

```python
dB = 10 * log10( E[|R̄_k|²] / N² )
```

Mainlobe sits at 0 dB; sidelobes are negative dB. The x-axis shows delay in symbol periods: the full ACF has LN lags, but we subsample at every L-th index (then fftshift to center lag 0), so one unit on the axis equals one symbol period T. Because the pulse is oversampled by L, the RRC's own first sidelobes—the "iceberg"—fall adjacent to the mainlobe and appear near ±L on this axis.
