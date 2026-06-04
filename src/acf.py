import numpy as np
from params import Params
from constellation import draw_symbols
from waveform import generate_signal


def compute_acf(x_tilde: np.ndarray) -> np.ndarray:
    """
    Compute the cyclic ACF of x̃ for all lags k = 0, …, LN-1.

    R_k = x̃^H J_k x̃  (paper eq. (48))

    Using the identity: cyclic ACF = IFFT(|FFT(x̃)|²),
    which evaluates all LN lags in O(LN log LN).

    Returns complex array R of length LN.
    """
    X = np.fft.fft(x_tilde)
    R = np.fft.ifft(np.abs(X) ** 2)
    return R


def coherent_integration(
    constellation: np.ndarray,
    p: np.ndarray,
    prm: Params,
    modulation: str,
    M: int,
) -> np.ndarray:
    R_sum = np.zeros(prm.LN, dtype=complex)
    for _ in range(M):
        s = draw_symbols(constellation, prm.N)
        x_tilde = generate_signal(s, p, prm.L, modulation)
        R_sum += compute_acf(x_tilde)
    return R_sum / M


def monte_carlo_avg_sq_acf(
    constellation: np.ndarray,
    p: np.ndarray,
    prm: Params,
    modulation: str,
    M: int,
) -> np.ndarray:
    acc = np.zeros(prm.LN)
    for _ in range(prm.n_trials):
        R_bar = coherent_integration(constellation, p, prm, modulation, M)
        acc += np.abs(R_bar) ** 2
    return acc / prm.n_trials
