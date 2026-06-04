import numpy as np
from params import Params
from pulse import g_tilde


def _f_tilde(k: int, N: int, L: int) -> np.ndarray:
    """
    f̃_{k+1} ∈ C^N : first N entries of column (k+1) of the LN-point DFT
    matrix F_LN.

    (F_LN)_{m,n} = (1/√LN) exp(-j2π mn / LN),  0-indexed.
    Column k+1 is the (k+1)-th column (0-indexed: column index k).

    Returns vector of length N.
    """
    LN = L * N
    m = np.arange(N)
    return (1.0 / np.sqrt(N)) * np.exp(-1j * 2 * np.pi * m * k / LN)


def _V_tilde(N: int, modulation: str = 'OFDM') -> np.ndarray:
    """
    Ṽ = (F_N U) ⊙ (F_N U)*  [paper eq. (53)], shape (N, N).
    Ṽ is bi-stochastic with nonneg real entries.

    OFDM : U = F_N^H  →  F_N U = I_N  →  Ṽ = I_N ⊙ I_N = I_N
           (each row and column sums to 1 via a single 1)
    SC   : U = I_N    →  F_N U = F_N   →  Ṽ_{ij} = (1/N) for all i,j
           (uniform bi-stochastic matrix)
    """
    if modulation == 'OFDM':
        return np.eye(N)
    elif modulation == 'SC':
        return np.ones((N, N)) / N
    else:
        raise ValueError(f"Unknown modulation for theory: {modulation}")


def theoretical_sq_acf(
    prm: Params,
    g: np.ndarray,
    kappa: float,
    M: int,
    modulation: str = 'OFDM',
) -> tuple:
    """
    Closed-form E[|R̄_k|²] from paper eq. (52), for all lags k=0…LN-1.

    E(|R̄_k|²) =  N |f̃_{k+1}^H g̃_k|²          ← iceberg
                + (1/M){ ||g̃_k||² + (κ-2) N ||Ṽᵀ (g̃_k ⊙ f̃*_{k+1})||² }
                                                   ← sea level

    Parameters
    ----------
    prm        : Params
    g          : squared-spectrum vector, length N  (from pulse.compute_g)
    kappa      : constellation kurtosis κ
    M          : coherent integration count
    modulation : 'OFDM' or 'SC'

    Returns
    -------
    total    : E[|R̄_k|²], real array length LN
    iceberg  : N |f̃_{k+1}^H g̃_k|², real array length LN
    """
    N, L, LN = prm.N, prm.L, prm.LN
    V = _V_tilde(N, modulation)   

    total = np.zeros(LN)
    iceberg = np.zeros(LN)

    for k in range(LN):
        fk1 = _f_tilde(k, N, L)       
        gk = g_tilde(g, k, L)          
        ice = N * np.abs(fk1.conj() @ gk) ** 2
        norm_gk_sq = np.linalg.norm(gk) ** 2
        v_term = V.T @ (gk * fk1.conj())          
        norm_v_sq = np.linalg.norm(v_term) ** 2
        sea = (norm_gk_sq + (kappa - 2) * N * norm_v_sq) / M

        total[k] = ice + sea
        iceberg[k] = ice

    return total, iceberg


def pulse_acf_sq(p: np.ndarray) -> np.ndarray:
    """
    |p^H J_k p|²  for all lags k  [paper eq. (56)], i.e. the iceberg = |ACF of p|².
    Computed via cyclic autocorrelation of p using FFT.
    Returns real array length LN.
    """
    P = np.fft.fft(p)
    acf_p = np.fft.ifft(np.abs(P) ** 2)
    return np.abs(acf_p) ** 2
