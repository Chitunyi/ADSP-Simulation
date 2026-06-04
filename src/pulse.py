import numpy as np


def rrc_pulse(alpha: float, L: int, N: int, span: int) -> np.ndarray:
    LN = L * N
    t_idx = np.arange(-span * L, span * L + 1)
    t = t_idx / L  

    p = np.zeros(len(t))
    for i, ti in enumerate(t):
        if ti == 0:
            p[i] = (1 - alpha + 4 * alpha / np.pi)
        elif abs(ti) == 1 / (4 * alpha) and alpha != 0:
            p[i] = (alpha / np.sqrt(2)) * (
                (1 + 2 / np.pi) * np.sin(np.pi / (4 * alpha))
                + (1 - 2 / np.pi) * np.cos(np.pi / (4 * alpha))
            )
        else:
            num = np.sin(np.pi * ti * (1 - alpha)) + 4 * alpha * ti * np.cos(
                np.pi * ti * (1 + alpha)
            )
            den = np.pi * ti * (1 - (4 * alpha * ti) ** 2)
            p[i] = num / den

    p_full = np.zeros(LN)
    half = len(t) // 2
    for i, val in enumerate(p):
        p_full[(i - half) % LN] = val

    p_full /= np.linalg.norm(p_full)  
    return p_full


def compute_g(p: np.ndarray, N: int, L: int) -> np.ndarray:
    """
    Compute the squared-spectrum vector g of length N.

    g contains the first N samples of  N * (F_LN p) ⊙ (F_LN p)*,
    i.e., g_n = N * |P(f_n)|^2  where f_n = n/(LN).
    This satisfies the folded-spectrum (Nyquist) criterion:
        sum_{m} g[(n + m*N) % LN] = 1  for all n.

    Paper eq. (55):  g̃_k = g + (1_N - g) * exp(-j2πk/L)

    Returns
    -------
    g : real np.ndarray of length N, entries in [0, 1]
    """
    LN = L * N
    P_freq = np.fft.fft(p)                         
    sq_spec = (N / LN) * (P_freq * P_freq.conj()).real  
    g = sq_spec[:N].real                            
    return g


def g_tilde(g: np.ndarray, k: int, L: int) -> np.ndarray:
    """
    Compute g̃_k = g + (1 - g) * exp(-j2πk/L)  [paper eq. (55)].
    Returns complex vector of length N.
    """
    N = len(g)
    return g + (np.ones(N) - g) * np.exp(-1j * 2 * np.pi * k / L)
