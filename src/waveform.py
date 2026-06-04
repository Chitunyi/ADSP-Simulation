import numpy as np


def apply_modulation(symbols: np.ndarray, modulation: str) -> np.ndarray:
    """
    Apply modulation basis U to symbol vector s.
    Returns x = U s  (length N, time-domain samples).

    OFDM : U = F_N^H  →  x = ifft(s) * sqrt(N)   (unitary IDFT)
    SC   : U = I_N    →  x = s
    """
    N = len(symbols)
    if modulation == 'OFDM':
        return np.fft.ifft(symbols) * np.sqrt(N)
    elif modulation == 'SC':
        return symbols.copy()
    else:
        raise ValueError(f"Unknown modulation: {modulation}")


def upsample(x: np.ndarray, L: int) -> np.ndarray:
    """
    Upsample by factor L: insert L-1 zeros after each sample.
    Returns x_up of length L*N  [paper eq. (46)].
    """
    N = len(x)
    x_up = np.zeros(N * L, dtype=complex)
    x_up[::L] = x
    return x_up


def cyclic_conv(x_up: np.ndarray, p: np.ndarray) -> np.ndarray:
    """
    Circular convolution via FFT: equivalent to P @ x_up where P
    is the circulant matrix built from p  [paper eq. (45)].
    Both x_up and p must have the same length LN.
    """
    return np.fft.ifft(np.fft.fft(p) * np.fft.fft(x_up))


def generate_signal(
    symbols: np.ndarray,
    p: np.ndarray,
    L: int,
    modulation: str = 'OFDM',
) -> np.ndarray:
    """
    Full transmit chain: symbols → modulation → upsample → pulse shaping.
    Returns x̃ of length LN (complex baseband discrete signal).
    """
    x = apply_modulation(symbols, modulation)
    x_up = upsample(x, L)
    x_tilde = cyclic_conv(x_up, p)
    return x_tilde
