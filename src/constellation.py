import numpy as np


def qam_constellation(mod: str) -> np.ndarray:
    """
    Build a normalized (unit-power) QAM constellation.
    Supported: 'QPSK', '16QAM', '64QAM'
    Returns complex array of constellation points.
    """
    order_map = {'QPSK': 4, '16QAM': 16, '64QAM': 64}
    if mod not in order_map:
        raise ValueError(f"Unsupported modulation: {mod}")
    M = order_map[mod]

    if mod == 'QPSK':
        angles = np.array([1, 3, 5, 7]) * np.pi / 4
        points = np.exp(1j * angles)
        return points

    K = int(np.sqrt(M))
    vals = np.arange(-(K - 1), K, 2)          
    re, im = np.meshgrid(vals, vals)
    points = (re + 1j * im).flatten().astype(complex)

    avg_power = np.mean(np.abs(points) ** 2)
    points /= np.sqrt(avg_power)
    return points


def draw_symbols(constellation: np.ndarray, N: int) -> np.ndarray:
    idx = np.random.randint(len(constellation), size=N)
    return constellation[idx]


def kurtosis(constellation: np.ndarray) -> float:
    """
    Compute kurtosis κ = E[|s|^4] for a unit-power constellation.
    Paper eq. (54).  Values: QPSK→1, 16-QAM≈1.32, 64-QAM≈1.38.
    """
    return float(np.mean(np.abs(constellation) ** 4))
