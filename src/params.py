from dataclasses import dataclass, field
from typing import List


@dataclass
class Params:
    N: int = 128          # number of symbols per block
    L: int = 10           # oversampling factor (must be > 1)
    alpha: float = 0.35   # RRC roll-off factor
    mod: str = '16QAM'    # constellation: 'QPSK','16QAM','64QAM'
    M_list: List[int] = field(default_factory=lambda: [1, 100, 1000])
    n_trials: int = 200   # Monte Carlo repetitions for estimating E[|R|^2]
    rrc_span: int = 10    # RRC filter half-span in symbols

    @property
    def LN(self) -> int:
        return self.N * self.L
