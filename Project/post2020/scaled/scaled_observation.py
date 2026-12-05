"""Scale the 181 policy inputs using one walk-forward fold's training history."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from market_env import INITIAL_CASH, N_STOCKS, OpenEnv


@dataclass(frozen=True)
class FoldScale:
    market: object
    first_date: int
    last_date: int
    fit_count: int
    mean: np.ndarray
    std: np.ndarray
    share_reference: np.ndarray
    observations: np.ndarray
    sha256: str

    @classmethod
    def fit(cls, market, valid_start):
        # OpenEnv(market, 1, valid_start) makes its last training decision
        # at close valid_start-2. Its terminal observation is never acted on.
        stop = int(valid_start) - 1
        if not 1 <= stop < len(market.dates):
            raise ValueError("Expected a nonempty training history before validation")

        raw = np.concatenate((market.prices, market.indicators), axis=1)
        mean = raw[:stop].mean(axis=0)
        std = raw[:stop].std(axis=0, ddof=0)
        std[std == 0] = 1.0
        share_reference = (INITIAL_CASH / N_STOCKS) / mean[:N_STOCKS]

        # Each row uses that date's own values with fixed training statistics.
        # Cache only a policy-input template. All fills and marks use the market.
        normalized = (raw - mean) / std
        observations = np.zeros_like(market.observations)
        observations[:, 1:31] = normalized[:, :N_STOCKS]
        observations[:, 61:] = normalized[:, N_STOCKS:]
        if not np.isfinite(observations).all() or not np.all(share_reference > 0):
            raise ValueError("Nonfinite observations or invalid reference holdings")

        checksum = sha256()
        for values, dtype in ((market.dates[:stop], '<i4'), (market.tickers, '<i4'),
                              ([INITIAL_CASH], '<f8'), (mean, '<f8'), (std, '<f8'),
                              (share_reference, '<f8')):
            checksum.update(np.asarray(values, dtype=dtype).tobytes(order='C'))
        for array in (mean, std, share_reference, observations):
            array.setflags(write=False)
        return cls(market, int(market.dates[0]), int(market.dates[stop-1]), stop,
                   mean, std, share_reference, observations, checksum.hexdigest())


class ScaledEnv(OpenEnv):
    def __init__(self, market, start, stop, turbulence_threshold=None, previous_state=None, *, scale):
        if scale.market is not market:
            raise ValueError("The observation templates must belong to the active price panel")
        self.scale = scale
        super().__init__(market, start, stop, turbulence_threshold, previous_state)

    def _observation(self):
        obs = self.scale.observations[self.day].copy()
        obs[0] = self.cash / INITIAL_CASH
        obs[31:61] = self.shares / self.scale.share_reference
        return obs
