"""Source-level aggregation: turn per-sample flags into a calibrated per-contributor risk.

For each attack class the detector's own false-alarm rate is measured on the trusted reference set
(``k0`` of ``n0``). Its Jeffreys 95% upper bound ``p0u`` is the honest baseline, and the tolerance is
``tau = max(2 * p0u, p0u + margin)``. A contributor with ``k`` of ``n`` samples flagged gets the
posterior ``Beta(1 + k, 1 + n - k)`` for its true rate:

* QUARANTINE when the posterior 5% quantile is above ``tau`` (confidently above baseline);
* REVIEW when ``P(rate > tau) > 0.5``;
* ACCEPT otherwise.

``risk = P(rate > tau)``: the posterior probability that the source exceeds the honest tolerance.
"""
from __future__ import annotations

from dataclasses import dataclass

from scipy.stats import beta

from kavach.schema import Disposition

DEFAULT_MARGIN = 0.02
ASSUMED_BASELINE = 0.01  # used only when no trusted reference set is available (stated as an assumption)


@dataclass
class Baseline:
    k: int
    n: int
    assumed: bool = False

    @property
    def upper(self) -> float:
        if self.n <= 0:
            return ASSUMED_BASELINE
        return float(beta(self.k + 0.5, self.n - self.k + 0.5).ppf(0.95))

    def tolerance(self, margin: float = DEFAULT_MARGIN) -> float:
        return max(2 * self.upper, self.upper + margin)


def source_rate(k: int, n: int, base: Baseline, margin: float = DEFAULT_MARGIN) -> dict:
    tau = base.tolerance(margin)
    post = beta(1 + k, 1 + max(n - k, 0))
    lo, hi = float(post.ppf(0.05)), float(post.ppf(0.95))
    p = float(post.sf(tau))
    if lo > tau:
        disp = Disposition.QUARANTINE
    elif p > 0.5:
        disp = Disposition.REVIEW
    else:
        disp = Disposition.ACCEPT
    return {"flagged": k, "samples": n, "rate": round(k / n, 4) if n else 0.0,
            "credible_interval_90": [round(lo, 4), round(hi, 4)],
            "baseline": {"flagged": base.k, "samples": base.n, "upper_95": round(base.upper, 4),
                         "assumed": base.assumed},
            "tolerance": round(tau, 4), "p_exceeds_tolerance": round(p, 4), "disposition": disp.value}
