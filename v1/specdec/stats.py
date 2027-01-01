"""Measurements from decoding. Each one has a single meaning; see the docstrings."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DecodeStats:
    tokens: int = 0
    target_passes: int = 0
    draft_passes: int = 0
    elapsed_s: float = 0.0
    drafted: int = 0
    accepted: int = 0
    # Indexed by draft position. A position is "tested" only if every earlier
    # token in its round was accepted.
    tested_at: list[int] = field(default_factory=list)
    accepted_at: list[int] = field(default_factory=list)
    overlap_at: list[float] = field(default_factory=list)

    def record_round(self, overlaps: list[float], n_accepted: int) -> None:
        k = len(overlaps)
        while len(self.tested_at) < k:
            self.tested_at.append(0)
            self.accepted_at.append(0)
            self.overlap_at.append(0.0)
        self.drafted += k
        self.accepted += n_accepted
        for i in range(min(n_accepted + 1, k)):
            self.tested_at[i] += 1
            self.accepted_at[i] += i < n_accepted
            self.overlap_at[i] += overlaps[i]

    def merge(self, other: "DecodeStats") -> None:
        """Add another run's counts to this one."""
        for name in ("tokens", "target_passes", "draft_passes", "elapsed_s", "drafted", "accepted"):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        for name in ("tested_at", "accepted_at", "overlap_at"):
            a, b = getattr(self, name), getattr(other, name)
            a.extend([0] * (len(b) - len(a)))
            for i, value in enumerate(b):
                a[i] += value

    @property
    def alpha(self) -> float:
        """Per-token acceptance: accepted / tested. Estimates 1 - TV(p, q)."""
        return _ratio(sum(self.accepted_at), sum(self.tested_at))

    @property
    def mean_overlap(self) -> float:
        """Mean 1 - TV(p, q) at the tested positions, computed from p and q directly.

        It has the same expected value as alpha with less noise, so a lasting gap
        between the two means the sampler is wrong.
        """
        return _ratio(sum(self.overlap_at), sum(self.tested_at))

    @property
    def draft_utilization(self) -> float:
        """Accepted / drafted. This is what v0 called "acceptance rate".

        It falls as gamma grows even when alignment is unchanged, so do not use it
        to compare alignment.
        """
        return _ratio(self.accepted, self.drafted)

    @property
    def tokens_per_target_pass(self) -> float:
        """What v0 reported as "speedup". It ignores the cost of the draft model."""
        return _ratio(self.tokens, self.target_passes)

    @property
    def tokens_per_s(self) -> float:
        """Divide by the autoregressive value on the same hardware to get real speedup."""
        return _ratio(self.tokens, self.elapsed_s)


def _ratio(a: float, b: float) -> float:
    return a / b if b else float("nan")
