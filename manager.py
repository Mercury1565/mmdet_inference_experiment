from __future__ import annotations
from dataclasses import dataclass
import numpy as np


# ── fused geometry pass ──────────────────────────────────────────────────────

def _sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    All-pairs squared distances via ||a-b||² = ||a||² + ||b||² − 2a·b.
    """
    d2 = (A * A).sum(axis=1)[:, None] + (B * B).sum(axis=1)[None, :] \
        - 2.0 * (A @ B.T)
    np.maximum(d2, 0.0, out=d2)
    return d2

def _cell_stats(P: np.ndarray, S: np.ndarray, chunk: int = 4096):
    """
    One chunked sweep of point-to-sample distances, returning everything the
    classifier *and* the snap step need:

        occupancy[m]  — cloud points whose nearest sample is m (Voronoi count)
        faith[m]      — distance from sample m to its nearest cloud point
        snap_idx[m]   — index (into P) of that nearest cloud point
    """
    P = np.ascontiguousarray(P, dtype=np.float32)
    S = np.ascontiguousarray(S, dtype=np.float32)
    N, M = P.shape[0], S.shape[0]

    occupancy = np.zeros(M, dtype=np.int64)
    faith_sq = np.full(M, np.inf, dtype=np.float32)
    snap_idx = np.zeros(M, dtype=np.int64)

    for lo in range(0, N, chunk):
        d2 = _sqdist(P[lo : lo + chunk], S)
        occupancy += np.bincount(d2.argmin(axis=1), minlength=M)

        col_min = d2.min(axis=0)
        closer = col_min < faith_sq
        faith_sq[closer] = col_min[closer]
        snap_idx[closer] = d2.argmin(axis=0)[closer] + lo

    return occupancy, np.sqrt(faith_sq), snap_idx


def _median_nn_spacing(S: np.ndarray) -> float:
    """
    Median nearest-neighbour distance among the samples — the length scale
    the data-adaptive thresholds are expressed in (mirrors the Torch demos).
    """
    if S.shape[0] < 2:
        return 0.0
    S = np.ascontiguousarray(S, dtype=np.float32)
    d2 = _sqdist(S, S)
    np.fill_diagonal(d2, np.inf)
    return float(np.median(np.sqrt(d2.min(axis=1))))


def _thin_redundant(S: np.ndarray, keep: np.ndarray, occupancy: np.ndarray,
                    separation_min: float) -> np.ndarray:
    """
    Greedily drop the lesser of any too-close pair of kept samples.
    """
    S = np.ascontiguousarray(S, dtype=np.float32)
    d2 = _sqdist(S, S)
    np.fill_diagonal(d2, np.inf)
    sep_sq = separation_min * separation_min
    for i in np.argsort(occupancy, kind="stable"):
        if not keep[i]:
            continue
        close = (d2[i] < sep_sq) & keep
        close[i] = False
        if close.any():
            keep[i] = False
    return keep


# ── reference refill (what the CUDA op does, in NumPy) ───────────────────────

def fps_refill(P: np.ndarray, seed_idx: np.ndarray, num_samples: int,
               chunk: int = 4096) -> np.ndarray:
    """Greedy FPS over ``P`` continued from already-selected ``seed_idx``.

    NumPy reference of ``farthest_point_sample_with_preidx``: seeds the
    min-distance field with ``P[seed_idx]``, then repeatedly picks the cloud
    point farthest from everything selected so far. Returns ``num_samples``
    indices into ``P``, seeds first. Used by the standalone/study path and by
    tests; in the TF integration the CUDA op performs this step in-graph.
    """
    P = np.ascontiguousarray(P, dtype=np.float32)
    N = P.shape[0]
    seed_idx = np.asarray(seed_idx, dtype=np.int64).ravel()
    if seed_idx.size == 0:
        raise ValueError("fps_refill needs at least one seed (cold start feeds "
                         "one random index — see module docstring).")
    if num_samples > N:
        raise ValueError(f"num_samples ({num_samples}) must be <= N ({N}).")

    have = min(seed_idx.size, num_samples)
    out = np.empty(num_samples, dtype=np.int64)
    out[:have] = seed_idx[:have]
    if have == num_samples:
        return out

    seeds = P[out[:have]]
    min_dist = np.empty(N, dtype=np.float32)
    for lo in range(0, N, chunk):
        min_dist[lo : lo + chunk] = np.sqrt(
            _sqdist(P[lo : lo + chunk], seeds).min(axis=1))

    while have < num_samples:
        j = int(min_dist.argmax())
        out[have] = j
        np.minimum(min_dist, np.linalg.norm(P - P[j], axis=1), out=min_dist)
        have += 1
    return out


# ── the manager ──────────────────────────────────────────────────────────────

@dataclass
class StepResult:
    """What one call to :meth:`WarmStartManager.step` decided.

    preidx          indices into the current cloud to feed the ``preidx``
                    placeholder (survivors snapped; a single random index when
                    ``cold``)
    cold            True when this frame runs as a from-scratch FPS
    reason          'warm' | 'first-frame' | 'budget-fallback' | 'reset'
                    | 'seed-deficit' (fixed-K mode only: fewer than K unique
                    survivors, so the graph's cold branch must run)
    n_carried       size of the carried sample set (0 on first frame)
    n_kept          survivors of the validity tests (before snap-dedup)
    n_dropped       carried samples discarded (vanished / stale / redundant)
    n_snap_merged   survivors lost to snap collisions — two survivors whose
                    nearest new-frame points coincide become one seed; the
                    in-graph refill makes up the difference
    median_spacing  the frame's adaptive length scale (metres)
    """

    preidx: np.ndarray
    cold: bool
    reason: str
    n_carried: int
    n_kept: int
    n_dropped: int
    n_snap_merged: int
    median_spacing: float

    @property
    def kept_fraction(self) -> float:
        return self.n_kept / self.n_carried if self.n_carried else 0.0


class WarmStartManager:
    """
    Carries layer-1 D-FPS samples across frames of a LiDAR sequence.
    """

    def __init__(self, num_samples: int, min_occupancy: int = 1,
                 stale_factor: float = 2.0, separation_factor: float = 0.5,
                 min_kept_fraction: float = 0.25, seed_count: int | None = None,
                 seed: int | None = None):
        if num_samples < 1:
            raise ValueError("num_samples must be >= 1")
        if seed_count is not None and not (0 < seed_count < num_samples):
            raise ValueError("seed_count must lie in (0, num_samples)")
        self.num_samples = num_samples
        self.min_occupancy = min_occupancy
        self.stale_factor = stale_factor
        self.separation_factor = separation_factor
        self.min_kept_fraction = min_kept_fraction
        self.seed_count = seed_count
        self._rng = np.random.default_rng(seed)
        self._S_prev: np.ndarray | None = None
        self._pending_reason = "first-frame"

    # ── state control ────────────────────────────────────────────────────────

    def reset(self) -> None:
        """Forget the carried samples (call at a sequence/drive boundary)."""
        self._S_prev = None
        self._pending_reason = "reset"

    @property
    def carrying(self) -> bool:
        return self._S_prev is not None

    # ── the per-frame decision ───────────────────────────────────────────────

    def step(self, P: np.ndarray, transform: np.ndarray | None = None) -> StepResult:
        """
        Classify the carried samples against cloud ``P`` ((N, dims) float)
        and return the ``preidx`` seeds for this frame.
        """
        P = np.asarray(P, dtype=np.float32)
        if P.ndim != 2:
            raise ValueError(f"P must be (N, dims), got {P.shape}")
        if P.shape[0] < self.num_samples:
            raise ValueError(f"cloud has {P.shape[0]} points < num_samples "
                             f"({self.num_samples})")

        if self._S_prev is None:
            return self._cold(P, self._pending_reason)

        S = self._S_prev
        if transform is not None:
            d = S.shape[1]  # homogeneous (d+1, d+1); dim-agnostic like the engine
            R = np.asarray(transform[:d, :d], dtype=np.float32)
            t = np.asarray(transform[:d, d], dtype=np.float32)
            S = S @ R.T + t

        spacing = _median_nn_spacing(S)
        occupancy, faith, snap_idx = _cell_stats(P, S)

        keep = occupancy >= self.min_occupancy
        if self.stale_factor > 0 and spacing > 0:
            keep &= faith <= self.stale_factor * spacing
        if self.separation_factor > 0 and spacing > 0 and S.shape[0] > 1:
            keep = _thin_redundant(S, keep, occupancy, self.separation_factor * spacing)

        n_kept = int(keep.sum())
        n_carried = S.shape[0]
        if n_carried and n_kept / n_carried < self.min_kept_fraction:
            return self._cold(P, "budget-fallback", n_carried=n_carried,
                              n_kept=n_kept)

        # Two survivors can share a nearest new-frame point; duplicate seeds
        # would waste sample budget, so merge them and let the refill recover.
        if self.seed_count is None:
            preidx = np.unique(snap_idx[keep])
            n_merged = n_kept - preidx.size
        else:
            # Fixed-K mode: rank survivors by cell occupancy (most load-bearing
            # first), dedupe snap collisions keeping the best-ranked, cut to K.
            order = np.argsort(-occupancy[keep], kind="stable")
            snapped = snap_idx[keep][order]
            _, first_pos = np.unique(snapped, return_index=True)
            uniq = snapped[np.sort(first_pos)]
            n_merged = n_kept - uniq.size
            if uniq.size < self.seed_count:
                return self._cold(P, "seed-deficit", n_carried=n_carried,
                                  n_kept=n_kept)
            preidx = uniq[: self.seed_count]
        return StepResult(
            preidx=preidx, cold=False, reason="warm",
            n_carried=n_carried, n_kept=n_kept, n_dropped=n_carried - n_kept,
            n_snap_merged=n_merged, median_spacing=spacing,
        )

    def commit(self, S_new: np.ndarray) -> None:
        """
        Store this frame's final sample *positions* ((M, dims)) as next frame's
        carry. In the TF path these are ``P[fps_idx]`` gathered after the
        in-graph refill; :meth:`resample` calls this automatically.
        """
        S_new = np.asarray(S_new, dtype=np.float32)
        if S_new.ndim != 2 or S_new.shape[0] != self.num_samples:
            raise ValueError(f"expected ({self.num_samples}, dims) sample "
                             f"positions, got {S_new.shape}")
        self._S_prev = S_new.copy()

    def _cold(self, P: np.ndarray, reason: str, n_carried: int = 0,
              n_kept: int = 0) -> StepResult:
        first = np.array([self._rng.integers(P.shape[0])], dtype=np.int64)
        return StepResult(
            preidx=first, cold=True, reason=reason,
            n_carried=n_carried, n_kept=n_kept,
            n_dropped=n_carried - n_kept, n_snap_merged=0,
            median_spacing=0.0,
        )

    # ── standalone mode (no TF): step + reference refill + commit ────────────

    def resample(self, P: np.ndarray, transform: np.ndarray | None = None):
        """Full host-side frame: returns ``(S, idx, step_result)`` where
        ``idx`` are ``num_samples`` indices into ``P`` and ``S = P[idx]``.
        Byte-for-byte the pipeline the TF graph runs, with :func:`fps_refill`
        standing in for the CUDA op — used by the Phase A study and the tests.
        """
        res = self.step(P, transform=transform)
        idx = fps_refill(P, res.preidx, self.num_samples)
        S = np.asarray(P, dtype=np.float32)[idx]
        self.commit(S)
        return S, idx, res
