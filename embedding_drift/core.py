"""Detect drift between two sets of embeddings.

Typical use: the embeddings of the documents (or past queries) your RAG index
was tuned on are the *baseline*; this week's user queries are the *current*
set. If the current set has moved, retrieval quality usually drops before
anyone notices.

Reported numbers:

- centroid_distance  1 - cosine(mean(baseline), mean(current))
- mmd2               squared Maximum Mean Discrepancy with an RBF kernel
                     (unbiased estimate, median-distance bandwidth)
- p_value            permutation test for mmd2 (seeded, repeatable)
- novel              current vectors whose best cosine to any baseline
                     vector is under ``novel_threshold`` (out-of-domain items)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

Vector = Sequence[float]


@dataclass
class Item:
    id: str
    vector: List[float]
    text: Optional[str] = None

    @classmethod
    def from_dict(cls, d: dict) -> "Item":
        if "id" not in d or "vector" not in d:
            raise ValueError("each line needs 'id' and 'vector'")
        vec = [float(x) for x in d["vector"]]
        if not vec:
            raise ValueError(f"item {d['id']!r} has an empty vector")
        return cls(id=str(d["id"]), vector=vec, text=d.get("text"))


@dataclass
class DriftReport:
    n_baseline: int
    n_current: int
    centroid_distance: float
    mmd2: float
    p_value: float
    bandwidth: float
    novel: List[Tuple[str, float, Optional[str]]] = field(default_factory=list)
    novel_rate: float = 0.0
    alpha: float = 0.05

    @property
    def drifted(self) -> bool:
        return self.p_value < self.alpha

    def to_dict(self) -> dict:
        return {
            "n_baseline": self.n_baseline,
            "n_current": self.n_current,
            "centroid_distance": round(self.centroid_distance, 6),
            "mmd2": round(self.mmd2, 6),
            "p_value": round(self.p_value, 4),
            "bandwidth": round(self.bandwidth, 6),
            "drifted": self.drifted,
            "alpha": self.alpha,
            "novel_rate": round(self.novel_rate, 4),
            "novel": [{"id": i, "best_cosine": round(s, 4), "text": t} for i, s, t in self.novel],
        }


def _dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(a: Vector) -> float:
    return math.sqrt(_dot(a, a))


def cosine(a: Vector, b: Vector) -> float:
    na, nb = _norm(a), _norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return _dot(a, b) / (na * nb)


def normalize(a: Vector) -> List[float]:
    n = _norm(a)
    return [x / n for x in a] if n else list(a)


def centroid(vectors: Sequence[Vector]) -> List[float]:
    dim = len(vectors[0])
    out = [0.0] * dim
    for v in vectors:
        for i, x in enumerate(v):
            out[i] += x
    return [x / len(vectors) for x in out]


def _sq_dist(a: Vector, b: Vector) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


def median_bandwidth(sq: List[List[float]]) -> float:
    """Median of the pairwise distances (a standard RBF bandwidth choice)."""
    vals = sorted(math.sqrt(sq[i][j]) for i in range(len(sq)) for j in range(i + 1, len(sq)))
    vals = [v for v in vals if v > 0]
    if not vals:
        return 1.0
    mid = len(vals) // 2
    return vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2


def _mmd2_from_kernel(K: List[List[float]], idx_x: Sequence[int], idx_y: Sequence[int]) -> float:
    """Unbiased MMD^2 for the rows/cols idx_x vs idx_y of a full kernel matrix."""
    m, n = len(idx_x), len(idx_y)
    sxx = sum(K[i][j] for i in idx_x for j in idx_x if i != j) / (m * (m - 1))
    syy = sum(K[i][j] for i in idx_y for j in idx_y if i != j) / (n * (n - 1))
    sxy = sum(K[i][j] for i in idx_x for j in idx_y) / (m * n)
    return sxx + syy - 2 * sxy


def mmd_test(
    baseline: Sequence[Vector],
    current: Sequence[Vector],
    n_permutations: int = 200,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Return (mmd2, p_value, bandwidth). Vectors should already be normalized."""
    if len(baseline) < 2 or len(current) < 2:
        raise ValueError("need at least 2 vectors on each side")
    allv = list(baseline) + list(current)
    N = len(allv)
    sq = [[0.0] * N for _ in range(N)]
    for i in range(N):
        for j in range(i + 1, N):
            d = _sq_dist(allv[i], allv[j])
            sq[i][j] = sq[j][i] = d
    bw = median_bandwidth(sq)
    gamma = 1.0 / (2 * bw * bw)
    K = [[math.exp(-gamma * sq[i][j]) for j in range(N)] for i in range(N)]

    m = len(baseline)
    idx = list(range(N))
    observed = _mmd2_from_kernel(K, idx[:m], idx[m:])

    rng = random.Random(seed)
    hits = 0
    for _ in range(n_permutations):
        rng.shuffle(idx)
        if _mmd2_from_kernel(K, idx[:m], idx[m:]) >= observed:
            hits += 1
    p = (hits + 1) / (n_permutations + 1)
    return observed, p, bw


def _subsample(items: List[int], k: Optional[int], rng: random.Random) -> List[int]:
    if k is None or len(items) <= k:
        return items
    return rng.sample(items, k)


def compare(
    baseline: Sequence[Item],
    current: Sequence[Item],
    n_permutations: int = 200,
    alpha: float = 0.05,
    novel_threshold: float = 0.5,
    max_items: Optional[int] = 300,
    top_novel: int = 10,
    seed: int = 0,
) -> DriftReport:
    """Compare a current set of embeddings against a baseline set."""
    base, cur = list(baseline), list(current)
    if not base or not cur:
        raise ValueError("both sets need at least one item")
    dims = {len(i.vector) for i in base + cur}
    if len(dims) != 1:
        raise ValueError(f"all vectors must have the same dimension, found {sorted(dims)}")

    rng = random.Random(seed)
    base_n = [normalize(i.vector) for i in base]
    cur_n = [normalize(i.vector) for i in cur]

    cdist = 1.0 - cosine(centroid(base_n), centroid(cur_n))

    # novelty uses every item, not the subsample
    scored = []
    for item, v in zip(cur, cur_n):
        best = max(_dot(v, b) for b in base_n)
        scored.append((item.id, best, item.text))
    novel_all = [s for s in scored if s[1] < novel_threshold]
    novel_all.sort(key=lambda s: (s[1], s[0]))

    sb = _subsample(list(range(len(base))), max_items, rng)
    sc = _subsample(list(range(len(cur))), max_items, rng)
    mmd2, p, bw = mmd_test([base_n[i] for i in sb], [cur_n[i] for i in sc], n_permutations, seed)

    return DriftReport(
        n_baseline=len(base),
        n_current=len(cur),
        centroid_distance=cdist,
        mmd2=mmd2,
        p_value=p,
        bandwidth=bw,
        novel=novel_all[:top_novel],
        novel_rate=len(novel_all) / len(cur),
        alpha=alpha,
    )


def format_report(r: DriftReport) -> str:
    verdict = "DRIFT" if r.drifted else "no drift"
    lines = [
        f"baseline: {r.n_baseline} vectors, current: {r.n_current} vectors",
        f"centroid distance : {r.centroid_distance:.4f}  (1 - cosine of the means)",
        f"MMD^2 (RBF)       : {r.mmd2:.5f}  (bandwidth {r.bandwidth:.4f})",
        f"permutation p     : {r.p_value:.4f}  -> {verdict} at alpha={r.alpha}",
        f"novel items       : {r.novel_rate:.1%} of current have best cosine to baseline under the threshold",
    ]
    if r.novel:
        lines.append("most novel:")
        for i, s, t in r.novel:
            lines.append(f"  {s:+.3f}  {i}" + (f"  {t}" if t else ""))
    return "\n".join(lines)
