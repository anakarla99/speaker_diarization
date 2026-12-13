"""Within-session clustering -> centroids.

Labels are anonymous: 0, 1, 2, ... in order of first appearance in the
session. They say nothing about identity and are not comparable between
sessions; that is the registry's job.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal, get_args

import numpy as np
from scipy.linalg import eigh
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.metrics import silhouette_score

from voicereg.extract import SessionEmbeddings, l2_normalise

log = logging.getLogger(__name__)

Method = Literal["agglomerative", "spectral", "kmeans"]

MIN_SPEAKERS = 2
MAX_SPEAKERS = 12
# Neighbours kept per window in the affinity graph. With the full matrix a
# dominant speaker swamps the eigengap and it reports 2-3 voices whatever
# the truth; in simulated lectures 10 recovered minority speakers best.
AFFINITY_NEIGHBOURS = 10
SEED = 0


@dataclass(frozen=True, eq=False)
class Centroid:
    """One anonymous voice in one session. Talk-time is internal (roles.py)
    and must never be an output, so it is left out of the repr."""

    vector: np.ndarray = field(repr=False)  # unit-norm mean of its windows
    n_windows: int = field(repr=False)
    total_seconds: float = field(repr=False)
    session_id: str


# --------------------------------------------------------------------------
# Similarity
# --------------------------------------------------------------------------


def cosine_distances(x: np.ndarray) -> np.ndarray:
    """Pairwise cosine distance of unit vectors, with an exact zero diagonal."""
    d = np.clip(1.0 - x @ x.T, 0.0, 2.0)
    np.fill_diagonal(d, 0.0)
    return d


def affinity_matrix(distances: np.ndarray, n_neighbours: int = AFFINITY_NEIGHBOURS) -> np.ndarray:
    """Symmetric graph of cosine similarities, negatives set to 0, keeping
    each window's `n_neighbours` most similar windows."""
    a = np.clip(1.0 - distances, 0.0, None)
    np.fill_diagonal(a, 0.0)
    n = len(a)
    if n_neighbours < n - 1:
        threshold = np.partition(a, n - n_neighbours, axis=1)[:, n - n_neighbours, None]
        a = np.where(a >= threshold, a, 0.0)
    return (a + a.T) / 2


# --------------------------------------------------------------------------
# Clustering
# --------------------------------------------------------------------------


def assign_labels(x: np.ndarray, distances: np.ndarray, k: int, method: Method) -> np.ndarray:
    """Cluster the rows of `x` (unit vectors) into `k` groups."""
    if k == 1:
        return np.zeros(len(x), dtype=int)
    if method == "agglomerative":
        model = AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average")
        return model.fit_predict(distances)
    if method == "spectral":
        model = SpectralClustering(n_clusters=k, affinity="precomputed", random_state=SEED)
        return model.fit_predict(affinity_matrix(distances))
    if method == "kmeans":
        # On unit vectors squared Euclidean distance is 2 x cosine distance,
        # so plain k-means already groups by cosine.
        return KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(x)
    raise ValueError(f"unknown method {method!r}; use one of {get_args(Method)}")


def relabel_by_appearance(labels: np.ndarray) -> np.ndarray:
    """Renumber labels 0, 1, 2, ... in order of first appearance."""
    _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    rank = np.empty(len(first), dtype=int)
    rank[np.argsort(first)] = np.arange(len(first))
    return rank[inverse]


# --------------------------------------------------------------------------
# Number of speakers
# --------------------------------------------------------------------------


def silhouette_k(x: np.ndarray, distances: np.ndarray, method: Method, k_max: int) -> int:
    """The k in MIN_SPEAKERS..k_max with the best cosine silhouette."""
    scores: dict[int, float] = {}
    for k in range(MIN_SPEAKERS, k_max + 1):
        labels = assign_labels(x, distances, k, method)
        if 2 <= len(np.unique(labels)) < len(x):
            scores[k] = silhouette_score(distances, labels, metric="precomputed")
    return max(scores, key=scores.__getitem__) if scores else 1


def eigengap_k(distances: np.ndarray, k_max: int) -> int:
    """The k in MIN_SPEAKERS..k_max with the largest gap between the k-th and
    (k+1)-th smallest eigenvalues of the normalised graph Laplacian."""
    a = affinity_matrix(distances)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(a.sum(axis=1), 1e-12))
    laplacian = np.eye(len(a)) - inv_sqrt[:, None] * a * inv_sqrt[None, :]
    eigenvalues = eigh(laplacian, eigvals_only=True, subset_by_index=[0, k_max])
    gaps = np.diff(eigenvalues)  # gaps[i] separates k = i + 1 from k = i + 2
    return int(np.argmax(gaps[MIN_SPEAKERS - 1:])) + MIN_SPEAKERS


def estimate_n_speakers(x: np.ndarray, distances: np.ndarray, method: Method) -> int:
    """Larger of the silhouette and eigengap estimates.

    Both tend to miss people who speak little. Guessing too low merges two
    people (a collision, fatal); guessing too high splits one person
    (fragmentation, which the registry can repair). So ties go high.

    Neither can report a single speaker: the search starts at 2.
    """
    k_max = min(MAX_SPEAKERS, len(x) - 1)
    if k_max < MIN_SPEAKERS:
        return 1
    by_silhouette = silhouette_k(x, distances, method, k_max)
    by_eigengap = eigengap_k(distances, k_max)
    if by_silhouette != by_eigengap:
        log.info("speaker count: silhouette=%d, eigengap=%d; using the larger",
                 by_silhouette, by_eigengap)
    return max(by_silhouette, by_eigengap)


# --------------------------------------------------------------------------
# Talk-time and centroids
# --------------------------------------------------------------------------


def owned_spans(starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(starts, ends) of the part of the session attributed to each window.

    Consecutive windows overlap, so summing their lengths would count most
    of the audio twice. Shared time is split at the midpoint of the overlap
    instead: the spans cover exactly the time covered by the windows, once,
    and a gap between windows belongs to nobody. Needs windows in time order.
    """
    starts, ends = np.asarray(starts, dtype=float), np.asarray(ends, dtype=float)
    if np.any(ends <= starts) or np.any(np.diff(starts) <= 0) or np.any(np.diff(ends) <= 0):
        raise ValueError("windows must have positive length and be in time order")
    midpoints = (ends[:-1] + starts[1:]) / 2
    left, right = starts.copy(), ends.copy()
    left[1:] = np.maximum(starts[1:], midpoints)
    right[:-1] = np.minimum(ends[:-1], midpoints)
    return left, right


def uninterrupted_runs(rows: np.ndarray, starts: np.ndarray) -> list[np.ndarray]:
    """Split the sorted window indices `rows` where the turn is interrupted:
    by a window of another voice, or by windows dropped as not speech, which
    leave a jump in `starts` (those of the whole session) but no index gap."""
    if len(rows) < 2:
        return [rows]
    hop = np.diff(starts).min()
    broken = (np.diff(rows) > 1) | (np.diff(starts[rows]) > 1.5 * hop)
    return np.split(rows, np.flatnonzero(broken) + 1)


def owned_seconds(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Length of each window's owned span."""
    left, right = owned_spans(starts, ends)
    return right - left


def build_centroids(session: SessionEmbeddings, x: np.ndarray, labels: np.ndarray) -> list[Centroid]:
    seconds = owned_seconds(session.starts, session.ends)
    return [
        Centroid(
            vector=l2_normalise(x[labels == k].mean(axis=0, keepdims=True))[0],
            n_windows=int(np.sum(labels == k)),
            total_seconds=float(seconds[labels == k].sum()),
            session_id=session.session_id,
        )
        for k in range(labels.max() + 1)
    ]


def cluster_session(
    embeddings: SessionEmbeddings,
    n_speakers: int | None = None,
    method: Method = "agglomerative",
) -> tuple[np.ndarray, list[Centroid]]:
    """Group one session's windows into anonymous voices.

    Returns (labels, centroids): one label per window, and `centroids[k]`
    describing label k. `n_speakers=None` estimates the count.
    """
    if method not in get_args(Method):
        raise ValueError(f"unknown method {method!r}; use one of {get_args(Method)}")
    n = len(embeddings.embeddings)
    if n == 0 or len(embeddings.starts) != n or len(embeddings.ends) != n:
        raise ValueError("need at least one window, each with a start and end time")
    if n_speakers is not None and not 1 <= n_speakers <= n:
        raise ValueError(f"n_speakers must be between 1 and {n}, got {n_speakers}")

    x = l2_normalise(embeddings.embeddings)
    distances = cosine_distances(x.astype(np.float64))
    k = n_speakers if n_speakers is not None else estimate_n_speakers(x, distances, method)
    labels = relabel_by_appearance(assign_labels(x, distances, k, method))
    return labels, build_centroids(embeddings, x, labels)
