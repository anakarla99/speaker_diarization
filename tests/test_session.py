"""Clustering tests on simulated embeddings: no audio, no encoder."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from voicereg.extract import SessionEmbeddings
from voicereg.session import cluster_session, owned_seconds, relabel_by_appearance

METHODS = ["agglomerative", "spectral", "kmeans"]


def make_session(sizes: list[int], noise: float = 0.5, seed: int = 0, dim: int = 64,
                 hop: float = 1.5) -> tuple[SessionEmbeddings, np.ndarray]:
    """Windows around one random direction per speaker, in shuffled order."""
    rng = np.random.default_rng(seed)
    voices = rng.standard_normal((len(sizes), dim))
    voices /= np.linalg.norm(voices, axis=1, keepdims=True)
    truth = rng.permutation(np.repeat(np.arange(len(sizes)), sizes))
    x = voices[truth] + noise * rng.standard_normal((len(truth), dim)) / np.sqrt(dim)
    x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
    starts = np.arange(len(x)) * hop
    return SessionEmbeddings("M1-01", x, starts, starts + 3.0, 0.0, "cpu", False), truth


@pytest.mark.parametrize("method", METHODS)
def test_recovers_known_speakers(method):
    s, truth = make_session([40, 25, 15])
    labels, centroids = cluster_session(s, n_speakers=3, method=method)
    assert adjusted_rand_score(truth, labels) == 1
    assert len(centroids) == 3


@pytest.mark.parametrize("sizes", [[60, 60], [200, 30, 25, 20, 15], [200] + [20] * 8, [25] * 12])
def test_estimates_speaker_count(sizes):
    s, truth = make_session(sizes)
    labels, centroids = cluster_session(s)
    assert len(centroids) == len(sizes)
    assert adjusted_rand_score(truth, labels) == 1


@pytest.mark.parametrize("method", ["spectral", "kmeans"])
def test_estimates_speaker_count_with_other_methods(method):
    s, _ = make_session([60, 30, 20])
    assert len(cluster_session(s, method=method)[1]) == 3


def test_larger_estimate_wins(monkeypatch):
    s, _ = make_session([20, 20])
    monkeypatch.setattr("voicereg.session.silhouette_k", lambda *a: 2)
    monkeypatch.setattr("voicereg.session.eigengap_k", lambda *a: 4)
    assert len(cluster_session(s)[1]) == 4


@pytest.mark.parametrize("method", METHODS)
def test_centroid_contents(method):
    s, _ = make_session([30, 20])
    labels, centroids = cluster_session(s, n_speakers=2, method=method)
    for k, c in enumerate(centroids):
        mean = s.embeddings[labels == k].mean(axis=0)
        np.testing.assert_allclose(c.vector, mean / np.linalg.norm(mean), atol=1e-6)
        assert c.n_windows == np.sum(labels == k)
        assert c.session_id == "M1-01"


def test_total_seconds_do_not_double_count_overlap():
    s, _ = make_session([30, 20])
    _, centroids = cluster_session(s, n_speakers=2)
    assert sum(c.total_seconds for c in centroids) == pytest.approx(s.ends[-1] - s.starts[0])


def test_owned_seconds():
    # 3 s windows, 1.5 s hop: overlaps are split at their midpoints.
    np.testing.assert_allclose(owned_seconds([0, 1.5, 3], [3, 4.5, 6]), [2.25, 1.5, 2.25])
    # A gap (silence removed) belongs to nobody: not a multiple of the count.
    np.testing.assert_allclose(owned_seconds([0, 10], [3, 13]), [3, 3])
    np.testing.assert_allclose(owned_seconds([0, 1, 2], [3, 4, 5]).sum(), 5)
    with pytest.raises(ValueError, match="time order"):
        owned_seconds([3, 0], [6, 3])


def test_talk_time_is_not_in_repr():
    s, _ = make_session([5, 5])
    text = repr(cluster_session(s, n_speakers=2)[1][0])
    assert "M1-01" in text and "seconds" not in text and "n_windows" not in text


def test_labels_follow_first_appearance_and_are_deterministic():
    np.testing.assert_array_equal(relabel_by_appearance(np.array([7, 7, 2, 9, 2])), [0, 0, 1, 2, 1])
    s, _ = make_session([20, 20, 20])
    for method in METHODS:
        a, b = (cluster_session(s, method=method)[0] for _ in range(2))
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_very_short_sessions_do_not_crash(n):
    s, _ = make_session([n])
    labels, centroids = cluster_session(s)
    assert len(labels) == n and sum(c.n_windows for c in centroids) == n


def test_bad_arguments():
    s, _ = make_session([5])
    for kwargs in ({"n_speakers": 0}, {"n_speakers": 6}, {"method": "dbscan"}):
        with pytest.raises(ValueError):
            cluster_session(s, **kwargs)
