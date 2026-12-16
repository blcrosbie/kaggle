"""Recover prompt groups from unlabeled passages and assign models within each group.

Each model answers a given prompt at most once, so once passages are grouped by prompt
the 18-way prediction becomes an assignment problem inside each group.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer


def topic_vectors(texts, fit_texts=None):
    """L2-normalised TF-IDF on content words: captures topic, ignores style."""
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=1,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b", lowercase=True)
    vec.fit(fit_texts if fit_texts is not None else texts)
    return vec.transform(texts)


def cluster_prompts(texts, threshold=0.85, linkage="average"):
    """Agglomerative clustering on cosine distance; threshold is a distance cut."""
    X = topic_vectors(texts)
    D = np.clip(1.0 - (X @ X.T).toarray(), 0.0, 2.0)  # rows are L2-normalised: cosine distance
    cl = AgglomerativeClustering(n_clusters=None, distance_threshold=threshold,
                                 metric="precomputed", linkage=linkage)
    return cl.fit_predict(D)


def assign_within_groups(proba, groups, eps=1e-9):
    """Hungarian assignment per group: maximise sum of log-probs, each model used
    at most ceil(n/K) times in a group (allows over-merged clusters)."""
    n, K = proba.shape
    logp = np.log(proba + eps)
    out = proba.argmax(1).copy()
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        if len(idx) == 1:
            continue
        reps = int(np.ceil(len(idx) / K))
        cost = -np.tile(logp[idx], (1, reps))        # columns: model k repeated reps times
        rows, cols = linear_sum_assignment(cost)
        out[idx[rows]] = cols % K
    return out
