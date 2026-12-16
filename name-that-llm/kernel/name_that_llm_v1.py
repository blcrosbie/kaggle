"""Name That LLM - v1: TF-IDF + logistic regression, then prompt-group assignment.

1. Train char+word TF-IDF logistic regression on all of train.csv.
2. Cluster test passages by topic (content-word TF-IDF, average-linkage cosine, cut 0.90)
   to recover the prompts they were written for.
3. Inside each cluster, assign models with the Hungarian algorithm so a model is used at
   most once per prompt (ceil(n/18) times if a cluster merged several prompts).

Grouped 5-fold CV (unseen prompts): 0.344 argmax -> ~0.37-0.44 depending on how complete
each prompt's set of 18 answers is in the test set.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import hstack
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

KAGGLE_DIR = Path("/kaggle/input/competitions/name-that-llm")
DATA = KAGGLE_DIR if KAGGLE_DIR.exists() else Path(os.environ.get("NTL_DATA", "data"))
CLUSTER_THRESHOLD = 0.90


def style_features(train_text, test_text):
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), min_df=2,
                           sublinear_tf=True, lowercase=False, max_features=300_000)
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                           lowercase=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]")
    Xtr = hstack([char.fit_transform(train_text), word.fit_transform(train_text)]).tocsr()
    Xte = hstack([char.transform(test_text), word.transform(test_text)]).tocsr()
    return Xtr, Xte


def cluster_prompts(texts, threshold=CLUSTER_THRESHOLD):
    if len(texts) < 2:
        return np.zeros(len(texts), int)
    X = TfidfVectorizer(stop_words="english", sublinear_tf=True,
                        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b").fit_transform(texts)
    D = np.clip(1.0 - (X @ X.T).toarray(), 0.0, 2.0)  # rows are L2-normalised: cosine distance
    return AgglomerativeClustering(n_clusters=None, distance_threshold=threshold,
                                   metric="precomputed", linkage="average").fit_predict(D)


def assign_within_groups(proba, groups, eps=1e-9):
    K = proba.shape[1]
    logp = np.log(proba + eps)
    out = proba.argmax(1).copy()
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        if len(idx) < 2:
            continue
        reps = int(np.ceil(len(idx) / K))
        rows, cols = linear_sum_assignment(-np.tile(logp[idx], (1, reps)))
        out[idx[rows]] = cols % K
    return out


def main():
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    classes = np.array(sorted(train.model.unique()))
    assert len(classes) == 18, classes

    Xtr, Xte = style_features(train.text, test.text)
    clf = LogisticRegression(C=20, max_iter=3000, class_weight="balanced")
    clf.fit(Xtr, np.searchsorted(classes, train.model.values))
    proba = clf.predict_proba(Xte)

    groups = cluster_prompts(test.text.tolist())
    pred = classes[assign_within_groups(proba, groups)]
    print(f"test={len(test)} clusters={groups.max() + 1} "
          f"argmax-changed={(pred != classes[proba.argmax(1)]).mean():.1%}")

    sub = pd.DataFrame({"id": test["id"].astype(str), "model": pred})
    assert sub.id.is_unique and sub.model.notna().all() and sub.model.isin(classes).all()
    sub.to_parquet("submission.parquet", index=False)
    print(sub.head())


if __name__ == "__main__":
    main()
