"""Baseline: char + word TF-IDF -> linear classifier, CV grouped by prompt_id.

Test prompts never appear in train, so folds must split by prompt_id;
a random split leaks topic and overstates the score.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC

DATA = Path(__file__).resolve().parents[1] / "data"


def features(tr_text, va_text):
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), min_df=2,
                           sublinear_tf=True, lowercase=False, max_features=300_000)
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                           sublinear_tf=True, lowercase=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]")
    Xtr = hstack([char.fit_transform(tr_text), word.fit_transform(tr_text)]).tocsr()
    Xva = hstack([char.transform(va_text), word.transform(va_text)]).tocsr()
    return Xtr, Xva


def main():
    tr = pd.read_csv(DATA / "train.csv")
    y, groups = tr.model.values, tr.prompt_id.values
    models = {
        "linsvc": lambda: LinearSVC(C=0.5, class_weight="balanced"),
        "logreg": lambda: LogisticRegression(C=20, max_iter=3000, class_weight="balanced"),
    }
    oof = {k: np.empty(len(tr), dtype=object) for k in models}
    for fold, (a, b) in enumerate(GroupKFold(n_splits=5).split(tr, y, groups)):
        Xa, Xb = features(tr.text.iloc[a], tr.text.iloc[b])
        for k, make in models.items():
            oof[k][b] = make().fit(Xa, y[a]).predict(Xb)
            print(f"fold {fold} {k}: {balanced_accuracy_score(y[b], oof[k][b]):.4f}", flush=True)
    for k in models:
        print(f"CV {k}: {balanced_accuracy_score(y, oof[k]):.4f}")
        per = pd.Series(oof[k] == y).groupby(y).mean().sort_values()
        print(per.round(3).to_string())
    pd.DataFrame({"id": tr.id, "model": y, **{f"pred_{k}": v for k, v in oof.items()}}).to_csv(
        Path(__file__).resolve().parents[1] / "oof_baseline.csv", index=False)


if __name__ == "__main__":
    sys.exit(main())
