"""CV: does grouping test passages by prompt + within-group assignment beat argmax?

Per validation fold (unseen prompts) we simulate the hidden test: each model keeps only
a random share of its passages (uneven class mix), prompt_id is hidden, passages are
clustered by topic, and models are assigned inside each cluster.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
from baseline_tfidf import features  # noqa: E402
from prompt_groups import assign_within_groups, cluster_prompts  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"
THRESHOLDS = [0.85, 0.88, 0.90, 0.92]
SCENARIOS = {"full": (1.0, 1.0), "keep40-100%": (0.4, 1.0), "keep20-60%": (0.2, 0.6)}
N_DRAWS = 5


def main():
    tr = pd.read_csv(DATA / "train.csv")
    classes = np.array(sorted(tr.model.unique()))
    y = np.searchsorted(classes, tr.model.values)
    groups = tr.prompt_id.values

    proba = np.zeros((len(tr), len(classes)))
    for a, b in GroupKFold(n_splits=5).split(tr, y, groups):
        Xa, Xb = features(tr.text.iloc[a], tr.text.iloc[b])
        clf = LogisticRegression(C=20, max_iter=3000, class_weight="balanced").fit(Xa, y[a])
        proba[b] = clf.predict_proba(Xb)
    fold_of = np.zeros(len(tr), int)
    for f, (_, b) in enumerate(GroupKFold(n_splits=5).split(tr, y, groups)):
        fold_of[b] = f

    rng = np.random.default_rng(0)
    rows = []
    for scen, (lo, hi) in SCENARIOS.items():
        for draw in range(N_DRAWS if scen != "full" else 1):
            for f in range(5):
                idx = np.flatnonzero(fold_of == f)
                keep_rate = rng.uniform(lo, hi, len(classes))
                idx = idx[rng.random(len(idx)) < keep_rate[y[idx]]]
                yt, P = y[idx], proba[idx]
                r = {"scenario": scen, "draw": draw, "fold": f, "n": len(idx),
                     "argmax": balanced_accuracy_score(yt, P.argmax(1)),
                     "oracle_groups": balanced_accuracy_score(yt, assign_within_groups(P, groups[idx]))}
                texts = tr.text.values[idx].tolist()
                for th in THRESHOLDS:
                    lab = cluster_prompts(texts, th)
                    r[f"clust{th}"] = balanced_accuracy_score(yt, assign_within_groups(P, lab))
                    r[f"ari{th}"] = adjusted_rand_score(groups[idx], lab)
                rows.append(r)
            print(f"{scen} draw {draw} done", flush=True)
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(res.drop(columns=["draw", "fold"]).groupby("scenario", sort=False).mean().round(3).T)


if __name__ == "__main__":
    main()
