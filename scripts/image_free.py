"""Image-free baseline: CatBoost on the tumor component, the question type, the number of scans and the time from the first to the last scan."""
import argparse
import os
import sys

import pandas as pd
import torch
from catboost import CatBoostClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from glitr.labels import COMPONENTS, LABELS

INPUTS = ["component", "question_type", "n_scans", "span"]
NO_SPAN = {"PatientID_0220"}


def table(cohort, feats):
    folds = pd.read_csv(f"configs/folds_{cohort}.csv").set_index("Patient_ID")["fold"].to_dict()
    rows = []
    for r in pd.read_csv(f"configs/gt_{cohort}.csv").itertuples():
        if folds.get(r.Patient_ID, 0) == 0:
            continue
        weeks = torch.load(os.path.join(feats, f"{r.Patient_ID}.pt"), weights_only=True)["time"]
        rows.append((r.Patient_ID, r.Component, r.Question_ID, folds[r.Patient_ID], r.Trend_Direction,
                     COMPONENTS.index(r.Component), int(r.Question_ID > 3), len(weeks), 0.0 if r.Patient_ID in NO_SPAN else float(weeks.max() - weeks.min())))
    return pd.DataFrame(rows, columns=["Patient_ID", "Component", "Question_ID", "fold", "y", *INPUTS])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cohort", choices=["lumiere", "mu"])
    ap.add_argument("feats", help="feature folder of the cohort; only the scan times are read")
    ap.add_argument("out", nargs="?", default="runs")
    a = ap.parse_args()
    t = table(a.cohort, a.feats)
    for seed in (42, 43, 44, 45, 46):
        parts = []
        for k in sorted(t.fold.unique()):
            train, test = t[t.fold != k], t[t.fold == k].copy()
            m = CatBoostClassifier(iterations=400, depth=4, learning_rate=0.05, auto_class_weights="Balanced", loss_function="MultiClass",
                                   random_seed=seed, verbose=False, allow_writing_files=False)
            m.fit(train[INPUTS], train.y)
            prob = pd.DataFrame(m.predict_proba(test[INPUTS]), index=test.index, columns=[f"P_{LABELS[int(c)]}" for c in m.classes_])
            test["GT_Label"], test["Pred_Label"] = test.y.map(LABELS), [LABELS[int(v)] for v in m.predict(test[INPUTS]).ravel()]
            parts.append(test.join(prob.round(6)))
        d = os.path.join(a.out, a.cohort, "image_free", f"s{seed}")
        os.makedirs(d, exist_ok=True)
        pd.concat(parts).sort_values(["Patient_ID", "Component", "Question_ID"]).drop(columns=["fold", "y", *INPUTS]).to_csv(
            os.path.join(d, "oof.csv"), index=False)
    print(f"wrote {a.out}/{a.cohort}/image_free: {len(t)} samples, {t.Patient_ID.nunique()} patients")


if __name__ == "__main__":
    main()
