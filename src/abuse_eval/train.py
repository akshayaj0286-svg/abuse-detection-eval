"""Tune on validation data, evaluate once on test data and write reports/."""
import json
import sqlite3

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score

from .attacks import ATTACKS, attack
from .data import DB, ROOT, build_db, load
from .model import build, threshold_for_precision

TARGET_PRECISION = 0.5
REPORTS = ROOT / "reports"
ARTIFACT = ROOT / "artifacts" / "model.joblib"


def bootstrap_ci(metric, *arrays, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    size = len(arrays[0])
    draws = (rng.integers(0, size, size) for _ in range(n))
    values = [metric(*(a[idx] for a in arrays)) for idx in draws]
    return [round(float(v), 3) for v in np.percentile(values, [2.5, 97.5])]


def main() -> None:
    if not DB.exists():
        build_db()
    train, val, test = load("train"), load("val"), load("test")
    y_val, y = val.label.to_numpy(), test.label.to_numpy()
    results, models, scores = {}, {}, {}

    for name in ("baseline", "hardened"):
        trials = {}
        for C in (0.1, 0.3, 1.0, 3.0):
            m = build(name, C).fit(train.text, train.label)
            trials[C] = (average_precision_score(y_val, m.predict_proba(val.text)[:, 1]), m)
        best_c = max(trials, key=lambda c: trials[c][0])
        model = trials[best_c][1]
        cut = threshold_for_precision(y_val, model.predict_proba(val.text)[:, 1], TARGET_PRECISION)

        s = model.predict_proba(test.text)[:, 1]
        flagged = (s >= cut).astype(int)
        evasion = {}
        for a in ATTACKS:
            attacked = test.text[test.label == 1].map(lambda t, a=a: attack(t, a))
            evasion[a] = round(float((model.predict_proba(attacked)[:, 1] >= cut).mean()), 3)
        results[name] = {
            "C": best_c,
            "threshold": round(cut, 4),
            "accuracy": round(float((flagged == y).mean()), 3),
            "pr_auc": round(average_precision_score(y, s), 3),
            "pr_auc_ci95": bootstrap_ci(average_precision_score, y, s),
            "precision": round(precision_score(y, flagged), 3),
            "precision_ci95": bootstrap_ci(precision_score, y, flagged),
            "recall": round(recall_score(y, flagged), 3),
            "recall_ci95": bootstrap_ci(recall_score, y, flagged),
            "recall_under_attack": evasion,
        }
        models[name], scores[name] = model, s

    diff = bootstrap_ci(
        lambda yy, a, b: average_precision_score(yy, a) - average_precision_score(yy, b),
        y, scores["hardened"], scores["baseline"],
    )
    results["comparison"] = {"pr_auc_gain_ci95": diff}
    results["always_no_accuracy"] = round(float((y == 0).mean()), 3)
    results["test_posts"], results["test_hate_posts"] = len(y), int(y.sum())

    cut = results["hardened"]["threshold"]
    scored = test.assign(score=scores["hardened"], flagged=(scores["hardened"] >= cut).astype(int))
    with sqlite3.connect(DB) as con:
        scored.drop(columns="text").to_sql("scored", con, if_exists="replace", index=False)
        slices = pd.read_sql((ROOT / "sql" / "03_slice_metrics.sql").read_text(), con)
    results["false_positives_by_original_class"] = (
        scored[(scored.label == 0) & (scored.flagged == 1)].original_class.value_counts().to_dict()
    )

    REPORTS.mkdir(exist_ok=True)
    ARTIFACT.parent.mkdir(exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2))
    slices.to_csv(REPORTS / "slices.csv", index=False)
    reference = np.histogram(
        models["hardened"].predict_proba(val.text)[:, 1], bins=np.linspace(0, 1, 11)
    )[0]
    joblib.dump(
        {"model": models["hardened"], "threshold": cut, "reference_hist": reference.tolist()},
        ARTIFACT,
    )
    print(json.dumps(results, indent=2))
    print(slices.to_string(index=False))


if __name__ == "__main__":
    main()
