"""Which anomaly detection algorithm to use? Compare it with Isolation Forest on logs with known faults."""

import numpy as np
from sklearn.ensemble import IsolationForest

from detector import detect, model_matrix
from features import window_features
from sample_logs import generate

CASES = {
    "Four faults, 2 hours": {},
    "Healthy, no faults": {"scenario": "healthy"},
    "One 40 minute outage": {"scenario": "long_outage"},
    "Four faults, 8 hours": {"minutes": 480},
}
MODELS = {
    "DBSCAN": lambda t: detect(t)["is_anomaly"].to_numpy(),
    "Isolation Forest": lambda t: IsolationForest(
        n_estimators=200, contamination=0.05, random_state=42
    ).fit_predict(model_matrix(t)) == -1,
    "Simple rule": lambda t: ((t["error_rate"] >= 0.15)
                              | (t["median_slowdown"] >= np.log(1.5))).to_numpy(),
}

for case, options in CASES.items():
    scores = {name: [] for name in MODELS}
    for seed in range(300, 320):
        logs, truth = generate(seed, **options)
        table = window_features(logs)
        actual = np.array([(s, m) in truth for s, m in zip(table.service, table.minute)])
        for name, model in MODELS.items():
            found = model(table)
            hits = (found & actual).sum()
            precision = hits / max(found.sum(), 1)
            recall = hits / max(actual.sum(), 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-9)
            scores[name].append((precision, recall, f1, (found & ~actual).sum()))
    print(f"\n{case} (average of 20 runs)")
    for name, values in scores.items():
        precision, recall, f1, false_alarms = np.mean(values, axis=0)
        if options.get("scenario") == "healthy":
            print(f"  {name:17s} false alarms {false_alarms:5.1f}")
        else:
            print(f"  {name:17s} precision {precision:.2f}  recall {recall:.2f}  "
                  f"F1 {f1:.2f}  false alarms {false_alarms:5.1f}")
