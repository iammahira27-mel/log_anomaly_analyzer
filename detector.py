"""Find unusual service-minutes with DBSCAN and group them into incidents."""

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from features import FEATURES, template

# How big a change in each feature counts as "one step" away from normal
UNITS = pd.Series({
    "error_rate": 0.05, "client_error_rate": 0.05,
    "median_slowdown": 0.2, "p95_slowdown": 0.3, "error_text_score": 0.3,
})
EPS, MIN_SAMPLES = 2.0, 10
MIN_WINDOWS, MAX_WINDOWS = 30, 8000


def model_matrix(table):
    """Distance above each service's own normal, in the units above."""
    normal = table.groupby("service")[FEATURES].transform("median")
    # Only "worse than normal" matters, so fewer errors or faster replies become 0
    return ((table[FEATURES] - normal) / UNITS[FEATURES]).clip(lower=0).to_numpy()


def detect(table, eps=EPS):
    """Add is_anomaly and severity columns. Normal = the largest DBSCAN cluster."""
    if len(table) < MIN_WINDOWS:
        raise ValueError(f"Need at least {MIN_WINDOWS} service-minutes of logs, "
                         f"found {len(table)}.")
    if len(table) > MAX_WINDOWS:
        raise ValueError(f"File is too large for this version ({len(table)} "
                         f"service-minutes, limit {MAX_WINDOWS}). Upload a shorter period.")
    X = model_matrix(table)
    labels = DBSCAN(eps=eps, min_samples=MIN_SAMPLES).fit_predict(X)
    if (labels < 0).all():
        raise ValueError("Could not learn what normal looks like in this file.")
    main = np.bincount(labels[labels >= 0]).argmax()

    result = table.copy()
    result["is_anomaly"] = labels != main
    result["severity"] = np.linalg.norm(X, axis=1)
    return result


def find_incidents(logs, result):
    """Join anomalous minutes of a service (gaps up to 2 minutes) into incidents."""
    logs = logs.assign(minute=logs["timestamp"].dt.floor("min"))
    incidents = []
    for service, windows in result[result["is_anomaly"]].groupby("service"):
        windows = windows.sort_values("minute")
        group = (windows["minute"].diff() > pd.Timedelta(minutes=2)).cumsum()
        for _, part in windows.groupby(group):
            own = logs[logs["service"] == service]
            rows = own[own["minute"].isin(part["minute"])]
            errors = rows[rows["status_code"] >= 400]
            messages = errors["message"].map(template).value_counts().head(3)
            incidents.append({
                "service": service,
                "start": part["minute"].min(),
                "end": part["minute"].max() + pd.Timedelta(minutes=1),
                "requests": len(rows),
                "error_rate": float((rows["status_code"] >= 500).mean()),
                "normal_error_rate": float((own["status_code"] >= 500).mean()),
                "median_ms": float(rows["response_time_ms"].median()),
                "normal_ms": float(own["response_time_ms"].median()),
                "severity": float(part["severity"].max()),
                "top_errors": [(str(m), int(n)) for m, n in messages.items()],
            })
    return sorted(incidents, key=lambda i: (i["start"], -i["severity"]))
