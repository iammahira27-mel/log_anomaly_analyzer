"""Read a log file and turn it into one row of numbers per service per minute."""

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

COLUMNS = ["timestamp", "service", "status_code", "response_time_ms", "message"]
FEATURES = ["error_rate", "client_error_rate", "median_slowdown", "p95_slowdown",
            "error_text_score"]


def load_logs(source):
    """Read a CSV path or file object and check it has what we need."""
    logs = pd.read_csv(source)
    logs.columns = [c.strip().lower() for c in logs.columns]
    missing = [c for c in COLUMNS if c not in logs.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    logs = logs[COLUMNS].copy()
    logs["timestamp"] = pd.to_datetime(logs["timestamp"], errors="coerce",
                                       format="mixed", utc=True).dt.tz_localize(None)
    for column in ["status_code", "response_time_ms"]:
        logs[column] = pd.to_numeric(logs[column], errors="coerce")
    logs = logs.dropna(subset=COLUMNS[:4])
    if logs.empty:
        raise ValueError("No usable rows. Check the timestamp and number columns.")
    logs["message"] = logs["message"].fillna("").astype(str)
    logs["service"] = logs["service"].astype(str)
    return logs


def template(message):
    """Replace changing values so that similar messages look identical."""
    text = re.sub(r"\b[0-9a-f]{8,}(-[0-9a-f]{4,})*\b", "<id>", message, flags=re.I)
    return re.sub(r"\d+(\.\d+)*", "<n>", text)


def window_features(logs):
    """One row per (service, minute) with the numbers the model looks at."""
    logs = logs.copy()
    logs["minute"] = logs["timestamp"].dt.floor("min")
    logs["error"] = logs["status_code"] >= 500
    logs["client_error"] = logs["status_code"].between(400, 499)
    logs["template"] = logs["message"].map(template)

    keys = ["service", "minute"]
    table = logs.groupby(keys).agg(
        requests=("status_code", "size"),
        error_rate=("error", "mean"),
        client_error_rate=("client_error", "mean"),
        median_ms=("response_time_ms", "median"),
        p95_ms=("response_time_ms", lambda x: x.quantile(0.95)),
    )

    # How much slower than this service normally is (0 means normal)
    for source, target in [("median_ms", "median_slowdown"), ("p95_ms", "p95_slowdown")]:
        normal = table.groupby(level="service")[source].transform("median")
        table[target] = np.log((table[source] + 1) / (normal + 1))

    # TF-IDF: each minute is a "document", each error message template is a "word".
    # Messages seen in few minutes weigh more than everyday ones.
    table["error_text_score"] = 0.0
    problems = logs[logs["status_code"] >= 400]
    if not problems.empty:
        documents = problems.groupby(keys)["template"].apply(list)
        vectorizer = TfidfVectorizer(analyzer=lambda words: words, norm=None)
        weights = vectorizer.fit_transform(documents)
        score = pd.Series(np.asarray(weights.sum(axis=1)).ravel(), index=documents.index)
        table.loc[score.index, "error_text_score"] = score / table.loc[score.index, "requests"]

    return table.reset_index()
