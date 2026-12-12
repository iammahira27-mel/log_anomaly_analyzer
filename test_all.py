import io

import pandas as pd
import pytest

import detector
import report
from features import load_logs, template, window_features
from sample_logs import generate


def test_template_hides_changing_numbers():
    assert template("Timeout after 5021 ms for order 77") == "Timeout after <n> ms for order <n>"


def test_load_logs_rejects_missing_columns():
    with pytest.raises(ValueError):
        load_logs(io.StringIO("timestamp,service\n2026-01-01,a\n"))


def test_load_logs_accepts_sample(tmp_path):
    logs, _ = generate(minutes=40)
    path = tmp_path / "x.csv"
    logs.to_csv(path, index=False)
    assert len(load_logs(path)) == len(logs)


def test_finds_the_planted_faults():
    logs, truth = generate(seed=7)
    result = detector.detect(window_features(logs))
    found = {(s, m) for s, m in result.loc[result.is_anomaly, ["service", "minute"]].itertuples(index=False)}
    assert len(found & truth) / len(truth) > 0.8       # most faults found
    assert len(found - truth) <= 3                      # very few false alarms


def test_healthy_logs_have_no_incidents():
    logs, _ = generate(seed=3, scenario="healthy")
    result = detector.detect(window_features(logs))
    assert len(detector.find_incidents(logs, result)) == 0


def test_incidents_name_the_right_services():
    logs, truth = generate(seed=7)
    incidents = detector.find_incidents(logs, detector.detect(window_features(logs)))
    assert {"database", "order-service"} <= {i["service"] for i in incidents}


def test_too_little_data_is_a_clear_error():
    logs, _ = generate(minutes=3)
    with pytest.raises(ValueError, match="at least"):
        detector.detect(window_features(logs))


def test_mask_hides_secrets():
    text = report.mask("user bob@x.com from 10.1.2.3 password=hunter2 Bearer abc.def")
    for secret in ["bob@x.com", "10.1.2.3", "hunter2", "abc.def"]:
        assert secret not in text


def test_template_report_without_ai():
    logs, _ = generate(seed=7)
    incidents = detector.find_incidents(logs, detector.detect(window_features(logs)))
    text = report.template_report(incidents)
    assert "Summary" in text
    assert "connection pool" in text.lower()


def test_llm_errors_do_not_leak_the_key(monkeypatch):
    class Fake:
        status_code, ok, text = 401, False, ""
    monkeypatch.setattr(report.requests, "post", lambda *a, **k: Fake())
    with pytest.raises(RuntimeError) as error:
        report.ask_llm([], "SECRET-KEY-123")
    assert "SECRET-KEY-123" not in str(error.value)


def test_injected_fault_is_found_and_truth_matches():
    from sample_logs import inject_fault
    base, _ = generate(seed=11, scenario="healthy")
    broken, truth = inject_fault(base, "order-service", 40, 8, "Outage (errors + slow)", "Severe")
    assert len(truth) == 8 and len(broken) == len(base)
    result = detector.detect(window_features(broken))
    found = {(s, m) for s, m in result.loc[result.is_anomaly, ["service", "minute"]].itertuples(index=False)}
    assert len(found & truth) >= 7


def test_lower_sensitivity_value_catches_more():
    from sample_logs import inject_fault
    base, _ = generate(seed=11, scenario="healthy")
    broken, _ = inject_fault(base, "order-service", 40, 8, "Slow responses", "Mild")
    table = window_features(broken)
    assert detector.detect(table, 1.0).is_anomaly.sum() > detector.detect(table, 3.0).is_anomaly.sum()
