"""Make synthetic server logs with known faults, so detection can be measured.

Run  python sample_logs.py  to write sample_logs.csv.
"""

import numpy as np
import pandas as pd

# service name -> typical response time in ms
SERVICES = {
    "api-gateway": 80, "auth-service": 60, "order-service": 150,
    "payment-service": 200, "database": 30,
}
OK = ["Request completed", "Handled request successfully", "OK"]
NOISE = [  # harmless errors that happen even on a good day
    (400, "Invalid input for field user_id={n}"),
    (404, "Resource {n} not found"),
    (500, "Unexpected error while handling request {n}"),
    (503, "Temporary upstream hiccup, retry {n}"),
]


def generate(seed=7, minutes=120, scenario="mixed"):
    """Return (logs, truth). truth is a set of (service, minute) with a fault.

    scenario: "mixed" (four faults), "healthy" (none) or "long_outage".
    """
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-12-10 10:00:00")

    # Each fault: service, first minute, length, error share, slowdown, status, message
    db = int(rng.integers(15, 35))
    slow = int(rng.integers(50, 70))
    bug = int(rng.integers(85, 105))
    faults = [
        # A database problem that spreads to the services that call it
        ("database", db, int(rng.integers(6, 11)), rng.uniform(.25, .6), rng.uniform(4, 9),
         503, "Connection pool exhausted, {n} requests waiting"),
        ("payment-service", db + 1, int(rng.integers(5, 9)), rng.uniform(.2, .5), rng.uniform(3, 6),
         504, "Upstream timeout calling database after {n} ms"),
        # Slow responses without any errors
        ("auth-service", slow, int(rng.integers(4, 8)), 0.0, rng.uniform(2.5, 5), 200, ""),
        # A new code bug: few errors, normal speed
        ("order-service", bug, int(rng.integers(4, 8)), rng.uniform(.1, .3), 1.0,
         500, "NullPointerException in CouponValidator for order {n}"),
    ]

    if scenario == "healthy":
        faults = []
    elif scenario == "long_outage":  # one database failure lasting 40 minutes
        faults = [("database", db, 40, rng.uniform(.25, .6), rng.uniform(4, 9),
                   503, "Connection pool exhausted, {n} requests waiting")]

    rows, truth = [], set()
    for minute in range(minutes):
        for service, base in SERVICES.items():
            fault = next((f for f in faults
                          if f[0] == service and f[1] <= minute < f[1] + f[2]), None)
            if fault:
                truth.add((service, start + pd.Timedelta(minutes=minute)))
            for _ in range(rng.poisson(20)):
                ms = base * rng.lognormal(0, 0.35)
                status, message = 200, OK[rng.integers(len(OK))]
                if rng.random() < 0.015:
                    status, message = NOISE[rng.integers(len(NOISE))]
                if fault:
                    ms *= fault[4]
                    if rng.random() < fault[3]:
                        status, message = fault[5], fault[6]
                when = start + pd.Timedelta(minutes=minute, seconds=float(rng.uniform(0, 59)))
                rows.append((when.floor("ms"), service, status, round(float(ms), 1),
                             message.format(n=int(rng.integers(100, 9999)))))

    logs = pd.DataFrame(rows, columns=["timestamp", "service", "status_code",
                                       "response_time_ms", "message"])
    return logs.sort_values("timestamp").reset_index(drop=True), truth


if __name__ == "__main__":
    logs, truth = generate()
    logs.to_csv("sample_logs.csv", index=False)
    print(f"Wrote {len(logs)} log lines, {len(truth)} faulty service-minutes")


FAULT_KINDS = {  # name -> (shows errors, shows slowness, status, message)
    "Error burst": (True, False, 500, "NullPointerException in CouponValidator for order {n}"),
    "Slow responses": (False, True, 200, ""),
    "Outage (errors + slow)": (True, True, 503, "Connection pool exhausted, {n} requests waiting"),
}
STRENGTHS = {"Mild": (0.10, 1.6), "Medium": (0.25, 2.5), "Severe": (0.50, 5.0)}  # error share, slowdown


def inject_fault(logs, service, start_minute, length, kind, strength, seed=0):
    """Return (new_logs, truth): your own fault added to existing logs.

    start_minute counts from the first minute of the logs.
    """
    shows_errors, shows_slowness, status, message = FAULT_KINDS[kind]
    error_share, slowdown = STRENGTHS[strength]
    rng = np.random.default_rng(seed)
    logs = logs.copy()
    first = logs["timestamp"].min().floor("min")
    begin = first + pd.Timedelta(minutes=start_minute)
    end = begin + pd.Timedelta(minutes=length)
    hit = ((logs["service"] == service) & (logs["timestamp"] >= begin)
           & (logs["timestamp"] < end))
    if shows_slowness:
        logs.loc[hit, "response_time_ms"] = (logs.loc[hit, "response_time_ms"] * slowdown).round(1)
    if shows_errors:
        bad = hit & (rng.random(len(logs)) < error_share)
        logs.loc[bad, "status_code"] = status
        logs.loc[bad, "message"] = [message.format(n=int(n))
                                    for n in rng.integers(100, 9999, int(bad.sum()))]
    truth = {(service, begin + pd.Timedelta(minutes=m)) for m in range(length)}
    return logs, truth
