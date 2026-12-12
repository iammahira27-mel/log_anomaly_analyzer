# Log Anomaly & Root-Cause Analyzer

A Streamlit tool that reads server logs, finds unusual behaviour with machine learning,
and writes a plain-English incident post-mortem with an LLM.

## How it works
1. **Features** (`features.py`): logs become one row per service per minute: error rate,
   slowdown against that service's normal, and a TF-IDF score for how rare its error messages are.
2. **Detection** (`detector.py`): DBSCAN learns what normal looks like. Minutes outside the
   main cluster are unusual. Nearby unusual minutes of a service form an incident.
3. **Report** (`report.py`): a short summary of the worst incidents goes to Groq's LLM
   (emails, IPs and tokens masked first). If there is no key or the API fails, a rule-based
   template report is shown instead.

## Features
- **Analyze logs**: anomaly timeline, incident table, an incident inspector (per-minute charts and raw error lines), and an AI or template post-mortem you can download as Markdown.
- **Sensitivity slider**: changes DBSCAN's `eps`. Lower catches milder problems but raises false alarms.
- **Fault lab**: inject your own fault (service, type, strength, start, length) into healthy logs and see how much of it the detector catches.

## Setup (Python 3.10+)
```bash
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Groq API key (free)
Create a key at https://console.groq.com. Then use one of these:
- Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and paste the key. This file is git-ignored.
- Or set the `GROQ_API_KEY` environment variable.
- Or paste it in the app sidebar (kept only for that session).

Never commit your key. Without a key the app still works with the template report.
Model names change over time; if Groq reports an unknown model, edit the Model box in the sidebar.

## Log format
CSV with columns `timestamp, service, status_code, response_time_ms, message`.
Try the built-in sample, or run `python sample_logs.py` to create `sample_logs.csv`.

## Tests and model comparison
```bash
python -m pytest
python compare_models.py
```

## Why DBSCAN? Results on synthetic logs with known faults
Average of 20 runs per case (`compare_models.py`):

| Case | DBSCAN F1 / false alarms | Isolation Forest F1 / false alarms | Simple rule F1 / false alarms |
|---|---|---|---|
| Four faults, 2 hours | 0.95 / 0.0 | 0.87 / 5.9 | 0.96 / 0.2 |
| Healthy, no faults | - / 0.0 | - / 30.0 | - / 0.3 |
| One 40 minute outage | 1.00 / 0.0 | 0.70 / 5.5 | 1.00 / 0.2 |
| Four faults, 8 hours | 0.95 / 0.1 | 0.34 / 95.2 | 0.94 / 1.1 |

DBSCAN beat Isolation Forest clearly: Isolation Forest always flags a fixed share of the data,
so it raises false alarms on healthy logs and misses long outages. DBSCAN does not.
Honest note: on this synthetic data a simple threshold rule does about as well as DBSCAN.
The data is made by us, so real logs may behave differently. DBSCAN's advantage is that it
learns normal from the data instead of needing hand-set limits for every system.

## Limitations
- Evaluated only on synthetic logs, not real production logs.
- Up to 8,000 service-minutes (about 5.5 days of 5 services) per file.
- Normal is judged from the uploaded file itself, so a file that is mostly faulty will confuse it.
- The AI report gives probable causes from log evidence, not proof. The LLM path needs a valid Groq key and was not tested with a live key here.
