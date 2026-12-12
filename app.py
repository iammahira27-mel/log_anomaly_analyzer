"""Log Anomaly & Root-Cause Analyzer.   Run: streamlit run app.py"""

import os

import altair as alt
import pandas as pd
import streamlit as st

import detector
import report
from features import load_logs, window_features
from sample_logs import FAULT_KINDS, SERVICES, STRENGTHS, generate, inject_fault

st.set_page_config(page_title="Log Analyzer", layout="wide")
st.title("Log Anomaly & Root-Cause Analyzer")
st.caption("Upload server logs. DBSCAN finds unusual minutes, then an AI writes the post-mortem.")


def get_api_key():
    """Key from Streamlit secrets or the GROQ_API_KEY variable. Never from the code."""
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:  # no secrets file is normal
        pass
    return os.environ.get("GROQ_API_KEY", "")


@st.cache_data(show_spinner=False)
def analyse(logs, eps):
    table = window_features(logs)
    result = detector.detect(table, eps)
    return result, detector.find_incidents(logs, result)


def timeline(result, truth=None):
    """Dot chart of every service-minute. Unusual minutes are red."""
    plot = result.assign(status=result["is_anomaly"].map({True: "Unusual", False: "Normal"}))
    chart = alt.Chart(plot).mark_circle(size=60).encode(
        x=alt.X("minute:T", title="Time"), y=alt.Y("service:N", title=None),
        color=alt.Color("status:N", scale=alt.Scale(domain=["Normal", "Unusual"],
                                                    range=["#c9d1d9", "#d62728"]), title=None),
        opacity=alt.condition(alt.datum.status == "Unusual", alt.value(1), alt.value(0.35)),
        tooltip=["service", "minute", "error_rate", "median_ms", "severity"],
    )
    if truth:  # outline the fault the user injected
        box = pd.DataFrame({"start": [min(m for _, m in truth)],
                            "end": [max(m for _, m in truth) + pd.Timedelta(minutes=1)]})
        chart = alt.Chart(box).mark_rect(opacity=0.15, color="#1f77b4").encode(
            x="start:T", x2="end:T") + chart
    return chart


with st.sidebar:
    source = st.radio("Logs", ["Sample logs", "Upload CSV"])
    st.caption("CSV columns: timestamp, service, status_code, response_time_ms, message")
    sensitivity = st.slider(
        "Sensitivity", 1.0, 3.0, detector.EPS, 0.25,
        help="Lower = catches milder problems but may raise false alarms. "
             "This is DBSCAN's eps: how far from normal a minute must be.")
    use_ai = st.toggle("Write report with AI (Groq)", value=True)
    api_key = get_api_key()
    if use_ai and not api_key:
        api_key = st.text_input("Groq API key", type="password",
                                help="Kept only in this session. Or set GROQ_API_KEY.")
    model = st.text_input("Model", report.DEFAULT_MODEL) if use_ai else report.DEFAULT_MODEL

analysis_tab, lab_tab = st.tabs(["Analyze logs", "Fault lab"])

# ---------------- Tab 1: analyse logs ----------------
with analysis_tab:
    try:
        if source == "Sample logs":
            logs, _ = generate()
        else:
            file = st.sidebar.file_uploader("Log file", type="csv")
            if file is None:
                st.info("Upload a CSV, or switch to Sample logs.")
                logs = None
            else:
                logs = load_logs(file)
        result, incidents = analyse(logs, sensitivity) if logs is not None else (None, [])
    except ValueError as error:
        st.error(str(error))
        logs = None
    except Exception as error:  # unreadable file and similar
        st.error(f"Could not read this file: {type(error).__name__}")
        logs = None

    if logs is not None:
        a, b, c, d = st.columns(4)
        a.metric("Log lines", f"{len(logs):,}")
        b.metric("Service-minutes checked", f"{len(result):,}")
        c.metric("Unusual minutes", int(result["is_anomaly"].sum()))
        d.metric("Incidents", len(incidents))

        st.subheader("Anomaly timeline")
        st.altair_chart(timeline(result), width="stretch")

        if not incidents:
            st.success("No incidents found. These logs look healthy.")
        else:
            st.subheader("Incidents")
            st.dataframe(pd.DataFrame([{
                "Service": i["service"], "Start": f"{i['start']:%H:%M}", "End": f"{i['end']:%H:%M}",
                "5xx error rate": f"{i['error_rate']:.0%}", "Median ms": round(i["median_ms"]),
                "Top error": i["top_errors"][0][0] if i["top_errors"] else "-",
            } for i in incidents]), hide_index=True, width="stretch")

            # ---- Feature: drill into one incident ----
            st.subheader("Inspect an incident")
            names = [f"{i['service']}  {i['start']:%H:%M}-{i['end']:%H:%M}" for i in incidents]
            chosen = incidents[names.index(st.selectbox("Incident", names))]
            around = result[(result["service"] == chosen["service"])
                            & (result["minute"] >= chosen["start"] - pd.Timedelta(minutes=10))
                            & (result["minute"] <= chosen["end"] + pd.Timedelta(minutes=10))]
            band = pd.DataFrame({"start": [chosen["start"]], "end": [chosen["end"]]})
            shade = alt.Chart(band).mark_rect(opacity=0.15, color="#d62728").encode(
                x="start:T", x2="end:T")
            left, right = st.columns(2)
            for column, field, title in [(left, "error_rate", "5xx error rate"),
                                         (right, "median_ms", "Median response (ms)")]:
                line = alt.Chart(around).mark_line(point=True).encode(
                    x=alt.X("minute:T", title=None), y=alt.Y(f"{field}:Q", title=title))
                column.altair_chart(shade + line, width="stretch")
            rows = logs[(logs["service"] == chosen["service"])
                        & (logs["timestamp"] >= chosen["start"])
                        & (logs["timestamp"] < chosen["end"])
                        & (logs["status_code"] >= 400)]
            st.caption(f"Raw error lines in this window ({len(rows)} total, first 15 shown):")
            st.dataframe(rows.head(15), hide_index=True, width="stretch")

            # ---- Post-mortem ----
            st.subheader("Post-mortem")
            if st.button("Generate report", type="primary"):
                text, note = None, None
                if use_ai and api_key:
                    with st.spinner("Asking the AI..."):
                        try:
                            text = report.ask_llm(incidents, api_key, model)
                        except RuntimeError as error:
                            note = f"{error} Showing the template report instead."
                elif use_ai:
                    note = "No API key, so this is the template report."
                st.session_state["report"] = (text or report.template_report(incidents), note)
            if "report" in st.session_state:  # kept so the download click does not erase it
                text, note = st.session_state["report"]
                if note:
                    st.warning(note)
                st.markdown(text)
                st.download_button("Download report (.md)", text, "incident_report.md")
                st.caption("Probable causes, not proven ones. Check them against your own system.")

# ---------------- Tab 2: fault lab ----------------
with lab_tab:
    st.markdown("**Break it yourself.** Add a fault to healthy logs and see whether the detector "
                "notices. Use the *Sensitivity* slider in the sidebar to change what it catches.")
    c1, c2, c3 = st.columns(3)
    service = c1.selectbox("Service to break", list(SERVICES), index=2)
    kind = c2.selectbox("Type of fault", list(FAULT_KINDS))
    strength = c3.select_slider("Strength", list(STRENGTHS), value="Medium")
    c4, c5 = st.columns(2)
    start_minute = c4.slider("Starts at minute", 10, 100, 40)
    length = c5.slider("Lasts (minutes)", 2, 15, 8)

    base, _ = generate(seed=11, scenario="healthy")
    broken, truth = inject_fault(base, service, start_minute, length, kind, strength, seed=1)
    lab_result, lab_incidents = analyse(broken, sensitivity)
    found = {(s, m) for s, m in lab_result.loc[lab_result["is_anomaly"],
                                               ["service", "minute"]].itertuples(index=False)}
    caught, false_alarms = len(found & truth), len(found - truth)

    m1, m2, m3 = st.columns(3)
    m1.metric("Faulty minutes injected", len(truth))
    m2.metric("Caught by the detector", f"{caught} ({caught / len(truth):.0%})")
    m3.metric("False alarms", false_alarms)
    st.altair_chart(timeline(lab_result, truth), width="stretch")
    st.caption("The blue band is the fault you injected. Red dots are what DBSCAN flagged.")
    if caught == len(truth):
        st.success("Fully caught.")
    elif caught == 0:
        st.error("Missed completely. Try a stronger fault, or lower the sensitivity.")
    else:
        st.warning("Partly caught. Lower the sensitivity to catch more, at the cost of false alarms.")

with st.expander("How it works and privacy"):
    st.markdown(
        "1. Logs become one row per service per minute: error rate, slowdown, error-text rarity (TF-IDF).\n"
        "2. DBSCAN learns what normal looks like for each service. Minutes outside it are unusual.\n"
        "3. Nearby unusual minutes of a service are joined into an incident.\n"
        "4. Only a short summary of the worst incidents goes to the AI, with emails, IPs and "
        "tokens masked. Raw logs never leave your computer.")
