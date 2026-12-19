"""Wi-FiSense Local Streamlit Dashboard (thin client over FastAPI)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontend.api_client import WiFiSenseAPIClient

API_URL = os.environ.get("WIFISENSE_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Wi-FiSense Research Prototype", layout="wide")


def _api() -> WiFiSenseAPIClient:
    return WiFiSenseAPIClient(base_url=API_URL)


def _render_overview(client: WiFiSenseAPIClient) -> None:
    st.header("Overview")
    ov = client.overview()
    st.warning(ov["disclaimer"])

    rx = ov["receiver"]
    model = ov["active_model"]
    stats = ov["alert_stats"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("System Status", ov["system_status"].upper())
    col2.metric("Receiver Status", "CONNECTED" if rx["connected"] else "PENDING")
    col3.metric("Current Activity", ov["current_activity"])
    col4.metric("Active Stage 1 Rule", ov["stage1_rule"])

    st.info(
        f"**Model (`{model['version']}`):** {model['honesty_label']}  \n"
        f"**Stage 1 Rule Note:** `{ov['stage1_rule']}` — {ov['stage1_rule_note']}"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("REAL Alerts", stats["real_alerts"])
    c2.metric("REAL False Alarms (Reviewed)", stats["real_false_alarms"])
    c3.metric("Replay Alerts (SIMULATED/PUBLIC)", stats["replay_alerts"])
    c4.metric("Unreviewed Alerts", stats["unreviewed_alerts"])

    st.subheader("Hardware Capability Status")
    st.json(
        {
            "board": rx["board"],
            "available_ports": rx["available_ports"],
            "csi_available": rx["csi_available"],
            "packet_rate_status": rx["packet_rate_status"],
            "subcarrier_status": rx["subcarrier_status"],
            "phase_available": rx["phase_available"],
            "aoa_supported": rx["aoa_supported"],
        }
    )

    st.subheader("Latest Event")
    if ov["latest_event"] is None:
        st.write("no data")
    else:
        ev = ov["latest_event"]
        badge = f"[REPLAY: {ev['source_type']}] " if ev.get("is_replay") else ""
        st.write(f"**{badge}{ev['alert_text']}** (`{ev['created_at_utc']}`, review: `{ev['review_status']}`)")


def _render_live(client: WiFiSenseAPIClient) -> None:
    st.header("Live / Replay Stream")

    with st.expander("Run Offline Replay Through FastAPI Pipeline", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            seed = st.number_input("Simulated stream seed", value=101, step=1)
            dur = st.number_input("Duration (seconds)", value=45.0, min_value=10.0, max_value=180.0)
            if st.button("Run SIMULATED Fall-Like Replay"):
                snap = client.trigger_simulated_replay(seed=int(seed), duration_seconds=float(dur))
                st.success(
                    f"Replay `{snap['session_id']}` completed ({len(snap['decisions'])} windows, "
                    f"{len(snap['alerts_raised'])} alert(s) raised)."
                )
        with c2:
            ds = client.datasets()
            eligible = [f["path"] for f in ds["files"] if not f["exceeds_20mb_limit"]]
            if eligible:
                chosen = st.selectbox("Saved file replay (<= 20 MB)", eligible)
                src_opt = st.selectbox("Source label", ["PUBLIC DATASET", "SIMULATED", "REAL"])
                if st.button("Replay Selected File"):
                    snap = client.trigger_file_replay(chosen, source_type=src_opt)
                    st.success(f"Replayed `{snap['session_id']}`.")
            else:
                st.write("no data (no eligible <= 20 MB replay files found)")

    live = client.live_latest()
    snap = live.get("snapshot")
    if snap is None:
        st.info("no data — run a replay or connect live hardware to inspect signals.")
        return

    badge = f"REPLAY ({snap['source_type']})" if snap["is_replay"] else "REAL"
    st.subheader(f"[{badge}] Session `{snap['session_id']}`")
    st.caption(
        f"Model: `{snap['model_version']}` — **{snap['model_label']}** | "
        f"Stage 1 Rule: `{snap['active_stage1_rule']}` ({snap['stage1_rule_note']})"
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=snap["timestamps_s"], y=snap["raw_sub0"], name="Raw Subcarrier #0"))
    fig.add_trace(
        go.Scatter(x=snap["timestamps_s"], y=snap["proc_sub0"], name="Processed Subcarrier #0")
    )
    fig.update_layout(
        title=f"[{snap['source_type']}] Raw vs Processed CSI Amplitude",
        xaxis_title="Elapsed Time (s)",
        yaxis_title="Amplitude / Normalized",
        height=380,
    )
    st.plotly_chart(fig, width="stretch")

    decs = snap["decisions"]
    if decs:
        latest = decs[-1]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Latest Activity", latest["predicted_activity"])
        m2.metric("Confidence Category", latest["confidence_category"])
        m3.metric("Signal Quality", latest["signal_quality"])
        m4.metric("Verification Status", latest["verification_status"])
        st.caption(snap["confidence_disclaimer"])
        st.dataframe(pd.DataFrame(decs).tail(20), width="stretch")


def _render_alerts(client: WiFiSenseAPIClient) -> None:
    st.header("Alerts & Human Review")
    payload = client.alerts()
    stats = payload["stats"]
    st.info(
        f"**Active Stage 1 Rule:** `{payload['stage1_rule']}` — {payload['stage1_rule_note']}  \n"
        f"**REAL False Alarms:** `{stats['real_false_alarms']}` (strictly excludes replay alerts) | "
        f"**Replay Alerts:** `{stats['replay_alerts']}`"
    )

    alerts = payload["alerts"]
    if not alerts:
        st.write("no data")
        return

    for al in alerts:
        is_rep = bool(al.get("is_replay")) or al["source_type"] != "REAL"
        badge = f"[REPLAY: {al['source_type']}]" if is_rep else "[REAL]"
        header = (
            f"{badge} {al['alert_text']} | {al['created_at_utc']} | "
            f"Review: {al['review_status']} | Ack: {bool(al['acknowledged'])}"
        )
        with st.expander(header, expanded=(al["review_status"] == "not_reviewed")):
            st.write(
                f"- **Alert ID:** `{al['alert_id']}` | **Model:** `{al['model_version']}` "
                f"(Pipeline verification model, not validated for fall detection)\n"
                f"- **Stage 1 Rule:** `{al['stage1_rule']}` | **Confidence:** `{al['confidence_score']}` "
                f"(`{al['confidence_category']}`) | **Signal Quality:** `{al['signal_quality']}`\n"
                f"- **External Notification:** `{al['external_notification_status']}`"
            )
            c1, c2 = st.columns([1, 2])
            with c1:
                if not al["acknowledged"] and st.button("Acknowledge", key=f"ack_{al['alert_id']}"):
                    client.acknowledge_alert(al["alert_id"])
                    st.rerun()
            with c2:
                status = st.selectbox(
                    "Review Status",
                    ["not_reviewed", "confirmed", "false_alarm", "uncertain"],
                    index=["not_reviewed", "confirmed", "false_alarm", "uncertain"].index(
                        al["review_status"]
                    ),
                    key=f"rev_{al['alert_id']}",
                )
                notes = st.text_input("Notes", key=f"note_{al['alert_id']}")
                if st.button("Save Review", key=f"save_{al['alert_id']}"):
                    client.review_alert(al["alert_id"], status, notes=notes)
                    st.rerun()


def _render_analytics(client: WiFiSenseAPIClient) -> None:
    st.header("Analytics & Evaluation")
    data = client.analytics()
    for b in data["banners"]:
        st.warning(b)

    st.subheader("Phase 4 Baseline Comparison (PUBLIC DATASET — Zenodo 7791532)")
    p4 = data.get("phase4_evaluation")
    if p4 is None:
        st.write("no data")
    else:
        rows = []
        for mname, rep in p4["models"].items():
            rows.append(
                {
                    "Model": mname,
                    "Source Type": ", ".join(rep["source_types"]),
                    "Macro F1": rep["macro_f1_raw_top_class"],
                    "Balanced Acc": rep["balanced_accuracy_raw_top_class"],
                    "Rejection Rate": rep["rejection_rate"],
                    "Accepted Acc": rep["accepted_accuracy"],
                    "Latency Mean (ms)": rep["latency_mean_ms"],
                    "Fall Status": rep["fall_detection_status"],
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch")

    st.subheader("Phase 5 Verification Ablation (SIMULATED & PUBLIC DATASET Replay)")
    p5 = data.get("phase5_ablation")
    if p5 is None:
        st.write("no data")
    else:
        st.caption(p5["pending_statement"])
        combined = p5.get("simulated_results", []) + p5.get("public_dataset_replay_results", [])
        # Show exact unrounded false_alarms_per_hour as measured
        st.dataframe(pd.DataFrame(combined), width="stretch")

    st.subheader("Recorded Predictions Distribution")
    dist = data.get("activity_distribution", [])
    if not dist:
        st.write("no data")
    else:
        st.dataframe(pd.DataFrame(dist), width="stretch")


def _render_dataset(client: WiFiSenseAPIClient) -> None:
    st.header("Datasets & Recordings")
    ds = client.datasets()

    st.subheader("Upload Safe CSV / JSONL Recording")
    up = st.file_uploader("Choose .csv or .jsonl (<= 20 MB; .pkl forbidden)", type=["csv", "jsonl"])
    src_lbl = st.selectbox("Data Source Label", ["SIMULATED", "PUBLIC DATASET", "REAL"])
    if up is not None and st.button("Upload to Backend"):
        res = client.upload_dataset(up.name, up.getvalue(), src_lbl)
        st.success(f"Uploaded `{res['path']}` ({res['size_bytes']} bytes, `{res['source_type']}`).")

    st.subheader("Stored Files (Files > 20 MB Blocked from UI Rendering)")
    files = ds["files"]
    if not files:
        st.write("no data")
    else:
        st.dataframe(pd.DataFrame(files), width="stretch")
        previewable = [f["path"] for f in files if f["renderable_in_ui"]]
        if previewable:
            sel = st.selectbox("Preview file (bounded to 100 rows)", previewable)
            if st.button("Preview File"):
                prev = client.preview_dataset(sel, max_rows=100)
                st.write(f"Source Type: `{prev['source_type']}` | Rows previewed: `{prev['preview_count']}`")
                st.dataframe(pd.DataFrame(prev["rows"]), width="stretch")

    st.subheader("Database Sessions")
    sessions = ds["sessions"]
    if not sessions:
        st.write("no data")
    else:
        st.dataframe(pd.DataFrame(sessions), width="stretch")


def _render_models(client: WiFiSenseAPIClient) -> None:
    st.header("Models (SHA-256 Verified)")
    data = client.models()
    st.warning(data["honesty_label"])
    st.write(f"**Active Version:** `{data['active_version']}`")
    models = data["models"]
    if not models:
        st.write("no data")
        return
    st.dataframe(pd.DataFrame(models), width="stretch")
    versions = [m["version"] for m in models]
    target = st.selectbox("Switch active model version", versions)
    if st.button("Switch Model (Verifies SHA-256 Manifest)"):
        res = client.switch_model(target)
        st.success(f"Activated `{res['active_version']}` (SHA-256 verified).")
        st.rerun()


def _render_settings(client: WiFiSenseAPIClient) -> None:
    st.header("Settings, Backup & Audit Logs")
    cfg = client.settings()
    st.json({k: v for k, v in cfg.items() if k != "users"})

    with st.form("settings_form"):
        dup_s = st.number_input(
            "Duplicate suppression (s)",
            value=float(cfg["alerts"]["duplicate_suppression_seconds"]),
            min_value=0.0,
        )
        peak_rate = st.number_input(
            "Stage 1 min_peak_change_rate",
            value=float(cfg["verification"]["stage1"]["min_peak_change_rate"]),
            min_value=1.0,
        )
        cool_s = st.number_input(
            "Stage 2 cooldown (s)",
            value=float(cfg["verification"]["stage2"]["cooldown_seconds"]),
            min_value=0.0,
        )
        ret_d = st.number_input("Retention days", value=int(cfg["retention_days"]), min_value=1)
        if st.form_submit_button("Apply Settings"):
            client.update_settings(
                {
                    "duplicate_suppression_seconds": dup_s,
                    "min_peak_change_rate": peak_rate,
                    "cooldown_seconds": cool_s,
                    "retention_days": int(ret_d),
                }
            )
            st.success("Settings updated and logged.")

    if st.button("Backup SQLite Database"):
        b = client.backup_database()
        st.success(f"Backup written to `{b['backup_path']}`.")

    st.subheader("Audit Logs")
    logs = client.logs()["logs"]
    if not logs:
        st.write("no data")
    else:
        st.dataframe(pd.DataFrame(logs), width="stretch")


def main() -> None:
    st.sidebar.title("Wi-FiSense")
    st.sidebar.caption("Local Research Prototype (Not a Medical Device)")
    page = st.sidebar.radio(
        "Navigation",
        ["Overview", "Live", "Alerts", "Analytics", "Dataset", "Models", "Settings"],
    )

    client = _api()
    try:
        client.health()
    except Exception as exc:  # noqa: BLE001
        st.error(
            f"FastAPI backend is unreachable at `{API_URL}` ({exc}). "
            "Start it first with `python run.py serve-api`."
        )
        return

    pages = {
        "Overview": _render_overview,
        "Live": _render_live,
        "Alerts": _render_alerts,
        "Analytics": _render_analytics,
        "Dataset": _render_dataset,
        "Models": _render_models,
        "Settings": _render_settings,
    }
    pages[page](client)


if __name__ == "__main__":
    main()
