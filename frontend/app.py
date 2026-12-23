"""Wi-FiSense Local Streamlit Dashboard (authenticated thin client over FastAPI)."""

from __future__ import annotations

import html
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

load_dotenv(override=False)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontend.api_client import WiFiSenseAPIClient

API_URL = os.environ.get("WIFISENSE_API_URL", "http://127.0.0.1:8000")
FOOTER_TEXT = (
    "Wi-FiSense Research Prototype — Local single-machine use only. Not a medical or emergency "
    "device. Detections indicate a suspected fall requiring human check and cannot determine "
    "injury or medical condition."
)

st.set_page_config(page_title="Wi-FiSense Research Prototype", layout="wide")


def _esc(val: Any) -> str:
    """Escape any user-supplied text before displaying in Streamlit text/markdown."""
    return html.escape(str(val if val is not None else ""))


def _api(token: str | None = None) -> WiFiSenseAPIClient:
    return WiFiSenseAPIClient(base_url=API_URL, token=token)


def _render_overview(client: WiFiSenseAPIClient, role: str) -> None:
    st.header("Overview")
    ov = client.overview()
    st.warning(ov["disclaimer"])

    rx = ov["receiver"]
    model = ov["active_model"]
    stats = ov["alert_stats"]

    col1, col2 = st.columns(2)
    col1.metric("System Status", ov["system_status"].upper())
    col2.metric("Receiver Status", "CONNECTED" if rx["connected"] else "PENDING")
    col3, col4 = st.columns(2)
    col3.metric("Current Activity", ov["current_activity"])
    col4.metric("Active Detection Mode", ov["stage1_rule"])

    if model["version"] == "none":
        st.warning(
            "**No trained model loaded (`model.joblib` missing or unverified).** "
            f"Running safely in `{_esc(ov['stage1_rule'])}` fallback mode — {_esc(ov['stage1_rule_note'])}"
        )
    else:
        st.info(
            f"**Model (`{_esc(model['version'])}`):** {_esc(model['honesty_label'])}  \n"
            f"**Active Detection Mode:** `{_esc(ov['stage1_rule'])}` — {_esc(ov['stage1_rule_note'])}"
        )

    c1, c2 = st.columns(2)
    c1.metric("REAL Alerts", stats["real_alerts"])
    c2.metric("REAL False Alarms", stats["real_false_alarms"])
    c3, c4 = st.columns(2)
    c3.metric(
        "Replay Alerts",
        stats["replay_alerts"],
        help="Alerts from SIMULATED or PUBLIC DATASET replays (excluded from REAL counts).",
    )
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
        is_rep = bool(ev.get("is_replay")) or ev.get("source_type") != "REAL"
        badge = f"[REPLAY: {_esc(ev['source_type'])}] " if is_rep else "[LIVE REAL] "
        st.write(
            f"**{badge}{_esc(ev['alert_text'])}** (`{_esc(ev['created_at_utc'])}`, "
            f"review: `{_esc(ev['review_status'])}`)"
        )


def _render_live(client: WiFiSenseAPIClient, role: str) -> None:
    st.header("Live / Replay Stream")

    if role in {"admin", "reviewer"}:
        with st.expander("Run Offline Replay Through FastAPI Pipeline", expanded=True):
            c1, c2 = st.columns(2)
            with c1:
                seed = st.number_input("Simulated stream seed", value=101, step=1)
                dur = st.number_input(
                    "Duration (seconds)", value=45.0, min_value=10.0, max_value=180.0
                )
                if st.button("Run SIMULATED Fall-Like Replay"):
                    snap = client.trigger_simulated_replay(
                        seed=int(seed), duration_seconds=float(dur)
                    )
                    st.success(
                        f"Replay `{_esc(snap['session_id'])}` completed ({len(snap['decisions'])} windows, "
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
                        st.success(f"Replayed `{_esc(snap['session_id'])}`.")
                else:
                    st.write("no data (no eligible <= 20 MB replay files found)")
    else:
        st.info("Viewer role is read-only; ask a reviewer or admin to trigger a replay.")

    live = client.live_latest()
    snap = live.get("snapshot")
    if snap is None:
        st.info("no data — run a replay or connect live hardware to inspect signals.")
        return

    is_rep_snap = bool(snap["is_replay"]) or snap["source_type"] != "REAL"
    badge = f"REPLAY ({_esc(snap['source_type'])})" if is_rep_snap else "LIVE REAL"
    st.subheader(f"[{badge}] Session `{_esc(snap['session_id'])}`")
    st.caption(
        f"Model: `{_esc(snap['model_version'])}` — **{_esc(snap['model_label'])}** | "
        f"Stage 1 Rule: `{_esc(snap['active_stage1_rule'])}` ({_esc(snap['stage1_rule_note'])})"
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=snap["timestamps_s"], y=snap["raw_sub0"], name="Raw Subcarrier #0"))
    fig.add_trace(
        go.Scatter(x=snap["timestamps_s"], y=snap["proc_sub0"], name="Processed Subcarrier #0")
    )
    fig.update_layout(
        title=f"[{_esc(snap['source_type'])}] Raw vs Processed CSI Amplitude",
        xaxis_title="Elapsed Time (s)",
        yaxis_title="Amplitude / Normalized",
        height=380,
    )
    st.plotly_chart(fig, width="stretch")

    decs = snap["decisions"]
    if decs:
        latest = decs[-1]
        m1, m2 = st.columns(2)
        m1.metric("Latest Activity", latest["predicted_activity"])
        m2.metric("Confidence Category", latest["confidence_category"])
        m3, m4 = st.columns(2)
        m3.metric("Signal Quality", latest["signal_quality"])
        m4.metric("Verification Status", latest["verification_status"])
        st.caption(snap["confidence_disclaimer"])
        st.dataframe(pd.DataFrame(decs).tail(20), width="stretch")


def _render_alerts(client: WiFiSenseAPIClient, role: str) -> None:
    st.header("Alerts & Human Review")
    payload = client.alerts()
    stats = payload["stats"]
    st.info(
        f"**Active Stage 1 Rule:** `{_esc(payload['stage1_rule'])}` — {_esc(payload['stage1_rule_note'])}  \n"
        f"**REAL False Alarms:** `{stats['real_false_alarms']}` (strictly excludes replay alerts) | "
        f"**Replay Alerts:** `{stats['replay_alerts']}`"
    )

    alerts = payload["alerts"]
    if not alerts:
        st.write("no data")
        return

    can_review = role in {"admin", "reviewer"}
    for al in alerts:
        is_rep = bool(al.get("is_replay")) or al["source_type"] != "REAL"
        badge = f"[REPLAY: {_esc(al['source_type'])}]" if is_rep else "[REAL]"
        header = (
            f"{badge} {_esc(al['alert_text'])} | {_esc(al['created_at_utc'])} | "
            f"Review: {_esc(al['review_status'])} | Ack: {bool(al['acknowledged'])}"
        )
        with st.expander(header, expanded=(al["review_status"] == "not_reviewed")):
            st.write(
                f"- **Alert ID:** `{_esc(al['alert_id'])}` | **Model:** `{_esc(al['model_version'])}` "
                f"(Pipeline verification model, not validated for fall detection)\n"
                f"- **Stage 1 Rule:** `{_esc(al['stage1_rule'])}` | **Confidence:** `{al['confidence_score']}` "
                f"(`{_esc(al['confidence_category'])}`) | **Signal Quality:** `{al['signal_quality']}`\n"
                f"- **External Notification:** `{_esc(al['external_notification_status'])}`"
            )
            if can_review:
                c1, c2 = st.columns([1, 2])
                with c1:
                    if not al["acknowledged"] and st.button(
                        "Acknowledge", key=f"ack_{al['alert_id']}"
                    ):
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
            else:
                st.caption("Viewer role is read-only; review actions are disabled.")


def _render_analytics(client: WiFiSenseAPIClient, role: str) -> None:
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
        st.dataframe(pd.DataFrame(combined), width="stretch")

    st.subheader("Recorded Predictions Distribution")
    dist = data.get("activity_distribution", [])
    if not dist:
        st.write("no data")
    else:
        st.dataframe(pd.DataFrame(dist), width="stretch")


def _render_dataset(client: WiFiSenseAPIClient, role: str) -> None:
    st.header("Datasets, Labels & Statistics")
    ds = client.datasets()
    sessions = ds["sessions"]
    files = ds["files"]

    st.subheader("Dataset Summary Statistics")
    if not sessions:
        st.write("no data")
    else:
        sess_df = pd.DataFrame(sessions)
        st.dataframe(
            sess_df.groupby("source_type", as_index=False)["frame_count"].agg(
                sessions="count", total_frames="sum"
            ),
            width="stretch",
        )

    if role == "admin":
        st.subheader("Upload Safe CSV / JSONL Recording (Generated Filename Outside Web Root)")
        up = st.file_uploader(
            "Choose .csv or .jsonl (<= 20 MB; .pkl forbidden)", type=["csv", "jsonl"]
        )
        src_lbl = st.selectbox("Data Source Label", ["SIMULATED", "PUBLIC DATASET", "REAL"])
        if up is not None and st.button("Upload to Backend"):
            res = client.upload_dataset(up.name, up.getvalue(), src_lbl)
            st.success(
                f"Uploaded safely as `{_esc(res['generated_filename'])}` "
                f"({res['size_bytes']} bytes, `{_esc(res['source_type'])}`)."
            )

        if sessions:
            st.subheader("Label Session / Delete Participant Data")
            c1, c2 = st.columns(2)
            with c1:
                sid = st.selectbox("Session to label", [s["session_id"] for s in sessions])
                lbl = st.selectbox(
                    "Activity label",
                    ["walking", "sitting", "standing", "lying_down", "other_normal", "fall_like"],
                )
                note = st.text_input("Label note", key="lbl_note")
                if st.button("Add Label"):
                    row = next(s for s in sessions if s["session_id"] == sid)
                    client.label_session(
                        sid, row["started_at_utc"], row["ended_at_utc"] or row["started_at_utc"], lbl, note
                    )
                    st.success("Label recorded.")
            with c2:
                pids = sorted({s["participant_id"] for s in sessions if s.get("participant_id")})
                if pids:
                    del_pid = st.selectbox("Participant ID to delete", pids)
                    if st.button("Delete Participant Data"):
                        res = client.delete_participant(del_pid)
                        st.warning(f"Deleted participant `{_esc(del_pid)}`: {res}")

    st.subheader("Stored Files (Files > 20 MB Blocked from UI Rendering)")
    if not files:
        st.write("no data")
    else:
        st.dataframe(pd.DataFrame(files), width="stretch")
        previewable = [f["path"] for f in files if f["renderable_in_ui"]]
        if previewable:
            sel = st.selectbox("Preview file (bounded to 100 rows)", previewable)
            if st.button("Preview File"):
                prev = client.preview_dataset(sel, max_rows=100)
                st.write(
                    f"Source Type: `{_esc(prev['source_type'])}` | Rows previewed: `{prev['preview_count']}`"
                )
                st.dataframe(pd.DataFrame(prev["rows"]), width="stretch")

    st.subheader("Database Sessions")
    if not sessions:
        st.write("no data")
    else:
        st.dataframe(pd.DataFrame(sessions), width="stretch")


def _render_models(client: WiFiSenseAPIClient, role: str) -> None:
    st.header("Models (SHA-256 Verified & Rollback)")
    data = client.models()
    st.warning(data["honesty_label"])
    st.write(
        f"**Active Version:** `{_esc(data['active_version'])}` | "
        f"**Previous Version:** `{_esc(data.get('previous_version') or 'no data')}`"
    )
    if data["active_version"] == "none":
        st.warning(
            "No SHA-256 verified model bundle (`model.joblib`) is currently loaded. "
            "Inference falls back to `signal_only` Stage 1 detection until verified bundles are present."
        )
    models = data["models"]
    if not models:
        st.write("no data")
        return
    st.dataframe(pd.DataFrame(models), width="stretch")
    if role == "admin":
        versions = [m["version"] for m in models]
        target = st.selectbox("Switch active model version", versions)
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Switch Model (Verifies SHA-256 Manifest)"):
                res = client.switch_model(target)
                st.success(f"Activated `{_esc(res['active_version'])}` (SHA-256 verified).")
                st.rerun()
        with c2:
            if data.get("previous_version") and st.button("Rollback to Previous Model"):
                res = client.rollback_model()
                st.success(f"Rolled back to `{_esc(res['active_version'])}`.")
                st.rerun()


def _render_settings(client: WiFiSenseAPIClient, role: str) -> None:
    st.header("Settings, Retention, Users & Audit Logs")
    cfg = client.settings()
    st.json({k: v for k, v in cfg.items() if k != "users"})

    if role != "admin":
        st.info("Settings changes, retention purges, user management, and audit logs require admin role.")
        return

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

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Retention Purge Dry-Run"):
            res = client.purge_retention(int(cfg["retention_days"]), dry_run=True)
            st.json(res)
        if st.button("Execute Retention Purge"):
            res = client.purge_retention(int(cfg["retention_days"]), dry_run=False)
            st.warning(res)
    with c2:
        if st.button("Backup SQLite Database"):
            b = client.backup_database()
            st.success(f"Backup written to `{_esc(b['backup_path'])}`.")

    st.subheader("Users (Admin Only)")
    if cfg.get("users"):
        st.dataframe(pd.DataFrame(cfg["users"]), width="stretch")
    with st.form("create_user_form"):
        new_u = st.text_input("Username")
        new_pw = st.text_input("Password (min 8 chars)", type="password")
        new_r = st.selectbox("Role", ["viewer", "reviewer", "admin"])
        if st.form_submit_button("Create User"):
            client.create_user(new_u, new_pw, new_r)
            st.success(f"Created user `{_esc(new_u)}` ({_esc(new_r)}).")
            st.rerun()

    st.subheader("Audit Logs (Admin Only)")
    logs = client.logs()["logs"]
    if not logs:
        st.write("no data")
    else:
        st.dataframe(pd.DataFrame(logs), width="stretch")


def main() -> None:
    st.sidebar.title("Wi-FiSense")
    st.sidebar.caption("Local Research Prototype (Not a Medical Device)")

    probe = _api()
    try:
        probe.health()
    except Exception as exc:  # noqa: BLE001
        st.error(
            f"FastAPI backend is unreachable at `{_esc(API_URL)}` ({_esc(exc)}). "
            "Start it first with `python run.py serve-api`."
        )
        st.divider()
        st.caption(FOOTER_TEXT)
        return

    if "auth_token" not in st.session_state:
        st.session_state["auth_token"] = None
        st.session_state["auth_user"] = None

    if not st.session_state["auth_token"]:
        st.title("Wi-FiSense Sign In")
        with st.form("login_form"):
            uname = st.text_input("Username")
            pw = st.text_input("Password", type="password")
            if st.form_submit_button("Sign In"):
                try:
                    res = probe.login(uname, pw)
                    st.session_state["auth_token"] = res["access_token"]
                    st.session_state["auth_user"] = res["user"]
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Sign-in failed ({_esc(exc)}).")
        st.divider()
        st.caption(FOOTER_TEXT)
        return

    user = st.session_state["auth_user"]
    role = str(user["role"])
    st.sidebar.success(f"Signed in: `{_esc(user['username'])}` ({_esc(role)})")
    if st.sidebar.button("Sign Out"):
        st.session_state["auth_token"] = None
        st.session_state["auth_user"] = None
        st.rerun()

    page = st.sidebar.radio(
        "Navigation",
        ["Overview", "Live", "Alerts", "Analytics", "Dataset", "Models", "Settings"],
    )

    client = _api(token=st.session_state["auth_token"])
    pages = {
        "Overview": _render_overview,
        "Live": _render_live,
        "Alerts": _render_alerts,
        "Analytics": _render_analytics,
        "Dataset": _render_dataset,
        "Models": _render_models,
        "Settings": _render_settings,
    }
    pages[page](client, role)
    st.divider()
    st.caption(FOOTER_TEXT)


if __name__ == "__main__":
    main()
