"""Self-contained WiFiSense V2 entrypoint for Streamlit Community Cloud.

Runs the full WiFiSense V2 signal-processing, 32-feature extraction, Stage 1/2
verification, post-fall activity timeline, and Phase 8 alert prioritization pipeline
in-process — NO locally running FastAPI server required.

Security & Privacy:
- Per-session isolated temporary directory + SQLite DB (no cross-user state sharing).
- Authenticates via Streamlit Secrets (`WIFISENSE_ADMIN_USER` / `WIFISENSE_ADMIN_PASSWORD`)
  or explicit `WIFISENSE_DEMO_MODE=true`. Never hardcodes credentials.
- Strict upload validation (<= 20 MB, .csv/.jsonl only, .pkl forbidden, full-recording check).
- Runs safely in `signal_only` mode when trained `model.joblib` files are absent.
- Preserves the existing React dashboard and FastAPI backend untouched.
"""

from __future__ import annotations

import hmac
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.api.security import LoginRateLimiter
from backend.api.service import PipelineService
from backend.hardware.models import DataSourceType

st.set_page_config(
    page_title="WiFiSense V2 — Research Prototype",
    page_icon="📡",
    layout="wide",
)

DISCLAIMER = (
    "Research Prototype Only — NOT a medical or emergency device. Every detection indicates "
    "'Suspected fall: human check required'. Post-fall movement status is informational only "
    "and does not clear alerts or indicate medical recovery. Real ESP32-S3 hardware accuracy "
    "remains PENDING."
)


def _get_setting(key: str, default: str = "") -> str:
    """Read a configuration key from st.secrets first, then environment variables."""
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:  # noqa: BLE001
        pass
    return os.environ.get(key, default).strip()


def _get_session_service() -> PipelineService:
    """Return a session-isolated PipelineService backed by a temp directory + temp SQLite DB."""
    if "ws_tmpdir" not in st.session_state:
        tmp_obj = tempfile.TemporaryDirectory(prefix="wifisense_cloud_")
        st.session_state["ws_tmpdir"] = tmp_obj
        tmp_root = Path(tmp_obj.name)
        st.session_state["ws_service"] = PipelineService(
            db_path=tmp_root / "session.db",
            config_path=REPO_ROOT / "config" / "default_config.yaml",
            models_dir=REPO_ROOT / "trained_models",
            datasets_dir=tmp_root / "datasets",
            evaluation_dir=REPO_ROOT / "evaluation",
        )
    return st.session_state["ws_service"]


@st.cache_resource
def _get_login_rate_limiter() -> LoginRateLimiter:
    """Process-wide login rate limiter with exponential lockout backoff."""
    return LoginRateLimiter(max_attempts=5, base_lockout_seconds=60.0)


def _check_auth() -> bool:
    """Authenticate using configured Streamlit secrets / env vars, or explicit demo mode."""
    demo_mode = _get_setting("WIFISENSE_DEMO_MODE", "false").lower() in {"1", "true", "yes"}
    expected_user = _get_setting("WIFISENSE_ADMIN_USER", "")
    expected_pw = _get_setting("WIFISENSE_ADMIN_PASSWORD", "")

    if demo_mode:
        st.session_state["ws_auth_user"] = "demo-sandbox"
        return True

    if not expected_user or not expected_pw:
        st.title("WiFiSense V2 — Configuration Required")
        st.error(
            "Authentication secrets are not configured. In Streamlit Community Cloud, open "
            "**App Settings → Secrets** and set `WIFISENSE_ADMIN_USER` and "
            "`WIFISENSE_ADMIN_PASSWORD` (see `.streamlit/secrets.toml.example`). "
            "For an open sandbox demo without login, explicitly set `WIFISENSE_DEMO_MODE = \"true\"`."
        )
        return False

    if st.session_state.get("ws_authenticated"):
        return True

    st.title("WiFiSense V2 — Sign In")
    st.caption(DISCLAIMER)
    limiter = _get_login_rate_limiter()
    with st.form("cloud_login_form"):
        uname = st.text_input("Username")
        pw = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign In")
        if submitted:
            key = uname.strip().lower() or "anonymous"
            locked_for = limiter.check_allowed(key)
            if locked_for is not None:
                st.error(f"Too many failed login attempts. Try again in {locked_for}s.")
                return False
            user_ok = hmac.compare_digest(uname.strip(), expected_user)
            pw_ok = hmac.compare_digest(pw, expected_pw)
            if user_ok and pw_ok:
                limiter.reset(key)
                st.session_state["ws_authenticated"] = True
                st.session_state["ws_auth_user"] = expected_user
                st.rerun()
            else:
                lock_s = limiter.record_failure(key)
                if lock_s is not None:
                    st.error(f"Too many failed login attempts. Locked for {lock_s}s.")
                else:
                    st.error("Invalid username or password.")
    return False


def _group_timeline_segments(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    segs: list[dict[str, Any]] = []
    for e in entries:
        if segs and segs[-1]["state"] == e["state"] and segs[-1]["label"] == e["display_label"]:
            segs[-1]["end_s"] = e["elapsed_s"]
            segs[-1]["windows"] += 1
        else:
            segs.append(
                {
                    "state": e["state"],
                    "label": e["display_label"],
                    "start_s": e["elapsed_s"],
                    "end_s": e["elapsed_s"],
                    "windows": 1,
                }
            )
    return segs


def _render_csi_chart(snap: dict[str, Any]) -> None:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=snap["timestamps_s"],
            y=snap["raw_sub0"],
            name="Raw Subcarrier #0",
            line=dict(color="#818CF8", width=1.6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=snap["timestamps_s"],
            y=snap["proc_sub0"],
            name="Processed Subcarrier #0",
            line=dict(color="#22D3EE", width=2.0),
        )
    )
    pf = snap.get("post_fall_status") or {}
    fall_x = pf.get("suspected_fall_elapsed_s") if pf.get("has_suspected_fall") else None
    resumed_x = pf.get("resumed_elapsed_s")
    max_t = snap["timestamps_s"][-1] if snap["timestamps_s"] else 0

    if fall_x is not None and resumed_x is not None and resumed_x > fall_x:
        fig.add_vrect(
            x0=fall_x,
            x1=resumed_x,
            fillcolor="rgba(245, 158, 11, 0.10)",
            line_width=0,
            annotation_text="Post-fall inactivity",
            annotation_position="top left",
        )
    if resumed_x is not None and max_t > resumed_x:
        fig.add_vrect(
            x0=resumed_x,
            x1=max_t,
            fillcolor="rgba(16, 185, 129, 0.09)",
            line_width=0,
            annotation_text="Resumed movement",
            annotation_position="top right",
        )
    if fall_x is not None:
        fig.add_vline(
            x=fall_x,
            line_color="#EF4444",
            line_dash="dash",
            line_width=2,
            annotation_text="Suspected fall",
            annotation_position="top",
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111C2E",
        plot_bgcolor="#0B1424",
        xaxis_title="Elapsed Time (s)",
        yaxis_title="Amplitude / Normalized",
        height=380,
        margin=dict(l=40, r=20, t=35, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_analysis(snap: dict[str, Any]) -> None:
    pf = snap.get("post_fall_status") or {}
    priority = str(pf.get("alert_priority", "none")).upper().replace("_", " ")
    rule = snap.get("active_stage1_rule", "signal_only")

    st.subheader(f"[{snap['source_type']} · REPLAY] Session `{snap['session_id']}`")
    st.caption(
        f"Frames analyzed: **{snap.get('frames_total', '—')}** "
        f"({'truncated' if snap.get('truncated') else 'full recording'}) | "
        f"Model: `{snap.get('model_version', 'none')}` | "
        f"Detection mode: `{rule}` | {snap.get('classifier_note', '')}"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Alert Priority", priority)
    k2.metric("Alerts Raised", len(snap.get("alerts_raised", [])))
    k3.metric(
        "Max Post-Fall Inactivity",
        f"{float(pf.get('max_contiguous_inactivity_s', 0.0)):.1f} s"
        if pf.get("has_suspected_fall")
        else "—",
    )
    k4.metric(
        "Sustained Movement Resumed",
        f"{float(pf['resumed_elapsed_s']):.2f} s"
        if pf.get("resumed_elapsed_s") is not None
        else "—",
    )

    if pf.get("alert_priority") == "high_priority":
        st.error(f"**HIGH PRIORITY:** {pf.get('recommended_action', '')}")
    elif pf.get("alert_priority") == "uncertain":
        st.warning(f"**UNCERTAIN:** {pf.get('recommended_action', '')}")
    elif pf.get("has_suspected_fall"):
        st.warning(f"**STANDARD ALERT:** {pf.get('recommended_action', '')}")
    else:
        st.success(pf.get("recommended_action", "Normal monitoring — no suspected fall detected."))

    if pf.get("has_suspected_fall"):
        st.info(
            f"**Alert Preserved:** {pf.get('note', '')} "
            f"*(Prolonged inactivity escalation threshold: {pf.get('prolonged_inactivity_threshold_s', 10.0)} s "
            "— research-only demo setting, not medically validated.)*"
        )

    _render_csi_chart(snap)

    if snap.get("decisions") and len(snap["decisions"]) <= 5 and not snap.get("alerts_raised"):
        st.warning(
            f"**Short Clip Notice:** Produced only {len(snap['decisions'])} window(s), shorter than "
            "Stage 2's 5-window temporal verification horizon (~4.5 s). Showing classification output only."
        )

    timeline = snap.get("activity_timeline") or []
    if timeline:
        st.subheader("Timestamped Activity Timeline")
        segs = _group_timeline_segments(timeline)
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Start (s)": s["start_s"],
                        "End (s)": s["end_s"],
                        "Phase / Activity": s["label"],
                        "Windows": s["windows"],
                    }
                    for s in segs
                ]
            ),
            use_container_width=True,
        )

    if snap.get("decisions"):
        with st.expander("Window-Level Decisions", expanded=False):
            st.dataframe(pd.DataFrame(snap["decisions"]).tail(30), use_container_width=True)


def main() -> None:
    if not _check_auth():
        return

    svc = _get_session_service()
    actor = str(st.session_state.get("ws_auth_user", "operator"))

    st.sidebar.title("WiFiSense V2")
    st.sidebar.caption("Self-Contained Streamlit Cloud Edition")
    st.sidebar.write(f"Signed in: `{actor}`")
    if st.session_state.get("ws_authenticated") and st.sidebar.button("Sign Out"):
        st.session_state.clear()
        st.rerun()

    page = st.sidebar.radio(
        "Navigation",
        ["Overview & Upload", "Alerts & Review", "Analytics", "About & Limitations"],
    )

    active_rule, rule_note = svc._resolve_stage1_rule()  # noqa: SLF001
    st.sidebar.markdown("---")
    st.sidebar.caption(f"Active model: `{svc.active_model_version}`")
    st.sidebar.caption(f"Mode: `{active_rule}`")

    if page == "Overview & Upload":
        st.title("WiFiSense V2 — CSI Fall Detection & Post-Fall Tracking")
        st.warning(DISCLAIMER)
        if svc.active_model_version == "none":
            st.info(
                "**No trained `.joblib` model bundled.** Running safely in **`signal_only`** mode "
                "(distinguishes movement, inactivity, and unknown without fabricating activity labels)."
            )

        c1, c2 = st.columns([2, 1])
        with c1:
            uploaded = st.file_uploader(
                "Upload CSI recording (.csv or .jsonl, <= 20 MB; .pkl forbidden)",
                type=["csv", "jsonl"],
            )
            src_label = st.selectbox("Data Source Label", ["SIMULATED", "PUBLIC DATASET", "REAL"])
            if uploaded is not None and st.button("Upload & Detect", type="primary"):
                try:
                    src = DataSourceType(src_label)
                    saved = svc.save_validated_upload(
                        original_filename=uploaded.name,
                        content=uploaded.getvalue(),
                        source_type=src,
                        actor=actor,
                    )
                    snap = svc.replay_file(
                        file_path=saved["path"],
                        source_type=src,
                        actor=actor,
                    )
                    st.session_state["ws_latest_snap"] = snap
                    st.success(
                        f"Analyzed {snap['frames_total']} frames from `{uploaded.name}` "
                        f"({len(snap['alerts_raised'])} alert(s) raised)."
                    )
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Validation / analysis failed: {exc}")

        with c2:
            st.markdown("#### Quick Simulated Demo")
            dur = st.number_input("Duration (s)", min_value=15.0, max_value=120.0, value=45.0, step=5.0)
            seed = st.number_input("Seed", min_value=1, value=101, step=1)
            if st.button("Run SIMULATED Demo"):
                snap = svc.replay_simulated_demo(seed=int(seed), duration_seconds=float(dur), actor=actor)
                st.session_state["ws_latest_snap"] = snap
                st.success(f"Simulated demo completed ({snap['frames_total']} frames).")

        snap = st.session_state.get("ws_latest_snap") or svc.latest_live_snapshot
        if snap:
            _render_analysis(snap)
        else:
            st.info("Upload a CSV/JSONL recording or run the simulated demo to inspect results.")

    elif page == "Alerts & Review":
        st.title("Alerts & Human Review")
        st.info(f"Active Stage 1 rule: `{active_rule}` — {rule_note}")
        stats = svc.repo.count_alert_stats()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Alerts", stats["total_alerts"])
        m2.metric("REAL Alerts", stats["real_alerts"])
        m3.metric("Replay Alerts", stats["replay_alerts"])
        m4.metric("Unreviewed", stats["unreviewed_alerts"])

        alerts = svc.repo.list_alerts(limit=100)
        if not alerts:
            st.write("No alerts recorded in this session yet.")
        for al in alerts:
            with st.expander(
                f"[REPLAY: {al['source_type']}] {al['alert_text']} | {al['created_at_utc']} | Review: {al['review_status']}",
                expanded=(al["review_status"] == "not_reviewed"),
            ):
                st.write(
                    f"ID: `{al['alert_id']}` | Model: `{al['model_version']}` | "
                    f"Rule: `{al['stage1_rule']}` | Quality: `{al['signal_quality']}`"
                )
                col_a, col_b = st.columns([1, 2])
                with col_a:
                    if not al["acknowledged"] and st.button("Acknowledge", key=f"ack_{al['alert_id']}"):
                        svc.repo.acknowledge_alert(al["alert_id"], actor=actor)
                        st.rerun()
                with col_b:
                    statuses = ["not_reviewed", "confirmed", "false_alarm", "uncertain"]
                    new_st = st.selectbox(
                        "Review Status",
                        statuses,
                        index=statuses.index(al["review_status"]),
                        key=f"st_{al['alert_id']}",
                    )
                    note = st.text_input("Notes", key=f"note_{al['alert_id']}")
                    if st.button("Save Review", key=f"save_{al['alert_id']}"):
                        svc.repo.review_alert(al["alert_id"], new_st, reviewer=actor, notes=note)
                        st.rerun()

    elif page == "Analytics":
        st.title("Evaluation Benchmarks (PUBLIC DATASET)")
        analytics = svc.get_analytics()
        for b in analytics["banners"]:
            st.warning(b)
        p4 = analytics.get("phase4_evaluation")
        if p4 and "models" in p4:
            rows = [
                {
                    "Model": name,
                    "Macro F1": m["macro_f1_raw_top_class"],
                    "Balanced Acc": m["balanced_accuracy_raw_top_class"],
                    "Rejection Rate": m["rejection_rate"],
                    "Accepted Acc": m["accepted_accuracy"],
                    "Fall Status": m["fall_detection_status"],
                }
                for name, m in p4["models"].items()
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.write("No evaluation report available.")

    else:
        st.title("About WiFiSense V2 & Known Limitations")
        st.warning(DISCLAIMER)
        st.markdown(
            """
            - **Architecture:** Self-contained Streamlit entrypoint running the full WiFiSense V2 backend
              in-process (no FastAPI server required). The React + FastAPI stack remains preserved separately.
            - **Session Isolation:** Each visitor session gets its own temporary SQLite database and upload
              directory under the OS temp folder (never shared across users, never committed to Git).
            - **Model Availability:** Restricted `RS2002/WiFall` data and derived `.joblib` binaries are
              excluded from the public repo; cloud deployments run cleanly in `signal_only` fallback mode.
            - **Alert Prioritization (Phase 8):** Escalates alerts to `HIGH PRIORITY` after `10.0 s` of
              contiguous post-fall inactivity (research-only demo threshold, **not** medically validated).
              Brief 1–2 window trailing spikes after a fall are filtered as `post_fall_transient`.
            - **Hardware Status:** Physical ESP32-S3 CSI validation and real-world fall detection accuracy
              remain **PENDING**.
            """
        )


if __name__ == "__main__":
    main()
