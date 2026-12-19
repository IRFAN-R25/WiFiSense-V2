"""Run Phase 5 Stage 1 vs Stage 1+2 ablation on separate selection and reporting streams."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.features.config import FeatureConfig
from backend.hardware.file_playback import FilePlaybackAdapter
from backend.hardware.models import DataSourceType
from backend.models.artifacts import load_verified_bundle
from backend.preprocessing.config import PreprocessingConfig
from backend.verification.ablation import (
    ABLATION_PENDING_STATEMENT,
    SIMULATED_CIRCULARITY_NOTE,
    AblationConfigMetrics,
    AblationReport,
    generate_continuous_stream,
    run_stream_verification,
    select_thresholds_on_selection_streams,
)
from backend.verification.config import AlertConfig, VerificationConfig


def _aggregate_metrics(
    runs: list[AblationConfigMetrics], config_name: str, source_type: str
) -> AblationConfigMetrics:
    tot_h = sum(r.total_hours for r in runs)
    tot_ev = sum(r.total_events for r in runs)
    det_ev = sum(r.detected_events for r in runs)
    tot_fa = sum(r.false_alarms for r in runs)
    tot_sup = sum(r.suppressed_duplicates for r in runs)
    delays = [r.mean_detection_delay_s for r in runs if r.mean_detection_delay_s is not None]
    return AblationConfigMetrics(
        config_name=config_name,
        source_type=source_type,
        total_hours=round(tot_h, 4),
        total_events=tot_ev,
        detected_events=det_ev,
        event_recall=round(det_ev / tot_ev, 4) if tot_ev > 0 else None,
        false_alarms=tot_fa,
        false_alarms_per_hour=round(tot_fa / max(tot_h, 1e-6), 2),
        mean_detection_delay_s=round(sum(delays) / len(delays), 3) if delays else None,
        suppressed_duplicates=tot_sup,
        active_stage1_rule=runs[0].active_stage1_rule,
    )


def _render_ablation_markdown(report: AblationReport) -> str:
    lines = [
        "# Wi-FiSense Phase 5 Verification Ablation Report",
        "",
        f"> **PENDING STATEMENT:** {report.pending_statement}",
        ">",
        f"> **METHODOLOGICAL LIMITATION:** {report.circularity_disclaimer}",
        "",
        f"- **Threshold-selection seeds (SIMULATED):** `{report.selection_seeds}`",
        f"- **Reporting seeds (SIMULATED, strictly disjoint):** `{report.reporting_seeds}`",
        f"- **Selected thresholds:** `{report.selected_thresholds}`",
        "",
        "## 1. Simulated Continuous Streams (With vs Without Stage 2)",
        "",
        "| Configuration | Source Type | Hours | Events | Detected | Recall | False Alarms | False Alarms / Hr | Mean Delay (s) | Suppressed Duplicates | Active Rule |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in report.simulated_results:
        lines.append(
            f"| {r.config_name} | {r.source_type} | {r.total_hours:.3f} | {r.total_events} | "
            f"{r.detected_events} | {r.event_recall} | {r.false_alarms} | "
            f"{r.false_alarms_per_hour:.2f} | {r.mean_detection_delay_s} | "
            f"{r.suppressed_duplicates} | `{r.active_stage1_rule}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Public Dataset Continuous Replay (Zero Falls — Any Alert Is a False Alarm)",
            "",
            "| Configuration | Source Type | Hours | False Alarms | False Alarms / Hr | Suppressed Duplicates | Active Rule |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for r in report.public_dataset_replay_results:
        lines.append(
            f"| {r.config_name} | {r.source_type} | {r.total_hours:.3f} | {r.false_alarms} | "
            f"{r.false_alarms_per_hour:.2f} | {r.suppressed_duplicates} | `{r.active_stage1_rule}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Threshold Sensitivity Sweep (Selection Streams Only)",
            "",
            "| `min_peak_change_rate` | `max_post_event_activity` | Event Recall | False Alarms / Hr | Suppressed Duplicates |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for pt in report.sensitivity_sweep:
        lines.append(
            f"| {pt.min_peak_change_rate} | {pt.max_post_event_activity} | "
            f"{pt.event_recall} | {pt.false_alarms_per_hour:.2f} | {pt.suppressed_duplicates} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    cfg_path = "config/default_config.yaml"
    pre_cfg = PreprocessingConfig.from_yaml(cfg_path)
    feat_cfg = FeatureConfig.from_yaml(cfg_path)
    base_ver_cfg = VerificationConfig.from_yaml(cfg_path)
    alert_cfg = AlertConfig.from_yaml(cfg_path)

    selection_seeds = [11, 12]
    reporting_seeds = [101, 102, 103, 104, 105]

    tuned_cfg, sweep = select_thresholds_on_selection_streams(
        selection_seeds=selection_seeds,
        pre_cfg=pre_cfg,
        feat_cfg=feat_cfg,
        base_ver_cfg=base_ver_cfg,
        alert_cfg=alert_cfg,
    )

    sim_s1_runs = []
    sim_s2_runs = []
    for s in reporting_seeds:
        frames, events = generate_continuous_stream(seed=s)
        m1, _ = run_stream_verification(
            frames,
            events,
            pre_cfg,
            feat_cfg,
            tuned_cfg,
            alert_cfg,
            use_stage2=False,
            session_id=f"rep_sim_{s}",
        )
        m2, _ = run_stream_verification(
            frames,
            events,
            pre_cfg,
            feat_cfg,
            tuned_cfg,
            alert_cfg,
            use_stage2=True,
            session_id=f"rep_sim_{s}",
        )
        sim_s1_runs.append(m1)
        sim_s2_runs.append(m2)

    sim_results = [
        _aggregate_metrics(sim_s1_runs, "Stage 1 only", DataSourceType.SIMULATED.value),
        _aggregate_metrics(sim_s2_runs, "Stage 1 + Stage 2", DataSourceType.SIMULATED.value),
    ]

    # Public dataset continuous replay on Zenodo 7791532 walking & standing (0 falls)
    bundle_path = Path("trained_models/v0.1.0-zenodo7791532-baseline")
    zen_model = load_verified_bundle(bundle_path) if bundle_path.exists() else None
    pub_s1_runs = []
    pub_s2_runs = []
    for name in ("walking", "standing"):
        zp = Path(f"datasets/raw/zenodo_7791532_csi_traces/{name}.zip")
        if not zp.exists():
            continue
        adapter = FilePlaybackAdapter(
            zp,
            source_type=DataSourceType.PUBLIC_DATASET,
            source_name=f"zenodo_7791532_{name}",
            assumed_rate_hz=pre_cfg.target_rate_hz,
        )
        with adapter:
            p_frames = list(adapter.iter_frames())
        for use_s2, bucket in ((False, pub_s1_runs), (True, pub_s2_runs)):
            m, _ = run_stream_verification(
                frames=p_frames,
                fall_events=[],
                pre_cfg=pre_cfg,
                feat_cfg=feat_cfg,
                ver_cfg=tuned_cfg,
                alert_cfg=alert_cfg,
                use_stage2=use_s2,
                session_id=f"pub_zenodo_{name}",
                model=zen_model,
                model_version="v0.1.0-zenodo7791532-baseline",
            )
            bucket.append(m)

    pub_results = []
    if pub_s1_runs and pub_s2_runs:
        pub_results = [
            _aggregate_metrics(pub_s1_runs, "Stage 1 only", DataSourceType.PUBLIC_DATASET.value),
            _aggregate_metrics(pub_s2_runs, "Stage 1 + Stage 2", DataSourceType.PUBLIC_DATASET.value),
        ]

    report = AblationReport(
        pending_statement=ABLATION_PENDING_STATEMENT,
        circularity_disclaimer=SIMULATED_CIRCULARITY_NOTE,
        selection_seeds=selection_seeds,
        reporting_seeds=reporting_seeds,
        selected_thresholds={
            "min_peak_change_rate": tuned_cfg.stage1.min_peak_change_rate,
            "max_post_to_pre_ratio": tuned_cfg.stage1.max_post_to_pre_ratio,
            "max_post_event_activity": tuned_cfg.stage2.max_post_event_activity,
            "min_post_reduction_ratio": tuned_cfg.stage2.min_post_reduction_ratio,
            "min_consistent_windows": float(tuned_cfg.stage2.min_consistent_windows),
        },
        simulated_results=sim_results,
        public_dataset_replay_results=pub_results,
        sensitivity_sweep=sweep,
    )

    out_dir = Path("evaluation/verification")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ablation_report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    (out_dir / "ablation_report.md").write_text(
        _render_ablation_markdown(report), encoding="utf-8"
    )
    print(report.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
