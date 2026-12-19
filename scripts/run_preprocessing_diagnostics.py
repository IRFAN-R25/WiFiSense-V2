"""Generate Phase 2 preprocessing diagnostic plots and movement-preservation checks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.hardware.file_playback import FilePlaybackAdapter
from backend.hardware.models import DataSourceType
from backend.hardware.simulator import SimulatedCSIAdapter
from backend.preprocessing.config import PreprocessingConfig
from backend.preprocessing.pipeline import (
    CSIPreprocessor,
    evaluate_movement_preservation,
)
from backend.preprocessing.visualization import save_preprocessing_plot


def run_diagnostics(
    config_path: str | Path = "config/default_config.yaml",
    output_dir: str | Path = "evaluation/preprocessing",
    public_files: Optional[list[tuple[str | Path, str, bool]]] = None,
) -> dict[str, object]:
    """Run preprocessing diagnostics on simulated fall/walking and public datasets."""
    cfg = PreprocessingConfig.from_yaml(config_path)
    proc = CSIPreprocessor(cfg)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, object]] = []

    for activity in ("fall_like", "walking"):
        sim = SimulatedCSIAdapter(
            num_frames=400,
            num_subcarriers=52,
            sample_rate_hz=cfg.target_rate_hz,
            activity_label=activity,
            seed=101 if activity == "fall_like" else 202,
            nan_indices={45},
            gap_after_index={260: 0.08} if activity == "walking" else {},
        )
        with sim:
            frames = list(sim.iter_frames())
        sess = proc.process(
            frames,
            session_id=f"sim_{activity}_diag",
            participant_id="P_SIM_01",
            environment_id="sim_room_01",
        )
        mv = evaluate_movement_preservation(
            sess.raw_aligned,
            sess.filtered_pre_norm,
            cfg,
            segment_label=f"SIMULATED:{activity}",
        )
        html_path = save_preprocessing_plot(
            sess,
            out_dir / f"sim_{activity}_raw_vs_processed.html",
            subcarrier_pos=0,
            title_prefix=f"Simulated {activity}",
        )
        results.append(
            {
                "session_id": sess.session_id,
                "source_type": sess.source_type.value,
                "source_name": sess.source_name,
                "activity": activity,
                "windows_total": len(sess.windows),
                "windows_insufficient_quality": sum(
                    1 for w in sess.windows if w.insufficient_quality
                ),
                "movement_preservation": mv.model_dump(),
                "plot_html": str(html_path),
            }
        )

    for pub_file, pub_name, strict_mode in public_files or []:
        pub_path = Path(pub_file)
        if not pub_path.exists():
            continue
        adapter = FilePlaybackAdapter(
            file_path=pub_path,
            source_type=DataSourceType.PUBLIC_DATASET,
            source_name=pub_name,
            assumed_rate_hz=cfg.target_rate_hz,
            strict=strict_mode,
        )
        with adapter:
            pub_frames = list(adapter.iter_frames(max_frames=1000))
        sess = proc.process(
            pub_frames,
            session_id=f"pub_{pub_name}",
            participant_id="P_PUB_01",
            environment_id="pub_env_01",
        )
        mv = evaluate_movement_preservation(
            sess.raw_aligned,
            sess.filtered_pre_norm,
            cfg,
            segment_label=f"PUBLIC_DATASET:{pub_name}",
        )
        html_path = save_preprocessing_plot(
            sess,
            out_dir / f"public_{pub_name}_raw_vs_processed.html",
            subcarrier_pos=0,
            title_prefix=f"Public Dataset ({pub_name})",
        )
        results.append(
            {
                "session_id": sess.session_id,
                "source_type": sess.source_type.value,
                "source_name": sess.source_name,
                "activity": pub_frames[0].activity_label or "unmapped_label",
                "windows_total": len(sess.windows),
                "windows_insufficient_quality": sum(
                    1 for w in sess.windows if w.insufficient_quality
                ),
                "movement_preservation": mv.model_dump(),
                "plot_html": str(html_path),
            }
        )

    summary = {"config": cfg.model_dump(), "runs": results}
    report_path = out_dir / "movement_preservation_report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 2 preprocessing diagnostics and generate Plotly comparisons."
    )
    parser.add_argument("--config", default="config/default_config.yaml")
    parser.add_argument("--out-dir", default="evaluation/preprocessing")
    args = parser.parse_args()

    default_public_sources = [
        (
            "datasets/raw/zenodo_7791532_csi_traces/walking.zip",
            "zenodo_7791532_walking",
            True,
        ),
        (
            "datasets/raw/hf_wifi_csi_esp32/id_person_01_label_00_test1_dev1.data",
            "hf_esp32_router_csi",
            False,
        ),
    ]
    summary = run_diagnostics(
        config_path=args.config,
        output_dir=args.out_dir,
        public_files=default_public_sources,
    )
    print(json.dumps(summary["runs"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
