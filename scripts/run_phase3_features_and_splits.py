"""Phase 3 verification script: feature extraction speed, public feature tables, and splits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.features.config import FeatureConfig, FeatureSelectionConfig, SplittingConfig
from backend.features.extractor import CSIFeatureExtractor
from backend.features.selector import FeaturePipeline
from backend.features.splitter import (
    SessionRecord,
    preprocess_and_window_splits,
    split_sessions,
)
from backend.hardware.file_playback import FilePlaybackAdapter
from backend.hardware.models import DataSourceType
from backend.hardware.simulator import SimulatedCSIAdapter
from backend.preprocessing.config import PreprocessingConfig
from backend.preprocessing.pipeline import CSIPreprocessor


def main() -> int:
    out_dir = Path("evaluation/features")
    out_dir.mkdir(parents=True, exist_ok=True)

    pre_cfg = PreprocessingConfig.from_yaml("config/default_config.yaml")
    feat_cfg = FeatureConfig.from_yaml("config/default_config.yaml")
    sel_cfg = FeatureSelectionConfig.from_yaml("config/default_config.yaml")

    preproc = CSIPreprocessor(pre_cfg)
    extractor = CSIFeatureExtractor(feat_cfg)

    summary: dict[str, object] = {}

    # 1. Public Dataset #1: Zenodo 7791532 (30 subchannels, walking, CC BY 4.0)
    z_path = Path("datasets/raw/zenodo_7791532_csi_traces/walking.zip")
    if z_path.exists():
        adapter = FilePlaybackAdapter(
            z_path,
            source_type=DataSourceType.PUBLIC_DATASET,
            source_name="zenodo_7791532_walking",
            assumed_rate_hz=pre_cfg.target_rate_hz,
        )
        with adapter:
            frames = list(adapter.iter_frames(max_frames=3000))
        sess = preproc.process(
            frames,
            session_id="zenodo_7791532_walk_chunk",
            participant_id="P_ZENODO_UNKNOWN",
            environment_id="env_zenodo",
        )
        df_z, rep_z = extractor.extract_table(sess.windows)
        csv_z = out_dir / "public_zenodo_walking_features.csv"
        df_z.to_csv(csv_z, index=False)
        summary["public_zenodo_walking"] = {
            "source_type": DataSourceType.PUBLIC_DATASET.value,
            "hardware_profile": "30-subchannel (.mat)",
            "csv_path": str(csv_z),
            "report": rep_z.model_dump(),
        }

    # 2. Public Dataset #2: HF ESP32 router CSI (64 subcarriers, unmapped labels) - kept separate!
    hf_files = sorted(Path("datasets/raw/hf_wifi_csi_esp32").glob("*.data"))
    if hf_files:
        hf_windows = []
        for idx, fp in enumerate(hf_files):
            adapter = FilePlaybackAdapter(
                fp,
                source_type=DataSourceType.PUBLIC_DATASET,
                source_name="hf_esp32_router_csi",
                assumed_rate_hz=pre_cfg.target_rate_hz,
                strict=False,
            )
            with adapter:
                frames = list(adapter.iter_frames())
            # Keep activity_label explicitly unmapped (e.g., unmapped_label_00)
            raw_lbl = fp.stem.split("_test1")[0].split("id_person_01_")[-1]
            for f in frames:
                f.activity_label = f"unmapped_{raw_lbl}"
            sess = preproc.process(
                frames,
                session_id=f"hf_esp32_{idx:02d}",
                participant_id="id_person_01",
                environment_id="hf_router_env",
            )
            hf_windows.extend(sess.windows)
        df_hf, rep_hf = extractor.extract_table(hf_windows)
        csv_hf = out_dir / "public_hf_esp32_features.csv"
        df_hf.to_csv(csv_hf, index=False)
        summary["public_hf_esp32"] = {
            "source_type": DataSourceType.PUBLIC_DATASET.value,
            "hardware_profile": "64-subcarrier ESP32 CSI_DATA",
            "csv_path": str(csv_hf),
            "report": rep_hf.model_dump(),
        }

    # 3. Leakage-safe LOPO split & train-only feature selection demo on SIMULATED multi-room sessions
    sim_sessions: list[SessionRecord] = []
    for p_idx, pid in enumerate(["P_SIM_01", "P_SIM_02", "P_SIM_03"]):
        for e_idx, env in enumerate(["room_a", "room_b"]):
            for act in ["walking", "fall_like"]:
                sim = SimulatedCSIAdapter(
                    num_frames=350,
                    num_subcarriers=52,
                    activity_label=act,
                    seed=100 * p_idx + 10 * e_idx + (1 if act == "fall_like" else 2),
                )
                with sim:
                    s_frames = list(sim.iter_frames())
                sim_sessions.append(
                    SessionRecord(
                        session_id=f"sim_{pid}_{env}_{act}",
                        frames=s_frames,
                        participant_id=pid,
                        environment_id=env,
                        hardware_profile="simulated_52sc",
                    )
                )

    lopo_cfg = SplittingConfig(mode="leave_one_participant_out", seed=42)
    splits = split_sessions(sim_sessions, lopo_cfg, holdout_group="P_SIM_03")
    manifest_path = splits.manifest.save_json(out_dir / "sim_lopo_split_manifest.json")
    win_splits = preprocess_and_window_splits(
        splits,
        pre_cfg.model_copy(update={"normalization_mode": "train_fit"}),
    )

    df_train, rep_sim_train = extractor.extract_table(win_splits["train"])
    pipeline = FeaturePipeline(sel_cfg)
    sel_report = pipeline.fit(df_train, extractor.feature_names)
    sel_path = out_dir / "sim_feature_selection_report.json"
    sel_path.write_text(sel_report.model_dump_json(indent=2), encoding="utf-8")

    summary["simulated_lopo_selection"] = {
        "source_type": DataSourceType.SIMULATED.value,
        "split_manifest": str(manifest_path),
        "selection_report_path": str(sel_path),
        "extraction_report": rep_sim_train.model_dump(),
        "kept_feature_count": len(sel_report.kept_features),
        "kept_features": sel_report.kept_features,
    }

    (out_dir / "phase3_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
