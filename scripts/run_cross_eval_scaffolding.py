"""Run Phase 7 LOEO and LOPO evaluation scaffolding on SIMULATED data only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.features.config import FeatureConfig, FeatureSelectionConfig
from backend.features.splitter import SessionRecord
from backend.hardware.simulator import SimulatedCSIAdapter
from backend.models.config import ModelTrainingConfig
from backend.models.cross_eval import run_grouped_holdout_evaluation
from backend.preprocessing.config import PreprocessingConfig


def build_simulated_multi_env_sessions() -> list[SessionRecord]:
    sessions: list[SessionRecord] = []
    for p_idx, pid in enumerate(["P_SIM_01", "P_SIM_02", "P_SIM_03"]):
        for e_idx, env in enumerate(["room_a", "room_b", "room_c"]):
            for act in ("walking", "sitting"):
                sim = SimulatedCSIAdapter(
                    num_frames=260,
                    num_subcarriers=16,
                    activity_label=act,
                    seed=100 * p_idx + 10 * e_idx + (1 if act == "walking" else 2),
                )
                with sim:
                    frames = list(sim.iter_frames())
                sessions.append(
                    SessionRecord(
                        session_id=f"sim_{pid}_{env}_{act}",
                        frames=frames,
                        participant_id=pid,
                        environment_id=env,
                        hardware_profile="sim_16sc",
                    )
                )
    return sessions


def main() -> int:
    sessions = build_simulated_multi_env_sessions()
    pre_cfg = PreprocessingConfig(
        target_rate_hz=100.0,
        outlier_method="none",
        filter_method="none",
        window_seconds=1.5,
        stride_seconds=0.5,
    )
    feat_cfg = FeatureConfig()
    sel_cfg = FeatureSelectionConfig(top_k_features=10, seed=42)
    mod_cfg = ModelTrainingConfig(
        random_seed=42,
        cv_folds=2,
        rf_n_estimators=[20],
        rf_max_depth=[5],
        rf_min_samples_leaf=[1],
        svm_c_values=[1.0],
        svm_gamma_values=["scale"],
    )

    out_dir = Path("evaluation/models/cross_eval_simulated")
    loeo = run_grouped_holdout_evaluation(
        sessions,
        mode="leave_one_environment_out",
        holdout_group="room_c",
        pre_cfg=pre_cfg,
        feat_cfg=feat_cfg,
        sel_cfg=sel_cfg,
        mod_cfg=mod_cfg,
        version="v0-sim-loeo",
        output_dir=out_dir,
    )
    lopo = run_grouped_holdout_evaluation(
        sessions,
        mode="leave_one_participant_out",
        holdout_group="P_SIM_03",
        pre_cfg=pre_cfg,
        feat_cfg=feat_cfg,
        sel_cfg=sel_cfg,
        mod_cfg=mod_cfg,
        version="v0-sim-lopo",
        output_dir=out_dir,
    )
    print(
        json.dumps(
            {
                "loeo_selected": loeo.selected_model,
                "lopo_selected": lopo.selected_model,
                "output_dir": str(out_dir),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
