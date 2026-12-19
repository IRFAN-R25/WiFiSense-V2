"""Wi-FiSense command-line entrypoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=False)

from backend.acquisition.recorder import AcquisitionSessionRunner
from backend.hardware.models import DataSourceType
from backend.hardware.simulator import SimulatedCSIAdapter
from scripts.check_hardware import check_hardware_capabilities


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="wifisense",
        description="Wi-FiSense privacy-preserving indoor CSI sensing prototype (research only).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    hw_cmd = sub.add_parser("check-hardware", help="Check COM ports and ESP32-S3 CSI stream.")
    hw_cmd.add_argument("--port", default=None)
    hw_cmd.add_argument("--baud", type=int, default=921600)
    hw_cmd.add_argument("--duration", type=float, default=5.0)

    sim_cmd = sub.add_parser(
        "simulate",
        help="Generate, validate, and store a SIMULATED CSI recording for software testing.",
    )
    sim_cmd.add_argument("--session-id", default="sim_demo_01")
    sim_cmd.add_argument("--frames", type=int, default=150)
    sim_cmd.add_argument("--activity", default="walking")
    sim_cmd.add_argument("--format", choices=["jsonl", "csv"], default="jsonl")
    sim_cmd.add_argument("--out-dir", default="datasets/recordings")

    rep_cmd = sub.add_parser("replay", help="Load, validate, and replay a saved CSI recording.")
    rep_cmd.add_argument("path", help="Path to recording (.jsonl or .csv).")
    rep_cmd.add_argument(
        "--source-type",
        choices=[m.value for m in DataSourceType],
        default=None,
        help="Override source type only for raw captures lacking a header label.",
    )

    api_cmd = sub.add_parser("serve-api", help="Start the local FastAPI backend server.")
    api_cmd.add_argument("--host", default="127.0.0.1")
    api_cmd.add_argument("--port", type=int, default=8000)

    ui_cmd = sub.add_parser("serve-dashboard", help="Start the local Streamlit dashboard.")
    ui_cmd.add_argument("--host", default="127.0.0.1")
    ui_cmd.add_argument("--port", type=int, default=8501)

    args = parser.parse_args()

    if args.command == "check-hardware":
        report = check_hardware_capabilities(
            port=args.port,
            baud_rate=args.baud,
            duration_seconds=args.duration,
        )
        print(report.model_dump_json(indent=2))
        return 0

    if args.command == "simulate":
        runner = AcquisitionSessionRunner(storage_dir=args.out_dir)
        adapter = SimulatedCSIAdapter(
            num_frames=args.frames,
            activity_label=args.activity,
        )
        result = runner.record(
            adapter=adapter,
            session_id=args.session_id,
            participant_id="P_SIM_01",
            environment_id="sim_room_01",
            activity_label=args.activity,
            export_format=args.format,
            notes="SIMULATED recording for software testing only.",
        )
        print(
            json.dumps(
                {
                    "data_path": str(result.data_path),
                    "meta_path": str(result.meta_path),
                    "source_type": result.metadata.source_type.value,
                    "validation_passed": result.report.passed,
                    "valid_frames": result.report.valid_frames,
                },
                indent=2,
            )
        )
        return 0 if result.report.passed else 1

    if args.command == "replay":
        runner = AcquisitionSessionRunner()
        override = DataSourceType(args.source_type) if args.source_type else None
        frames, report = runner.replay(Path(args.path), source_type=override)
        print(
            json.dumps(
                {
                    "replayed_frames": len(frames),
                    "source_type": report.source_type.value,
                    "passed": report.passed,
                    "valid_frames": report.valid_frames,
                    "invalid_frames": report.invalid_frames,
                    "packet_loss_count": report.estimated_packet_loss_count,
                    "gap_count": report.gap_count,
                    "observed_rate_hz": report.observed_rate_hz,
                },
                indent=2,
            )
        )
        return 0 if report.passed else 1

    if args.command == "serve-api":
        import uvicorn

        uvicorn.run(
            "backend.api.app:create_app",
            factory=True,
            host=args.host,
            port=args.port,
            reload=False,
        )
        return 0

    if args.command == "serve-dashboard":
        import subprocess

        return subprocess.call(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "frontend/app.py",
                "--server.address",
                args.host,
                "--server.port",
                str(args.port),
            ]
        )

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
