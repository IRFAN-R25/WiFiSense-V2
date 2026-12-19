"""Create and validate real-recording session metadata manifests before training."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REQUIRED_METADATA_FIELDS = (
    "session_id",
    "participant_id",
    "environment_id",
    "receiver_placement",
    "activity_label",
)


def validate_session_manifest(payload: dict[str, object]) -> list[str]:
    """Return list of missing/blank required metadata fields."""
    errors: list[str] = []
    for field in REQUIRED_METADATA_FIELDS:
        val = payload.get(field)
        if val is None or not str(val).strip():
            errors.append(f"Missing required field: {field}")
    return errors


def create_session_manifest(
    session_id: str,
    participant_id: str,
    environment_id: str,
    receiver_placement: str,
    activity_label: str,
    channel: int = 6,
    source_type: str = "REAL",
    out_dir: str | Path = "datasets/recordings",
) -> Path:
    """Create and validate a session metadata file ready for recording."""
    payload = {
        "session_id": session_id.strip(),
        "participant_id": participant_id.strip(),
        "environment_id": environment_id.strip(),
        "receiver_placement": receiver_placement.strip(),
        "activity_label": activity_label.strip(),
        "channel_24ghz": channel,
        "source_type": source_type,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "consent_verified": True,
        "ready_for_training": False,
    }
    errs = validate_session_manifest(payload)
    if errs:
        raise ValueError("; ".join(errs))
    payload["ready_for_training"] = True

    dest_dir = Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / f"{session_id}.session.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create or validate a Wi-FiSense recording session manifest."
    )
    parser.add_argument("--validate-only", default=None, help="Existing .session.json to check.")
    parser.add_argument("--session-id", default="")
    parser.add_argument("--participant", default="")
    parser.add_argument("--environment", default="")
    parser.add_argument("--placement", default="")
    parser.add_argument("--label", default="")
    parser.add_argument("--channel", type=int, default=6)
    parser.add_argument("--out-dir", default="datasets/recordings")
    args = parser.parse_args()

    if args.validate_only:
        data = json.loads(Path(args.validate_only).read_text(encoding="utf-8"))
        errs = validate_session_manifest(data)
        if errs:
            print(json.dumps({"valid": False, "errors": errs}, indent=2))
            return 1
        print(json.dumps({"valid": True, "session_id": data["session_id"]}, indent=2))
        return 0

    try:
        out = create_session_manifest(
            session_id=args.session_id,
            participant_id=args.participant,
            environment_id=args.environment,
            receiver_placement=args.placement,
            activity_label=args.label,
            channel=args.channel,
            out_dir=args.out_dir,
        )
    except ValueError as exc:
        print(json.dumps({"created": False, "error": str(exc)}, indent=2))
        return 1

    print(json.dumps({"created": True, "manifest_path": str(out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
