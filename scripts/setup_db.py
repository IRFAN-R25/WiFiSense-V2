"""Initialize SQLite database and register verified models."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.api.service import PipelineService


def main() -> int:
    parser = argparse.ArgumentParser(description="Initialize Wi-FiSense SQLite database.")
    parser.add_argument("--db-path", default="datasets/wifisense.db")
    parser.add_argument("--admin-user", default=None)
    parser.add_argument("--admin-password-env", default="WIFISENSE_ADMIN_PASSWORD")
    args = parser.parse_args()

    svc = PipelineService(db_path=args.db_path)
    if args.admin_user:
        pw = os.environ.get(args.admin_password_env, "")
        if not pw:
            print(
                f"Environment variable {args.admin_password_env} not set; skipping admin creation."
            )
        else:
            svc.repo.create_user(args.admin_user, pw, role="admin")
            print(f"Created admin user: {args.admin_user}")

    print(
        f"Database ready at {svc.repo.db_path} | Active model: {svc.active_model_version}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
