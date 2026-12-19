"""Initialize SQLite database and register verified models."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.api.service import PipelineService


def main() -> int:
    load_dotenv(override=False)
    parser = argparse.ArgumentParser(description="Initialize Wi-FiSense SQLite database.")
    parser.add_argument("--db-path", default="datasets/wifisense.db")
    parser.add_argument("--reset", action="store_true", help="Remove existing DB file before initializing.")
    parser.add_argument("--admin-user", default=None)
    parser.add_argument("--admin-password-env", default="WIFISENSE_ADMIN_PASSWORD")
    args = parser.parse_args()

    db_file = Path(args.db_path)
    if args.reset and db_file.exists():
        db_file.unlink()
        print(f"Removed existing database at {db_file}")

    svc = PipelineService(db_path=args.db_path)
    if args.admin_user:
        pw = os.environ.get(args.admin_password_env, "")
        if not pw:
            print(
                f"Environment variable {args.admin_password_env} not set; skipping admin creation."
            )
        elif svc.repo.get_user_by_username(args.admin_user) is None:
            svc.repo.create_user(args.admin_user, pw, role="admin")
            print(f"Created admin user: {args.admin_user}")
        else:
            print(f"Admin user already exists: {args.admin_user}")

    print(
        f"Database ready at {svc.repo.db_path} | Active model: {svc.active_model_version}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
