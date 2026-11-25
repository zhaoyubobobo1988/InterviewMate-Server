"""Database migration and trusted operator commands for InterviewMate accounts."""

import argparse
import asyncio
import json
import os
from pathlib import Path
from uuid import UUID

from psycopg import connect

from .store import PHONE, AccountError, open_store


def migrate(database_url):
    with connect(database_url) as db:
        db.execute("SELECT pg_advisory_xact_lock(hashtext('interviewmate.account_migrations'))")
        db.execute("CREATE SCHEMA IF NOT EXISTS interviewmate")
        db.execute("""
            CREATE TABLE IF NOT EXISTS interviewmate.account_migrations (
                version text PRIMARY KEY,
                applied_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        for version in ("001_accounts", "002_membership", "003_interviews", "004_campus_login", "005_campus_minute_only"):
            if db.execute("SELECT 1 FROM interviewmate.account_migrations WHERE version = %s", (version,)).fetchone():
                continue
            migration = Path(__file__).with_name(f"{version}.sql")
            db.execute(migration.read_text(encoding="utf-8"), prepare=False)
            db.execute("INSERT INTO interviewmate.account_migrations (version) VALUES (%s)", (version,))


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("migrate")

    listing = commands.add_parser("list-users")
    listing.add_argument("--user-id", type=UUID)
    listing.add_argument("--phone")
    listing.add_argument("--status", choices=("active", "disabled"))
    listing.add_argument("--offset", type=int, default=0)

    status = commands.add_parser("set-status")
    status.add_argument("user_id", type=UUID)
    status.add_argument("status", choices=("active", "disabled"))

    unbind = commands.add_parser("unbind-device")
    unbind.add_argument("user_id", type=UUID)
    unbind.add_argument("device_binding_id", type=UUID)

    for command in (status, unbind):
        command.add_argument("--actor", required=True)
        command.add_argument("--reason")

    args = parser.parse_args()
    database_url = os.environ["IM_ACCOUNTS_DATABASE_URL"]
    if args.command == "migrate":
        migrate(database_url)
        print("InterviewMate account migration applied")
        return

    if args.command == "list-users":
        if args.offset < 0:
            listing.error("--offset must be non-negative")
        if args.phone is not None and not PHONE.fullmatch(args.phone):
            listing.error("--phone must be in E.164 format")
    elif not args.actor.strip():
        parser.error("--actor must not be blank")

    try:
        async with open_store(database_url) as store:
            if args.command == "list-users":
                users = await store.list_users(
                    user_id=args.user_id, phone=args.phone, status=args.status, offset=args.offset,
                )
                print(json.dumps(users, default=str, ensure_ascii=False))
            elif args.command == "set-status":
                await store.set_status(args.user_id, args.status, actor=args.actor, reason=args.reason)
                print(f"User {args.user_id} status is {args.status}")
            else:
                await store.admin_unbind_device(args.user_id, args.device_binding_id, actor=args.actor, reason=args.reason)
                print(f"Device {args.device_binding_id} unbound")
    except AccountError as error:
        parser.error(error.code)


if __name__ == "__main__":
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(main())
