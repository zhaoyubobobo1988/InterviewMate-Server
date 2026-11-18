"""Hashed per-user API keys; management never prints plaintext credentials."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets


def read_users(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or set(payload) != {"users"} or not isinstance(payload["users"], list):
        raise ValueError("User registry must contain a users list")
    ids, hashes = set(), set()
    for entry in payload["users"]:
        if not isinstance(entry, dict) or set(entry) != {"user_id", "key_sha256", "enabled"}:
            raise ValueError("Invalid user registry entry")
        user_id, digest = entry["user_id"], entry["key_sha256"]
        if not isinstance(user_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", user_id) or user_id == "legacy":
            raise ValueError("Invalid or reserved user ID")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest) or type(entry["enabled"]) is not bool:
            raise ValueError("Invalid user key hash or enabled flag")
        if user_id in ids or digest in hashes:
            raise ValueError("Duplicate user or API key")
        ids.add(user_id)
        hashes.add(digest)
    return payload["users"]


class UserRegistry:
    def __init__(self, path):
        self.path = Path(path) if path else None
        self.signature = None
        self.keys = {}
        self.refresh()

    def refresh(self):
        if self.path is None:
            return
        stat = self.path.stat()
        signature = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        if signature != self.signature:
            entries = read_users(self.path)
            self.keys = {entry["key_sha256"]: entry["user_id"] for entry in entries if entry["enabled"]}
            self.signature = signature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add")
    add.add_argument("user_id")
    add.add_argument("--credential-file", required=True)
    disable = sub.add_parser("disable")
    disable.add_argument("user_id")
    sub.add_parser("list")
    args = parser.parse_args()
    path = Path(args.registry)
    entries = read_users(path) if path.exists() else []
    if args.command == "list":
        for entry in entries:
            print(entry["user_id"], "enabled" if entry["enabled"] else "disabled")
        return
    if args.command == "add":
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", args.user_id) or args.user_id == "legacy":
            parser.error("Invalid or reserved user ID")
        if any(entry["user_id"] == args.user_id for entry in entries):
            parser.error("User already exists")
        token = "im_" + secrets.token_urlsafe(32)
        target = Path(args.credential_file)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump({"user_id": args.user_id, "api_key": token}, stream)
            stream.write("\n")
        entries.append({"user_id": args.user_id, "key_sha256": hashlib.sha256(token.encode()).hexdigest(), "enabled": True})
    else:
        selected = [entry for entry in entries if entry["user_id"] == args.user_id]
        if not selected:
            parser.error("Unknown user")
        selected[0]["enabled"] = False
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"users": entries}, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(f"{args.command}: {args.user_id}; registry updated; no key printed")


if __name__ == "__main__":
    main()
