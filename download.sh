#!/bin/sh
set -u
cd "$(dirname "$0")"
mkdir -p logs
python3 -u download_model.py
result=$?
printf '%s\n' "$result" > logs/download.exit
exit "$result"
