#!/bin/sh
set -u
cd "$(dirname "$0")"
mkdir -p logs
docker compose --progress plain build
result=$?
printf '%s\n' "$result" > logs/build.exit
exit "$result"
