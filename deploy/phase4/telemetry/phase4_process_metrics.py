"""Measure only the calling Linux worker; never enumerate host processes."""

import os
import time
from pathlib import Path


def process_snapshot():
    try:
        # Starting after comm (which may contain spaces or parentheses), state is field 3.
        fields = Path("/proc/self/stat").read_bytes().rsplit(b")", 1)[1].split()
        threads = int(fields[20 - 3])
        rss_bytes = int(fields[24 - 3]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return [], []
    labels = {"worker": str(os.getpid())}
    return (
        [{"n": "app_process_cpu_seconds_total", "l": labels, "v": time.process_time()}],
        [{"n": "app_process_resident_bytes", "l": labels, "m": "sum", "v": rss_bytes},
         {"n": "app_process_threads", "l": labels, "m": "sum", "v": threads}],
    )
