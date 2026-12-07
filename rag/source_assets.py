"""Private revision objects and the campus worker's ephemeral parse checkpoint."""

import asyncio
import json
import re
import shutil
from pathlib import Path
from urllib.parse import quote

from .errors import InvalidDocument


TEMPORARY_KINDS = {"mineru_middle", "raw_book", "visual_records"}
ENCODED_MEDIA = re.compile(
    rb'data:[^"\s,]{0,160};base64,[a-z0-9+/]{4}|"image_base64"\s*:\s*"[a-z0-9+/]{4}', re.I)


def validate_index_text(bundle):
    for name in ("blocks.jsonl", "chunks.jsonl"):
        with (bundle / name).open("rb") as records:
            if any(ENCODED_MEDIA.search(record) for record in records):
                raise InvalidDocument("embedded_binary_in_evidence")


def asset_prefix(job):
    user = quote(str(job["user_id"]), safe="")
    return f"interviewmate-rag/users/u-{user}/{job['document_id']}/{job['revision_id']}/assets/"


def read_manifest(bundle):
    document = json.loads((bundle / "document.json").read_text(encoding="utf-8"))
    document["assets"] = [a for a in document["assets"] if a["kind"] not in TEMPORARY_KINDS]
    for field in ("mineru_asset_id", "book_md_asset_id", "image_records_asset_id"):
        document.pop(field, None)
    return document


def cache_bundle(bundle, checkpoint):
    # Called with the revision locked. A partial copy is never a readable checkpoint.
    stage = checkpoint.with_suffix(".parsing")
    remove_directory(stage)
    stage.mkdir()
    document = read_manifest(bundle)
    for name in ("blocks.jsonl", "chunks.jsonl"):
        shutil.copyfile(bundle / name, stage / name)
    for asset in document["assets"]:
        if asset["kind"] != "original":
            dest = stage / asset["path"]
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(bundle / asset["path"], dest)
    (stage / "document.json").write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    stage.replace(checkpoint)


def remove_directory(path: Path):
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        pass


async def finish_io(awaitable):
    # Keep the PG fence until an in-flight filesystem or object write has stopped.
    task = asyncio.create_task(awaitable)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise
