"""Replay the five archived revisions without access to the vision endpoint."""

import argparse
import gzip
import json
from pathlib import Path

from rag.evidence import read_lines
from rag.preprocess import build
from rag.vision import CONTEXT_PROMPT_VERSION, VisionConfig
from tools.manual_evidence_experiment import RecordedFigures


def main():
    p = argparse.ArgumentParser()
    p.add_argument("full", type=Path, help="extracted 全本 directory")
    p.add_argument("out", type=Path)
    p.add_argument("--target", type=int, default=700)
    args = p.parse_args()
    if args.full.resolve() == args.out.resolve():
        p.error("use a different output directory")
    for path in sorted(args.full.glob("*/document.json")):
        folder = path.parent
        doc = json.loads(path.read_text(encoding="utf8"))
        assets = {a["asset_id"]: folder / a["path"] for a in doc["assets"]}
        raw = assets[doc["original_asset_id"]]
        mid = json.loads(gzip.decompress(assets[doc["mineru_asset_id"]].read_bytes()))
        records = read_lines(folder / "audit.jsonl")
        model = next(
            r["result"]["model"] for r in records if r["reason"] == "image_vision"
        )
        config = VisionConfig(
            "", model, "", args.out, prompt_version=CONTEXT_PROMPT_VERSION
        )
        _, chunks = build(
            raw,
            args.out / folder.name,
            filename=doc["filename"],
            middle=mid,
            raw_markdown=assets[doc["book_md_asset_id"]].read_bytes(),
            target=args.target,
            overlap=min(doc.get("chunk_overlap",100),args.target-1),
            document_id=doc["document_id"],
            revision_id=doc["revision_id"],
            client=RecordedFigures(records, config),
        )
        if args.target == doc["chunk_target"]:
            actual = chunks
            if not doc.get("section_chunk_version"):
                from tools.legacy_manual_chunks import make_chunks as old_chunks

                original = read_lines(folder/"blocks.jsonl")
                actual = old_chunks(original,args.target)
                new_blocks = read_lines(args.out/folder.name/"blocks.jsonl")
                if ({b["block_id"]: (b["content"],b["locator"]) for b in new_blocks}
                        != {b["block_id"]: (b["content"],b["locator"]) for b in original}):
                    raise RuntimeError(f"source differs for {folder.name}")
            if actual != read_lines(folder / "chunks.jsonl"):
                raise RuntimeError(f"replay differs for {folder.name}")
        print(f"{folder.name} {len(chunks)}", flush=True)


if __name__ == "__main__":
    main()
