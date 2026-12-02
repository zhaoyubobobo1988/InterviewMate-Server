"""Revision-scoped evidence, independent of the size of retrieval chunks."""

import hashlib
import gzip
import json
import mimetypes
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid5

from .section_chunks import make_chunks


def digest(data):
    return hashlib.sha256(data).hexdigest()


def jsonl(path, records):
    with Path(path).open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(
                json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            )


def read_lines(path):
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


class Evidence:
    def __init__(
        self, folder, filename, source, kind, document_id=None, revision_id=None
    ):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        fingerprint = digest(source)
        doc = UUID(str(document_id)) if document_id else uuid5(NAMESPACE_URL, filename)
        rev = UUID(str(revision_id)) if revision_id else uuid5(doc, fingerprint)
        self.document = dict(
            document_id=str(doc),
            revision_id=str(rev),
            filename=filename,
            document_hash=fingerprint,
            document_type=kind,
        )
        self.revision = rev
        self.blocks, self.audit, self.assets = [], [], {}
        mime = {
            "md": "text/markdown",
            "pdf": "application/pdf",
            "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        }
        self.document["original_asset_id"] = self.asset(
            source, mime[kind], "original", "." + kind
        )

    def asset(self, data, mime, kind, extension=None):
        key = digest(data)
        if key not in self.assets:
            ext = extension or mimetypes.guess_extension(mime) or ".bin"
            name = "assets/" + key + ext
            target = self.folder / name
            target.parent.mkdir(exist_ok=True)
            if not target.exists():
                target.write_bytes(data)
            self.assets[key] = dict(
                asset_id=key, mime=mime, kind=kind, path=name, bytes=len(data)
            )
        return key

    def block_id(self, kind, locator):
        token = json.dumps(
            [kind, locator], ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        return str(uuid5(self.revision, token))

    def add(self, kind, content, section, locator, method, asset=None, **details):
        if not content.strip():
            return None
        block = dict(
            block_id=self.block_id(kind, locator),
            document_id=self.document["document_id"],
            revision_id=str(self.revision),
            block_index=len(self.blocks),
            content_type=kind,
            section_path=list(section),
            content=content,
            locator=locator,
            pdf_page_number=locator.get("pdf_page_number"),
            printed_page_number=locator.get("printed_page_number"),
            bbox=locator.get("bbox"),
            source_asset_id=asset,
            extraction_method=method,
            **details,
        )
        self.blocks.append(block)
        return block

    def save(self):
        visuals = [
            v
            for v in self.audit
            if v["reason"].startswith(("image_", "cell_")) and "result" in v
        ]
        if visuals:
            data = "".join(
                json.dumps(v, ensure_ascii=False) + "\n" for v in visuals
            ).encode()
            self.document["image_records_asset_id"] = self.asset(
                gzip.compress(data, mtime=0),
                "application/gzip",
                "visual_records",
                ".jsonl.gz",
            )
        jsonl(self.folder / "blocks.jsonl", self.blocks)
        jsonl(self.folder / "audit.jsonl", self.audit)
        (self.folder / "document.json").write_text(
            json.dumps(
                dict(self.document, assets=list(self.assets.values())),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        rendered = []
        code = []
        for b in self.blocks:
            raw = b["content"]
            if b["content_type"] == "code" and self.document["document_type"] == "pdf":
                code.append(raw)
                continue
            if code:
                rendered.append("~~~\n" + "\n".join(code) + "\n~~~")
                code.clear()
            if (
                b["content_type"] == "heading"
                and b["section_path"]
                and not raw.startswith("#")
                and raw.strip() == b["section_path"][-1].strip()
            ):
                raw = "#" * min(len(b["section_path"]), 6) + " " + raw
            rendered.append(raw)
        if code:
            rendered.append("~~~\n" + "\n".join(code) + "\n~~~")
        (self.folder / "retrieval.md").write_text(
            "\n\n".join(rendered) + "\n", encoding="utf-8"
        )


def evidence_anchor(block, start=0, end=None, *, fact_id=None):
    text = block["content"]
    end = len(text) if end is None else end
    if not 0 <= start < end <= len(text):
        raise ValueError("invalid evidence range")
    anchor = dict(
        fact_id=fact_id,
        document_id=block["document_id"],
        revision_id=block["revision_id"],
        section_path=block["section_path"],
        locator=block["locator"],
        source_asset_id=block.get("source_asset_id"),
        start=start,
        end=end,
        quote=text[start:end],
    )
    for cell in block.get("cell_spans", ()):
        if cell["start"] <= start and end <= cell["end"]:
            anchor["table_cell"] = {k: cell[k] for k in ("row", "col")}
            break
    return anchor


def map_evidence(anchor, chunks):
    covered, ids = [], []
    for chunk in chunks:
        if (anchor["document_id"], anchor["revision_id"]) != (
            chunk["document_id"],
            chunk["revision_id"],
        ):
            continue
        for span in chunk["source_spans"]:
            if span["locator"] != anchor["locator"] or span.get(
                "source_asset_id"
            ) != anchor.get("source_asset_id"):
                continue
            cell = anchor.get("table_cell")
            if cell and not any(
                c["row"] == cell["row"]
                and c["col"] == cell["col"]
                and c["start"] <= anchor["start"]
                and c["end"] >= anchor["end"]
                for c in span.get("cell_spans", ())
            ):
                continue
            a, b = max(anchor["start"], span["start"]), min(anchor["end"], span["end"])
            if a >= b:
                continue
            pos = span["chunk_start"] + a - span["start"]
            if (
                chunk["content"][pos : pos + b - a]
                != anchor["quote"][a - anchor["start"] : b - anchor["start"]]
            ):
                continue
            covered.append((a, b))
            ids.append(chunk["chunk_id"])
    upto = anchor["start"]
    for a, b in sorted(covered):
        if a > upto:
            break
        upto = max(upto, b)
    return dict(complete=upto == anchor["end"], chunk_ids=list(dict.fromkeys(ids)))
