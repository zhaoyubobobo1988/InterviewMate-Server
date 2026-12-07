import base64
import hashlib
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from rag import evidence_pdf
from rag.errors import InvalidDocument
from rag.preprocess import build
from rag.source_assets import asset_prefix, cache_bundle, validate_index_text


def test_markdown_table_image_is_private_text_with_cell_origin(tmp_path, monkeypatch):
    data = b"test-image-with-an-independent-original"
    uri = "data:image/png;base64," + base64.b64encode(data).decode()
    source = tmp_path / "fixture.md"
    source.write_text(f"# 面板\n| 项目 | 标记 |\n|---|---|\n| 状态 | ![铭牌]({uri}) |\n", encoding="utf8")
    monkeypatch.setattr(evidence_pdf, "read_figure", lambda *_: {
        "status": "vision", "index": True, "literal": "SAMPLE-41", "knowledge": ""})
    bundle = tmp_path / "parsed"
    evidence, chunks = build(source, bundle, client=SimpleNamespace())
    validate_index_text(bundle)
    digest = hashlib.sha256(data).hexdigest()
    row = next(b for b in evidence.blocks if b["content_type"] == "table_row" and not b["header_row"])
    assert "SAMPLE-41" in row["content"] and row["cells"][1]["image_asset_ids"] == [digest]
    assert any(s["source_asset_id"] == digest and s["locator"]["table_col"] == 1 for s in row["related_sources"])
    assert any(s["source_asset_id"] == digest for c in chunks for s in c["source_spans"])
    checkpoint = tmp_path / "revision.evidence"
    cache_bundle(bundle, checkpoint)
    assets = json.loads((checkpoint / "document.json").read_text(encoding="utf8"))["assets"]
    assert (checkpoint / next(a["path"] for a in assets if a["asset_id"] == digest)).read_bytes() == data
    assert not any(a["kind"] == "visual_records" for a in assets)
    assert not (checkpoint / next(a["path"] for a in assets if a["kind"] == "original")).exists()


def test_binary_in_nested_metadata_stops_before_embedding(tmp_path):
    (tmp_path / "blocks.jsonl").write_text('{"metadata":{"bad":"data:image/png;base64,aGVsbG8="}}')
    with pytest.raises(InvalidDocument, match="embedded_binary_in_evidence"):
        validate_index_text(tmp_path)


def test_equal_images_have_distinct_tenant_and_revision_namespaces():
    job = dict(user_id="one/two", document_id=uuid4(), revision_id=uuid4())
    prefix = asset_prefix(job)
    assert "u-one%2Ftwo/" in prefix
    assert prefix != asset_prefix(dict(job, user_id="one%2Ftwo"))
    assert prefix != asset_prefix(dict(job, revision_id=uuid4()))
