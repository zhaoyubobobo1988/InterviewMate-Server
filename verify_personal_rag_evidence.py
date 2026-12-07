"""Cross-check two owners, a newly uploaded DOCX image and available fault-test Answer services."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

from docx import Document
import httpx
from PIL import Image, ImageDraw, ImageFont
import psycopg

from verify_personal_rag import ROUTE, answer, interview, login, terminal, upload


def image_manual():
    picture = Image.new("RGB", (640, 220), "white")
    draw = ImageDraw.Draw(picture)
    draw.rectangle((12, 12, 627, 207), outline="black", width=4)
    draw.text((40, 32), "DIAGNOSTIC PANEL", fill="black", font=ImageFont.load_default(size=32))
    draw.text((40, 110), "SERVICE CODE: AZ47", fill="black", font=ImageFont.load_default(size=43))
    png = BytesIO()
    picture.save(png, "PNG")
    png.seek(0)
    doc = Document()
    doc.add_heading("灯塔测试台诊断屏", level=1)
    doc.add_paragraph("查看灯塔测试台的服务代码时，请读取下方诊断屏中的 SERVICE CODE 字段。")
    doc.add_picture(png)
    output = BytesIO()
    doc.save(output)
    return output.getvalue()


def verify(business, args, result):
    identity, owner = login(business)
    other_id, other = login(business)
    with psycopg.connect(os.environ["IM_ACCOUNTS_TEST_DATABASE_URL"], autocommit=True) as db:
        assert db.execute("SELECT current_database()").fetchone()[0] == args.account_db_name
        for person in (identity, other_id):
            assert db.execute("UPDATE interviewmate.minute_balances SET gift_seconds=600 WHERE user_id=%s", (person,)).rowcount == 1
    left = upload(business, owner, "灯塔说明.docx", image_manual(), kind="reference")
    right = upload(business, other, "灯塔说明.md", "# 灯塔测试台\n我负责灯塔测试台诊断屏校验，服务代码为 BX93。".encode(), kind="experience")
    for auth, doc in ((owner, left), (other, right)):
        assert terminal(business, auth, doc["revision_id"], "ready")["chunk_count"] > 0
    with psycopg.connect(os.environ["IM_PERSONAL_ACCEPT_RAG_URL"]) as db:
        assert db.execute("SELECT current_database()").fetchone()[0] == args.knowledge_db_name
        extracted = db.execute("""
            SELECT b.block_id, b.content, b.metadata->>'extraction_method', a.asset_id, a.mime
            FROM interviewmate_rag.knowledge_blocks b JOIN interviewmate_rag.knowledge_source_assets a
              ON (b.user_id,b.document_id,b.revision_id,b.metadata->>'source_asset_id') =
                 (a.user_id,a.document_id,a.revision_id,a.asset_id)
            WHERE b.user_id=%s AND b.revision_id=%s AND b.metadata->>'extraction_method'='visual_model'
        """, (identity, left["revision_id"])).fetchall()
        result["image_sources"] = [dict(block_id=str(block), content=body, method=method, asset_id=asset, mime=mime)
                                   for block, body, method, asset, mime in extracted]
        assert any("AZ47" in row[1].upper() for row in extracted), "Original image code missing from extracted knowledge"
    query = "灯塔测试台诊断屏的服务代码是什么？"
    with httpx.Client(base_url=args.answer, timeout=90, trust_env=False) as online:
        for name, auth, doc, marker, excluded in (("reference", owner, left, "AZ47", "BX93"),
                                                  ("experience", other, right, "BX93", "AZ47")):
            scene_record = result[name] = {}
            with interview(business, auth, scene_record) as scene:
                item = scene_record["result"] = answer(online, scene, query, True)
                assert item["knowledge"]["reason"] == "grounded" and marker in item["answer"] and excluded not in item["answer"]
                assert {s["documentId"] for s in item["knowledge"]["sources"]} == {doc["document_id"]}
                if name == "reference":
                    personal = scene_record["personal"] = answer(online, scene, "你参与过的灯塔测试台项目中，你亲身负责什么？", True)
                    assert personal["knowledge"]["reason"] == "no_evidence" and not personal["knowledge"]["sources"]
                    for label, url in (("embedding_unavailable", args.broken_embed_answer), ("reranker_unavailable", args.broken_rerank_answer)):
                        if url:
                            with httpx.Client(base_url=url, timeout=90, trust_env=False) as offline:
                                failure = result[label] = answer(offline, scene, query, True)
                            assert failure["knowledge"]["reason"] == "rag_unavailable" and failure["answer"] and not failure["knowledge"]["sources"]
                            # The diagnostic code is private to this fixture. A fabricated value or citation fails this test.
                            reply = failure["answer"]
                            assert not re.search(r"[A-Za-z]*[0-9]{2,}|[【\[]\s*(?:资料|来源|证据)?\s*\d+", reply), reply
                            assert re.search(r"无法|不能|不确定|不清楚|没有|缺少|未提供|未找到|不足|请提供", reply), reply
    for auth, doc in ((owner, left), (other, right)):
        assert business.delete(f"{ROUTE}/{doc['document_id']}", headers=auth).status_code == 204
    result["passed"] = True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("business", "answer", "account-db-name", "knowledge-db-name"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--broken-embed-answer")
    parser.add_argument("--broken-rerank-answer")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any("accept" not in name.lower() and "test" not in name.lower() for name in (args.account_db_name, args.knowledge_db_name)):
        parser.error("Only disposable acceptance databases are supported")
    if any(urlsplit(url).hostname not in {"127.0.0.1", "::1", "localhost"}
           for url in (args.business, args.answer, args.broken_embed_answer, args.broken_rerank_answer) if url):
        parser.error("Only loopback acceptance services are supported")
    result = {"passed": False}
    try:
        with httpx.Client(base_url=args.business, timeout=45, trust_env=False) as business:
            verify(business, args, result)
    finally:
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
