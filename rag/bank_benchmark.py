"""Inventory or run the external bank corpus against an isolated InterviewMate deployment."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
from time import monotonic, sleep
from uuid import uuid4

import httpx
from openpyxl import load_workbook
from pypdf import PdfReader

from verify_campus_knowledge import ROUTE, login

DOC_ID = re.compile(r"A(?:100|[0-9]{2})(?![0-9])")


def load_cases(root):
    files = {}
    for path in sorted((root / "documents").glob("*.pdf")):
        code = path.name.split("_", 1)[0]
        if not DOC_ID.fullmatch(code) or code in files:
            raise ValueError(f"Invalid or duplicate document code: {path.name}")
        files[code] = path
    book = load_workbook(root / "bank-rag-benchmark-test-cases.xlsx", read_only=True, data_only=True)
    cases = {}
    try:
        rows = book.active.values
        header = next(rows)
        for row in rows:
            record = dict(zip(header, row, strict=True))
            case_id = record["案例编号"]
            if not case_id:
                continue
            expected = set(DOC_ID.findall(record["应命中文档"]))
            if case_id in cases or not expected or expected.difference(files) or not record["测试问题"]:
                raise ValueError(f"Invalid case, duplicate ID or missing document: {case_id}")
            cases[case_id] = record["测试问题"], expected
    finally:
        book.close()
    return files, cases


def summarize(results):
    n = len(results)
    return {"evaluated": n, "at_least_one_expected_file": sum(r["matched"] != [] for r in results),
            "all_expected_files": sum(r["expected"] == r["matched"] for r in results),
            "no_sources": sum(r["reason"] == "no_evidence" for r in results),
            "request_errors": sum("error" in r for r in results),
            "mean_document_recall": round(sum(len(r["matched"]) / len(r["expected"]) for r in results) / n, 4)}


def run(root, business_url, rag_url, output):
    files, cases = load_cases(root)
    with httpx.Client(base_url=business_url, timeout=45, trust_env=False) as client, httpx.Client(
        base_url=rag_url, timeout=90, trust_env=False,
        headers={"Authorization": "Bearer " + os.environ["RAG_INTERNAL_TOKEN"]},
    ) as rag:
        user, auth = login(client)
        # Each run gets a fresh login. Only the PDFs are uploaded.
        document_ids = {}
        started = monotonic()
        for code, path in files.items():
            with path.open("rb") as pdf:
                resp = client.post(ROUTE, headers=auth, files={"file": (path.name, pdf, "application/pdf")})
            resp.raise_for_status()
            document_ids[resp.json()["document_id"]] = code
        print(f"Uploaded {len(document_ids)} documents", flush=True)
        deadline = monotonic() + 3600
        while monotonic() < deadline:
            resp = client.get(ROUTE, headers=auth)
            resp.raise_for_status()
            library = resp.json()
            failed = [(d["filename"], d["error_code"]) for d in library["documents"] if d["index_status"] == "failed"]
            if failed:
                raise ValueError(f"Indexing failed: {failed}")
            if library["ready"] and {d["document_id"] for d in library["documents"]} == document_ids.keys():
                break
            sleep(2)
        else:
            raise TimeoutError("Not all test documents became ready")
        index_seconds = round(monotonic() - started, 2)
        chunk_count = sum(d["chunk_count"] for d in library["documents"])
        print(f"Ready: {len(files)} documents, {chunk_count} chunks in {index_seconds}s", flush=True)
        results = []
        for case_id, (question, expected) in cases.items():
            record = {"case": case_id, "expected": sorted(expected), "matched": [], "reason": "request_error"}
            try:
                response = rag.post("/internal/retrieve", headers={"X-InterviewMate-User": user},
                                    json={"question": question, "request_id": uuid4().hex})
                response.raise_for_status()
                body = response.json()
                found = [document_ids[s["document_id"]] for s in body["sources"]]
                record.update(reason=body["reason"], returned=found, matched=sorted(expected.intersection(found)),
                              sections=[s["section_title"] for s in body["sources"]])
            except httpx.HTTPError as error:
                record["error"] = type(error).__name__
            results.append(record)
        summary = {"documents": len(files), "chunks": chunk_count, "upload_to_ready_seconds": index_seconds,
                   **summarize(results)}
        output.write_text(json.dumps({"summary": summary, "cases": results}, ensure_ascii=False, indent=2),
                          encoding="utf-8")
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--business-url")
    parser.add_argument("--rag-url")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if any([args.business_url, args.rag_url, args.output]):
        if not all([args.business_url, args.rag_url, args.output]):
            parser.error("Supply --business-url, --rag-url and --output together for an isolated evaluation")
        stats = run(args.dataset, args.business_url, args.rag_url, args.output)
    else:
        files, cases = load_cases(args.dataset)
        stats = {"documents": len(files), "pages": sum(len(PdfReader(p).pages) for p in files.values()),
                 "cases": len(cases), "expected_file_counts": dict(sorted(Counter(len(c[1]) for c in cases.values()).items()))}
    print(json.dumps(stats, ensure_ascii=False, indent=2))
