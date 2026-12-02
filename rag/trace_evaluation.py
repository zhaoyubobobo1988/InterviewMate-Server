"""Score a real capture offline against PDF labels; no model, database or server credentials needed."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

from .trace_evidence import Corpus, covered, fact_ids, jsonl, write_lines


PARENTS = {"index": [], "vector15": ["index"], "bm25_30": ["index"], "union": ["vector15", "bm25_30"],
           "rrf15": ["union"], "rerank5": ["rrf15"], "eligible": ["rrf15"], "final": ["eligible", "rerank5"]}


def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def ids(rows):
    return {r["chunk_id"] for r in rows}


def first_loss(hits, fact, threshold_ok, kind_ok):
    if hits["final"]:
        return "retained"
    if not hits["index"]:
        return "chunk_alignment_unknown" if fact["complete_in_parsed_pages"] else "parse_alignment_unknown"
    if not hits["union"]:
        return "both_initial"
    if not hits["rrf15"]:
        return "rrf_cut"
    if hits["eligible"]:
        return "final_top_k"
    threshold, kind = covered(fact, threshold_ok), covered(fact, kind_ok)
    if not threshold and kind:
        return "threshold"
    if threshold and not kind:
        return "source_kind"
    return "threshold_and_type" if not threshold else "different_paths_blocked_by_filters"


def route(hits):
    if hits["vector15"] and hits["bm25_30"]:
        return "both_found"
    if hits["vector15"]:
        return "vector_only"
    if hits["bm25_30"]:
        return "bm25_only"
    return "complementary_union" if hits["union"] else "neither"


def record_stages(stages, gold_ids, facts):
    records = {}
    for name, selected in stages.items():
        correct = gold_ids & selected
        hit = {f["fact_id"] for f in facts if covered(f, selected)}
        delta = {}
        for parent in PARENTS[name]:
            prev = stages[parent]
            prev_facts = {f["fact_id"] for f in facts if covered(f, prev)}
            delta[parent] = {"lost_evidence": len((prev & gold_ids) - correct),
                             "gained_evidence": len(correct - prev),
                             "lost_facts": len(prev_facts - hit), "gained_facts": len(hit - prev_facts)}
        records[name] = {"candidates": len(selected), "correct_chunks": len(correct), "facts": len(hit),
                         "complete_cases": int(len(hit) == len(facts)), "change_from": delta}
    return records


def score_trace(t, label, corpus, config):
    if t["query"] != label["question"] or t["index_sha256"] != config["index_sha256"]:
        raise ValueError(f"Different question or index for {t['case_id']}")
    if t["reason"] not in {"grounded", "no_evidence"}:
        raise ValueError(f"Retrieval did not complete normally: {t['reason']}")
    facts = label["facts"]
    related = defaultdict(set)
    for fact in facts:
        for i in fact_ids(fact):
            related[i].add(fact["fact_id"])
    truth = set(related)
    ranked = t["rerank"]
    stages = {"index": set(corpus.chunks), "vector15": ids(t["vector"]), "bm25_30": ids(t["bm25"]),
              "union": ids(t["fusion"]), "rrf15": ids(t["reranker_input"]),
              "rerank5": ids(ranked[:config["final_k"]]),
              "eligible": ids([r for r in ranked if not (set(r["drop_reasons"]) & {"below_threshold", "source_kind"})]),
              "final": ids(t["final"])}
    threshold_ok = ids([r for r in ranked if "below_threshold" not in r["drop_reasons"]])
    kind_ok = ids([r for r in ranked if "source_kind" not in r["drop_reasons"]])
    fusion_top5 = ids(t["reranker_input"][:config["final_k"]])
    full_rank = {}
    for entry in t["fusion"]:
        i = entry["chunk_id"]
        r = corpus.chunks[i]
        full_rank[i] = {k: r[k] for k in ("chunk_id", "document_id", "revision_id", "chunk_index",
                                            "filename", "section_title", "content", "kind")}
        full_rank[i].update(entry, gold_fact_ids=sorted(related.get(i, set())),
                            contains_correct_evidence=i in truth, final_retained=i in stages["final"])
        full_rank[i]["drop_reasons"] = [entry["drop_reason"]] if entry["drop_reason"] else []
    for name, score_key, rank_key in [("vector","cosine_distance","vector_rank"),("bm25","bm25_score","bm25_rank")]:
        for entry in t[name]:
            i = entry["chunk_id"]
            full_rank[i][score_key] = entry[score_key]
            if name == "vector":
                full_rank[i]["cosine_similarity"] = entry["cosine_similarity"]
            if full_rank[i][rank_key] != entry["rank"]:
                raise ValueError("Candidate rank mismatch")
    for entry in ranked:
        i = entry["chunk_id"]
        full_rank[i].update(entry, sent_text=t["reranker_request"]["documents"][entry["input_rank"] - 1])
    # Preserve original stage order and payloads, add judgements only after collection.
    for key in ("vector", "bm25", "fusion", "reranker_input", "rerank", "final"):
        for entry in t[key]:
            i = entry["chunk_id"]
            entry.update(contains_correct_evidence=i in truth, gold_fact_ids=sorted(related.get(i, set())))
    t["candidates"] = full_rank
    t["gold_id"] = label["case_id"]
    t["gold_chunks_not_recalled"] = sorted(truth - stages["union"])
    t["expected_files"] = label["expected_docs"]
    t["facts"] = []
    csv_rows = []
    for fact in facts:
        fid = fact["fact_id"]
        relevant = fact_ids(fact)
        hit = {name: covered(fact, s) for name, s in stages.items()}
        ranks = []
        for i in sorted(relevant):
            v = full_rank.get(i, {})
            ranks.append(dict(chunk_id=i, filename=corpus.chunks[i]["filename"],
                              chunk_index=corpus.chunks[i]["chunk_index"],
                              **{k: v.get(k) for k in ("vector_rank","cosine_similarity","bm25_rank","bm25_score",
                                                      "rank","rrf_score","rerank_rank","rank_gain","score","final_rank")},
                              drop_reasons=v.get("drop_reasons", ["not_recalled"])))
        before = covered(fact, fusion_top5)
        crossover = ("promoted_into_5" if hit["rerank5"] and not before else
                     "demoted_out_of_5" if before and not hit["rerank5"] else "same_side_of_5")
        cause = first_loss(hit, fact, threshold_ok, kind_ok)
        attrs = {"fact_id": fid, "fact": fact["fact"], "complete_in_parsed_pages": fact["complete_in_parsed_pages"],
                 "stage_hits": hit, "initial_routes": route(hit), "rrf_top5": before,
                 "rerank_change_at_5": crossover, "first_irreversible_loss": cause,
                 "complete_if_threshold_only": covered(fact, threshold_ok),
                 "complete_if_type_only": covered(fact, kind_ok), "rank_paths": ranks}
        t["facts"].append(attrs)
        csv_rows.append({"corpus": t["corpus"], "case_id": t["case_id"], "request_id": t["request_id"],
                         "category": label["category"], "expected_behavior": label["behavior"], "fact_id": fid,
                         "fact": fact["fact"], "initial_routes": attrs["initial_routes"], **hit,
                         "rerank_change_at_5": crossover, "first_irreversible_loss": cause,
                         "min_score": config["min_score"], "rank_paths": json.dumps(ranks, ensure_ascii=False)})
    summaries = record_stages(stages, truth, facts)
    returned = {r["filename"].split("_",1)[0] for r in t["final"]}
    expected = set(label["expected_docs"])
    t["summary"] = {"case_id": t["case_id"], "category": label["category"], "reason": t["reason"],
                    "gold_evidence": len(truth), "gold_facts":len(facts), "stages": summaries,
                    "returned_files": sorted(returned), "expected_files_returned":sorted(expected & returned),
                    "file_any": bool(expected & returned), "file_all":expected.issubset(returned),
                    "causes": dict(Counter(f["first_irreversible_loss"] for f in t["facts"]))}
    return csv_rows


def ratio(n, d):
    return {"numerator": n, "denominator": d, "value": n/d if d else None}


def aggregate(traces):
    q = len(traces)
    summaries = [t["summary"] for t in traces]
    gold = sum(s["gold_evidence"] for s in summaries)
    nfacts = sum(s["gold_facts"] for s in summaries)
    report = {"questions": q, "gold_chunk_query_pairs":gold, "required_fact_query_pairs": nfacts,
              "file_any":ratio(sum(s["file_any"] for s in summaries),q),
              "file_all":ratio(sum(s["file_all"] for s in summaries),q),
              "statuses":dict(Counter(t["reason"] for t in traces)), "stages":{}}
    for stage in PARENTS:
        rows = [s["stages"][stage] for s in summaries]
        totals = {key: sum(r[key] for r in rows) for key in ("candidates","correct_chunks","facts","complete_cases")}
        totals["evidence_recall"] = ratio(totals["correct_chunks"], gold)
        totals["precision"] = ratio(totals["correct_chunks"], totals["candidates"])
        totals["fact_coverage"] = ratio(totals["facts"],nfacts)
        totals["complete_hit_rate"] = ratio(totals["complete_cases"], q)
        totals["change_from"] = {p: dict(sum((Counter(r["change_from"][p]) for r in rows), Counter())) for p in PARENTS[stage]}
        for p in PARENTS[stage]:
            for k in ("lost_evidence","gained_evidence","lost_facts","gained_facts"):
                totals["change_from"][p].setdefault(k,0)
        report["stages"][stage] = totals
    f = [a for t in traces for a in t["facts"]]
    report["first_loss_by_fact"] = dict(Counter(a["first_irreversible_loss"] for a in f))
    report["affected_questions_by_cause"] = dict(Counter(c for t in traces for c in set(a["first_irreversible_loss"] for a in t["facts"])))
    report["initial_routes_by_fact"] = dict(Counter(a["initial_routes"] for a in f))
    report["rerank_at_five"] = dict(Counter(a["rerank_change_at_5"] for a in f))
    scored = [r for t in traces for r in t["rerank"]]
    report["gold_candidate_rank_change"] = dict(Counter(
        "up" if r["rank_gain"] > 0 else "down" if r["rank_gain"] < 0 else "unchanged"
        for r in scored if r["contains_correct_evidence"]))
    report["candidate_filter_reasons"] = dict(Counter(
        reason for r in scored for reason in (r["drop_reasons"] or ["retained"])))
    return report


def verify_pages(corpus, pages):
    from unittest.mock import patch
    from . import documents
    audit = {}
    for doc, page_map in corpus.pages.items():
        rows = [r for r in corpus.chunks.values() if r["filename"].split("_",1)[0] == doc]
        expected = [(r["section_title"], r["content"]) for r in sorted(rows, key=lambda r:r["chunk_index"])]
        with patch.object(documents, "markdown_pages", return_value=list(page_map.items())):
            rebuilt = documents.extract(b"replay saved MinerU pages", "pdf")
        audit[doc] = {"pages":len(page_map), "stored":len(expected), "from_real_parser_pages":len(rebuilt),
                      "exact_order_and_text":expected == rebuilt, "page_file_sha256":file_digest(pages/f"{doc}.json")}
    return audit


def evaluate(capture, gold, out, alignments=None, dataset=None, token_audit=None):
    from subprocess import check_output
    out.mkdir(parents=True, exist_ok=True)
    reference = {r["case_id"]:r for r in jsonl(gold)}
    mappings = json.loads(alignments.read_text(encoding="utf-8")) if alignments else []
    configs, metrics, labels, traces, csv_rows = {}, {}, [], [], []
    all_audits, requests = {}, set()
    for folder in sorted((capture/"runs").iterdir()):
        if not folder.is_dir():
            continue
        config = json.loads((folder/"run-config.json").read_text(encoding="utf-8"))
        name = folder.name
        data = jsonl(folder/"index-chunks.jsonl")
        packed = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        if sha256(packed).hexdigest() != config["index_sha256"]:
            raise ValueError(f"Index snapshot does not match collector in {name}")
        corpus = Corpus(data, capture/"parsed-pages", mappings)
        all_audits[name] = verify_pages(corpus, capture/"parsed-pages")
        outputs = jsonl(folder/"raw-traces.jsonl")
        seen_cases = set()
        for t in outputs:
            if t["request_id"] in requests or t["case_id"] in seen_cases or t["corpus"] != name:
                raise ValueError("Duplicate or mismatched trace")
            requests.add(t["request_id"])
            seen_cases.add(t["case_id"])
            label = corpus.label(reference[t["case_id"]])
            label.update(corpus=name, index_sha256=config["index_sha256"])
            labels.append(label)
            csv_rows.extend(score_trace(t, label, corpus, config))
        configs[name] = config
        metrics[name] = aggregate(outputs)
        metrics[name]["by_category"] = {cat:aggregate([t for t in outputs if t["summary"]["category"] == cat])
                                       for cat in sorted({t["summary"]["category"] for t in outputs})}
        traces.extend(outputs)
    if not traces:
        raise ValueError("No real traces found")
    if token_audit:
        supplemental = json.loads(token_audit.read_text(encoding="utf-8"))
        for raw_file, expected in supplemental["source_traces_sha256"].items():
            if file_digest(capture/raw_file) != expected:
                raise ValueError("Tokenizer audit does not match the captured requests")
        token_rows = {r["request_id"]:r for r in supplemental["traces"]}
        if token_rows.keys() != requests:
            raise ValueError("Tokenizer audit differs from request set")
        for t in traces:
            audit = token_rows[t["request_id"]]
            if [r["chunk_id"] for r in audit["reranker_documents"]] != [r["chunk_id"] for r in t["reranker_input"]]:
                raise ValueError("Model token counts belong to different candidates")
            t["model_token_audit"] = audit
    write_lines(out/"evidence-labels.jsonl", labels)
    write_lines(out/"rag-traces.jsonl", traces)
    write_json(out/"stage-metrics.json", {"aggregation":"micro; chunk IDs deduplicated per query",
               "metrics_by_corpus":metrics, "per_request":[dict(corpus=t["corpus"],request_id=t["request_id"],
                                                                **t["summary"]) for t in traces]})
    with (out/"failure-analysis.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer = csv.DictWriter(file, fieldnames=csv_rows[0].keys())
        writer.writeheader()
        writer.writerows(csv_rows)
    with (out/"case-summary.csv").open("w", encoding="utf-8-sig", newline="") as file:
        columns = ["corpus","case_id","category","question","status","gold_facts",*PARENTS,
                   "relevant_returned","total_returned","expected_files","returned_files","loss_by_fact"]
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for t in traces:
            s = t["summary"]
            stages = s["stages"]
            writer.writerow({"corpus": t["corpus"], "case_id": t["case_id"], "category": s["category"],
                             "question":t["query"], "status":t["reason"], "gold_facts":s["gold_facts"],
                             **{k:stages[k]["facts"] for k in PARENTS},
                             "relevant_returned":stages["final"]["correct_chunks"],
                             "total_returned":stages["final"]["candidates"],
                             "expected_files":",".join(t["expected_files"]), "returned_files":",".join(s["returned_files"]),
                             "loss_by_fact":json.dumps(s["causes"], ensure_ascii=False)})
    write_json(out/"parser-index-audit.json", all_audits)
    meta = {p.stem:json.loads(p.read_text(encoding="utf-8")) for p in (capture/"meta").glob("*.json")}
    pdf_manifest = meta.pop("pdf-parse-manifest")
    artifact = {"run":configs, "capture_metadata":meta, "capture_validation":json.loads(
                (capture/"runs/validation.json").read_text(encoding="utf-8")), "gold_sha256":file_digest(gold),
                "alignment_sha256":file_digest(alignments) if alignments else None,
                "token_audit_sha256":file_digest(token_audit) if token_audit else None,
                "token_audit_summary":supplemental["summary"] if token_audit else None,
                "pdf_manifest_sha256":file_digest(capture/"meta/pdf-parse-manifest.json"),
                "sources_sha256": {p.name:file_digest(p) for p in Path(__file__).parent.glob("trace_*.py")}}
    repo = Path(__file__).resolve().parent.parent
    artifact["local_base_commit"] = check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    artifact["repo_source_matches_runner"] = {}
    for cfg in configs.values():
        for f, remote_hash in cfg["primary_runtime_sha256"].items():
            local = (repo/"rag"/f).read_bytes()
            artifact["repo_source_matches_runner"][f] = {
                "raw_sha256":sha256(local).hexdigest(), "runner_sha256":remote_hash,
                "match":remote_hash in {sha256(local).hexdigest(), sha256(local.replace(b"\r\n", b"\n")).hexdigest()}}
    for entry in pdf_manifest["entries"]:
        if file_digest(capture/entry["parsed_json"]) != entry["parsed_sha256"]:
            raise ValueError("PDF replay page file differs from recorded manifest")
    if dataset:
        for entry in pdf_manifest["entries"]:
            if file_digest(dataset/"documents"/entry["pdf"]) != entry["pdf_sha256"]:
                raise ValueError(f"Original PDF differs: {entry['pdf']}")
        workbook = dataset/"bank-rag-benchmark-test-cases.xlsx"
        artifact["dataset"] = {"workbook":workbook.name,"workbook_sha256":file_digest(workbook),
                               "original_pdf_count_and_hashes_verified":len(pdf_manifest["entries"])}
    write_json(out/"experiment-config.json", artifact)
    return traces, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture","gold","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    for name in ("alignments","dataset","token-audit"):
        parser.add_argument("--"+name,type=Path)
    a = parser.parse_args()
    evaluate(a.capture, a.gold, a.out, a.alignments, a.dataset, a.token_audit)
