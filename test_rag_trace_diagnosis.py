from rag.trace_benchmark import fused_rows, rerank_rows
from rag.trace_evaluation import first_loss, record_stages, route
from rag.trace_evidence import canonical, covered, page_matches
from rag.trace_gold import validity_equivalents


def test_rrf_preserves_union_and_marks_cutoff():
    a = [{"chunk_id":str(i)} for i in range(15)]
    b = [{"chunk_id":"40"}, a[12], {"chunk_id":"41"}]
    fused = fused_rows(a, b)
    assert len(fused) == 17
    assert len([r for r in fused if r["enters_reranker"]]) == 15
    both = next(r for r in fused if r["chunk_id"] == "12")
    assert (both["vector_rank"], both["bm25_rank"]) == (13, 2)
    assert both["rrf_score"] == 1/73 + 1/62
    assert fused[-1]["drop_reason"] == "rrf_top_k"


def test_all_rerank_scores_and_competing_filters():
    rows = [{"chunk_id":str(i),"kind":"experience" if i not in (0, 7) else "reference"} for i in range(8)]
    scores = [{"index":i,"relevance_score":v} for i,v in enumerate([1, .99, .98, .97, .96, .7, .6, .01])]
    trace = rerank_rows(rows, scores, .6, "讲讲你做过的项目")
    assert [r["chunk_id"] for r in trace if r["final_rank"]] == ["1","2","3","4","5"]
    assert trace[0]["drop_reasons"] == ["source_kind"]
    assert trace[6]["drop_reasons"] == ["final_top_k"]
    assert trace[7]["drop_reasons"] == ["below_threshold","source_kind"]


def test_projection_keeps_both_parts_of_split_quote_and_standalone_equivalent():
    rows = [{"chunk_id":k, "content":v, "section_title":"第一页"} for k,v in
            [("a","须提交**审批**"),("b","材料"),("c","另须提交审批材料")]]
    assert page_matches(rows, canonical("审批材料")) == [("c",), ("a","b")]
    assert not page_matches(rows, canonical("免提交审批材料"))
    assert canonical("## C#") != canonical("C")
    assert canonical("3*7") != canonical("37")
    fact = {"alternatives":[[{"index_chunk_groups":[["a","b"],["c"]]}, {"index_chunk_groups":[["d"]]}],
                            [{"index_chunk_groups":[["e"]]}]],"fact_id":"F1"}
    assert covered(fact, {"a","b","d"}) and covered(fact, {"c","d"}) and covered(fact, {"e"})
    assert not covered(fact, {"a","d"}) and not covered(fact, {"a","b"})


def test_complementary_routes_and_final_topk_are_distinct():
    f = {"fact_id":"F","complete_in_parsed_pages":True,"alternatives":[
        [{"index_chunk_groups":[["a"]]}, {"index_chunk_groups":[["b"]]}]]}
    stage = {"index":{"a","b"}, "vector15":{"a"}, "bm25_30":{"b"}, "union":{"a","b"},
             "rrf15":{"a","b"}, "rerank5":{"a"}, "eligible":{"a","b"}, "final":{"a"}}
    h = {k:covered(f,v) for k,v in stage.items()}
    assert route(h) == "complementary_union"
    assert first_loss(h,f,{"a","b"},{"a","b"}) == "final_top_k"
    h["eligible"] = False
    assert first_loss(h,f,{"a"},{"a","b"}) == "threshold"
    counts = record_stages(stage, {"a","b"}, [f])
    assert counts["union"]["change_from"]["vector15"]["gained_facts"] == 1
    assert counts["final"]["change_from"]["eligible"]["lost_evidence"] == 1


def test_interval_equivalence_requires_two_labels_from_same_source():
    option = [[{"equivalent_occurrences":[{"doc":"A05","quote":"2024-06-01至2025-02-28期间有效"}]}]]
    source = {"A05":[(1,"首页","生效日期 2024-06-01；失效日期 2025-02-28")]}
    matches = validity_equivalents(option,source)
    assert [s["equivalent_occurrences"][0]["quote"] for s in matches[0]] == [
        "生效日期 2024-06-01","失效日期 2025-02-28"]
    assert not validity_equivalents(option, {"A05":[(1,"首页","生效日期 2024-06-01")]})
