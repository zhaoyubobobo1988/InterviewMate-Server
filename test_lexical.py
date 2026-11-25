from rag import lexical


def test_tokenize_mixes_words_and_cjk_bigrams():
    tokens = lexical.tokenize("Node.js 的缓存优化")
    assert "node.js" in tokens
    assert "缓存" in tokens
    assert "存优" in tokens
    assert "什么" not in lexical.tokenize("什么")


def test_counts_length_excludes_stopwords():
    counted, length = lexical.counts("缓存 缓存 什么")
    assert counted["缓存"] == 2
    assert length == 2


def test_rrf_prefers_candidates_present_in_both_lists():
    vector = [{"chunk_id": "a"}, {"chunk_id": "b"}]
    lexical_rows = [{"chunk_id": "b"}, {"chunk_id": "c"}]
    fused = lexical.rrf_fuse([vector, lexical_rows], 3)
    assert [row["chunk_id"] for row in fused][0] == "b"
    assert len(fused) == 3


def test_score_ignores_absent_tokens():
    assert lexical.score(["缺失"], {"缓存": 1}, 10, 10.0, {"缓存": 1}, 5) == 0.0