-- The leading key of knowledge_chunks is user_id. Use exact cosine distance.
SELECT c.document_id, c.revision_id, c.chunk_id, c.section_title, c.content, c.chunk_index,
       r.kind, r.filename
FROM interviewmate_rag.knowledge_chunks c
JOIN interviewmate_rag.knowledge_documents d
  ON (d.user_id, d.document_id, d.active_revision_id) = (c.user_id, c.document_id, c.revision_id)
JOIN interviewmate_rag.knowledge_revisions r
  ON (r.user_id, r.document_id, r.revision_id) = (c.user_id, c.document_id, c.revision_id)
WHERE c.user_id = %s
  AND r.index_status = 'ready'
  AND c.embedding_model_version = %s
ORDER BY c.embedding <=> %s::vector, c.chunk_id
LIMIT %s
