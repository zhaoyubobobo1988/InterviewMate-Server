-- Apply after rag.migrate with psql -v django_role=... -v worker_role=... -v rag_role=...
\set ON_ERROR_STOP on
BEGIN;
GRANT CONNECT ON DATABASE :"DBNAME" TO :"django_role", :"worker_role", :"rag_role";
GRANT USAGE ON SCHEMA interviewmate_rag TO :"django_role", :"worker_role", :"rag_role";
GRANT SELECT, INSERT, UPDATE, DELETE ON interviewmate_rag.knowledge_documents,
    interviewmate_rag.knowledge_revisions, interviewmate_rag.file_cleanup TO :"django_role";
GRANT SELECT, INSERT, UPDATE ON interviewmate_rag.knowledge_versions TO :"django_role";
GRANT SELECT (user_id, document_id, revision_id), DELETE ON interviewmate_rag.knowledge_chunks TO :"django_role";
GRANT SELECT, UPDATE (active_revision_id) ON interviewmate_rag.knowledge_documents TO :"worker_role";
GRANT SELECT, UPDATE ON interviewmate_rag.knowledge_revisions TO :"worker_role";
GRANT INSERT ON interviewmate_rag.knowledge_chunks, interviewmate_rag.file_cleanup TO :"worker_role";
GRANT INSERT ON interviewmate_rag.knowledge_blocks, interviewmate_rag.knowledge_source_assets TO :"worker_role";
GRANT SELECT ON interviewmate_rag.knowledge_documents, interviewmate_rag.knowledge_revisions,
    interviewmate_rag.knowledge_chunks, interviewmate_rag.knowledge_versions TO :"rag_role";
GRANT SELECT,INSERT,UPDATE,DELETE ON interviewmate_rag.embedding_progress TO :"worker_role";
GRANT INSERT ON interviewmate_rag.processing_errors TO :"worker_role", :"django_role";
GRANT SELECT ON interviewmate_rag.processing_errors TO :"django_role";
GRANT USAGE ON SEQUENCE interviewmate_rag.processing_errors_id_seq TO :"worker_role", :"django_role";
COMMIT;
