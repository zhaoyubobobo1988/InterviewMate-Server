"""Campus activation is bound to a released library generation, never a client document list."""


async def unavailable_reason(store, user, version, *, source_revisions=()):
    if version is None:
        # Private diagnostic and standalone requests have no campus activation preference.
        return None if await store.has_ready(user, source_revisions=source_revisions) else "index_unavailable"
    library = await store.library(user)
    if not library["ready"]:
        return "knowledge_not_ready"
    if library["knowledge_version"] != version:
        return "knowledge_changed"
    if source_revisions:
        active = {str(doc["active_revision_id"]) for doc in library["documents"]}
        if any(str(revision) not in active for revision in source_revisions):
            return "knowledge_changed"
    return None
