"""Document errors shared by the ingestion path and the export tooling."""


class InvalidDocument(Exception):
    """The uploaded document cannot be indexed as a knowledge document."""

class TransientDocumentError(Exception):
    """A conversion failed in a way that is worth retrying (missing pages, vision outage)."""
