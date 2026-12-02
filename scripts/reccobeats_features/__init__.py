"""Importable metadata enrichment helpers; no actions occur on import."""

from .client import ApiError, ReccoBeatsClient
from .enrich import EnrichmentResult, aggregate_features, enrich_metadata, select_album

__all__ = ["ApiError", "ReccoBeatsClient", "EnrichmentResult", "aggregate_features", "enrich_metadata", "select_album"]
