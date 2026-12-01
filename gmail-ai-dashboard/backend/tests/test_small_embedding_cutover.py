"""Guards for the 3072-to-1536 PostgreSQL embedding cutover."""

import pytest

from app.core.config import settings
from app.models.rag import EmailEmbedding
from app.rag.embeddings import DeterministicOfflineEmbeddings
from scripts import reindex_embeddings_1536 as migration


def test_orm_matches_schema_after_column_swap():
    columns = EmailEmbedding.__table__.columns
    assert str(columns["embedding"].type) == "HALFVEC(1536)"
    assert str(columns["embedding_3072"].type) == "HALFVEC(3072)"
    assert "embedding_1536" not in columns


def test_reindex_rejects_offline_embeddings(monkeypatch):
    monkeypatch.setattr(settings, "embedding_model_deployment", "text-embedding-3-small")
    monkeypatch.setattr(settings, "azure_openai_embedding_model", "text-embedding-3-small")
    monkeypatch.setattr(settings, "embedding_dimensions", 1536)
    monkeypatch.setattr(migration, "get_embedding_model", lambda: DeterministicOfflineEmbeddings())

    with pytest.raises(RuntimeError, match="live Azure"):
        migration.small_embedding_model()


def test_reindex_probes_small_vector_dimensions(monkeypatch):
    monkeypatch.setattr(settings, "embedding_model_deployment", "text-embedding-3-small")
    monkeypatch.setattr(settings, "azure_openai_embedding_model", "text-embedding-3-small")
    monkeypatch.setattr(settings, "embedding_dimensions", 1536)

    class WrongDeployment:
        def embed_query(self, _text):
            return [0.0] * 3072

    monkeypatch.setattr(migration, "get_embedding_model", WrongDeployment)
    with pytest.raises(RuntimeError, match="3072 dimensions instead of 1536"):
        migration.small_embedding_model()
