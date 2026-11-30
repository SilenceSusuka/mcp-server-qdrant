"""Unit tests for the read-only CVE RAG adapter.

They cover the pieces of the adapter that do not need a running Qdrant server
or a downloaded embedding model:

- the configurable vector name (instead of ``fast-<model>``),
- hybrid search construction (dense + sparse RRF via ``prefetch``),
- flat payload mapping (text field + the remaining fields as metadata),
- the local custom ONNX model registration.
"""

from unittest.mock import AsyncMock

import pytest
from qdrant_client import models
from qdrant_client.http.models import models as http_models

from mcp_server_qdrant.embeddings.base import EmbeddingProvider
from mcp_server_qdrant.embeddings.fastembed import FastEmbedProvider
from mcp_server_qdrant.qdrant import Entry, QdrantConnector
from mcp_server_qdrant.settings import EmbeddingProviderSettings, QdrantSettings


class FakeEmbeddingProvider(EmbeddingProvider):
    """A deterministic provider that never downloads a model."""

    def __init__(self, vector_name="fake", size=8):
        self._vector_name = vector_name
        self._size = size

    async def embed_documents(self, documents: list[str]) -> list[list[float]]:
        return [[0.0] * self._size for _ in documents]

    async def embed_query(self, query: str) -> list[float]:
        return [0.0] * self._size

    def get_vector_name(self) -> str:
        return self._vector_name

    def get_vector_size(self) -> int:
        return self._size


class _FakeSparseProvider:
    """Mimics ``fastembed.SparseTextEmbedding`` for hybrid search tests."""

    def query_embed(self, queries):
        import numpy as np
        from fastembed.sparse.sparse_embedding_base import SparseEmbedding

        for _ in queries:
            yield SparseEmbedding(
                values=np.array([1.0, 2.0]), indices=np.array([11, 22])
            )


class _FakeCollectionParams:
    vectors = None
    sparse_vectors = None


class _FakeCollectionConfig:
    params = _FakeCollectionParams()


class _FakeCollectionInfo:
    """Mimics the collection info returned by ``get_collection``."""

    config = _FakeCollectionConfig()
    payload_schema = None


def make_connector(*, vector_name="dense", text_field="text", sparse=False):
    return QdrantConnector(
        qdrant_url=":memory:",
        qdrant_api_key=None,
        collection_name="cve",
        embedding_provider=FakeEmbeddingProvider(vector_name=vector_name),
        field_indexes=None,
        text_field=text_field,
        sparse_model="Qdrant/bm25" if sparse else None,
        sparse_vector_name="bm25" if sparse else None,
    )


def _dense_collection_info():
    info = _FakeCollectionInfo()
    info.config.params.vectors = {
        "dense": models.VectorParams(size=8, distance=models.Distance.COSINE)
    }
    info.config.params.sparse_vectors = {"bm25": models.SparseVectorParams()}
    return info


class TestVectorName:
    async def test_vector_name_from_embedding_provider(self):
        connector = make_connector(vector_name="dense")
        assert connector._embedding_provider.get_vector_name() == "dense"

    def test_custom_model_registration_sets_dim(self):
        # Register the custom model (this only records metadata, it does not
        # load the ONNX file), then resolve its size from the registry.
        FastEmbedProvider._register_custom_model("custom/bge-m3", "/m", 1024)
        assert FastEmbedProvider.get_registered_vector_size("custom/bge-m3") == 1024

    def test_custom_model_registration_requires_dim(self):
        with pytest.raises(ValueError, match="EMBEDDING_MODEL_DIM"):
            FastEmbedProvider._register_custom_model("custom/bge-m3", "/m", None)


class TestHybridSearch:
    async def test_hybrid_query_builds_prefetch_with_rrf(self):
        connector = make_connector(sparse=True)
        connector._get_collection = AsyncMock(return_value=_dense_collection_info())
        connector._create_missing_indexes = AsyncMock()
        connector._sparse_provider = _FakeSparseProvider()

        captured = {}

        async def fake_query_points(**kwargs):
            captured.update(kwargs)
            return http_models.QueryResponse(points=[])

        connector._client.query_points = AsyncMock(side_effect=fake_query_points)

        await connector.search("log4j")

        # One dense and one sparse prefetch, fused with RRF.
        prefetch = captured["prefetch"]
        assert len(prefetch) == 2
        assert prefetch[0].using == "dense"
        assert prefetch[1].using == "bm25"
        assert isinstance(prefetch[1].query, models.SparseVector)
        assert captured["query"] == models.FusionQuery(fusion=models.Fusion.RRF)
        assert captured["limit"] == 10

    async def test_dense_only_when_sparse_unset(self):
        connector = make_connector(sparse=False)
        connector._get_collection = AsyncMock(return_value=_dense_collection_info())
        connector._create_missing_indexes = AsyncMock()

        captured = {}

        async def fake_query_points(**kwargs):
            captured.update(kwargs)
            return http_models.QueryResponse(points=[])

        connector._client.query_points = AsyncMock(side_effect=fake_query_points)

        await connector.search("log4j")

        assert "prefetch" not in captured
        assert captured["using"] == "dense"
        assert captured["query"] == [0.0] * 8


class TestPayloadMapping:
    async def test_flat_payload_maps_text_and_metadata(self):
        connector = make_connector(text_field="text")
        payload = {
            "text": "CVE description",
            "cve_id": "CVE-2024-1234",
            "severity": "critical",
            "vendor": "acme",
            "kev": True,
            "has_poc": False,
        }
        entry = connector._entry_from_payload(payload)
        assert entry is not None
        assert entry.content == "CVE description"
        assert entry.metadata == {
            "cve_id": "CVE-2024-1234",
            "severity": "critical",
            "vendor": "acme",
            "kev": True,
            "has_poc": False,
        }

    async def test_flat_payload_without_text_is_skipped(self):
        connector = make_connector(text_field="text")
        assert connector._entry_from_payload({"cve_id": "CVE-1"}) is None

    async def test_default_document_payload_keeps_upstream_shape(self):
        connector = make_connector(text_field="document")
        payload = {"document": "hello", "metadata": {"a": 1}}
        entry = connector._entry_from_payload(payload)
        assert entry is not None
        assert entry.content == "hello"
        assert entry.metadata == {"a": 1}

    async def test_flat_payload_text_only_has_no_metadata(self):
        connector = make_connector(text_field="text")
        entry = connector._entry_from_payload({"text": "only text"})
        assert entry is not None
        assert entry.content == "only text"
        assert entry.metadata is None

    def test_store_writes_flat_payload(self):
        connector = make_connector(text_field="text")
        payload = connector._make_payload(
            Entry(content="desc", metadata={"severity": "high"})
        )
        assert payload == {"text": "desc", "severity": "high"}


class TestSettings:
    def test_vector_name_and_sparse_defaults(self, monkeypatch):
        monkeypatch.setenv("QDRANT_VECTOR_NAME", "dense")
        monkeypatch.setenv("QDRANT_SPARSE_VECTOR_NAME", "bm25")
        settings = QdrantSettings()
        assert settings.vector_name == "dense"
        assert settings.sparse_vector_name == "bm25"
        assert settings.use_sparse is True

    def test_text_field_defaults_to_document(self):
        settings = QdrantSettings()
        assert settings.text_field == "document"
        assert settings.is_flat_payload is False

    def test_custom_model_path_round_trips(self, monkeypatch):
        monkeypatch.setenv("EMBEDDING_MODEL_PATH", "/models/bge-m3")
        monkeypatch.setenv("EMBEDDING_MODEL_DIM", "1024")
        settings = EmbeddingProviderSettings()
        assert settings.model_path == "/models/bge-m3"
        assert settings.model_dim == 1024

    def test_auth_token_default_is_none(self):
        assert QdrantSettings().auth_token is None
