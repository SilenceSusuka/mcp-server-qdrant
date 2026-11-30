import logging
import uuid
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from mcp_server_qdrant.embeddings.base import EmbeddingProvider
from mcp_server_qdrant.settings import DOCUMENT_PATH, METADATA_PATH, FilterableField

logger = logging.getLogger(__name__)

Metadata = dict[str, Any]
ArbitraryFilter = dict[str, Any]


class Entry(BaseModel):
    """
    A single entry in the Qdrant collection.
    """

    content: str
    metadata: Metadata | None = None


class SearchResults(list[Entry]):
    """
    The entries found by a search. It is a plain list of entries, plus the
    number of matching points that were skipped because their payload has no
    text field.
    """

    def __init__(self, entries: Iterable[Entry] = (), skipped: int = 0):
        super().__init__(entries)
        self.skipped = skipped


class IncompatibleCollectionError(ValueError):
    """
    The collection's vectors do not match the configured embedding model.
    """


class QdrantConnector:
    """
    Encapsulates the connection to a Qdrant server and all the methods to interact with it.
    :param qdrant_url: The URL of the Qdrant server.
    :param qdrant_api_key: The API key to use for the Qdrant server.
    :param collection_name: The name of the default collection to use. If not provided, each tool will require
                            the collection name to be provided.
    :param embedding_provider: The embedding provider to use.
    :param qdrant_local_path: The path to the storage directory for the Qdrant client, if local mode is used.
    :param field_indexes: Payload indexes for the filterable fields.
    :param text_field: Name of the payload field holding the text. When it is the
        default ``document`` field, metadata is read from the ``metadata`` payload
        field; otherwise the whole payload (minus ``text_field``) is the metadata.
    :param sparse_model: FastEmbed sparse model (e.g. ``Qdrant/bm25``) used for
        hybrid search. When ``sparse_vector_name`` is also set, dense and sparse
        results are fused with RRF.
    :param sparse_vector_name: Name of the sparse vector in the collection.
    :param filterable_fields: Optional filterable fields. When set, they are
        passed to ``make_indexes`` so the connector can create their payload
        indexes itself, with the metadata prefix matching the payload layout.
    """

    def __init__(
        self,
        qdrant_url: str | None,
        qdrant_api_key: str | None,
        collection_name: str | None,
        embedding_provider: EmbeddingProvider,
        qdrant_local_path: str | None = None,
        field_indexes: dict[str, models.PayloadSchemaType] | None = None,
        text_field: str = DOCUMENT_PATH,
        sparse_model: str | None = None,
        sparse_vector_name: str | None = None,
        filterable_fields: dict[str, FilterableField] | None = None,
    ):
        if field_indexes is None and filterable_fields:
            from mcp_server_qdrant.common.filters import make_indexes

            field_indexes = make_indexes(
                filterable_fields,
                metadata_path=None if text_field != DOCUMENT_PATH else METADATA_PATH,
            )
        self._qdrant_url = qdrant_url.rstrip("/") if qdrant_url else None
        self._qdrant_api_key = qdrant_api_key
        self._default_collection_name = collection_name
        self._embedding_provider = embedding_provider
        self._text_field = text_field
        self._sparse_model = sparse_model
        self._sparse_vector_name = sparse_vector_name
        self._client = AsyncQdrantClient(
            location=qdrant_url, api_key=qdrant_api_key, path=qdrant_local_path
        )
        self._field_indexes = field_indexes
        # Local mode ignores payload indexes: it never reports them and warns
        # every time one is created.
        self._is_local = qdrant_local_path is not None or qdrant_url == ":memory:"

    def _sparse_embedding_provider(self):
        """Lazily load the sparse embedding model (e.g. Qdrant/bm25)."""
        if self._sparse_model is None:
            return None
        from fastembed import SparseTextEmbedding

        if not hasattr(self, "_sparse_provider"):
            self._sparse_provider = SparseTextEmbedding(self._sparse_model)
        return self._sparse_provider

    async def get_collection_names(self) -> list[str]:
        """
        Get the names of all collections in the Qdrant server.
        :return: A list of collection names.
        """
        response = await self._client.get_collections()
        return [collection.name for collection in response.collections]

    async def store(self, entry: Entry, *, collection_name: str | None = None):
        """
        Store some information in the Qdrant collection, along with the specified metadata.
        :param entry: The entry to store in the Qdrant collection.
        :param collection_name: The name of the collection to store the information in, optional. If not provided,
                                the default collection is used.
        """
        collection_name = collection_name or self._default_collection_name
        assert collection_name is not None
        await self._ensure_collection_exists(collection_name)

        # Embed the document
        # ToDo: instead of embedding text explicitly, use `models.Document`,
        # it should unlock usage of server-side inference.
        embeddings = await self._embedding_provider.embed_documents([entry.content])

        # Add to Qdrant
        vector_name = self._embedding_provider.get_vector_name()
        payload = self._make_payload(entry)
        await self._client.upsert(
            collection_name=collection_name,
            points=[
                models.PointStruct(
                    id=uuid.uuid4().hex,
                    vector={vector_name: embeddings[0]},
                    payload=payload,
                )
            ],
        )

    async def search(
        self,
        query: str,
        *,
        collection_name: str | None = None,
        limit: int = 10,
        query_filter: models.Filter | None = None,
    ) -> SearchResults:
        """
        Find points in the Qdrant collection. If there are no entries found, an empty list is returned.
        Points without the configured text field in their payload are skipped and
        counted in ``SearchResults.skipped``.
        :param query: The query to use for the search.
        :param collection_name: The name of the collection to search in, optional. If not provided,
                                the default collection is used.
        :param limit: The maximum number of entries to return.
        :param query_filter: The filter to apply to the query, if any.

        :return: The entries found.
        """
        collection_name = collection_name or self._default_collection_name
        assert collection_name is not None
        collection_info = await self._get_collection(collection_name)
        if collection_info is None:
            return SearchResults()
        self._check_vectors(collection_name, collection_info)
        # In read-only mode, search is the only call that reaches the collection.
        await self._create_missing_indexes(collection_name, collection_info)

        # Embed the query
        # ToDo: instead of embedding text explicitly, use `models.Document`,
        # it should unlock usage of server-side inference.
        query_vector = await self._embedding_provider.embed_query(query)
        vector_name = self._embedding_provider.get_vector_name()

        # Search in Qdrant
        if self._sparse_vector_name:
            search_results = await self._hybrid_query(
                collection_name=collection_name,
                query=query,
                query_vector=query_vector,
                vector_name=vector_name,
                limit=limit,
                query_filter=query_filter,
            )
        else:
            search_results = await self._client.query_points(
                collection_name=collection_name,
                query=query_vector,
                using=vector_name,
                limit=limit,
                query_filter=query_filter,
            )

        results = SearchResults()
        for point in search_results.points:
            payload = point.payload or {}
            entry = self._entry_from_payload(payload)
            if entry is None:
                results.skipped += 1
                continue
            results.append(entry)
        if results.skipped:
            logger.warning(
                "Skipped %d point(s) without a %r payload field in collection %r",
                results.skipped,
                self._text_field,
                collection_name,
            )
        return results

    async def _hybrid_query(
        self,
        *,
        collection_name: str,
        query: str,
        query_vector: list[float],
        vector_name: str,
        limit: int,
        query_filter: models.Filter | None,
    ):
        """
        Fuse dense and sparse retrieval with RRF using the Query API.

        A single ``query_points`` call carries two prefetch queries (dense and
        sparse) and an RRF fusion query that merges their results. The filter
        is applied to both prefetch queries.
        """
        sparse_provider = self._sparse_embedding_provider()
        assert sparse_provider is not None
        sparse_query = await self._embed_sparse_query(query, sparse_provider)

        return await self._client.query_points(
            collection_name=collection_name,
            prefetch=[
                models.Prefetch(
                    query=query_vector,
                    using=vector_name,
                    limit=limit,
                    filter=query_filter,
                ),
                models.Prefetch(
                    query=sparse_query,
                    using=self._sparse_vector_name,
                    limit=limit,
                    filter=query_filter,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
        )

    @staticmethod
    async def _embed_sparse_query(query: str, sparse_provider) -> models.SparseVector:
        """Embed a query with a FastEmbed sparse model into a Qdrant sparse vector."""
        import asyncio

        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None, lambda: list(sparse_provider.query_embed([query]))
        )
        embedding = embeddings[0]
        return models.SparseVector(
            indices=embedding.indices.tolist(), values=embedding.values.tolist()
        )

    def _make_payload(self, entry: Entry) -> dict[str, Any]:
        """
        Build the payload written by ``store``.

        With the default ``document`` text field, the payload keeps the upstream
        shape (``document`` + ``metadata``). With a custom text field, the text
        and the metadata are all stored as flat top-level payload fields.
        """
        if self._text_field == DOCUMENT_PATH:
            return {DOCUMENT_PATH: entry.content, METADATA_PATH: entry.metadata}
        payload: dict[str, Any] = {self._text_field: entry.content}
        if entry.metadata:
            payload.update(entry.metadata)
        return payload

    def _entry_from_payload(self, payload: dict[str, Any]) -> Entry | None:
        """
        Read an ``Entry`` from a point's payload.

        Returns ``None`` when the payload has no text field, so the caller can
        count the point as skipped. With a flat payload, every other field
        (including ``cve_id``, ``severity``, etc.) becomes the metadata.
        """
        if self._text_field not in payload:
            return None
        content = payload[self._text_field]
        if self._text_field == DOCUMENT_PATH:
            metadata = payload.get(METADATA_PATH)
        else:
            metadata = {k: v for k, v in payload.items() if k != self._text_field}
            if not metadata:
                metadata = None
        return Entry(content=content, metadata=metadata)

    async def _get_collection(
        self, collection_name: str
    ) -> models.CollectionInfo | None:
        """
        Get the collection's info, or None if it does not exist. This replaces a
        separate existence check, so validating the collection costs no extra request.
        """
        try:
            return await self._client.get_collection(collection_name)
        except UnexpectedResponse as e:
            # Remote mode: the server returns 404 for a missing collection.
            if e.status_code == 404:
                return None
            raise
        except ValueError as e:
            # Local mode raises ValueError("Collection ... not found").
            if "not found" in str(e).lower():
                return None
            raise

    def _check_vectors(
        self, collection_name: str, collection_info: models.CollectionInfo
    ) -> None:
        """
        Raise a clear error if the collection has no vector with the name and size
        that the embedding model produces. Without this check, Qdrant rejects the
        request with a cryptic "Not existing vector name" or dimension error.
        """
        expected_name = self._embedding_provider.get_vector_name()
        expected_size = self._embedding_provider.get_vector_size()
        vectors = collection_info.config.params.vectors

        if isinstance(vectors, dict):
            params = vectors.get(expected_name)
            if params is not None and params.size == expected_size:
                self._check_sparse_vectors(collection_name, collection_info)
                return
            names = ", ".join(
                f"'{name}' (size {p.size})" for name, p in vectors.items()
            )
            found = f"named vectors {names}" if names else "no dense vectors"
        elif vectors is not None:
            found = f"a single unnamed vector (size {vectors.size})"
        else:
            found = "no dense vectors"

        raise IncompatibleCollectionError(
            f"Collection '{collection_name}' does not match the embedding model this "
            f"server uses. The server needs a vector named '{expected_name}' with size "
            f"{expected_size}, but the collection has {found}. The vector name and size "
            "come from EMBEDDING_MODEL (or QDRANT_VECTOR_NAME): use the model the "
            "collection was created with, or use a different collection."
        )

    def _check_sparse_vectors(
        self, collection_name: str, collection_info: models.CollectionInfo
    ) -> None:
        """
        Raise a clear error when hybrid search is configured but the collection
        has no sparse vector with the configured name.
        """
        if self._sparse_vector_name is None:
            return
        sparse_vectors = collection_info.config.params.sparse_vectors or {}
        if self._sparse_vector_name in sparse_vectors:
            return
        names = ", ".join(sparse_vectors) if sparse_vectors else "no sparse vectors"
        raise IncompatibleCollectionError(
            f"Collection '{collection_name}' does not match the sparse model this "
            f"server uses. The server needs a sparse vector named "
            f"'{self._sparse_vector_name}', but the collection has {names}."
        )

    async def _create_missing_indexes(
        self, collection_name: str, collection_info: models.CollectionInfo
    ) -> None:
        """
        Create the payload indexes for the filterable fields that the collection
        doesn't have yet. The collection may predate a filterable field, or may have
        been created outside this server. Without the index, filtering is slow, and
        collections in strict mode, the default on Qdrant Cloud, reject the filter.

        If the API key isn't allowed to create indexes, log a warning and carry on.
        """
        if not self._field_indexes or self._is_local:
            return
        existing = collection_info.payload_schema or {}
        for field_name, field_type in self._field_indexes.items():
            if field_name in existing:
                continue
            try:
                await self._client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field_name,
                    field_schema=field_type,
                )
            except UnexpectedResponse as e:
                if e.status_code != 403:
                    raise
                logger.warning(
                    "Collection %r has no payload index on %r, and the API key is not "
                    "allowed to create one. Filters on this field may fail: create the "
                    "index with a key that has write access to the collection.",
                    collection_name,
                    field_name,
                )
                # Every other index would be refused the same way.
                return

    async def _ensure_collection_exists(self, collection_name: str):
        """
        Ensure that the collection exists, creating it if necessary.

        Safe against concurrent callers: the check-then-create window is not
        atomic against the server, so two callers can both see the collection
        as missing and both attempt to create it. The loser gets a "collection
        already exists" error, which we treat as success because the
        collection now exists.

        :param collection_name: The name of the collection to ensure exists.
        """
        collection_info = await self._get_collection(collection_name)
        if collection_info is not None:
            self._check_vectors(collection_name, collection_info)
            await self._create_missing_indexes(collection_name, collection_info)
            return

        vector_size = self._embedding_provider.get_vector_size()
        vector_name = self._embedding_provider.get_vector_name()

        vectors_config: dict[str, models.VectorParams] = {
            vector_name: models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            )
        }
        sparse_vectors_config: dict[str, models.SparseVectorParams] | None = None
        if self._sparse_vector_name:
            sparse_vectors_config = {
                self._sparse_vector_name: models.SparseVectorParams(
                    modifier=models.Modifier.IDF
                )
            }

        try:
            await self._client.create_collection(
                collection_name=collection_name,
                vectors_config=vectors_config,
                sparse_vectors_config=sparse_vectors_config,
            )
        except ValueError as e:
            # Local mode raises ValueError("Collection ... already exists")
            # when another caller wins the race between us. Treat as success.
            if "already exists" not in str(e).lower():
                raise
        except UnexpectedResponse as e:
            # Remote mode: server returns 409 Conflict on duplicate create.
            if e.status_code != 409:
                raise

        # Creating a payload index that already exists succeeds, so callers
        # that lost the race above can safely repeat this.
        if self._field_indexes:
            for field_name, field_type in self._field_indexes.items():
                await self._client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field_name,
                    field_schema=field_type,
                )
