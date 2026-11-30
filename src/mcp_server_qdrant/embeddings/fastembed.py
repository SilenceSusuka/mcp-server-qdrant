import asyncio

from fastembed import TextEmbedding
from fastembed.common.model_description import (
    DenseModelDescription,
    ModelSource,
    PoolingType,
)

from mcp_server_qdrant.embeddings.base import EmbeddingProvider


class FastEmbedProvider(EmbeddingProvider):
    """
    FastEmbed implementation of the embedding provider.

    :param model_name: The name of the FastEmbed model to use.
    :param model_path: Optional path to a local directory containing a custom
        ONNX model (``tokenizer.json``, ``tokenizer_config.json`` and
        ``onnx/model.onnx``). When set, the model is registered with FastEmbed
        via ``TextEmbedding.add_custom_model`` using CLS pooling and L2
        normalization, and loaded from this directory instead of being
        downloaded.
    :param model_dim: Dimension of the custom ONNX model. Required when
        ``model_path`` is set.
    :param vector_name: Optional override for the Qdrant vector name. When
        unset, the name is derived from the model (``fast-<model>``).
    """

    def __init__(
        self,
        model_name: str,
        model_path: str | None = None,
        model_dim: int | None = None,
        vector_name: str | None = None,
    ):
        self.model_name = model_name
        self._vector_name = vector_name
        if model_path is not None:
            self._register_custom_model(model_name, model_path, model_dim)
            self.embedding_model = TextEmbedding(
                model_name, local_files_only=True, specific_model_path=model_path
            )
        else:
            self.embedding_model = TextEmbedding(model_name)

    @staticmethod
    def _register_custom_model(
        model_name: str, model_path: str, model_dim: int | None
    ) -> None:
        """
        Register a local ONNX model with FastEmbed so it can be loaded from
        ``model_path``. CLS pooling and L2 normalization match the bge-m3
        recipe used for the collection.
        """
        if model_dim is None:
            raise ValueError(
                "EMBEDDING_MODEL_DIM must be set when EMBEDDING_MODEL_PATH is used"
            )
        TextEmbedding.add_custom_model(
            model=model_name,
            pooling=PoolingType.CLS,
            normalization=True,
            sources=ModelSource(hf=model_name),
            dim=model_dim,
            model_file="onnx/model.onnx",
        )

    async def embed_documents(self, documents: list[str]) -> list[list[float]]:
        """Embed a list of documents into vectors."""
        # Run in a thread pool since FastEmbed is synchronous
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None, lambda: list(self.embedding_model.passage_embed(documents))
        )
        return [embedding.tolist() for embedding in embeddings]

    async def embed_query(self, query: str) -> list[float]:
        """Embed a query into a vector."""
        # Run in a thread pool since FastEmbed is synchronous
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None, lambda: list(self.embedding_model.query_embed([query]))
        )
        return embeddings[0].tolist()

    def get_vector_name(self) -> str:
        """
        Return the name of the vector for the Qdrant collection.
        Important: This is compatible with the FastEmbed logic used before 0.6.0.
        """
        if self._vector_name:
            return self._vector_name
        model_name = self.embedding_model.model_name.split("/")[-1].lower()
        return f"fast-{model_name}"

    def get_vector_size(self) -> int:
        """Get the size of the vector for the Qdrant collection."""
        return self.get_vector_size_of(self.embedding_model, self.model_name)

    @staticmethod
    def get_vector_size_of(embedding_model: TextEmbedding, model_name: str) -> int:
        """Resolve the dense vector size from a FastEmbed model's registry."""
        model_description: DenseModelDescription = (
            embedding_model._get_model_description(model_name)
        )
        return model_description.dim  # type: ignore[return-value]

    @staticmethod
    def get_registered_vector_size(model_name: str) -> int:
        """Resolve a registered model's size without constructing an instance."""
        for model in TextEmbedding._list_supported_models():
            if model_name.lower() == model.model.lower():
                return model.dim  # type: ignore[return-value]
        raise ValueError(f"Model {model_name} is not registered in TextEmbedding")
