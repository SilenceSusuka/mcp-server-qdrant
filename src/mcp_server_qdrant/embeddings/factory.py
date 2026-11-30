from mcp_server_qdrant.embeddings.base import EmbeddingProvider
from mcp_server_qdrant.embeddings.types import EmbeddingProviderType
from mcp_server_qdrant.settings import EmbeddingProviderSettings


def create_embedding_provider(
    settings: EmbeddingProviderSettings, vector_name: str | None = None
) -> EmbeddingProvider:
    """
    Create an embedding provider based on the specified type.
    :param settings: The settings for the embedding provider.
    :param vector_name: Optional override for the Qdrant vector name.
    :return: An instance of the specified embedding provider.
    """
    if settings.provider_type == EmbeddingProviderType.FASTEMBED:
        from mcp_server_qdrant.embeddings.fastembed import FastEmbedProvider

        return FastEmbedProvider(
            settings.model_name,
            model_path=settings.model_path,
            model_dim=settings.model_dim,
            vector_name=vector_name,
        )
    else:
        raise ValueError(f"Unsupported embedding provider: {settings.provider_type}")
