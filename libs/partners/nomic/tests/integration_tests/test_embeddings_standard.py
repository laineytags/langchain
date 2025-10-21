"""Standard LangChain interface tests."""

from langchain_tests.integration_tests import EmbeddingsIntegrationTests

from langchain_nomic import NomicEmbeddings


class TestNomicEmbeddingsStandard(EmbeddingsIntegrationTests):
    @property
    def embeddings_class(self) -> type[NomicEmbeddings]:
        return NomicEmbeddings

    @property
    def embedding_model_params(self) -> dict:
        return {"model": "nomic-embed-text-v1.5"}
