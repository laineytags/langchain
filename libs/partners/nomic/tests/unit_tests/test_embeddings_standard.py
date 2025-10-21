"""Standard LangChain interface tests."""

from langchain_core.embeddings import Embeddings
from langchain_tests.unit_tests.embeddings import EmbeddingsUnitTests

from langchain_nomic import NomicEmbeddings


class TestNomicEmbeddingsStandard(EmbeddingsUnitTests):
    @property
    def embeddings_class(self) -> type[Embeddings]:
        return NomicEmbeddings

    @property
    def embeddings_params(self) -> dict:
        return {"nomic_api_key": "test_api_key"}

    @property
    def init_from_env_params(self) -> tuple[dict, dict, dict]:
        return (
            {
                "NOMIC_API_KEY": "api_key",
            },
            {},
            {
                "nomic_api_key": "api_key",
            },
        )
