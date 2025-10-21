"""Standard LangChain interface tests."""

from langchain_tests.integration_tests import EmbeddingsIntegrationTests

from langchain_mistralai import MistralAIEmbeddings


class TestMistralAIEmbeddingsStandard(EmbeddingsIntegrationTests):
    @property
    def embeddings_class(self) -> type[MistralAIEmbeddings]:
        return MistralAIEmbeddings

    @property
    def embedding_model_params(self) -> dict:
        return {"model": "mistral-embed"}
