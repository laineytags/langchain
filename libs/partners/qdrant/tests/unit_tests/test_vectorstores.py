"""Standard LangChain interface tests."""

from collections.abc import Generator

import pytest
from langchain_core.vectorstores import VectorStore
from langchain_tests.integration_tests.vectorstores import VectorStoreIntegrationTests

from langchain_qdrant import QdrantVectorStore


class TestQdrantStandard(VectorStoreIntegrationTests):
    @pytest.fixture()
    def vectorstore(self) -> Generator[VectorStore, None, None]:
        """Get an empty vectorstore for unit tests."""
        from qdrant_client import QdrantClient

        client = QdrantClient(":memory:")
        store = QdrantVectorStore(
            client=client,
            collection_name="test_collection",
            embedding=self.get_embeddings(),
        )
        try:
            yield store
        finally:
            client.delete_collection("test_collection")
