"""Standard LangChain interface tests"""

from unittest.mock import MagicMock

from langchain_core.language_models import BaseChatModel
from langchain_tests.unit_tests import ChatModelUnitTests

from langchain_huggingface import ChatHuggingFace


class TestHuggingFaceStandard(ChatModelUnitTests):
    @property
    def chat_model_class(self) -> type[BaseChatModel]:
        return ChatHuggingFace

    @property
    def chat_model_params(self) -> dict:
        mock_llm = MagicMock()
        mock_llm.model_id = "test-model"
        return {"llm": mock_llm}

    @property
    def init_from_env_params(self) -> tuple[dict, dict, dict]:
        mock_llm = MagicMock()
        mock_llm.model_id = "test-model"
        return (
            {
                "HUGGINGFACEHUB_API_TOKEN": "api_token",
            },
            {"llm": mock_llm},
            {
                "huggingfacehub_api_token": "api_token",
            },
        )
