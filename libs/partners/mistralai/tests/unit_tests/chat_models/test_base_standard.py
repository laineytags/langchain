"""Standard LangChain interface tests"""

from langchain_core.language_models import BaseChatModel
from langchain_tests.unit_tests import ChatModelUnitTests

from langchain_mistralai import ChatMistralAI


class TestMistralAIStandard(ChatModelUnitTests):
    @property
    def chat_model_class(self) -> type[BaseChatModel]:
        return ChatMistralAI

    @property
    def init_from_env_params(self) -> tuple[dict, dict, dict]:
        return (
            {
                "MISTRAL_API_KEY": "api_key",
            },
            {},
            {
                "mistral_api_key": "api_key",
            },
        )
