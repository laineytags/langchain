"""Standard LangChain interface tests."""

from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_tests.unit_tests import ChatModelUnitTests

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint


class TestHuggingFaceStandard(ChatModelUnitTests):
    @property
    def chat_model_class(self) -> type[BaseChatModel]:
        return ChatHuggingFace

    @property
    def chat_model_params(self) -> dict:
        llm = HuggingFaceEndpoint(
            repo_id="meta-llama/Llama-4-Maverick-17B-128E-Instruct",
            task="conversational",
            provider="fireworks-ai",
            temperature=0,
        )
        return {"llm": llm}

    @pytest.mark.xfail(
        reason="HuggingFace does not support Pydantic schemas for structured output"
    )
    def test_with_structured_output(
        self,
        model: BaseChatModel,
        schema: Any,
    ) -> None:
        super().test_with_structured_output(model, schema)

    @pytest.mark.xfail(reason="HuggingFace has tool_choice validation constraints")
    def test_bind_tool_pydantic(
        self,
        model: BaseChatModel,
    ) -> None:
        super().test_bind_tool_pydantic(model)

    @pytest.mark.xfail(reason="HuggingFace model does not provide ls_model_name")
    def test_standard_params(self, model: BaseChatModel) -> None:
        super().test_standard_params(model)
