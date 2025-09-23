"""Test the AsyncFinalIteratorCallbackHandler."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from langchain.callbacks.streaming_aiter_final_only import (
    DEFAULT_ANSWER_PREFIX_TOKENS,
    AsyncFinalIteratorCallbackHandler,
)
from langchain_core.outputs import LLMResult


def test_default_initialization() -> None:
    """Test default initialization of AsyncFinalIteratorCallbackHandler."""
    handler = AsyncFinalIteratorCallbackHandler()
    
    assert handler.answer_prefix_tokens == DEFAULT_ANSWER_PREFIX_TOKENS
    assert handler.answer_prefix_tokens_stripped == ["Final", "Answer", ":"]
    assert handler.strip_tokens is True
    assert handler.stream_prefix is False
    assert handler.answer_reached is False
    assert len(handler.last_tokens) == len(DEFAULT_ANSWER_PREFIX_TOKENS)
    assert len(handler.last_tokens_stripped) == len(DEFAULT_ANSWER_PREFIX_TOKENS)
    assert all(token == "" for token in handler.last_tokens)
    assert all(token == "" for token in handler.last_tokens_stripped)


def test_custom_initialization() -> None:
    """Test custom initialization parameters."""
    custom_tokens = ["Custom", "Prefix"]
    handler = AsyncFinalIteratorCallbackHandler(
        answer_prefix_tokens=custom_tokens,
        strip_tokens=False,
        stream_prefix=True
    )
    
    assert handler.answer_prefix_tokens == custom_tokens
    assert handler.answer_prefix_tokens_stripped == custom_tokens
    assert handler.strip_tokens is False
    assert handler.stream_prefix is True
    assert handler.answer_reached is False
    assert len(handler.last_tokens) == len(custom_tokens)


def test_custom_initialization_with_stripping() -> None:
    """Test initialization with custom tokens and stripping enabled."""
    custom_tokens = [" Custom ", "\nPrefix\n"]
    handler = AsyncFinalIteratorCallbackHandler(
        answer_prefix_tokens=custom_tokens,
        strip_tokens=True
    )
    
    assert handler.answer_prefix_tokens == custom_tokens
    assert handler.answer_prefix_tokens_stripped == ["Custom", "Prefix"]
    assert handler.strip_tokens is True


def test_append_to_last_tokens() -> None:
    """Test appending tokens to the last tokens list."""
    handler = AsyncFinalIteratorCallbackHandler()
    
    handler.append_to_last_tokens("Hello")
    assert handler.last_tokens == ["", "", "Hello"]
    assert handler.last_tokens_stripped == ["", "", "Hello"]
    
    handler.append_to_last_tokens(" World ")
    assert handler.last_tokens == ["", "Hello", " World "]
    assert handler.last_tokens_stripped == ["", "Hello", "World"]
    
    handler.append_to_last_tokens("!")
    assert handler.last_tokens == ["Hello", " World ", "!"]
    assert handler.last_tokens_stripped == ["Hello", "World", "!"]
    
    handler.append_to_last_tokens("Extra")
    assert handler.last_tokens == [" World ", "!", "Extra"]
    assert handler.last_tokens_stripped == ["World", "!", "Extra"]


def test_check_if_answer_reached_with_stripping() -> None:
    """Test answer detection with token stripping enabled."""
    handler = AsyncFinalIteratorCallbackHandler(strip_tokens=True)
    
    assert not handler.check_if_answer_reached()
    
    handler.last_tokens_stripped = ["Final", "Answer", ":"]
    assert handler.check_if_answer_reached()
    
    handler.last_tokens_stripped = ["Final", "Answer", "!"]
    assert not handler.check_if_answer_reached()


def test_check_if_answer_reached_without_stripping() -> None:
    """Test answer detection with token stripping disabled."""
    handler = AsyncFinalIteratorCallbackHandler(strip_tokens=False)
    
    assert not handler.check_if_answer_reached()
    
    handler.last_tokens = ["Final", "Answer", ":"]
    assert handler.check_if_answer_reached()
    
    handler.last_tokens = [" Final ", " Answer ", " : "]
    assert not handler.check_if_answer_reached()


@pytest.mark.asyncio
async def test_on_llm_start() -> None:
    """Test on_llm_start callback method."""
    handler = AsyncFinalIteratorCallbackHandler()
    handler.answer_reached = True
    handler.done.set()
    
    await handler.on_llm_start({"test": "data"}, ["prompt1", "prompt2"])
    
    assert handler.answer_reached is False
    assert not handler.done.is_set()


@pytest.mark.asyncio
async def test_on_llm_end_answer_reached() -> None:
    """Test on_llm_end when answer was reached."""
    handler = AsyncFinalIteratorCallbackHandler()
    handler.answer_reached = True
    
    mock_result = MagicMock(spec=LLMResult)
    await handler.on_llm_end(mock_result)
    
    assert handler.done.is_set()


@pytest.mark.asyncio
async def test_on_llm_end_answer_not_reached() -> None:
    """Test on_llm_end when answer was not reached."""
    handler = AsyncFinalIteratorCallbackHandler()
    handler.answer_reached = False
    
    mock_result = MagicMock(spec=LLMResult)
    await handler.on_llm_end(mock_result)
    
    assert not handler.done.is_set()


@pytest.mark.asyncio
async def test_on_llm_new_token_before_answer() -> None:
    """Test token handling before answer prefix is detected."""
    handler = AsyncFinalIteratorCallbackHandler()
    handler.queue = AsyncMock()
    
    await handler.on_llm_new_token("Hello")
    await handler.on_llm_new_token("World")
    
    handler.queue.put_nowait.assert_not_called()
    assert not handler.answer_reached


@pytest.mark.asyncio
async def test_on_llm_new_token_answer_detection() -> None:
    """Test token handling when answer prefix is detected."""
    handler = AsyncFinalIteratorCallbackHandler()
    handler.queue = MagicMock()
    
    await handler.on_llm_new_token("Final")
    await handler.on_llm_new_token("Answer")
    await handler.on_llm_new_token(":")
    
    assert handler.answer_reached is True
    handler.queue.put_nowait.assert_not_called()


@pytest.mark.asyncio
async def test_on_llm_new_token_answer_detection_with_stream_prefix() -> None:
    """Test token handling with stream_prefix enabled."""
    handler = AsyncFinalIteratorCallbackHandler(stream_prefix=True)
    handler.queue = MagicMock()
    
    await handler.on_llm_new_token("Final")
    await handler.on_llm_new_token("Answer")
    await handler.on_llm_new_token(":")
    
    assert handler.answer_reached is True
    assert handler.queue.put_nowait.call_count == 3
    handler.queue.put_nowait.assert_any_call("Final")
    handler.queue.put_nowait.assert_any_call("Answer")
    handler.queue.put_nowait.assert_any_call(":")


@pytest.mark.asyncio
async def test_on_llm_new_token_after_answer_reached() -> None:
    """Test token streaming after answer prefix is detected."""
    handler = AsyncFinalIteratorCallbackHandler()
    handler.answer_reached = True
    handler.queue = MagicMock()
    
    await handler.on_llm_new_token("This")
    await handler.on_llm_new_token(" is")
    await handler.on_llm_new_token(" the")
    await handler.on_llm_new_token(" answer")
    
    assert handler.queue.put_nowait.call_count == 4
    handler.queue.put_nowait.assert_any_call("This")
    handler.queue.put_nowait.assert_any_call(" is")
    handler.queue.put_nowait.assert_any_call(" the")
    handler.queue.put_nowait.assert_any_call(" answer")


@pytest.mark.asyncio
async def test_full_workflow() -> None:
    """Test complete workflow from start to finish."""
    handler = AsyncFinalIteratorCallbackHandler()
    handler.queue = MagicMock()
    
    await handler.on_llm_start({}, [])
    
    await handler.on_llm_new_token("Let")
    await handler.on_llm_new_token(" me")
    await handler.on_llm_new_token(" think")
    await handler.on_llm_new_token("...")
    
    handler.queue.put_nowait.assert_not_called()
    assert not handler.answer_reached
    
    await handler.on_llm_new_token("Final")
    await handler.on_llm_new_token("Answer")
    await handler.on_llm_new_token(":")
    
    assert handler.answer_reached is True
    handler.queue.put_nowait.assert_not_called()
    
    await handler.on_llm_new_token(" The")
    await handler.on_llm_new_token(" answer")
    await handler.on_llm_new_token(" is")
    await handler.on_llm_new_token(" 42")
    
    assert handler.queue.put_nowait.call_count == 4
    handler.queue.put_nowait.assert_any_call(" The")
    handler.queue.put_nowait.assert_any_call(" answer")
    handler.queue.put_nowait.assert_any_call(" is")
    handler.queue.put_nowait.assert_any_call(" 42")
    
    mock_result = MagicMock(spec=LLMResult)
    await handler.on_llm_end(mock_result)
    assert handler.done.is_set()


@pytest.mark.asyncio
async def test_full_workflow_with_stream_prefix() -> None:
    """Test complete workflow with stream_prefix enabled."""
    handler = AsyncFinalIteratorCallbackHandler(stream_prefix=True)
    handler.queue = MagicMock()
    
    await handler.on_llm_start({}, [])
    
    await handler.on_llm_new_token("Thinking")
    await handler.on_llm_new_token("...")
    await handler.on_llm_new_token("Final")
    await handler.on_llm_new_token("Answer")
    await handler.on_llm_new_token(":")
    
    assert handler.answer_reached is True
    assert handler.queue.put_nowait.call_count == 3
    handler.queue.put_nowait.assert_any_call("Final")
    handler.queue.put_nowait.assert_any_call("Answer")
    handler.queue.put_nowait.assert_any_call(":")
    
    handler.queue.reset_mock()
    
    await handler.on_llm_new_token(" Result")
    await handler.on_llm_new_token(" here")
    
    assert handler.queue.put_nowait.call_count == 2
    handler.queue.put_nowait.assert_any_call(" Result")
    handler.queue.put_nowait.assert_any_call(" here")


@pytest.mark.asyncio
async def test_custom_answer_prefix() -> None:
    """Test with custom answer prefix tokens."""
    custom_prefix = ["RESULT", "IS"]
    handler = AsyncFinalIteratorCallbackHandler(
        answer_prefix_tokens=custom_prefix
    )
    handler.queue = MagicMock()
    
    await handler.on_llm_new_token("Processing")
    await handler.on_llm_new_token("RESULT")
    await handler.on_llm_new_token("IS")
    
    assert handler.answer_reached is True
    handler.queue.put_nowait.assert_not_called()
    
    await handler.on_llm_new_token(" Success")
    handler.queue.put_nowait.assert_called_once_with(" Success")


@pytest.mark.asyncio
async def test_answer_prefix_with_whitespace() -> None:
    """Test answer detection with whitespace in tokens."""
    handler = AsyncFinalIteratorCallbackHandler(strip_tokens=True)
    handler.queue = MagicMock()
    
    await handler.on_llm_new_token(" Final ")
    await handler.on_llm_new_token("\nAnswer\n")
    await handler.on_llm_new_token(" : ")
    
    assert handler.answer_reached is True
    handler.queue.put_nowait.assert_not_called()


@pytest.mark.asyncio
async def test_answer_prefix_without_stripping() -> None:
    """Test answer detection without stripping when exact match required."""
    handler = AsyncFinalIteratorCallbackHandler(strip_tokens=False)
    handler.queue = MagicMock()
    
    await handler.on_llm_new_token(" Final ")
    await handler.on_llm_new_token("Answer")
    await handler.on_llm_new_token(":")
    
    assert not handler.answer_reached
    handler.queue.put_nowait.assert_not_called()
    
    await handler.on_llm_new_token("Final")
    await handler.on_llm_new_token("Answer")
    await handler.on_llm_new_token(":")
    
    assert handler.answer_reached is True


@pytest.mark.asyncio
async def test_reset_on_new_llm_start() -> None:
    """Test that answer_reached and done are reset on new LLM start."""
    handler = AsyncFinalIteratorCallbackHandler()
    handler.answer_reached = True
    handler.done.set()
    
    await handler.on_llm_start({}, [])
    assert handler.answer_reached is False
    assert not handler.done.is_set()


@pytest.mark.asyncio
async def test_empty_answer_prefix_tokens() -> None:
    """Test behavior with empty answer prefix tokens."""
    handler = AsyncFinalIteratorCallbackHandler(answer_prefix_tokens=[])
    handler.queue = MagicMock()
    
    assert len(handler.last_tokens) == 0
    assert len(handler.last_tokens_stripped) == 0
    assert handler.check_if_answer_reached() is True
    
    await handler.on_llm_new_token("Any")
    await handler.on_llm_new_token("Token")
    
    assert handler.queue.put_nowait.call_count == 0
    assert handler.answer_reached is True


@pytest.mark.asyncio
async def test_single_token_answer_prefix() -> None:
    """Test with single token answer prefix."""
    handler = AsyncFinalIteratorCallbackHandler(answer_prefix_tokens=["ANSWER"])
    handler.queue = MagicMock()
    
    await handler.on_llm_new_token("ANSWER")
    
    assert handler.answer_reached is True
    handler.queue.put_nowait.assert_not_called()
    
    await handler.on_llm_new_token(" follows")
    handler.queue.put_nowait.assert_called_once_with(" follows")


@pytest.mark.asyncio
async def test_multiple_llm_sessions() -> None:
    """Test handling multiple LLM sessions."""
    handler = AsyncFinalIteratorCallbackHandler()
    handler.queue = MagicMock()
    
    await handler.on_llm_start({}, [])
    await handler.on_llm_new_token("Final")
    await handler.on_llm_new_token("Answer")
    await handler.on_llm_new_token(":")
    await handler.on_llm_new_token(" First")
    
    assert handler.answer_reached is True
    handler.queue.put_nowait.assert_called_once_with(" First")
    
    mock_result = MagicMock(spec=LLMResult)
    await handler.on_llm_end(mock_result)
    assert handler.done.is_set()
    
    handler.queue.reset_mock()
    
    await handler.on_llm_start({}, [])
    assert handler.answer_reached is False
    assert not handler.done.is_set()
    
    await handler.on_llm_new_token("Final")
    await handler.on_llm_new_token("Answer")
    await handler.on_llm_new_token(":")
    await handler.on_llm_new_token(" Second")
    
    assert handler.answer_reached is True
    handler.queue.put_nowait.assert_called_once_with(" Second")
