"""Test the FinalStreamingStdOutCallbackHandler."""

import sys
from io import StringIO
from unittest.mock import patch

import pytest

from langchain.callbacks.streaming_stdout_final_only import (
    DEFAULT_ANSWER_PREFIX_TOKENS,
    FinalStreamingStdOutCallbackHandler,
)


def test_default_initialization() -> None:
    """Test default initialization of FinalStreamingStdOutCallbackHandler."""
    handler = FinalStreamingStdOutCallbackHandler()
    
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
    handler = FinalStreamingStdOutCallbackHandler(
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
    handler = FinalStreamingStdOutCallbackHandler(
        answer_prefix_tokens=custom_tokens,
        strip_tokens=True
    )
    
    assert handler.answer_prefix_tokens == custom_tokens
    assert handler.answer_prefix_tokens_stripped == ["Custom", "Prefix"]
    assert handler.strip_tokens is True


def test_append_to_last_tokens() -> None:
    """Test appending tokens to the last tokens list."""
    handler = FinalStreamingStdOutCallbackHandler()
    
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
    handler = FinalStreamingStdOutCallbackHandler(strip_tokens=True)
    
    assert not handler.check_if_answer_reached()
    
    handler.last_tokens_stripped = ["Final", "Answer", ":"]
    assert handler.check_if_answer_reached()
    
    handler.last_tokens_stripped = ["Final", "Answer", "!"]
    assert not handler.check_if_answer_reached()


def test_check_if_answer_reached_without_stripping() -> None:
    """Test answer detection with token stripping disabled."""
    handler = FinalStreamingStdOutCallbackHandler(strip_tokens=False)
    
    assert not handler.check_if_answer_reached()
    
    handler.last_tokens = ["Final", "Answer", ":"]
    assert handler.check_if_answer_reached()
    
    handler.last_tokens = [" Final ", " Answer ", " : "]
    assert not handler.check_if_answer_reached()


def test_on_llm_start() -> None:
    """Test on_llm_start callback method."""
    handler = FinalStreamingStdOutCallbackHandler()
    handler.answer_reached = True
    
    handler.on_llm_start({"test": "data"}, ["prompt1", "prompt2"])
    
    assert handler.answer_reached is False


def test_on_llm_new_token_before_answer() -> None:
    """Test token handling before answer prefix is detected."""
    handler = FinalStreamingStdOutCallbackHandler()
    
    with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
        handler.on_llm_new_token("Hello")
        handler.on_llm_new_token("World")
        
        assert mock_stdout.getvalue() == ""
        assert not handler.answer_reached


def test_on_llm_new_token_answer_detection() -> None:
    """Test token handling when answer prefix is detected."""
    handler = FinalStreamingStdOutCallbackHandler()
    
    with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
        handler.on_llm_new_token("Final")
        handler.on_llm_new_token("Answer")
        handler.on_llm_new_token(":")
        
        assert handler.answer_reached is True
        assert mock_stdout.getvalue() == ""


def test_on_llm_new_token_answer_detection_with_stream_prefix() -> None:
    """Test token handling with stream_prefix enabled."""
    handler = FinalStreamingStdOutCallbackHandler(stream_prefix=True)
    
    with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
        handler.on_llm_new_token("Final")
        handler.on_llm_new_token("Answer")
        handler.on_llm_new_token(":")
        
        assert handler.answer_reached is True
        assert mock_stdout.getvalue() == "FinalAnswer:"


def test_on_llm_new_token_after_answer_reached() -> None:
    """Test token streaming after answer prefix is detected."""
    handler = FinalStreamingStdOutCallbackHandler()
    handler.answer_reached = True
    
    with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
        handler.on_llm_new_token("This")
        handler.on_llm_new_token(" is")
        handler.on_llm_new_token(" the")
        handler.on_llm_new_token(" answer")
        
        assert mock_stdout.getvalue() == "This is the answer"


def test_full_workflow() -> None:
    """Test complete workflow from start to finish."""
    handler = FinalStreamingStdOutCallbackHandler()
    
    with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
        handler.on_llm_start({}, [])
        
        handler.on_llm_new_token("Let")
        handler.on_llm_new_token(" me")
        handler.on_llm_new_token(" think")
        handler.on_llm_new_token("...")
        
        assert mock_stdout.getvalue() == ""
        assert not handler.answer_reached
        
        handler.on_llm_new_token("Final")
        handler.on_llm_new_token("Answer")
        handler.on_llm_new_token(":")
        
        assert handler.answer_reached is True
        assert mock_stdout.getvalue() == ""
        
        handler.on_llm_new_token(" The")
        handler.on_llm_new_token(" answer")
        handler.on_llm_new_token(" is")
        handler.on_llm_new_token(" 42")
        
        assert mock_stdout.getvalue() == " The answer is 42"


def test_full_workflow_with_stream_prefix() -> None:
    """Test complete workflow with stream_prefix enabled."""
    handler = FinalStreamingStdOutCallbackHandler(stream_prefix=True)
    
    with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
        handler.on_llm_start({}, [])
        
        handler.on_llm_new_token("Thinking")
        handler.on_llm_new_token("...")
        handler.on_llm_new_token("Final")
        handler.on_llm_new_token("Answer")
        handler.on_llm_new_token(":")
        
        assert handler.answer_reached is True
        assert mock_stdout.getvalue() == "FinalAnswer:"
        
        mock_stdout.seek(0)
        mock_stdout.truncate(0)
        
        handler.on_llm_new_token(" Result")
        handler.on_llm_new_token(" here")
        
        assert mock_stdout.getvalue() == " Result here"


def test_custom_answer_prefix() -> None:
    """Test with custom answer prefix tokens."""
    custom_prefix = ["RESULT", "IS"]
    handler = FinalStreamingStdOutCallbackHandler(
        answer_prefix_tokens=custom_prefix
    )
    
    with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
        handler.on_llm_new_token("Processing")
        handler.on_llm_new_token("RESULT")
        handler.on_llm_new_token("IS")
        
        assert handler.answer_reached is True
        assert mock_stdout.getvalue() == ""
        
        handler.on_llm_new_token(" Success")
        assert mock_stdout.getvalue() == " Success"


def test_answer_prefix_with_whitespace() -> None:
    """Test answer detection with whitespace in tokens."""
    handler = FinalStreamingStdOutCallbackHandler(strip_tokens=True)
    
    with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
        handler.on_llm_new_token(" Final ")
        handler.on_llm_new_token("\nAnswer\n")
        handler.on_llm_new_token(" : ")
        
        assert handler.answer_reached is True
        assert mock_stdout.getvalue() == ""


def test_answer_prefix_without_stripping() -> None:
    """Test answer detection without stripping when exact match required."""
    handler = FinalStreamingStdOutCallbackHandler(strip_tokens=False)
    
    with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
        handler.on_llm_new_token(" Final ")
        handler.on_llm_new_token("Answer")
        handler.on_llm_new_token(":")
        
        assert not handler.answer_reached
        assert mock_stdout.getvalue() == ""
        
        handler.on_llm_new_token("Final")
        handler.on_llm_new_token("Answer")
        handler.on_llm_new_token(":")
        
        assert handler.answer_reached is True


def test_reset_on_new_llm_start() -> None:
    """Test that answer_reached is reset on new LLM start."""
    handler = FinalStreamingStdOutCallbackHandler()
    handler.answer_reached = True
    
    handler.on_llm_start({}, [])
    assert handler.answer_reached is False


def test_empty_answer_prefix_tokens() -> None:
    """Test behavior with empty answer prefix tokens."""
    handler = FinalStreamingStdOutCallbackHandler(answer_prefix_tokens=[])
    
    assert len(handler.last_tokens) == 0
    assert len(handler.last_tokens_stripped) == 0
    assert handler.check_if_answer_reached() is True
    
    with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
        handler.on_llm_new_token("Any")
        handler.on_llm_new_token("Token")
        
        assert mock_stdout.getvalue() == ""
        assert handler.answer_reached is True


def test_single_token_answer_prefix() -> None:
    """Test with single token answer prefix."""
    handler = FinalStreamingStdOutCallbackHandler(answer_prefix_tokens=["ANSWER"])
    
    with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
        handler.on_llm_new_token("ANSWER")
        
        assert handler.answer_reached is True
        assert mock_stdout.getvalue() == ""
        
        handler.on_llm_new_token(" follows")
        assert mock_stdout.getvalue() == " follows"
