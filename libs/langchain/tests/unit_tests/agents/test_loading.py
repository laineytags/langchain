"""Test the agent loading functionality."""

import json
import tempfile
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

import yaml
from langchain_core.language_models import BaseLanguageModel
from langchain_core.tools import Tool

from langchain.agents.agent import BaseMultiActionAgent, BaseSingleActionAgent
from langchain.agents.loading import (
    _load_agent_from_tools,
    load_agent_from_config,
    load_agent,
    _load_agent_from_file,
)


def test_load_agent_from_tools_success() -> None:
    """Test successful agent loading from tools."""
    config = {"_type": "zero-shot-react-description"}
    mock_llm = MagicMock(spec=BaseLanguageModel)
    mock_tools = [MagicMock(spec=Tool)]
    
    mock_agent_cls = MagicMock()
    mock_agent_instance = MagicMock(spec=BaseSingleActionAgent)
    mock_agent_cls.from_llm_and_tools.return_value = mock_agent_instance
    
    with patch("langchain.agents.loading.AGENT_TO_CLASS", {"zero-shot-react-description": mock_agent_cls}):
        result = _load_agent_from_tools(config, mock_llm, mock_tools, extra_param="test")
        
        assert result == mock_agent_instance
        mock_agent_cls.from_llm_and_tools.assert_called_once_with(
            mock_llm, mock_tools, extra_param="test"
        )


def test_load_agent_from_tools_unsupported_type() -> None:
    """Test agent loading with unsupported agent type."""
    config = {"_type": "unsupported-agent-type"}
    mock_llm = MagicMock(spec=BaseLanguageModel)
    mock_tools = [MagicMock(spec=Tool)]
    
    with patch("langchain.agents.loading.AGENT_TO_CLASS", {}):
        with pytest.raises(ValueError, match="Loading unsupported-agent-type agent not supported"):
            _load_agent_from_tools(config, mock_llm, mock_tools)


def test_load_agent_from_config_missing_type() -> None:
    """Test load_agent_from_config with missing _type."""
    config = {"some_param": "value"}
    
    with pytest.raises(ValueError, match="Must specify an agent Type in config"):
        load_agent_from_config(config)


def test_load_agent_from_config_load_from_tools_missing_llm() -> None:
    """Test load_agent_from_config with load_from_llm_and_tools but missing LLM."""
    config = {
        "_type": "zero-shot-react-description",
        "load_from_llm_and_tools": True
    }
    
    with pytest.raises(ValueError, match="If `load_from_llm_and_tools` is set to True, then LLM must be provided"):
        load_agent_from_config(config)


def test_load_agent_from_config_load_from_tools_missing_tools() -> None:
    """Test load_agent_from_config with load_from_llm_and_tools but missing tools."""
    config = {
        "_type": "zero-shot-react-description",
        "load_from_llm_and_tools": True
    }
    mock_llm = MagicMock(spec=BaseLanguageModel)
    
    with pytest.raises(ValueError, match="If `load_from_llm_and_tools` is set to True, then tools must be provided"):
        load_agent_from_config(config, llm=mock_llm)


def test_load_agent_from_config_load_from_tools_success() -> None:
    """Test successful load_agent_from_config with load_from_llm_and_tools."""
    config = {
        "_type": "zero-shot-react-description",
        "load_from_llm_and_tools": True
    }
    mock_llm = MagicMock(spec=BaseLanguageModel)
    mock_tools = [MagicMock(spec=Tool)]
    
    with patch("langchain.agents.loading._load_agent_from_tools") as mock_load:
        mock_agent = MagicMock(spec=BaseSingleActionAgent)
        mock_load.return_value = mock_agent
        
        result = load_agent_from_config(config, llm=mock_llm, tools=mock_tools, extra_param="test")
        
        assert result == mock_agent
        mock_load.assert_called_once_with(
            {"_type": "zero-shot-react-description"}, mock_llm, mock_tools, extra_param="test"
        )


def test_load_agent_from_config_unsupported_type() -> None:
    """Test load_agent_from_config with unsupported agent type."""
    config = {"_type": "unsupported-agent-type"}
    
    with patch("langchain.agents.loading.AGENT_TO_CLASS", {}):
        with pytest.raises(ValueError, match="Loading unsupported-agent-type agent not supported"):
            load_agent_from_config(config)


def test_load_agent_from_config_missing_llm_chain() -> None:
    """Test load_agent_from_config with missing llm_chain and llm_chain_path."""
    config = {"_type": "zero-shot-react-description"}
    
    mock_agent_cls = MagicMock()
    with patch("langchain.agents.loading.AGENT_TO_CLASS", {"zero-shot-react-description": mock_agent_cls}):
        with pytest.raises(ValueError, match="One of `llm_chain` and `llm_chain_path` should be specified"):
            load_agent_from_config(config)


def test_load_agent_from_config_with_llm_chain() -> None:
    """Test load_agent_from_config with llm_chain in config."""
    llm_chain_config = {"_type": "llm_chain", "prompt": "test"}
    config = {
        "_type": "zero-shot-react-description",
        "llm_chain": llm_chain_config
    }
    
    mock_agent_cls = MagicMock()
    mock_agent_instance = MagicMock(spec=BaseSingleActionAgent)
    mock_agent_cls.return_value = mock_agent_instance
    
    mock_chain = MagicMock()
    
    with patch("langchain.agents.loading.AGENT_TO_CLASS", {"zero-shot-react-description": mock_agent_cls}), \
         patch("langchain.agents.loading.load_chain_from_config", return_value=mock_chain):
        
        result = load_agent_from_config(config)
        
        assert result == mock_agent_instance
        mock_agent_cls.assert_called_once_with(llm_chain=mock_chain)


def test_load_agent_from_config_with_llm_chain_path() -> None:
    """Test load_agent_from_config with llm_chain_path in config."""
    config = {
        "_type": "zero-shot-react-description",
        "llm_chain_path": "/path/to/chain.json"
    }
    
    mock_agent_cls = MagicMock()
    mock_agent_instance = MagicMock(spec=BaseSingleActionAgent)
    mock_agent_cls.return_value = mock_agent_instance
    
    mock_chain = MagicMock()
    
    with patch("langchain.agents.loading.AGENT_TO_CLASS", {"zero-shot-react-description": mock_agent_cls}), \
         patch("langchain.agents.loading.load_chain", return_value=mock_chain):
        
        result = load_agent_from_config(config)
        
        assert result == mock_agent_instance
        mock_agent_cls.assert_called_once_with(llm_chain=mock_chain)


def test_load_agent_from_config_with_output_parser_warning() -> None:
    """Test load_agent_from_config with output_parser in config (should warn and remove)."""
    config = {
        "_type": "zero-shot-react-description",
        "llm_chain": {"_type": "llm_chain"},
        "output_parser": {"_type": "some_parser"}
    }
    
    mock_agent_cls = MagicMock()
    mock_agent_instance = MagicMock(spec=BaseSingleActionAgent)
    mock_agent_cls.return_value = mock_agent_instance
    
    mock_chain = MagicMock()
    
    with patch("langchain.agents.loading.AGENT_TO_CLASS", {"zero-shot-react-description": mock_agent_cls}), \
         patch("langchain.agents.loading.load_chain_from_config", return_value=mock_chain), \
         patch("langchain.agents.loading.logger") as mock_logger:
        
        result = load_agent_from_config(config)
        
        assert result == mock_agent_instance
        mock_logger.warning.assert_called_once()
        mock_agent_cls.assert_called_once_with(llm_chain=mock_chain)


def test_load_agent_deprecated_hub_path() -> None:
    """Test load_agent with deprecated LangChain Hub path."""
    path = "lc://agents/zero-shot-react-description/agent.json"
    
    with pytest.raises(RuntimeError, match="Loading from the deprecated github-based Hub is no longer supported"):
        load_agent(path)


def test_load_agent_success() -> None:
    """Test successful load_agent from file path."""
    path = "/path/to/agent.json"
    mock_agent = MagicMock(spec=BaseSingleActionAgent)
    
    with patch("langchain.agents.loading._load_agent_from_file", return_value=mock_agent) as mock_load:
        result = load_agent(path, extra_param="test")
        
        assert result == mock_agent
        mock_load.assert_called_once_with(path, extra_param="test")


def test_load_agent_from_file_json() -> None:
    """Test loading agent from JSON file."""
    config = {
        "_type": "zero-shot-react-description",
        "llm_chain": {"_type": "llm_chain"}
    }
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(config, f)
        temp_path = f.name
    
    try:
        mock_agent = MagicMock(spec=BaseSingleActionAgent)
        with patch("langchain.agents.loading.load_agent_from_config", return_value=mock_agent) as mock_load:
            result = _load_agent_from_file(temp_path, extra_param="test")
            
            assert result == mock_agent
            mock_load.assert_called_once_with(config, extra_param="test")
    finally:
        Path(temp_path).unlink()


def test_load_agent_from_file_yaml() -> None:
    """Test loading agent from YAML file."""
    config = {
        "_type": "zero-shot-react-description",
        "llm_chain": {"_type": "llm_chain"}
    }
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config, f)
        temp_path = f.name
    
    try:
        mock_agent = MagicMock(spec=BaseSingleActionAgent)
        with patch("langchain.agents.loading.load_agent_from_config", return_value=mock_agent) as mock_load:
            result = _load_agent_from_file(temp_path, extra_param="test")
            
            assert result == mock_agent
            mock_load.assert_called_once_with(config, extra_param="test")
    finally:
        Path(temp_path).unlink()


def test_load_agent_from_file_unsupported_extension() -> None:
    """Test loading agent from file with unsupported extension."""
    with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as f:
        temp_path = f.name
    
    try:
        with pytest.raises(ValueError, match="Unsupported file type, must be one of"):
            _load_agent_from_file(temp_path)
    finally:
        Path(temp_path).unlink()


def test_load_agent_from_file_path_object() -> None:
    """Test loading agent from Path object."""
    config = {
        "_type": "zero-shot-react-description",
        "llm_chain": {"_type": "llm_chain"}
    }
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(config, f)
        temp_path = Path(f.name)
    
    try:
        mock_agent = MagicMock(spec=BaseSingleActionAgent)
        with patch("langchain.agents.loading.load_agent_from_config", return_value=mock_agent) as mock_load:
            result = _load_agent_from_file(temp_path)
            
            assert result == mock_agent
            mock_load.assert_called_once_with(config)
    finally:
        temp_path.unlink()


def test_load_agent_from_file_invalid_json() -> None:
    """Test loading agent from invalid JSON file."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        f.write("invalid json content")
        temp_path = f.name
    
    try:
        with pytest.raises(json.JSONDecodeError):
            _load_agent_from_file(temp_path)
    finally:
        Path(temp_path).unlink()


def test_load_agent_from_file_invalid_yaml() -> None:
    """Test loading agent from invalid YAML file."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        f.write("invalid: yaml: content: [")
        temp_path = f.name
    
    try:
        with pytest.raises(yaml.YAMLError):
            _load_agent_from_file(temp_path)
    finally:
        Path(temp_path).unlink()
