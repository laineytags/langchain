"""Test the StreamlitCallbackHandler factory function."""

from unittest.mock import MagicMock, patch

import pytest

from langchain.callbacks.streamlit import StreamlitCallbackHandler


def test_streamlit_official_handler_available() -> None:
    """Test when official Streamlit handler is available."""
    mock_delta_generator = MagicMock()
    mock_thought_labeler = MagicMock()
    mock_handler = MagicMock()
    
    with patch('streamlit.external.langchain.StreamlitCallbackHandler', return_value=mock_handler) as mock_official:
        result = StreamlitCallbackHandler(
            mock_delta_generator,
            max_thought_containers=5,
            expand_new_thoughts=False,
            collapse_completed_thoughts=False,
            thought_labeler=mock_thought_labeler
        )
        
        mock_official.assert_called_once_with(
            mock_delta_generator,
            max_thought_containers=5,
            expand_new_thoughts=False,
            collapse_completed_thoughts=False,
            thought_labeler=mock_thought_labeler
        )
        assert result == mock_handler


def test_streamlit_official_handler_not_available_community_available() -> None:
    """Test when official handler not available but community handler is."""
    mock_delta_generator = MagicMock()
    mock_thought_labeler = MagicMock()
    mock_handler = MagicMock()
    
    with patch('streamlit.external.langchain.StreamlitCallbackHandler', side_effect=ImportError("No module")):
        with patch('langchain_community.callbacks.streamlit.streamlit_callback_handler.StreamlitCallbackHandler', return_value=mock_handler) as mock_community:
            result = StreamlitCallbackHandler(
                mock_delta_generator,
                max_thought_containers=3,
                expand_new_thoughts=True,
                collapse_completed_thoughts=True,
                thought_labeler=mock_thought_labeler
            )
            
            mock_community.assert_called_once_with(
                mock_delta_generator,
                max_thought_containers=3,
                expand_new_thoughts=True,
                collapse_completed_thoughts=True,
                thought_labeler=mock_thought_labeler
            )
            assert result == mock_handler


def test_streamlit_no_handlers_available() -> None:
    """Test when neither official nor community handlers are available."""
    mock_delta_generator = MagicMock()
    
    with patch('streamlit.external.langchain.StreamlitCallbackHandler', side_effect=ImportError("No module")):
        with patch('langchain_community.callbacks.streamlit.streamlit_callback_handler.StreamlitCallbackHandler', side_effect=ImportError("No module")):
            with pytest.raises(ImportError, match="To use the StreamlitCallbackHandler, please install langchain-community"):
                StreamlitCallbackHandler(mock_delta_generator)


def test_streamlit_default_parameters() -> None:
    """Test StreamlitCallbackHandler with default parameters."""
    mock_delta_generator = MagicMock()
    mock_handler = MagicMock()
    
    with patch('streamlit.external.langchain.StreamlitCallbackHandler', return_value=mock_handler) as mock_official:
        result = StreamlitCallbackHandler(mock_delta_generator)
        
        mock_official.assert_called_once_with(
            mock_delta_generator,
            max_thought_containers=4,
            expand_new_thoughts=True,
            collapse_completed_thoughts=True,
            thought_labeler=None
        )
        assert result == mock_handler


def test_streamlit_community_handler_with_defaults() -> None:
    """Test community handler fallback with default parameters."""
    mock_delta_generator = MagicMock()
    mock_handler = MagicMock()
    
    with patch('streamlit.external.langchain.StreamlitCallbackHandler', side_effect=ImportError("No module")):
        with patch('langchain_community.callbacks.streamlit.streamlit_callback_handler.StreamlitCallbackHandler', return_value=mock_handler) as mock_community:
            result = StreamlitCallbackHandler(mock_delta_generator)
            
            mock_community.assert_called_once_with(
                mock_delta_generator,
                max_thought_containers=4,
                expand_new_thoughts=True,
                collapse_completed_thoughts=True,
                thought_labeler=None
            )
            assert result == mock_handler


def test_streamlit_custom_parameters() -> None:
    """Test StreamlitCallbackHandler with all custom parameters."""
    mock_delta_generator = MagicMock()
    mock_thought_labeler = MagicMock()
    mock_handler = MagicMock()
    
    with patch('streamlit.external.langchain.StreamlitCallbackHandler', return_value=mock_handler) as mock_official:
        result = StreamlitCallbackHandler(
            mock_delta_generator,
            max_thought_containers=10,
            expand_new_thoughts=False,
            collapse_completed_thoughts=False,
            thought_labeler=mock_thought_labeler
        )
        
        mock_official.assert_called_once_with(
            mock_delta_generator,
            max_thought_containers=10,
            expand_new_thoughts=False,
            collapse_completed_thoughts=False,
            thought_labeler=mock_thought_labeler
        )
        assert result == mock_handler


def test_streamlit_community_import_error_propagation() -> None:
    """Test that the correct ImportError is raised when community package is missing."""
    mock_delta_generator = MagicMock()
    original_error = ImportError("Original community error")
    
    with patch('streamlit.external.langchain.StreamlitCallbackHandler', side_effect=ImportError("No streamlit module")):
        with patch('langchain_community.callbacks.streamlit.streamlit_callback_handler.StreamlitCallbackHandler', side_effect=original_error):
            with pytest.raises(ImportError) as exc_info:
                StreamlitCallbackHandler(mock_delta_generator)
            
            assert "To use the StreamlitCallbackHandler, please install langchain-community" in str(exc_info.value)
            assert exc_info.value.__cause__ == original_error


def test_streamlit_official_handler_priority() -> None:
    """Test that official handler takes priority over community handler."""
    mock_delta_generator = MagicMock()
    mock_official_handler = MagicMock()
    mock_community_handler = MagicMock()
    
    with patch('streamlit.external.langchain.StreamlitCallbackHandler', return_value=mock_official_handler) as mock_official:
        with patch('langchain_community.callbacks.streamlit.streamlit_callback_handler.StreamlitCallbackHandler', return_value=mock_community_handler) as mock_community:
            result = StreamlitCallbackHandler(mock_delta_generator)
            
            mock_official.assert_called_once()
            mock_community.assert_not_called()
            assert result == mock_official_handler


def test_streamlit_parameter_forwarding() -> None:
    """Test that all parameters are correctly forwarded to the handler."""
    mock_delta_generator = MagicMock()
    mock_thought_labeler = MagicMock()
    mock_handler = MagicMock()
    
    test_params = {
        'max_thought_containers': 7,
        'expand_new_thoughts': False,
        'collapse_completed_thoughts': True,
        'thought_labeler': mock_thought_labeler
    }
    
    with patch('streamlit.external.langchain.StreamlitCallbackHandler', return_value=mock_handler) as mock_official:
        result = StreamlitCallbackHandler(mock_delta_generator, **test_params)
        
        mock_official.assert_called_once_with(mock_delta_generator, **test_params)
        assert result == mock_handler


def test_streamlit_community_parameter_forwarding() -> None:
    """Test parameter forwarding to community handler."""
    mock_delta_generator = MagicMock()
    mock_thought_labeler = MagicMock()
    mock_handler = MagicMock()
    
    test_params = {
        'max_thought_containers': 2,
        'expand_new_thoughts': True,
        'collapse_completed_thoughts': False,
        'thought_labeler': mock_thought_labeler
    }
    
    with patch('streamlit.external.langchain.StreamlitCallbackHandler', side_effect=ImportError("No module")):
        with patch('langchain_community.callbacks.streamlit.streamlit_callback_handler.StreamlitCallbackHandler', return_value=mock_handler) as mock_community:
            result = StreamlitCallbackHandler(mock_delta_generator, **test_params)
            
            mock_community.assert_called_once_with(mock_delta_generator, **test_params)
            assert result == mock_handler
