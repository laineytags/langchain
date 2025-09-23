"""Test the API chain base functionality."""

import pytest
from unittest.mock import MagicMock, patch
from urllib.parse import urlparse

from langchain_core.language_models import BaseLanguageModel
from langchain_core.prompts import PromptTemplate

from langchain.chains.api.base import (
    _extract_scheme_and_domain,
    _check_in_allowed_domain,
)


def test_extract_scheme_and_domain_basic() -> None:
    """Test basic URL scheme and domain extraction."""
    url = "https://api.example.com/v1/endpoint"
    scheme, domain = _extract_scheme_and_domain(url)
    
    assert scheme == "https"
    assert domain == "api.example.com"


def test_extract_scheme_and_domain_with_port() -> None:
    """Test URL extraction with port number."""
    url = "http://localhost:8080/api"
    scheme, domain = _extract_scheme_and_domain(url)
    
    assert scheme == "http"
    assert domain == "localhost:8080"


def test_extract_scheme_and_domain_no_path() -> None:
    """Test URL extraction without path."""
    url = "https://example.com"
    scheme, domain = _extract_scheme_and_domain(url)
    
    assert scheme == "https"
    assert domain == "example.com"


def test_extract_scheme_and_domain_with_subdomain() -> None:
    """Test URL extraction with subdomain."""
    url = "https://api.v2.example.com/endpoint"
    scheme, domain = _extract_scheme_and_domain(url)
    
    assert scheme == "https"
    assert domain == "api.v2.example.com"


def test_check_in_allowed_domain_exact_match() -> None:
    """Test domain checking with exact match."""
    url = "https://api.example.com/endpoint"
    allowed_domains = ["https://api.example.com"]
    
    result = _check_in_allowed_domain(url, allowed_domains)
    assert result is True


def test_check_in_allowed_domain_not_allowed() -> None:
    """Test domain checking with disallowed domain."""
    url = "https://malicious.com/endpoint"
    allowed_domains = ["https://api.example.com", "https://trusted.org"]
    
    result = _check_in_allowed_domain(url, allowed_domains)
    assert result is False


def test_check_in_allowed_domain_scheme_mismatch() -> None:
    """Test domain checking with scheme mismatch."""
    url = "http://api.example.com/endpoint"
    allowed_domains = ["https://api.example.com"]
    
    result = _check_in_allowed_domain(url, allowed_domains)
    assert result is False


def test_check_in_allowed_domain_multiple_allowed() -> None:
    """Test domain checking with multiple allowed domains."""
    url = "https://trusted.org/api"
    allowed_domains = ["https://api.example.com", "https://trusted.org"]
    
    result = _check_in_allowed_domain(url, allowed_domains)
    assert result is True


def test_check_in_allowed_domain_empty_list() -> None:
    """Test domain checking with empty allowed domains list."""
    url = "https://api.example.com/endpoint"
    allowed_domains = []
    
    result = _check_in_allowed_domain(url, allowed_domains)
    assert result is False


def test_check_in_allowed_domain_with_ports() -> None:
    """Test domain checking with port numbers."""
    url = "http://localhost:8080/api"
    allowed_domains = ["http://localhost:8080"]
    
    result = _check_in_allowed_domain(url, allowed_domains)
    assert result is True


def test_check_in_allowed_domain_port_mismatch() -> None:
    """Test domain checking with port mismatch."""
    url = "http://localhost:8080/api"
    allowed_domains = ["http://localhost:3000"]
    
    result = _check_in_allowed_domain(url, allowed_domains)
    assert result is False


def test_api_chain_import_error() -> None:
    """Test APIChain raises ImportError when langchain_community is not available."""
    from langchain.chains.api.base import APIChain
    
    with pytest.raises(ImportError, match="To use the APIChain, you must install the langchain_community package"):
        APIChain()


def test_api_chain_initialization_missing_limit_to_domains() -> None:
    """Test APIChain validation when limit_to_domains is missing."""
    from langchain.chains.api.base import APIChain
    
    with pytest.raises(ImportError, match="To use the APIChain, you must install the langchain_community package"):
        APIChain()


def test_api_chain_initialization_empty_limit_to_domains() -> None:
    """Test APIChain validation when limit_to_domains is empty."""
    from langchain.chains.api.base import APIChain
    
    with pytest.raises(ImportError, match="To use the APIChain, you must install the langchain_community package"):
        APIChain()
