"""Test the tool rendering functionality."""

from inspect import signature
from unittest.mock import MagicMock

from langchain_core.tools.base import BaseTool
from langchain_core.tools.render import (
    render_text_description,
    render_text_description_and_args,
)


class MockTool(BaseTool):
    """Mock tool for testing."""
    
    name: str = "mock_tool"
    description: str = "A mock tool for testing"
    
    def _run(self, query: str) -> str:
        return f"Mock result for: {query}"
    
    @property
    def args(self) -> dict:
        """Return mock args."""
        return getattr(self, '_mock_args', {"query": {"type": "string"}})


class MockToolWithFunc(BaseTool):
    """Mock tool with func attribute for testing."""
    
    name: str = "mock_tool_with_func"
    description: str = "A mock tool with func"
    
    def _run(self, query: str) -> str:
        return f"Mock result for: {query}"
    
    def mock_func(self, arg1: str, arg2: int = 5) -> str:
        """Mock function."""
        return f"{arg1}_{arg2}"
    
    @property
    def func(self):
        return self.mock_func
    
    @property
    def args(self) -> dict:
        """Return mock args."""
        return getattr(self, '_mock_args', {"arg1": {"type": "string"}, "arg2": {"type": "integer"}})


def test_render_text_description_basic() -> None:
    """Test basic text description rendering."""
    tool1 = MockTool()
    tool2 = MockTool()
    tool2.name = "second_tool"
    tool2.description = "Second tool description"
    
    tools = [tool1, tool2]
    result = render_text_description(tools)
    
    expected = "mock_tool - A mock tool for testing\nsecond_tool - Second tool description"
    assert result == expected


def test_render_text_description_empty_list() -> None:
    """Test rendering with empty tool list."""
    result = render_text_description([])
    assert result == ""


def test_render_text_description_single_tool() -> None:
    """Test rendering with single tool."""
    tool = MockTool()
    result = render_text_description([tool])
    
    expected = "mock_tool - A mock tool for testing"
    assert result == expected


def test_render_text_description_with_func() -> None:
    """Test rendering tool with func attribute."""
    tool = MockToolWithFunc()
    result = render_text_description([tool])
    
    sig = signature(tool.func)
    expected = f"mock_tool_with_func{sig} - A mock tool with func"
    assert result == expected


def test_render_text_description_mixed_tools() -> None:
    """Test rendering mix of tools with and without func."""
    tool1 = MockTool()
    tool2 = MockToolWithFunc()
    
    tools = [tool1, tool2]
    result = render_text_description(tools)
    
    sig = signature(tool2.func)
    expected = f"mock_tool - A mock tool for testing\nmock_tool_with_func{sig} - A mock tool with func"
    assert result == expected


def test_render_text_description_and_args_basic() -> None:
    """Test basic text description and args rendering."""
    tool = MockTool()
    tool._mock_args = {"query": {"type": "string"}}
    
    result = render_text_description_and_args([tool])
    
    expected = "mock_tool - A mock tool for testing, args: {'query': {'type': 'string'}}"
    assert result == expected


def test_render_text_description_and_args_empty_list() -> None:
    """Test rendering args with empty tool list."""
    result = render_text_description_and_args([])
    assert result == ""


def test_render_text_description_and_args_multiple_tools() -> None:
    """Test rendering args with multiple tools."""
    tool1 = MockTool()
    tool1._mock_args = {"query": {"type": "string"}}
    
    tool2 = MockTool()
    tool2.name = "second_tool"
    tool2.description = "Second tool"
    tool2._mock_args = {"input": {"type": "integer"}}
    
    tools = [tool1, tool2]
    result = render_text_description_and_args(tools)
    
    expected = ("mock_tool - A mock tool for testing, args: {'query': {'type': 'string'}}\n"
                "second_tool - Second tool, args: {'input': {'type': 'integer'}}")
    assert result == expected


def test_render_text_description_and_args_with_func() -> None:
    """Test rendering args for tool with func attribute."""
    tool = MockToolWithFunc()
    tool._mock_args = {"arg1": {"type": "string"}, "arg2": {"type": "integer"}}
    
    result = render_text_description_and_args([tool])
    
    sig = signature(tool.func)
    expected = f'mock_tool_with_func{sig} - A mock tool with func, args: {str(tool.args)}'
    assert result == expected


def test_render_text_description_and_args_complex_args() -> None:
    """Test rendering with complex args schema."""
    tool = MockTool()
    complex_args = {
        "query": {"type": "string", "description": "Search query"},
        "limit": {"type": "integer", "default": 10},
        "filters": {
            "type": "object",
            "properties": {
                "category": {"type": "string"},
                "date_range": {"type": "array"}
            }
        }
    }
    tool._mock_args = complex_args
    
    result = render_text_description_and_args([tool])
    
    expected = f'mock_tool - A mock tool for testing, args: {str(complex_args)}'
    assert result == expected


def test_render_functions_handle_none_func() -> None:
    """Test that tools without func attribute are handled correctly."""
    tool = MockTool()
    assert not hasattr(tool, 'func') or tool.func is None
    
    result = render_text_description([tool])
    expected = "mock_tool - A mock tool for testing"
    assert result == expected


def test_render_functions_handle_false_func() -> None:
    """Test that tools with falsy func attribute are handled correctly."""
    tool = MockTool()
    
    result = render_text_description([tool])
    expected = "mock_tool - A mock tool for testing"
    assert result == expected


def test_render_with_special_characters() -> None:
    """Test rendering with special characters in names and descriptions."""
    tool = MockTool()
    tool.name = "special-tool_name"
    tool.description = "Tool with special chars: @#$%^&*()"
    
    result = render_text_description([tool])
    expected = "special-tool_name - Tool with special chars: @#$%^&*()"
    assert result == expected


def test_render_with_multiline_description() -> None:
    """Test rendering with multiline description."""
    tool = MockTool()
    tool.description = "First line\nSecond line\nThird line"
    
    result = render_text_description([tool])
    expected = "mock_tool - First line\nSecond line\nThird line"
    assert result == expected


def test_render_args_with_empty_args() -> None:
    """Test rendering args when tool has empty args."""
    tool = MockTool()
    tool._mock_args = {}
    
    result = render_text_description_and_args([tool])
    expected = "mock_tool - A mock tool for testing, args: {}"
    assert result == expected


def test_render_preserves_tool_order() -> None:
    """Test that rendering preserves the order of tools."""
    tools = []
    for i in range(5):
        tool = MockTool()
        tool.name = f"tool_{i}"
        tool.description = f"Tool number {i}"
        tools.append(tool)
    
    result = render_text_description(tools)
    lines = result.split('\n')
    
    for i, line in enumerate(lines):
        assert line.startswith(f"tool_{i}")
        assert f"Tool number {i}" in line
