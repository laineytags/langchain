"""Test the PNG graph drawing functionality."""

import pytest
from unittest.mock import MagicMock, patch

from pydantic import BaseModel

from langchain_core.runnables.graph import Graph, Node, LabelsDict
from langchain_core.runnables.graph_png import PngDrawer


def test_png_drawer_init_default() -> None:
    """Test PngDrawer initialization with default values."""
    drawer = PngDrawer()
    assert drawer.fontname == "arial"
    assert drawer.labels == {"nodes": {}, "edges": {}}


def test_png_drawer_init_custom() -> None:
    """Test PngDrawer initialization with custom values."""
    labels = LabelsDict(nodes={"node1": "Custom1"}, edges={"edge1": "Custom Edge"})
    drawer = PngDrawer(fontname="helvetica", labels=labels)
    assert drawer.fontname == "helvetica"
    assert drawer.labels == labels


def test_get_node_label() -> None:
    """Test node label formatting."""
    labels = LabelsDict(nodes={"test_node": "Custom Node"}, edges={})
    drawer = PngDrawer(labels=labels)
    
    assert drawer.get_node_label("test_node") == "<<B>Custom Node</B>>"
    
    assert drawer.get_node_label("other_node") == "<<B>other_node</B>>"


def test_get_edge_label() -> None:
    """Test edge label formatting."""
    labels = LabelsDict(nodes={}, edges={"test_edge": "Custom Edge"})
    drawer = PngDrawer(labels=labels)
    
    assert drawer.get_edge_label("test_edge") == "<<U>Custom Edge</U>>"
    
    assert drawer.get_edge_label("other_edge") == "<<U>other_edge</U>>"


def test_add_node() -> None:
    """Test adding a node to the graph."""
    drawer = PngDrawer(fontname="times")
    mock_viz = MagicMock()
    
    drawer.add_node(mock_viz, "test_node")
    
    mock_viz.add_node.assert_called_once_with(
        "test_node",
        label="<<B>test_node</B>>",
        style="filled",
        fillcolor="yellow",
        fontsize=15,
        fontname="times",
    )


def test_add_edge() -> None:
    """Test adding an edge to the graph."""
    drawer = PngDrawer(fontname="times")
    mock_viz = MagicMock()
    
    drawer.add_edge(mock_viz, "source", "target", "test_label", False)
    mock_viz.add_edge.assert_called_with(
        "source",
        "target",
        label="<<U>test_label</U>>",
        fontsize=12,
        fontname="times",
        style="solid",
    )
    
    mock_viz.reset_mock()
    drawer.add_edge(mock_viz, "source", "target", None, True)
    mock_viz.add_edge.assert_called_with(
        "source",
        "target",
        label="",
        fontsize=12,
        fontname="times",
        style="dotted",
    )


def test_add_nodes() -> None:
    """Test adding all nodes from a graph."""
    drawer = PngDrawer()
    mock_viz = MagicMock()
    
    graph = Graph()
    node1 = graph.add_node(BaseModel, id="node1")
    node2 = graph.add_node(BaseModel, id="node2")
    
    with patch.object(drawer, 'add_node') as mock_add_node:
        drawer.add_nodes(mock_viz, graph)
        
        assert mock_add_node.call_count == 2
        mock_add_node.assert_any_call(mock_viz, "node1")
        mock_add_node.assert_any_call(mock_viz, "node2")


def test_add_edges() -> None:
    """Test adding all edges from a graph."""
    drawer = PngDrawer()
    mock_viz = MagicMock()
    
    graph = Graph()
    node1 = graph.add_node(BaseModel, id="node1")
    node2 = graph.add_node(BaseModel, id="node2")
    graph.add_edge(node1, node2, data="edge_data", conditional=True)
    
    with patch.object(drawer, 'add_edge') as mock_add_edge:
        drawer.add_edges(mock_viz, graph)
        
        mock_add_edge.assert_called_once_with(
            mock_viz, "node1", "node2", "edge_data", True
        )


def test_update_styles() -> None:
    """Test updating styles for first and last nodes."""
    drawer = PngDrawer()
    mock_viz = MagicMock()
    
    graph = Graph()
    first_node = graph.add_node(BaseModel, id="__start__")
    last_node = graph.add_node(BaseModel, id="__end__")
    graph.add_edge(first_node, last_node)
    
    mock_first_node = MagicMock()
    mock_last_node = MagicMock()
    mock_viz.get_node.side_effect = [mock_first_node, mock_last_node]
    
    drawer.update_styles(mock_viz, graph)
    
    assert mock_viz.get_node.call_count == 2
    mock_viz.get_node.assert_any_call("__start__")
    mock_viz.get_node.assert_any_call("__end__")
    
    mock_first_node.attr.update.assert_called_once_with(fillcolor="lightblue")
    mock_last_node.attr.update.assert_called_once_with(fillcolor="orange")


def test_draw_missing_pygraphviz() -> None:
    """Test draw method when pygraphviz is not available."""
    drawer = PngDrawer()
    graph = Graph()
    
    with patch('builtins.__import__', side_effect=ImportError("No module named 'pygraphviz'")):
        with pytest.raises(ImportError, match="Install pygraphviz to draw graphs"):
            drawer.draw(graph)


@patch('builtins.__import__')
def test_draw_success(mock_import) -> None:
    """Test successful draw operation."""
    drawer = PngDrawer()
    graph = Graph()
    node1 = graph.add_node(BaseModel, id="node1")
    node2 = graph.add_node(BaseModel, id="node2")
    graph.add_edge(node1, node2)
    
    mock_pgv = MagicMock()
    mock_agraph = MagicMock()
    mock_pgv.AGraph.return_value = mock_agraph
    mock_agraph.draw.return_value = b"PNG_DATA"
    
    def mock_import_func(name, *args, **kwargs):
        if name == 'pygraphviz':
            return mock_pgv
        return __import__(name, *args, **kwargs)
    
    mock_import.side_effect = mock_import_func
    
    with patch.object(drawer, 'add_nodes') as mock_add_nodes, \
         patch.object(drawer, 'add_edges') as mock_add_edges, \
         patch.object(drawer, 'update_styles') as mock_update_styles:
        
        result = drawer.draw(graph, "output.png")
        
        mock_pgv.AGraph.assert_called_once_with(directed=True, nodesep=0.9, ranksep=1.0)
        
        mock_add_nodes.assert_called_once_with(mock_agraph, graph)
        mock_add_edges.assert_called_once_with(mock_agraph, graph)
        mock_update_styles.assert_called_once_with(mock_agraph, graph)
        
        mock_agraph.draw.assert_called_once_with("output.png", format="png", prog="dot")
        mock_agraph.close.assert_called_once()
        
        assert result == b"PNG_DATA"


@patch('builtins.__import__')
def test_draw_no_output_path(mock_import) -> None:
    """Test draw method without output path."""
    drawer = PngDrawer()
    graph = Graph()
    
    mock_pgv = MagicMock()
    mock_agraph = MagicMock()
    mock_pgv.AGraph.return_value = mock_agraph
    mock_agraph.draw.return_value = b"PNG_DATA"
    
    def mock_import_func(name, *args, **kwargs):
        if name == 'pygraphviz':
            return mock_pgv
        return __import__(name, *args, **kwargs)
    
    mock_import.side_effect = mock_import_func
    
    with patch.object(drawer, 'add_nodes'), \
         patch.object(drawer, 'add_edges'), \
         patch.object(drawer, 'update_styles'):
        
        result = drawer.draw(graph)
        
        mock_agraph.draw.assert_called_once_with(None, format="png", prog="dot")
        assert result == b"PNG_DATA"


@patch('builtins.__import__')
def test_draw_exception_handling(mock_import) -> None:
    """Test that close is called even when an exception occurs."""
    drawer = PngDrawer()
    graph = Graph()
    
    mock_pgv = MagicMock()
    mock_agraph = MagicMock()
    mock_pgv.AGraph.return_value = mock_agraph
    mock_agraph.draw.side_effect = Exception("Draw failed")
    
    def mock_import_func(name, *args, **kwargs):
        if name == 'pygraphviz':
            return mock_pgv
        return __import__(name, *args, **kwargs)
    
    mock_import.side_effect = mock_import_func
    
    with patch.object(drawer, 'add_nodes'), \
         patch.object(drawer, 'add_edges'), \
         patch.object(drawer, 'update_styles'):
        
        with pytest.raises(Exception, match="Draw failed"):
            drawer.draw(graph)
        
        mock_agraph.close.assert_called_once()
