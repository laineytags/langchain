"""Test the evaluation tracer functionality."""

import threading
import weakref
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
import langsmith
from langsmith.evaluation.evaluator import EvaluationResult

from langchain_core.tracers.evaluation import (
    EvaluatorCallbackHandler,
    wait_for_all_evaluators,
)
from langchain_core.tracers.schemas import Run


def test_wait_for_all_evaluators() -> None:
    """Test waiting for all evaluators to complete."""
    tracer1 = MagicMock()
    tracer2 = MagicMock()
    
    from langchain_core.tracers.evaluation import _TRACERS
    _TRACERS.add(tracer1)
    _TRACERS.add(tracer2)
    
    wait_for_all_evaluators()
    
    tracer1.wait_for_futures.assert_called_once()
    tracer2.wait_for_futures.assert_called_once()


def test_evaluator_callback_handler_init() -> None:
    """Test EvaluatorCallbackHandler initialization."""
    mock_evaluator = MagicMock()
    mock_client = MagicMock()
    example_id = uuid4()
    
    handler = EvaluatorCallbackHandler(
        evaluators=[mock_evaluator],
        client=mock_client,
        example_id=example_id,
        skip_unfinished=False,
        project_name="test_project",
        max_concurrency=2,
    )
    
    assert handler.evaluators == [mock_evaluator]
    assert handler.client == mock_client
    assert handler.example_id == example_id
    assert handler.skip_unfinished is False
    assert handler.project_name == "test_project"
    assert handler.executor is not None
    assert isinstance(handler.futures, weakref.WeakSet)
    assert isinstance(handler.logged_eval_results, dict)
    assert isinstance(handler.lock, type(threading.Lock()))


def test_evaluator_callback_handler_init_defaults() -> None:
    """Test EvaluatorCallbackHandler initialization with defaults."""
    mock_evaluator = MagicMock()
    
    with patch('langchain_core.tracers.evaluation.langchain_tracer.get_client') as mock_get_client:
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        
        handler = EvaluatorCallbackHandler(evaluators=[mock_evaluator])
        
        assert handler.evaluators == [mock_evaluator]
        assert handler.client == mock_client
        assert handler.example_id is None
        assert handler.skip_unfinished is True
        assert handler.project_name == "evaluators"


def test_evaluator_callback_handler_init_string_example_id() -> None:
    """Test EvaluatorCallbackHandler with string example_id."""
    mock_evaluator = MagicMock()
    example_id_str = str(uuid4())
    
    with patch('langchain_core.tracers.evaluation.langchain_tracer.get_client'):
        handler = EvaluatorCallbackHandler(
            evaluators=[mock_evaluator],
            example_id=example_id_str,
        )
        
        assert str(handler.example_id) == example_id_str


def test_evaluator_callback_handler_init_no_concurrency() -> None:
    """Test EvaluatorCallbackHandler with max_concurrency=0."""
    mock_evaluator = MagicMock()
    
    with patch('langchain_core.tracers.evaluation.langchain_tracer.get_client'):
        handler = EvaluatorCallbackHandler(
            evaluators=[mock_evaluator],
            max_concurrency=0,
        )
        
        assert handler.executor is None


def test_select_eval_results_single_result() -> None:
    """Test _select_eval_results with single EvaluationResult."""
    mock_evaluator = MagicMock()
    
    with patch('langchain_core.tracers.evaluation.langchain_tracer.get_client'):
        handler = EvaluatorCallbackHandler(evaluators=[mock_evaluator])
        
        result = EvaluationResult(key="test", score=0.8)
        results = handler._select_eval_results(result)
        
        assert results == [result]


def test_select_eval_results_multiple_results() -> None:
    """Test _select_eval_results with EvaluationResults dict."""
    mock_evaluator = MagicMock()
    
    with patch('langchain_core.tracers.evaluation.langchain_tracer.get_client'):
        handler = EvaluatorCallbackHandler(evaluators=[mock_evaluator])
        
        result1 = EvaluationResult(key="test1", score=0.8)
        result2 = EvaluationResult(key="test2", score=0.9)
        results_dict = {"results": [result1, result2]}
        
        results = handler._select_eval_results(results_dict)
        
        assert results == [result1, result2]


def test_select_eval_results_invalid_type() -> None:
    """Test _select_eval_results with invalid type."""
    mock_evaluator = MagicMock()
    
    with patch('langchain_core.tracers.evaluation.langchain_tracer.get_client'):
        handler = EvaluatorCallbackHandler(evaluators=[mock_evaluator])
        
        with pytest.raises(TypeError, match="Invalid evaluation result type"):
            handler._select_eval_results("invalid")


def test_log_evaluation_feedback() -> None:
    """Test _log_evaluation_feedback method."""
    mock_evaluator = MagicMock()
    mock_client = MagicMock()
    
    handler = EvaluatorCallbackHandler(
        evaluators=[mock_evaluator],
        client=mock_client,
    )
    
    run_id = uuid4()
    source_run_id = uuid4()
    run = Run(
        id=run_id,
        name="test_run",
        run_type="chain",
        inputs={},
        outputs={},
    )
    
    result = EvaluationResult(
        key="test_key",
        score=0.8,
        value="test_value",
        comment="test_comment",
        correction={"corrected": "test_correction"},
        evaluator_info={"model": "test_model"},
    )
    
    results = handler._log_evaluation_feedback(result, run, source_run_id)
    
    assert results == [result]
    mock_client.create_feedback.assert_called_once_with(
        run_id,
        "test_key",
        score=0.8,
        value="test_value",
        comment="test_comment",
        correction={"corrected": "test_correction"},
        source_info={"model": "test_model"},
        source_run_id=source_run_id,
        feedback_source_type=langsmith.schemas.FeedbackSourceType.MODEL,
    )


def test_persist_run_skip_unfinished() -> None:
    """Test _persist_run skips unfinished runs when configured."""
    mock_evaluator = MagicMock()
    
    with patch('langchain_core.tracers.evaluation.langchain_tracer.get_client'):
        handler = EvaluatorCallbackHandler(
            evaluators=[mock_evaluator],
            skip_unfinished=True,
        )
        
        run = Run(
            id=uuid4(),
            name="test_run",
            run_type="chain",
            inputs={},
            outputs=None,  # No outputs = unfinished
        )
        
        with patch.object(handler, '_evaluate_in_project') as mock_evaluate:
            handler._persist_run(run)
            mock_evaluate.assert_not_called()


def test_persist_run_with_outputs() -> None:
    """Test _persist_run processes runs with outputs."""
    mock_evaluator = MagicMock()
    example_id = uuid4()
    
    with patch('langchain_core.tracers.evaluation.langchain_tracer.get_client'):
        handler = EvaluatorCallbackHandler(
            evaluators=[mock_evaluator],
            example_id=example_id,
            max_concurrency=0,  # No executor
        )
        
        run = Run(
            id=uuid4(),
            name="test_run",
            run_type="chain",
            inputs={},
            outputs={"result": "test"},
        )
        
        with patch.object(handler, '_evaluate_in_project') as mock_evaluate:
            handler._persist_run(run)
            
            mock_evaluate.assert_called_once()
            called_run = mock_evaluate.call_args[0][0]
            assert called_run.reference_example_id == example_id


def test_persist_run_with_executor() -> None:
    """Test _persist_run with executor submits futures."""
    mock_evaluator = MagicMock()
    mock_executor = MagicMock()
    
    with patch('langchain_core.tracers.evaluation.langchain_tracer.get_client'):
        handler = EvaluatorCallbackHandler(
            evaluators=[mock_evaluator],
            max_concurrency=1,
        )
        handler.executor = mock_executor
        
        run = Run(
            id=uuid4(),
            name="test_run",
            run_type="chain",
            inputs={},
            outputs={"result": "test"},
        )
        
        mock_future = MagicMock()
        mock_executor.submit.return_value = mock_future
        
        handler._persist_run(run)
        
        mock_executor.submit.assert_called_once()
        assert mock_future in handler.futures


def test_wait_for_futures() -> None:
    """Test wait_for_futures method."""
    mock_evaluator = MagicMock()
    
    with patch('langchain_core.tracers.evaluation.langchain_tracer.get_client'):
        handler = EvaluatorCallbackHandler(evaluators=[mock_evaluator])
        
        mock_future1 = MagicMock()
        mock_future2 = MagicMock()
        handler.futures.add(mock_future1)
        handler.futures.add(mock_future2)
        
        with patch('langchain_core.tracers.evaluation.wait') as mock_wait:
            handler.wait_for_futures()
            mock_wait.assert_called_once_with(handler.futures)


def test_evaluate_in_project_no_project_name() -> None:
    """Test _evaluate_in_project without project name."""
    mock_evaluator = MagicMock()
    mock_client = MagicMock()
    
    handler = EvaluatorCallbackHandler(
        evaluators=[mock_evaluator],
        client=mock_client,
        project_name=None,
    )
    
    run = Run(
        id=uuid4(),
        name="test_run",
        run_type="chain",
        inputs={},
        outputs={"result": "test"},
    )
    
    mock_result = EvaluationResult(key="test", score=0.8)
    mock_client.evaluate_run.return_value = mock_result

    with patch.object(handler, '_log_evaluation_feedback', return_value=[mock_result]):
        handler._evaluate_in_project(run, mock_evaluator)
        
        mock_client.evaluate_run.assert_called_once_with(run, mock_evaluator)


def test_evaluate_in_project_with_project_name() -> None:
    """Test _evaluate_in_project with project name."""
    mock_evaluator = MagicMock()
    mock_client = MagicMock()
    
    handler = EvaluatorCallbackHandler(
        evaluators=[mock_evaluator],
        client=mock_client,
        project_name="test_project",
    )
    
    run_id = uuid4()
    run = Run(
        id=run_id,
        name="test_run",
        run_type="chain",
        inputs={},
        outputs={"result": "test"},
        reference_example_id=uuid4(),
    )
    
    mock_result = EvaluationResult(key="test", score=0.8)
    mock_evaluator.evaluate_run.return_value = mock_result
    
    mock_example = MagicMock()
    mock_client.read_example.return_value = mock_example
    
    mock_cb = MagicMock()
    mock_cb.latest_run.id = uuid4()
    
    with patch('langchain_core.tracers.evaluation.tracing_v2_enabled') as mock_tracing, \
         patch.object(handler, '_log_evaluation_feedback') as mock_log:
        
        mock_tracing.return_value.__enter__.return_value = mock_cb
        
        handler._evaluate_in_project(run, mock_evaluator)
        
        mock_client.read_example.assert_called_once_with(run.reference_example_id)
        mock_evaluator.evaluate_run.assert_called_once_with(run, example=mock_example)
        mock_log.assert_called_once_with(
            mock_result, run, source_run_id=mock_cb.latest_run.id
        )


def test_evaluate_in_project_exception_handling() -> None:
    """Test _evaluate_in_project handles exceptions properly."""
    mock_evaluator = MagicMock()
    mock_client = MagicMock()
    
    handler = EvaluatorCallbackHandler(
        evaluators=[mock_evaluator],
        client=mock_client,
        project_name=None,
    )
    
    run = Run(
        id=uuid4(),
        name="test_run",
        run_type="chain",
        inputs={},
        outputs={"result": "test"},
    )
    
    mock_client.evaluate_run.side_effect = Exception("Evaluation failed")
    
    with pytest.raises(Exception, match="Evaluation failed"):
        handler._evaluate_in_project(run, mock_evaluator)
