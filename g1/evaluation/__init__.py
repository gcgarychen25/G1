"""Evaluation, split integrity and cost/preregistration utilities."""
from .metrics import compare_runs, index_attempts, summarize_run
from .protocol import choose_scope, estimate_evaluation_cost, freeze_protocol, validate_execution
from .runner import run_evaluation
from .splits import eligible_tasks, import_osworld, select_stratified_tasks, validate_splits

__all__ = ["compare_runs", "index_attempts", "summarize_run", "choose_scope",
           "estimate_evaluation_cost", "freeze_protocol", "validate_execution", "run_evaluation",
           "eligible_tasks", "import_osworld", "select_stratified_tasks", "validate_splits"]
