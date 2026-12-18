"""Lightweight repeated-game primitives, with no SDK/model imports.

Concrete experiment entry points own match state; provider configuration and
adapters live in ``repeatedgames.config`` and ``repeatedgames.models``.
"""
from .payoffs import PayoffError, PayoffMatrix, make_binary_matrix, matrix_from_values, player_perspective
from .runner import ActionValidationError, RunWriter, validate_action
from .strategies import StrategyContext, alternating, always_action, defect_once, grim_trigger, tit_for_tat

__all__ = [
    "PayoffError", "PayoffMatrix", "make_binary_matrix", "matrix_from_values", "player_perspective",
    "ActionValidationError", "RunWriter", "validate_action", "StrategyContext",
    "alternating", "always_action", "defect_once", "grim_trigger", "tit_for_tat",
]
