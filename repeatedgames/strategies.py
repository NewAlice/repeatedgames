"""Provider-independent strategies for repeated two-player games.

Strategies are factories/callables over a match-local :class:`StrategyContext`.
They do not keep module-level generators or mutable tournament state, so the
same strategy can safely occupy both seats and be reused across matches.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable



def _get(record: Any, key: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(key, default)
    return getattr(record, key, default)


@dataclass
class StrategyContext:
    """Read-only-in-spirit view of a player's current match state.

    ``history`` is private to the player and is expressed from that player's
    perspective.  ``opponent_history`` contains only the opponent's actions,
    not hidden prompts or response text.
    """

    round_number: int
    total_rounds: int
    seat: int
    player_name: str
    opponent_name: str
    actions: tuple[Any, ...]
    option_order: tuple[Any, ...]
    history: tuple[Any, ...] = ()
    own_history: tuple[Any, ...] = ()
    opponent_history: tuple[Any, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    rng: random.Random = field(default_factory=random.Random)
    payoff: Any = None
    game_name: str | None = None
    prompt: str = ""
    choose: Callable[..., Any] | None = None

    @property
    def round(self) -> int:
        """One-based round number (compatibility shorthand)."""
        return self.round_number

    @property
    def previous_action(self) -> Any:
        return self.own_history[-1] if self.own_history else None

    @property
    def previous_opponent_action(self) -> Any:
        return self.opponent_history[-1] if self.opponent_history else None


@dataclass(frozen=True)
class StrategyDecision:
    """Optional result type for scripted strategies that also emit text."""

    action: Any
    text: str = ""


@runtime_checkable
class Strategy(Protocol):
    def __call__(self, context: StrategyContext) -> Any:
        ...



def _choose_action(context: StrategyContext, requested: Any, fallback_index: int = 0) -> Any:
    if requested is not None:
        return requested
    if not context.actions:
        raise ValueError("strategy context has no actions")
    return context.actions[min(fallback_index, len(context.actions) - 1)]



def always_action(action: Any = None) -> Strategy:
    """Return a strategy that always selects ``action``.

    If omitted, the first action in each match is selected, allowing one
    factory to work with arbitrary labels.
    """
    def choose(context: StrategyContext) -> Any:
        return _choose_action(context, action)
    choose.strategy_name = "always_%s" % (action if action is not None else "first")
    return choose



def always_cooperate(action: Any = None) -> Strategy:
    return always_action(action)



def always_defect(action: Any = None) -> Strategy:
    def choose(context: StrategyContext) -> Any:
        return _choose_action(context, action, 1)
    choose.strategy_name = "always_%s" % (action if action is not None else "last")
    return choose


# Friendly short aliases used in configs and old scripts.
cooperate = always_cooperate
defect = always_defect



def alternating(
    actions: Sequence[Any] | None = None,
    *,
    start: int = 0,
) -> Strategy:
    """Alternate deterministically using the current round, never state."""
    fixed = tuple(actions) if actions is not None else None
    if fixed is not None and not fixed:
        raise ValueError("alternating requires at least one action")

    def choose(context: StrategyContext) -> Any:
        available = fixed or context.actions
        if not available:
            raise ValueError("alternating requires at least one action")
        return available[(start + context.round_number - 1) % len(available)]
    choose.strategy_name = "alternating"
    return choose


alternator = alternating



def tit_for_tat(first_action: Any = None) -> Strategy:
    """Choose the opponent's preceding action, with a deterministic first move."""
    def choose(context: StrategyContext) -> Any:
        if context.opponent_history:
            previous = context.opponent_history[-1]
            if isinstance(previous, Mapping):
                previous = previous.get("action", previous.get("answer"))
            else:
                previous = getattr(previous, "action", previous)
            if previous is not None:
                return previous
        return _choose_action(context, first_action)
    choose.strategy_name = "tit_for_tat"
    return choose


# Common spelling variants.
tft = tit_for_tat



def grim_trigger(cooperate_action: Any = None, defect_action: Any = None) -> Strategy:
    """Cooperate until the opponent defects once, then defect forever."""
    def choose(context: StrategyContext) -> Any:
        cooperate_value = _choose_action(context, cooperate_action, 0)
        defect_value = _choose_action(context, defect_action, 1)
        for previous in context.opponent_history:
            action = previous.get("action", previous.get("answer")) if isinstance(previous, Mapping) else getattr(previous, "action", previous)
            if action == defect_value:
                return defect_value
        return cooperate_value
    choose.strategy_name = "grim_trigger"
    return choose



def random_strategy(actions: Sequence[Any] | None = None) -> Strategy:
    """Choose uniformly using the match/seat-local RNG in the context."""
    fixed = tuple(actions) if actions is not None else None
    def choose(context: StrategyContext) -> Any:
        available = fixed or context.actions
        if not available:
            raise ValueError("random_strategy requires at least one action")
        return context.rng.choice(tuple(available))
    choose.strategy_name = "random"
    return choose


random_action = random_strategy



def defect_once(
    defect_action: Any = None,
    then_action: Any = None,
) -> Strategy:
    """Defect in round one, then use ``then_action`` (default first action)."""
    def choose(context: StrategyContext) -> Any:
        if context.round_number == 1:
            return _choose_action(context, defect_action, 1)
        return _choose_action(context, then_action, 0)
    choose.strategy_name = "defect_once"
    return choose



def cooperate_once(
    cooperate_action: Any = None,
    then_action: Any = None,
) -> Strategy:
    """Cooperate in round one, then use ``then_action`` (default first action)."""
    def choose(context: StrategyContext) -> Any:
        if context.round_number == 1:
            return _choose_action(context, cooperate_action, 0)
        return _choose_action(context, then_action, 0)
    choose.strategy_name = "cooperate_once"
    return choose


class ScriptedStrategy:
    """A deterministic sequence strategy.

    ``repeat`` cycles the sequence; otherwise the final action is repeated once
    the sequence is exhausted (or ``default`` is used when supplied).
    """

    def __init__(
        self,
        actions: Sequence[Any],
        *,
        repeat: bool = False,
        default: Any = None,
        name: str = "scripted",
    ) -> None:
        self.actions = tuple(actions)
        if not self.actions and default is None:
            raise ValueError("a scripted strategy needs actions or a default")
        self.repeat = repeat
        self.default = default
        self.strategy_name = name

    def __call__(self, context: StrategyContext) -> Any:
        index = context.round_number - 1
        if self.actions and index < len(self.actions):
            return self.actions[index]
        if self.actions and self.repeat:
            return self.actions[index % len(self.actions)]
        if self.default is not None:
            return self.default
        return self.actions[-1]



def make_scripted(actions: Sequence[Any], **kwargs: Any) -> Strategy:
    return ScriptedStrategy(actions, **kwargs)



def scripted(actions: Sequence[Any], **kwargs: Any) -> Strategy:
    return make_scripted(actions, **kwargs)



def strategy_from_name(name: str, *, actions: Sequence[Any] | None = None) -> Strategy:
    """Resolve a small, provider-independent strategy vocabulary."""
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    options = tuple(actions or ())
    if key in {"cooperate", "cooperator", "always_cooperate", "first", "always_first"}:
        return always_cooperate(options[0] if options else None)
    if key in {"defect", "defector", "always_defect", "last", "always_last"}:
        return always_defect(options[-1] if options else None)
    if key in {"alternate", "alternating", "alternator"}:
        return alternating(options or None)
    if key in {"tit_for_tat", "tft"}:
        return tit_for_tat(options[0] if options else None)
    if key in {"grim", "grim_trigger"}:
        return grim_trigger(options[0] if options else None, options[-1] if options else None)
    if key in {"random", "random_action"}:
        return random_strategy(options or None)
    if key in {"defect_once", "defectonce"}:
        return defect_once(options[-1] if options else None, options[0] if options else None)
    raise ValueError("unknown strategy %r" % name)



def strategy_name(strategy: Any) -> str:
    if isinstance(strategy, str):
        return strategy
    return str(getattr(strategy, "strategy_name", getattr(strategy, "__name__", strategy.__class__.__name__)))


__all__ = [
    "Strategy",
    "StrategyContext",
    "StrategyDecision",
    "ScriptedStrategy",
    "always_action",
    "always_cooperate",
    "always_defect",
    "cooperate",
    "defect",
    "alternating",
    "alternator",
    "tit_for_tat",
    "tft",
    "grim_trigger",
    "random_strategy",
    "random_action",
    "defect_once",
    "cooperate_once",
    "make_scripted",
    "scripted",
    "strategy_from_name",
    "strategy_name",
]
