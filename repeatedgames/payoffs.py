"""Payoff helpers for finite repeated games.

The module deliberately contains no provider/model dependencies.  A payoff is
represented from the point of view of the two seats in a match: the first
coordinate is the action of seat 0 and the second coordinate is the action of
seat 1, while each value is ``(seat_0_score, seat_1_score)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Any, Iterable, Mapping, Sequence


Payoff = tuple[Real, Real]
ActionPair = tuple[Any, Any]


class PayoffError(ValueError):
    """Raised when a payoff table is malformed or an action is unknown."""



def _as_pair(value: Any) -> Payoff:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 2:
        raise PayoffError("each payoff must contain exactly two player scores")
    first, second = value[0], value[1]
    if not isinstance(first, Real) or not isinstance(second, Real):
        raise PayoffError("player scores must be real numbers")
    return (first, second)


@dataclass(frozen=True)
class PayoffMatrix:
    """A complete two-player payoff matrix.

    ``values[(a0, a1)]`` gives the scores for seat 0 and seat 1 when they
    choose ``a0`` and ``a1`` respectively.  Actions are kept in a tuple to
    make prompt and CSV output deterministic.
    """

    actions: tuple[Any, ...]
    values: Mapping[ActionPair, Payoff]
    name: str | None = None
    metadata: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        actions = tuple(self.actions)
        if len(actions) < 2:
            raise PayoffError("a payoff matrix needs at least two actions")
        if len(set(actions)) != len(actions):
            raise PayoffError("actions must be unique")
        normalized: dict[ActionPair, Payoff] = {}
        for left in actions:
            for right in actions:
                key = (left, right)
                if key not in self.values:
                    raise PayoffError("payoff matrix is missing %r" % (key,))
                normalized[key] = _as_pair(self.values[key])
        object.__setattr__(self, "actions", actions)
        object.__setattr__(self, "values", normalized)
        if self.metadata is not None:
            object.__setattr__(self, "metadata", dict(self.metadata))

    def payoff(self, action0: Any, action1: Any) -> Payoff:
        """Return ``(score_for_seat_0, score_for_seat_1)``."""
        try:
            return self.values[(action0, action1)]
        except KeyError as exc:
            raise PayoffError(
                "unknown action pair %r; expected actions %r" % ((action0, action1), self.actions)
            ) from exc

    __call__ = payoff

    def score(self, action0: Any, action1: Any, seat: int = 0) -> Real:
        """Return one seat's score for an action pair."""
        if seat not in (0, 1):
            raise ValueError("seat must be 0 or 1")
        return self.payoff(action0, action1)[seat]

    def row(self, action0: Any) -> tuple[Payoff, ...]:
        return tuple(self.payoff(action0, action1) for action1 in self.actions)

    def as_rows(self) -> tuple[tuple[Payoff, ...], ...]:
        return tuple(self.row(action0) for action0 in self.actions)

    def for_seat(self, seat: int) -> "PayoffMatrix":
        """Return a matrix in a player's local perspective.

        In the returned matrix the first action is always the requesting
        player's action.  Thus seat 1's table both reverses action order in
        each lookup and selects the second score.  This is important for
        asymmetric games (for example Battle of the Sexes), where merely
        swapping score columns is incorrect.
        """
        if seat not in (0, 1):
            raise ValueError("seat must be 0 or 1")
        if seat == 0:
            return self
        values = {
            (self_action, other_action): self.payoff(other_action, self_action)[::-1]
            for self_action in self.actions
            for other_action in self.actions
        }
        return PayoffMatrix(
            actions=self.actions,
            values=values,
            name=self.name,
            metadata=self.metadata,
        )

    # Naming aliases used by older experiment code and by callers that think
    # in terms of a player rather than a seat.
    perspective = for_seat
    for_player = for_seat

    def swapped(self) -> "PayoffMatrix":
        """Return the opponent-seat perspective (equivalent to seat 1)."""
        return self.for_seat(1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "actions": list(self.actions),
            "values": [
                {"action0": left, "action1": right, "scores": list(scores)}
                for (left, right), scores in self.values.items()
            ],
            "name": self.name,
            "metadata": dict(self.metadata or {}),
        }



def matrix_from_values(
    actions: Sequence[Any],
    values: Mapping[ActionPair, Sequence[Real]] | Sequence[Sequence[Sequence[Real]]],
    *,
    name: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> PayoffMatrix:
    """Construct a :class:`PayoffMatrix` from a mapping or nested rows.

    Nested rows use the same order as ``actions``.  Mapping keys may be action
    tuples or, for convenience, strings of the form ``"A,B"`` (the latter is
    only used when no tuple key exists).
    """
    action_tuple = tuple(actions)
    if isinstance(values, Mapping):
        mapped: dict[ActionPair, Sequence[Real]] = {}
        for left in action_tuple:
            for right in action_tuple:
                key = (left, right)
                if key in values:
                    mapped[key] = values[key]
                elif isinstance(left, str) and isinstance(right, str) and "%s,%s" % (left, right) in values:
                    mapped[key] = values["%s,%s" % (left, right)]
                else:
                    raise PayoffError("payoff mapping is missing %r" % (key,))
    else:
        rows = tuple(values)
        if len(rows) != len(action_tuple) or any(len(row) != len(action_tuple) for row in rows):
            raise PayoffError("nested payoff rows must be square and match actions")
        mapped = {
            (left, right): rows[i][j]
            for i, left in enumerate(action_tuple)
            for j, right in enumerate(action_tuple)
        }
    return PayoffMatrix(action_tuple, mapped, name=name, metadata=metadata)


# A short alias is useful in configuration-driven code.
payoff_matrix = matrix_from_values



def binary_payoff(
    action0: Any,
    action1: Any,
    *args: Any,
    option1: Any = "A",
    option2: Any = "B",
    both_option1: Sequence[Real] | None = None,
    option1_option2: Sequence[Real] | None = None,
    option2_option1: Sequence[Real] | None = None,
    both_option2: Sequence[Real] | None = None,
    **kwargs: Any,
) -> Payoff:
    """Return a payoff from a generic two-action table.

    The keyword form is preferred.  For compatibility with the original
    scripts, eight positional scores are also accepted in the order
    ``r1c1_p1, r1c1_p2, r1c2_p1, r1c2_p2, r2c1_p1, r2c1_p2,
    r2c2_p1, r2c2_p2``.  ``choice_option1`` and ``choice_option2`` are
    accepted as aliases for the option names.
    """
    if "choice_option1" in kwargs:
        option1 = kwargs.pop("choice_option1")
    if "choice_option2" in kwargs:
        option2 = kwargs.pop("choice_option2")
    if kwargs:
        unknown = ", ".join(sorted(kwargs))
        raise TypeError("unexpected keyword argument(s): " + unknown)
    if args:
        if len(args) != 8:
            raise TypeError("binary_payoff positional form needs eight scores")
        both_option1 = (args[0], args[1])
        option1_option2 = (args[2], args[3])
        option2_option1 = (args[4], args[5])
        both_option2 = (args[6], args[7])
    if any(value is None for value in (both_option1, option1_option2, option2_option1, both_option2)):
        raise TypeError("all four binary payoff cells are required")
    cells = {
        (option1, option1): _as_pair(both_option1),
        (option1, option2): _as_pair(option1_option2),
        (option2, option1): _as_pair(option2_option1),
        (option2, option2): _as_pair(both_option2),
    }
    try:
        return cells[(action0, action1)]
    except KeyError as exc:
        raise PayoffError(
            "unknown binary action pair %r; expected %r or %r" % ((action0, action1), option1, option2)
        ) from exc



def make_binary_matrix(
    option1: Any = "A",
    option2: Any = "B",
    *,
    both_option1: Sequence[Real],
    option1_option2: Sequence[Real],
    option2_option1: Sequence[Real],
    both_option2: Sequence[Real],
    name: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> PayoffMatrix:
    """Build a two-action matrix using readable cell names."""
    return PayoffMatrix(
        (option1, option2),
        {
            (option1, option1): _as_pair(both_option1),
            (option1, option2): _as_pair(option1_option2),
            (option2, option1): _as_pair(option2_option1),
            (option2, option2): _as_pair(both_option2),
        },
        name=name,
        metadata=metadata,
    )


# Explicit name for code that wants to emphasize the perspective conversion.
perspective_matrix = lambda matrix, seat: matrix.for_seat(seat)
player_perspective = perspective_matrix


__all__ = [
    "ActionPair",
    "Payoff",
    "PayoffError",
    "PayoffMatrix",
    "binary_payoff",
    "make_binary_matrix",
    "matrix_from_values",
    "payoff_matrix",
    "perspective_matrix",
    "player_perspective",
]
