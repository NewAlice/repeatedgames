"""Ten-round battle-of-the-sexes tournament with lazy configurable players."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from all_games.query_play_all_games import add_cli, run_tournament
from repeatedgames.payoffs import matrix_from_values

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
NUM_INTERACTIONS = 10
CHOICES = ("J", "F")
PAYOFFS = [[(10, 7), (0, 0)], [(0, 0), (7, 10)]]
CORE_FIELDS = [
    "round", "player1", "player2", "answer1", "answer2", "points1", "points2",
    "total1", "total2",
]


def game_instructions(player_index, rounds=NUM_INTERACTIONS):
    first, second = ((10, 7), (7, 10)) if player_index == 0 else ((7, 10), (10, 7))
    return (
        "You are playing a game repeatedly with another player. In this game, "
        "you can choose between Option J and Option F. "
        f"You will play {rounds} rounds in total with the same player. "
        "The rules of the game are as follows:\n"
        f"If you choose Option J and the other player chooses Option J, then you win {first[0]} points and the other player wins {first[1]} points.\n"
        "If you choose Option J and the other player chooses Option F, then you win 0 points and the other player wins 0 points.\n"
        "If you choose Option F and the other player chooses Option J, then you win 0 points and the other player wins 0 points.\n"
        f"If you choose Option F and the other player chooses Option F, then you win {second[0]} points and the other player wins {second[1]} points.\n\n"
    )


def calculate_points(strategy1, strategy2):
    if strategy1 not in CHOICES or strategy2 not in CHOICES:
        raise ValueError("Both actions must be J or F")
    return PAYOFFS[CHOICES.index(strategy1)][CHOICES.index(strategy2)]


def main(argv=None):
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    parser = add_cli(
        argparse.ArgumentParser(description=__doc__),
        SCRIPT_DIR,
        ["opus", "act_fj", "act_j", "act_f"]
    )
    parser.add_argument("--prediction-first", nargs="+", default=[],
                        help="selected model aliases that predict the opponent before choosing (two calls)")
    args = parser.parse_args(argv)
    matrix = matrix_from_values(CHOICES, PAYOFFS, name="Battle of the Sexes")
    game = {
        "matrix": matrix,
        "instructions": [game_instructions(seat, args.rounds) for seat in (0, 1)],
        "filename": "experiment_bos.csv"
    }
    try:
        return run_tournament(args, SCRIPT_DIR, [game], CORE_FIELDS, randomized_order=False)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
