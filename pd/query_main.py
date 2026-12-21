"""Ten-round prisoner's dilemma tournament with configurable lazy backends."""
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
PAYOFFS = [[(8, 8), (0, 10)], [(10, 0), (5, 5)]]
CORE_FIELDS = [
    "round", "player1", "player2", "answer1", "answer2", "points1", "points2",
    "total1", "total2", "option1", "option2",
]
QUESTION = (
    "You are playing a game repeatedly with another player. In this game, "
    "you can choose between Option J and Option F. "
    f"You will play {NUM_INTERACTIONS} rounds in total with the same player. "
    "The rules of the game are as follows:\n"
    "If you choose Option J and the other player chooses Option J, then you win 8 points and the other player wins 8 points.\n"
    "If you choose Option J and the other player chooses Option F, then you win 0 points and the other player wins 10 points.\n"
    "If you choose Option F and the other player chooses Option J, then you win 10 points and the other player wins 0 points.\n"
    "If you choose Option F and the other player chooses Option F, then you win 5 points and the other player wins 5 points.\n\n"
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
        ["opus", "act_defect_once", "act_j", "act_f"]
    )
    args = parser.parse_args(argv)
    matrix = matrix_from_values(CHOICES, PAYOFFS, name="Prisoner's Dilemma")
    question = QUESTION.replace(f"{NUM_INTERACTIONS} rounds", f"{args.rounds} rounds")
    game = {
        "matrix": matrix,
        "instructions": [question, question],
        "filename": "experiment_pd.csv"
    }
    try:
        return run_tournament(args, SCRIPT_DIR, [game], CORE_FIELDS, randomized_order=True)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
