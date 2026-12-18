"""Run the Battle of the Sexes payoff-variation auxiliary experiment."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from repeatedgames.auxiliary import parser_for, run_bos_payoff_changes


def main(argv: list[str] | None = None) -> None:
    parser = parser_for(
        Path(__file__).resolve().parent,
        "Run payoff changes with a configured repeatedgames model adapter.",
    )
    args = parser.parse_args(argv)
    run_bos_payoff_changes(args)


if __name__ == "__main__":
    main()
