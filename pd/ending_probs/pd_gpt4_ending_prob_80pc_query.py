"""Run the PD ending-probability (80 percent) experiment."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from repeatedgames.auxiliary import parser_for, run_pd_matches


def main(argv: list[str] | None = None) -> None:
    parser = parser_for(Path(__file__).resolve().parent, "Run PD matches with 80 percent ending probability.", players=True)
    args = parser.parse_args(argv)
    run_pd_matches(args, basic=False, ending_probability=80, output_filename="pd_gpt4_80p.csv")


if __name__ == "__main__":
    main()
