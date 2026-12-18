"""Run the Battle of the Sexes project-wording robustness experiment."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from repeatedgames.auxiliary import parser_for, run_bos_robustness


def main(argv: list[str] | None = None) -> None:
    parser = parser_for(Path(__file__).resolve().parent, "Run collaborative-project robustness checks.")
    args = parser.parse_args(argv)
    run_bos_robustness(
        args,
        treatment="project",
        outcomes=("credits", "reputation points", "bonus rewards"),
        output_filename="experiment_robustness_checks_project.csv",
    )


if __name__ == "__main__":
    main()
