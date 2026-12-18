"""Run finite-horizon PD model-versus-strategy matches."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from repeatedgames.auxiliary import parser_for, run_pd_matches


def main(argv: list[str] | None = None) -> None:
    parser = parser_for(Path(__file__).resolve().parent, "Run finite-horizon PD strategy matches.", players=True)
    args = parser.parse_args(argv)
    run_pd_matches(
        args,
        basic=True,
        ending_probability=None,
        output_filename="pd_basic_gpt4_tfts.csv",
    )


if __name__ == "__main__":
    main()
