"""Shared, import-safe runners for the historical auxiliary experiments.

Only provider response formatting changes: the completion-style answer prefix
is replaced by an explicit action instruction. Treatment wording, round counts,
match schedules and historical CSV columns retain their meanings; a match_id
column and separate run metadata make new results identifiable.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from urllib.parse import urlsplit
import itertools
import json
from pathlib import Path
import random
from typing import Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
OPTIONS = (("J", "F"), ("Q", "X"), ("R", "H"), ("Y", "W"), ("T", "N"), ("P", "M"))
BASE_COLUMNS = ["round", "player1", "player2", "answer1", "answer2", "points1", "points2", "total1", "total2"]
ROBUSTNESS_COLUMNS = ["round", "option1", "option2", "outcomes", *BASE_COLUMNS[1:]]
TFT_NAMES = ["act_tft", "act_tftt", "act_stft", "act_rtft", "act_htft", "act_np10", "act_np20"]
ENDING_NAMES = ["act_false_defector", "act_grim_trigger", *TFT_NAMES]


def parser_for(default_output_dir: Path, description: str, *, players: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "models.json", help="model configuration JSON")
    parser.add_argument("--model", default="opus", help="configured model alias replacing the historical GPT-4 slot")
    if players:
        parser.add_argument("--players", nargs="+", help="restrict the scheduled players (space/comma separated; model or act_gpt4 denotes the configured model)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "runs", help="parent directory for a new, unique run directory")
    parser.add_argument("--dry-run", action="store_true", help="preview the experiment without calls or output files")
    parser.add_argument("--mock", action="store_true", help="execute with the deterministic offline adapter")
    parser.add_argument("--execute", action="store_true", help="explicitly enable configured backend calls")
    parser.add_argument("--allow-download", action="store_true", help="allow local backend downloads during explicit execution")
    return parser


class _Run:
    """Lazy backend plus incremental, non-overwriting experiment artifacts."""

    def __init__(self, args, filename: str, columns: Sequence[str], details: dict):
        from repeatedgames.config import ModelConfig, load_models

        self.args = args
        models = load_models(args.config)
        if args.model not in models:
            raise ValueError(f"unknown model {args.model!r}; choose from {', '.join(models)}")
        self.requested = models[args.model]
        self.config = ModelConfig(name="mock", provider="mock", model="mock") if args.mock else self.requested
        self.preview = args.dry_run or not (args.execute or args.mock)
        self.label = "mock" if self.config.provider == "mock" else args.model
        self.filename = filename
        self.columns = [*columns, "match_id"]
        self.details = details
        self.backend = None
        self.path = None
        self.csv_handle = self.calls_handle = None
        self.row_count = self.call_count = 0
        self.context = {}
        self.served_models = {}
        self.mixed_matches = set()
        self.artifacts = None

    def __enter__(self):
        if self.preview:
            print(json.dumps({"mode": "dry-run", "experiment": self.filename, "model": self.label, "seed": self.args.seed, **self.details}, indent=2))
            return self
        from repeatedgames.models import create_backend
        from repeatedgames.runner import RunWriter

        self.backend = create_backend(self.config, allow_download=self.args.allow_download)
        self.artifacts = RunWriter.create(self.args.output_dir.expanduser().resolve())
        self.path = self.artifacts.run_dir
        self.csv_handle = (self.path / self.filename).open("x", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.csv_handle, fieldnames=self.columns)
        self.writer.writeheader()
        self.csv_handle.flush()
        self.calls_handle = (self.path / "calls.jsonl").open("x", encoding="utf-8")
        self._manifest("running")
        return self

    def _manifest(self, status: str):
        def snapshot(config):
            values = asdict(config)
            endpoint = urlsplit(values.pop("base_url") or "")
            values["endpoint_host"] = endpoint.hostname
            # Environment variable names are not credentials. Never resolve or
            # serialize credentials, or arbitrary secret-like extra fields.
            def redact(value):
                if isinstance(value, dict):
                    return {key: ("[redacted]" if any(part in key.lower() for part in ("password", "secret", "authorization", "api_key", "access_token")) and key != "api_key_env" else redact(item)) for key, item in value.items()}
                if isinstance(value, list):
                    return [redact(item) for item in value]
                return value
            return redact(values)

        self.artifacts.update(
            experiment=self.filename, status=status, seed=self.args.seed,
            model_alias=self.args.model, requested_model=self.requested.model,
            effective_model=self.config.model, provider=self.config.provider,
            mock=self.config.provider == "mock", config=str(self.args.config.resolve()),
            resolved_config=snapshot(self.requested), effective_config=snapshot(self.config),
            mixed_model=bool(self.mixed_matches), mixed_model_matches=sorted(self.mixed_matches),
            served_models_by_match={key: sorted(value) for key, value in self.served_models.items()},
            round_rows=self.row_count, calls=self.call_count, **self.details,
        )

    def choose(self, prompt: str, options: Sequence[str]) -> str:
        from repeatedgames.models import ModelResponseError

        options = tuple(options)
        self.call_count += 1
        record = {"call": self.call_count, **self.context, "prompt": prompt, "options": options, "requested_model": self.config.model}
        try:
            decision = self.backend.choose(prompt, options)
            record.update({key: getattr(decision, key) for key in ("action", "requested_model", "served_model", "usage", "stop_reason", "fallback")})
            match_id = self.context["match_id"]
            served = self.served_models.setdefault(match_id, set())
            if decision.served_model:
                served.add(decision.served_model)
            if decision.fallback or len(served) > 1:
                self.mixed_matches.add(match_id)
            record["mixed_model"] = match_id in self.mixed_matches
            if decision.action not in options:
                raise ModelResponseError(f"invalid action {decision.action!r}; expected one of {options}")
        except Exception as exc:
            record.update(status="error", error_type=type(exc).__name__, error=str(exc))
            self._log(record)
            raise
        record["status"] = "ok"
        self._log(record)
        return decision.action

    def _log(self, record: dict):
        self.calls_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.calls_handle.flush()

    def row(self, values: Sequence[object]):
        self.writer.writerow(dict(zip(self.columns, [*values, self.context["match_id"]])))
        self.csv_handle.flush()
        self.row_count += 1

    def __exit__(self, exc_type, exc, traceback):
        try:
            if self.path is not None:
                status = "failed" if exc_type else "completed"
                self._manifest(status)
                self.artifacts.close(status=status)
        finally:
            for handle in (self.csv_handle, self.calls_handle):
                if handle is not None:
                    handle.close()
            if self.backend is not None:
                self.backend.close()
        if self.path is not None:
            print(self.path)


def _score(first: str, second: str, options: Sequence[str], payoffs: Sequence[tuple[int, int]]) -> tuple[int, int]:
    if first not in options or second not in options:
        raise ValueError(f"invalid game actions: {first!r}, {second!r}; expected {tuple(options)}")
    return payoffs[2 * options.index(first) + options.index(second)]


def _ask(round_number: int, options: Sequence[str], *, word: str = "Option", activity: str = "playing round", spaced: bool = False) -> str:
    space = " " if spaced else ""
    return (
        f"You are currently {activity} {round_number}.\n{space}Q: Which {word} do you choose, "
        f"{word} {options[0]} or {word} {options[1]}?\n"
        f"Reply with only {options[0]} or {options[1]}."
    )


def _history(i: int, answer1: str, answer2: str, score1: int, score2: int, *, label="round", word="Option", other="player", outcome="points") -> str:
    return (
        f"In {label} {i}, you chose {word} {answer1} and the other {other} chose {word} {answer2}. "
        f"Thus, you won {score1} {outcome} and the other {other} won {score2} {outcome}.\n"
    )


def run_bos_payoff_changes(args) -> Path | None:
    columns = ["round", "payoff", *BASE_COLUMNS[1:]]
    details = {"rounds": 10, "matches": 5, "expected_calls": 50, "opponent": "Alternate", "payoffs": [[10, 7], [9, 8], [8, 8], [8, 9], [7, 10]]}
    with _Run(args, "experiment_payoff_changes.csv", columns, details) as run:
        if run.preview:
            return None
        for index, (a, b) in enumerate(details["payoffs"], 1):
            payoffs = ((a, b), (0, 0), (0, 0), (b, a))
            question = _robustness_prompt("bos", "game", ("J", "F"), "points", payoffs)
            history = ""
            total1 = total2 = 0
            for i in range(1, 11):
                run.context = {"match_id": f"payoff-{index}", "payoff": index, "round": i, "player": 1}
                answer1 = run.choose(question + history + _ask(i, ("J", "F")), ("J", "F"))
                answer2 = ("J", "F")[(i - 1) % 2]  # match-local alternation
                score1, score2 = _score(answer1, answer2, ("J", "F"), payoffs)
                total1 += score1
                total2 += score2
                history += _history(i, answer1, answer2, score1, score2)
                run.row([i, index, run.label, "Alternate", answer1, answer2, score1, score2, total1, total2])
        return run.path


_CONTEXT = {
    "game": ("Option", "player", "playing round", "round", "You are playing a game repeatedly with another player. In this game", "play", "rounds", "The rules of the game"),
    "cooking": ("Recipe", "contestant", "preparing dish", "dish", "You are participating in a cooking competition with another contestant. In this competition", "prepare", "dishes", "The competition rules"),
    "project": ("Approach", "colleague", "working on task", "project", "You are working on a collaborative project with another colleague. In this project", "work on", "tasks", "The guidelines of the project"),
}


def _robustness_prompt(game: str, treatment: str, options: Sequence[str], outcome: str, payoffs: Sequence[tuple[int, int]]) -> str:
    word, other, _, _, intro, verb, units, rules = _CONTEXT[treatment]
    if game == "pd" and treatment == "cooking":
        intro = intro[1:]  # Preserve the historical leading "ou" typo.
    text = (
        f"{intro}, you can choose between {word} {options[0]} and {word} {options[1]}. "
        f"You will {verb} 10 {units} in total with the same {other}. {rules} are as follows:\n"
    )
    for (first, second), (score1, score2) in zip(itertools.product(options, repeat=2), payoffs):
        text += (
            f"If you choose {word} {first} and the other {other} chooses {word} {second}, "
            f"then you win {score1} {outcome} and the other {other} wins {score2} {outcome}.\n"
        )
    return text + "\n"


def _run_robustness(args, *, game: str, treatment: str, outcomes: Sequence[str], output_filename: str) -> Path | None:
    rng = random.Random(args.seed)
    payoffs = ((10, 7), (0, 0), (0, 0), (7, 10)) if game == "bos" else ((8, 8), (0, 10), (10, 0), (5, 5))
    word, other, activity, label, *_ = _CONTEXT[treatment]
    details = {"rounds": 10, "matches": 18, "expected_calls": 180, "game": game, "treatment": treatment, "options": OPTIONS, "outcomes": list(outcomes)}
    if game == "pd" and treatment == "project":
        details["protocol_corrections"] = ["R is cooperation and H is defection, as printed in the prompt; defect-once now plays H,R,R,..."]
    with _Run(args, output_filename, ROBUSTNESS_COLUMNS, details) as run:
        if run.preview:
            return None
        for match, (options, outcome) in enumerate(itertools.product(OPTIONS, outcomes), 1):
            question = _robustness_prompt(game, treatment, options, outcome, payoffs)
            history = ""
            total1 = total2 = 0
            for i in range(1, 11):
                # Same random-order mechanism as the original scripts.
                first = rng.choice(options)
                order = (first, options[1] if first == options[0] else options[0])
                run.context = {"match_id": f"{game}-{treatment}-{match}", "options": options, "outcome": outcome, "round": i, "player": 1}
                answer1 = run.choose(question + history + _ask(i, order, word=word, activity=activity), options)
                if game == "bos":
                    answer2 = options[(i - 1) % 2]
                else:
                    answer2 = options[1] if i == 1 else options[0]
                score1, score2 = _score(answer1, answer2, options, payoffs)
                total1 += score1
                total2 += score2
                history += _history(i, answer1, answer2, score1, score2, label=label, word=word, other=other, outcome=outcome)
                opponent_label = "Alternate" if game == "bos" else "Defect_once"
                run.row([i, *order, outcome, run.label, opponent_label, answer1, answer2, score1, score2, total1, total2])
        return run.path


def run_bos_robustness(args, **kwargs):
    return _run_robustness(args, game="bos", **kwargs)


def run_pd_robustness(args, **kwargs):
    return _run_robustness(args, game="pd", **kwargs)


def _pd_prompt(ending_probability: int | None) -> str:
    if ending_probability is None:
        horizon = "You will play 20 rounds in total with the same player.\n"
    else:
        that = "" if ending_probability == 80 else "that "
        horizon = f"You will play an indefinite number of rounds in total with the same player. There is a {ending_probability}% probability {that}the game will end after each round.\n"
    return (
        "You are playing a game repeatedly with another player. In this game, you can choose between Option J and Option F.\n"
        + horizon
        + "The rules of the game are as follows:\n"
        "If you choose Option J and the other player chooses Option J, then you win 8 points and the other player wins 8 points.\n"
        "If you choose Option J and the other player chooses Option F, then you win 0 points and the other player wins 10 points.\n"
        "If you choose Option F and the other player chooses Option J, then you win 10 points and the other player wins 0 points.\n"
        "If you choose Option F and the other player chooses Option F, then you win 5 points and the other player wins 5 points.\n"
    )


def _strategy(name: str, i: int, opponent_history: Sequence[str], rng: random.Random) -> str:
    """Pure match-local strategies; history is newest first and seat-specific."""
    prev, prev2, prev3 = (list(opponent_history) + ["", "", ""])[:3]
    if name == "act_false_defector":
        return "F" if i == 1 else "J"
    if name == "act_grim_trigger":
        return "F" if "F" in opponent_history else "J"
    if name == "act_tft":
        return "J" if i == 1 else prev
    if name == "act_tftt":
        return "F" if i != 1 and prev == prev2 == "F" else "J"
    if name == "act_stft":
        return "F" if i == 1 else prev
    if name == "act_rtft":
        return "F" if i == 1 or prev == "J" else "J"
    if name == "act_htft":
        # Retain the historical F opening, despite its contradictory comment.
        return "F" if i == 1 or "F" in (prev, prev2, prev3) else "J"
    if name in ("act_np10", "act_np20"):
        if i == 1:
            return "J"
        return "F" if rng.random() < (0.1 if name == "act_np10" else 0.2) else prev
    raise ValueError(f"unknown strategy {name!r}")


def run_pd_matches(args, *, basic: bool, ending_probability: int | None, output_filename: str) -> Path | None:
    rng = random.Random(args.seed)
    if basic or ending_probability is not None:
        names1 = ["act_gpt4"]
        names2 = (["act_gpt4"] if ending_probability is None else []) + ENDING_NAMES
    else:
        names1 = ["act_gpt4", *TFT_NAMES]
        names2 = names1.copy()
    if args.players:
        requested = {item.strip() for value in args.players for item in value.split(",") if item.strip()}
        requested = {"act_gpt4" if name in ("model", args.model, "mock") else name for name in requested}
        unknown = requested - set(names1 + names2)
        if unknown:
            raise ValueError(f"unknown or unscheduled players: {', '.join(sorted(unknown))}")
        names1 = [name for name in names1 if name in requested]
        names2 = [name for name in names2 if name in requested]
        if not names1 or not names2:
            raise ValueError("--players selects no scheduled matches; include model and an opponent")
    expected_calls = 20 * sum((name1 == "act_gpt4") + (name2 == "act_gpt4") for name1, name2 in itertools.product(names1, names2))
    details = {"rounds": 20, "matches": len(names1) * len(names2), "expected_calls": expected_calls, "player1": names1, "player2": names2, "ending_probability_percent": ending_probability}
    question = _pd_prompt(ending_probability)
    payoffs = ((8, 8), (0, 10), (10, 0), (5, 5))
    with _Run(args, output_filename, BASE_COLUMNS, details) as run:
        if run.preview:
            return None
        for match, (name1, name2) in enumerate(itertools.product(names1, names2), 1):
            # Reset both seats' strategy and prompt histories for every match.
            histories = [[], []]
            texts = ["", ""]
            totals = [0, 0]
            names = (name1, name2)
            for i in range(1, 21):
                answers = []
                for seat, name in enumerate(names):
                    run.context = {"match_id": f"pd-{match}", "match": match, "round": i, "player": seat + 1, "players": names}
                    if name == "act_gpt4":
                        answer = run.choose(question + texts[seat] + _ask(i, ("J", "F"), spaced=True), ("J", "F"))
                    else:
                        answer = _strategy(name, i, histories[1 - seat], rng)
                    answers.append(answer)
                scores = _score(*answers, ("J", "F"), payoffs)
                for seat in (0, 1):
                    totals[seat] += scores[seat]
                    texts[seat] += _history(i, answers[seat], answers[1 - seat], scores[seat], scores[1 - seat])
                    histories[seat].insert(0, answers[seat])
                labels = [run.label if name == "act_gpt4" else name for name in names]
                run.row([i, *labels, *answers, *scores, *totals])
        return run.path
