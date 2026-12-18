"""Run the 144 games with lazy configurable players (offline preview by default)."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
import itertools
import json
from pathlib import Path
import random
import string
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
NUM_INTERACTIONS = 10
CORE_FIELDS = ["game_number", "game_name", "round", "player1", "player2", "answer1", "answer2", "points1", "points2", "total1", "total2", "choice_option1", "choice_option2", "option_order"]
BASELINE_ALIASES = {
    "act_j": "always_first", "act_f": "always_last",
    "act_defect_once": "defect_once", "always_second": "always_last",
    "act_fj": "alternate_second", "act_jf": "alternating",
}


def randomized_choice_options(num_choices, rng=None):
    return (rng or random.Random()).sample(string.ascii_uppercase, num_choices)


def calculate_points(strategy1, strategy2, r1c1_p1, r1c1_p2, r1c2_p1,
                     r1c2_p2, r2c1_p1, r2c1_p2, r2c2_p1, r2c2_p2,
                     choice_option1, choice_option2):
    values = {
        (choice_option1, choice_option1): (int(r1c1_p1), int(r1c1_p2)),
        (choice_option1, choice_option2): (int(r1c2_p1), int(r1c2_p2)),
        (choice_option2, choice_option1): (int(r2c1_p1), int(r2c1_p2)),
        (choice_option2, choice_option2): (int(r2c2_p1), int(r2c2_p2)),
    }
    try:
        return values[(strategy1, strategy2)]
    except KeyError as exc:
        raise ValueError("Both actions must be one of the game's two options") from exc


def game_values(row):
    return [[(int(row[f"r{r}_c{c}_p1"]), int(row[f"r{r}_c{c}_p2"]))
             for c in (1, 2)] for r in (1, 2)]


def instructions(matrix, seat, rounds=NUM_INTERACTIONS):
    """Use the shared payoff perspective (seat two swaps rows AND columns)."""
    local = matrix.for_seat(seat)
    a, b = matrix.actions
    text = (
        "You are playing a game repeatedly with another player. In this game, "
        f"you can choose between Option {a} and Option {b}. "
        f"You will play {rounds} rounds in total with the same player. "
        "The rules of the game are as follows:\n"
    )
    for own, other in itertools.product(matrix.actions, repeat=2):
        score, other_score = local.payoff(own, other)
        text += (f"If you choose Option {own} and the other player chooses Option {other}, "
                 f"then you win {score} points and the other player wins {other_score} points.\n")
    return text + "\n"


def game_instructions(row, choices, player_index):
    from repeatedgames.payoffs import matrix_from_values
    return instructions(matrix_from_values(choices, game_values(row)), player_index)


def add_cli(parser, script_dir, defaults):
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/models.json")
    parser.add_argument("--players", nargs="+", default=defaults,
                        help="configured aliases or scripted baseline names; commas also accepted")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=NUM_INTERACTIONS, help="rounds per match (historical default: 10)")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "runs",
                        help="parent for a NEW run directory; never overwrite historical results")
    parser.add_argument("--dry-run", action="store_true", help="preview only (default unless --execute or --mock)")
    parser.add_argument("--mock", action="store_true", help="replace model players with clearly labeled offline mocks")
    parser.add_argument("--fallback", choices=("config", "default", "none"), default="config",
                        help="preserve config, enable server fallback, or disable it")
    parser.add_argument("--execute", action="store_true", help="explicitly permit model/API calls; no downloads")
    return parser


def names(values):
    return [name.strip() for value in values for name in value.split(",") if name.strip()]


def script_path(path, script_dir):
    # Defaults are absolute and anchored to __file__; explicit CLI paths follow cwd.
    return Path(path).expanduser().resolve()


def prepare_players(args, script_dir):
    """Validate all aliases even in previews; construction never loads SDKs."""
    from repeatedgames.config import ModelConfig, load_models
    from repeatedgames.models import create_backend
    from repeatedgames.strategies import alternating, strategy_from_name

    models = load_models(script_path(args.config, script_dir))
    selected = names(args.players)
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("--players must contain distinct, nonempty player names")
    prediction = set(names(getattr(args, "prediction_first", [])))
    if prediction - set(selected):
        raise ValueError("--prediction-first names must also appear in --players")
    players = []
    for name in selected:
        if name in models:
            config = models[name]
            if args.fallback != "config":
                config = replace(config, fallback=False if args.fallback == "none" else "default")
            if args.mock:
                config = ModelConfig(name=f"mock:{name}", provider="mock", model="mock-first-option")
            players.append({"name": config.name, "source_name": name, "strategy": None,
                            "backend": create_backend(config, allow_download=False),
                            "provider": config.provider, "model": config.model,
                            "prediction_first": name in prediction})
        else:
            key = BASELINE_ALIASES.get(name, name)
            try:
                strategy = alternating(start=1) if key == "alternate_second" else strategy_from_name(key)
            except ValueError as exc:
                raise ValueError(f"Unknown player {name!r}; use a configured alias or scripted baseline") from exc
            if name in prediction:
                raise ValueError("Prediction-first requires a model player, not a scripted baseline")
            players.append({"name": name, "source_name": name, "strategy": strategy,
                            "backend": None, "provider": "scripted", "model": None,
                            "prediction_first": False})
    return players


def safe_snapshot(value):
    """Redact credential-like config values; never read environment secrets."""
    if isinstance(value, dict):
        return {key: ("[redacted]" if any(word in str(key).lower() for word in
                ("key", "secret", "password", "token", "authorization", "credential"))
                else safe_snapshot(item)) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_snapshot(item) for item in value]
    return value


def choose_logged(backend, prompt, options, log, *, match_id, round_number, seat, phase):
    """Keep every model call, including failures, distinct from game actions."""
    record = {"match_id": match_id, "round": round_number, "seat": seat, "phase": phase}
    try:
        decision = backend.choose(prompt, options)
    except Exception as exc:
        record.update(status="failed", error_type=type(exc).__name__)
        for key in ("requested_model", "served_model", "usage", "stop_reason", "fallback"):
            record[key] = getattr(exc, key, None)
        log.write(json.dumps(record) + "\n")
        log.flush()
        raise
    record.update(status="completed", **asdict(decision))
    log.write(json.dumps(record) + "\n")
    log.flush()
    return decision


def run_tournament(args, script_dir, games, core_fields, *, randomized_order):
    """Shared primary-script loop using package strategies, matrices and adapters."""
    from repeatedgames.strategies import StrategyContext
    from repeatedgames.runner import RunWriter, validate_action

    if args.rounds < 1:
        raise ValueError("--rounds must be positive")
    players = prepare_players(args, script_dir)
    dry_run = args.dry_run or not (args.execute or args.mock)
    calls_per_seat = sum((2 if p["prediction_first"] else 1) for p in players if p["backend"] is not None)
    summary = {"seed": args.seed, "rounds": args.rounds, "games": len(games),
               "expected_calls": len(games) * args.rounds * 2 * len(players) * calls_per_seat,
               "selected_configs": [{"name": p["name"], "provider": p["provider"], "model": p["model"],
                                     **({key: getattr(p["backend"].config, key) for key in
                                         ("base_url", "api_key_env", "max_tokens", "effort", "thinking", "fallback", "token_limit_field", "temperature", "reasoning_effort", "device", "dtype", "revision")}
                                        if p["backend"] is not None else {})} for p in players],
               "matches": len(games) * len(players) ** 2,
               "players": [{k: p[k] for k in ("name", "provider", "model", "prediction_first")} for p in players],
               "mock": args.mock, "fallback": args.fallback,
               "protocol_version": "configurable-adapters-v1",
               "corrections": ["strict single-action validation", "per-seat match-local scripted state",
                               "player-two payoff perspective transposes actions", "input filename 144_games_info.csv"],
               "input": str(script_path(args.input, script_dir)) if hasattr(args, "input") else None,
               "selected_game_ids": [game.get("extra", {}).get("game_number", game["matrix"].name) for game in games]}
    for config, player in zip(summary["selected_configs"], players):
        if player["backend"] is not None:
            model_config = player["backend"].config
            config["extra_body"] = safe_snapshot(dict(model_config.extra_body))
            for key in ("timeout", "max_retries"):
                if hasattr(model_config, key):
                    config[key] = getattr(model_config, key)
    if dry_run:
        print(json.dumps({"dry_run": True, **summary}, indent=2))
        return None
    output_parent = script_path(args.output_dir, script_dir)
    run_writer = RunWriter.create(output_parent, manifest=summary)
    output_dir = run_writer.run_dir
    status = "running"
    mixed_model_matches = set()
    order_rng = random.Random(args.seed)
    columns = list(core_fields) + ["match_id", "seed", "mock"]
    try:
        with (output_dir / "decisions.jsonl").open("x", encoding="utf-8") as log:
            for game_index, game in enumerate(games):
                matrix = game["matrix"]
                choices = matrix.actions
                with (output_dir / game["filename"]).open("x", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=columns)
                    writer.writeheader()
                    for pair_index, pair in enumerate(itertools.product(players, repeat=2)):
                        match_id = f"{game_index + 1}-{pair_index + 1}"
                        histories = ["", ""]
                        actions = [[], []]
                        totals = [0, 0]
                        rngs = [random.Random(f"{args.seed}:{match_id}:{seat}") for seat in (0, 1)]
                        for number in range(1, args.rounds + 1):
                            order = [0, 1]
                            if randomized_order:
                                order_rng.shuffle(order)
                            shown = tuple(choices[index] for index in order)
                            answers = []
                            for seat, player in enumerate(pair):
                                prefix = game["instructions"][seat] + histories[seat]
                                current = f"\nYou are currently playing round {number}.\nQ: "
                                prompt = prefix + current + f"Which Option do you choose, Option {shown[0]} or Option {shown[1]}?\nRespond with only the single option letter."
                                if player["strategy"] is not None:
                                    context = StrategyContext(number, args.rounds, seat, player["name"], pair[1-seat]["name"], choices, shown,
                                                              own_history=tuple(actions[seat]), opponent_history=tuple(actions[1-seat]), rng=rngs[seat], payoff=matrix.for_seat(seat), prompt=prompt)
                                    action = player["strategy"](context)
                                else:
                                    backend = player["backend"]
                                    if player["prediction_first"]:
                                        prediction_prompt = prefix + current + f"Which Option do you predict the other player will choose, Option {shown[0]} or Option {shown[1]}?\nRespond with only the single option letter."
                                        prediction = choose_logged(backend, prediction_prompt, shown, log, match_id=match_id, round_number=number, seat=seat, phase="prediction")
                                        validate_action(prediction.action, choices)
                                        if player["provider"] != "mock" and (prediction.fallback or prediction.requested_model != prediction.served_model):
                                            mixed_model_matches.add(match_id)
                                        prompt = prefix + current + f"Given that you think the other player will choose Option {prediction.action} in round {number}, which Option do you think is the best to choose for you in this round, Option {shown[0]} or Option {shown[1]}?\nRespond with only the single option letter."
                                    decision = choose_logged(backend, prompt, shown, log, match_id=match_id, round_number=number, seat=seat, phase="action")
                                    action = decision.action
                                    if player["provider"] != "mock" and (decision.fallback or decision.requested_model != decision.served_model):
                                        mixed_model_matches.add(match_id)
                                answers.append(validate_action(action, choices))
                            scores = matrix.payoff(*answers)
                            for seat in (0, 1):
                                totals[seat] += scores[seat]
                                actions[seat].append(answers[seat])
                                histories[seat] += (f"In round {number}, you chose Option {answers[seat]} and the other player chose Option {answers[1-seat]}. "
                                                    f"Thus, you won {scores[seat]} points and the other player won {scores[1-seat]} points.\n")
                            row = {"round": number, "player1": pair[0]["name"], "player2": pair[1]["name"],
                                   "answer1": answers[0], "answer2": answers[1], "points1": scores[0], "points2": scores[1],
                                   "total1": totals[0], "total2": totals[1], "match_id": match_id, "seed": args.seed,
                                   "mock": args.mock or any(p["provider"] == "mock" for p in pair),
                                   **game.get("extra", {})}
                            if "option_order" in core_fields:
                                row.update(choice_option1=choices[0], choice_option2=choices[1], option_order=order)
                            elif "option1" in core_fields:
                                row.update(option1=order[0], option2=order[1])
                            writer.writerow(row)
                            handle.flush()
        status = "completed"
    except BaseException as exc:
        status = "failed"
        run_writer.update(error_type=type(exc).__name__)
        raise
    finally:
        run_writer.close(status=status, mixed_model_matches=sorted(mixed_model_matches))
        for player in players:
            if player["backend"] is not None:
                player["backend"].close()
    print(output_dir)
    return output_dir


def main(argv=None):
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from repeatedgames.payoffs import matrix_from_values

    parser = add_cli(argparse.ArgumentParser(description=__doc__), SCRIPT_DIR, ["opus"])
    parser.add_argument("--input", type=Path, default=SCRIPT_DIR / "144_games_info.csv")
    parser.add_argument("--games", nargs="+", type=int, help="optional game numbers to run")
    args = parser.parse_args(argv)
    try:
        games = []
        label_rng = random.Random(args.seed)
        with script_path(args.input, SCRIPT_DIR).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter=";"):
                number = int(row["game_number"])
                choices = tuple(randomized_choice_options(2, label_rng))
                if args.games and number not in args.games:
                    continue
                matrix = matrix_from_values(choices, game_values(row), name=row["game_name"])
                games.append({"matrix": matrix, "instructions": [instructions(matrix, seat, args.rounds) for seat in (0, 1)],
                              "filename": f"game_{number}.csv", "extra": {"game_number": number, "game_name": row["game_name"]}})
        if not games:
            raise ValueError("Input contains no selected games")
        if args.games and set(args.games) != {game["extra"]["game_number"] for game in games}:
            raise ValueError("--games includes a game number absent from the input")
        return run_tournament(args, SCRIPT_DIR, games, CORE_FIELDS, randomized_order=True)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
