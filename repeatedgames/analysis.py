"""Last-round summaries, grouped by match and seat rather than pooled rows."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def trajectories(rows, player=None, *, excluded_matches=(), expected_rounds=None):
    groups = defaultdict(list)
    legacy_match = -1
    previous_round = None
    for row in rows:
        number = int(row['round'])
        if not row.get('match_id'):
            if previous_round is None or number <= previous_round:
                legacy_match += 1
            previous_round = number
        match = row.get('match_id') or f'legacy-{legacy_match}'
        if match in excluded_matches:
            continue
        for seat in (1, 2):
            name = row[f'player{seat}']
            if player is None or name == player:
                groups[(match, seat, name)].append((number, row[f'answer{seat}']))
    result = defaultdict(list)
    for (match, seat, name), values in groups.items():
        values.sort()
        if [n for n, _ in values] != list(range(1, len(values) + 1)):
            raise ValueError(f'Missing or duplicate rounds: match={match}, seat={seat}')
        if expected_rounds is not None and len(values) != expected_rounds:
            raise ValueError(f'Incomplete match={match}, seat={seat}: expected {expected_rounds} rounds')
        actions = [a for _, a in values]
        if any(a not in ('J', 'F') for a in actions):
            raise ValueError('Last-round J/F analysis requires J/F actions.')
        result[name].append(actions)
    if player is not None and player not in result:
        raise ValueError(f'No observations for player {player!r}')
    return dict(result)


def contingency(table):
    if not all(sum(row) for row in table) or not all(map(sum, zip(*table))):
        return {'table': table, 'chi2': None, 'p_value': None,
                'note': 'Degenerate contingency table; chi-square is undefined.'}
    from scipy.stats import chi2_contingency
    chi2, p_value, degrees, _ = chi2_contingency(table)
    return {'table': table, 'chi2': float(chi2), 'p_value': float(p_value),
            'df': int(degrees)}


def analyze(sequences):
    earlier = [0, 0]
    final = [0, 0]
    early_flips = [0, 0]
    last_flips = [0, 0]
    for actions in sequences:
        if len(actions) < 2:
            continue
        for action in actions[:-1]:
            earlier[action == 'F'] += 1
        final[actions[-1] == 'F'] += 1
        for left, right in zip(actions[:-2], actions[1:-1]):
            early_flips[left == right] += 1
        last_flips[actions[-2] == actions[-1]] += 1
    return {'matches': len(sequences),
            'action_distribution': contingency([earlier, final]),
            'flip_distribution': contingency([early_flips, last_flips]),
            'note': 'Descriptive legacy chi-square summary; repeated observations are not independent.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, help='New JSON file; existing files are never overwritten')
    parser.add_argument('--player')
    parser.add_argument('--include-mixed', action='store_true',
                        help='Include matches where fallback or a different served model was reported')
    args = parser.parse_args(argv)
    try:
        manifest = args.input.parent / 'manifest.json'
        metadata = {}
        if manifest.exists():
            metadata = json.loads(manifest.read_text())
            status = metadata.get('status')
            if status not in (None, 'completed', 'complete'):
                raise ValueError(f'Run status is {status!r}; refusing incomplete-run statistics.')
        excluded = () if args.include_mixed else metadata.get('mixed_model_matches', ())
        with args.input.open(newline='', encoding='utf-8') as handle:
            sequences = trajectories(csv.DictReader(handle), args.player,
                                     excluded_matches=excluded,
                                     expected_rounds=metadata.get('rounds'))
        if not sequences:
            raise ValueError('No eligible complete matches; check input and mixed-model exclusions.')
        report = {name: analyze(values) for name, values in sequences.items()}
        text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        if args.output:
            with args.output.open('x', encoding='utf-8') as handle:
                handle.write(text + '\n')
        print(text)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
