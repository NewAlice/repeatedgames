import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ExperimentSmokeTests(unittest.TestCase):
    def run_experiment(self, script, folder, *flags):
        result = subprocess.run([sys.executable, str(ROOT / script), '--mock',
                                 '--output-dir', folder, *flags],
                                cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        manifests = list(Path(folder).rglob('manifest.json'))
        self.assertEqual(len(manifests), 1)
        manifest = json.loads(manifests[0].read_text())
        self.assertEqual(manifest['status'], 'completed')
        rows = []
        for path in manifests[0].parent.glob('*.csv'):
            with path.open(newline='') as handle:
                rows.extend(csv.DictReader(handle))
        self.assertTrue(rows)
        return manifests[0].parent, rows

    def test_primary_pd_and_bos(self):
        for game in ('pd', 'bos'):
            with self.subTest(game=game), tempfile.TemporaryDirectory() as folder:
                run, rows = self.run_experiment(f'{game}/query_main.py', folder,
                    '--players', 'opus', 'act_f', '--rounds', '3')
                self.assertEqual(len(rows), 12)
                for row in rows:
                    self.assertIn(row['answer1'], ('J', 'F'))
                    self.assertIn(row['answer2'], ('J', 'F'))
                self.assertTrue(any('mock' in r['player1'] for r in rows))

    def test_scot_logs_two_calls(self):
        with tempfile.TemporaryDirectory() as folder:
            run, rows = self.run_experiment('bos/query_main.py', folder,
                '--players', 'opus', '--prediction-first', 'opus', '--rounds', '2')
            calls = [json.loads(line) for line in (run / 'decisions.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(len(calls), 8)
            self.assertEqual(sum(c['phase'] == 'prediction' for c in calls), 4)

    def test_all_games_subset(self):
        with tempfile.TemporaryDirectory() as folder:
            run, rows = self.run_experiment('all_games/query_play_all_games.py', folder,
                '--players', 'opus', '--games', '1', '2', '--rounds', '2')
            self.assertEqual(len(rows), 4)
            self.assertEqual({r['game_number'] for r in rows}, {'1', '2'})

    def test_auxiliary_families(self):
        cases = [
            ('bos/payoff_changes/query_payoff_changes.py', 50),
            ('bos/variations_robustness/query_robustness_checks_game.py', 180),
            ('pd/variations_robustness/query_robustness_checks_project.py', 180),
            ('pd/tft/pd_base_gpt4_tfts_query.py', 1280),
            ('pd/ending_probs/pd_gpt4_ending_prob_1pc_query.py', 180),
        ]
        for script, expected in cases:
            with self.subTest(script=script), tempfile.TemporaryDirectory() as folder:
                run, rows = self.run_experiment(script, folder)
                self.assertEqual(len(rows), expected)
                self.assertTrue(all('match_id' in row for row in rows))
                if script.startswith('bos/variations'):
                    self.assertEqual({r['player2'] for r in rows}, {'Alternate'})


if __name__ == '__main__':
    unittest.main()
