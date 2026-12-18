import unittest

from repeatedgames.analysis import analyze, trajectories


class AnalysisTests(unittest.TestCase):
    def test_self_play_seats_are_separate(self):
        rows = [{'match_id': '1', 'round': n, 'player1': 'same', 'player2': 'same',
                 'answer1': 'J', 'answer2': 'F'} for n in range(1, 4)]
        self.assertEqual(trajectories(rows)['same'], [['J'] * 3, ['F'] * 3])

    def test_legacy_match_boundaries(self):
        rows = [{'round': n, 'player1': 'a', 'player2': 'b',
                 'answer1': 'J', 'answer2': 'F'} for n in [1, 2, 1, 2]]
        self.assertEqual(trajectories(rows, 'a'), {'a': [['J', 'J'], ['J', 'J']]})

    def test_duplicate_and_missing_rounds_rejected(self):
        for rounds in ([1, 1], [1, 3]):
            rows = [{'match_id': '1', 'round': n, 'player1': 'a', 'player2': 'b',
                     'answer1': 'J', 'answer2': 'F'} for n in rounds]
            with self.assertRaises(ValueError):
                trajectories(rows)

    def test_invalid_action_not_counted_as_defection(self):
        with self.assertRaises(ValueError):
            trajectories([{'round': 1, 'player1': 'a', 'player2': 'b',
                           'answer1': 'invalid', 'answer2': 'F'}])

    def test_flip_denominator_excludes_final_transition(self):
        result = analyze([['J', 'F', 'F'], ['F', 'F', 'J']])
        self.assertEqual(result['flip_distribution']['table'], [[1, 1], [1, 1]])
        self.assertEqual(result['action_distribution']['table'], [[1, 3], [1, 1]])

    def test_exclude_mixed_and_require_complete_matches(self):
        rows = [{'match_id': match, 'round': n, 'player1': 'a', 'player2': 'b',
                 'answer1': 'J', 'answer2': 'F'} for match in ('mixed', 'fixed') for n in (1, 2)]
        result = trajectories(rows, 'a', excluded_matches=('mixed',), expected_rounds=2)
        self.assertEqual(result, {'a': [['J', 'J']]})
        with self.assertRaises(ValueError):
            trajectories(rows, expected_rounds=3)

    def test_degenerate_table(self):
        result = analyze([['J', 'J', 'J']])
        self.assertIsNone(result['action_distribution']['p_value'])
        self.assertIsNone(result['flip_distribution']['p_value'])


if __name__ == '__main__':
    unittest.main()
