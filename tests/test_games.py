import unittest

from repeatedgames.payoffs import PayoffError, matrix_from_values
from repeatedgames.strategies import StrategyContext, alternating, tit_for_tat, grim_trigger


def context(round_number, opponent=(), seat=0):
    return StrategyContext(round_number=round_number, total_rounds=10, seat=seat,
                           player_name='a', opponent_name='b', actions=('J', 'F'),
                           option_order=('J', 'F'), opponent_history=opponent)


class GameTests(unittest.TestCase):
    def test_asymmetric_seat_two_perspective(self):
        matrix = matrix_from_values(('J', 'F'), [[(1, 2), (3, 4)], [(5, 6), (7, 8)]])
        second = matrix.for_seat(1)
        self.assertEqual(second.payoff('J', 'F'), (6, 5))
        self.assertEqual(second.payoff('F', 'J'), (4, 3))
        self.assertEqual(second.for_seat(1).values, matrix.values)

    def test_payoffs_are_label_independent(self):
        pd = [[(8, 8), (0, 10)], [(10, 0), (5, 5)]]
        for labels in [('J', 'F'), ('R', 'H'), ('P', 'M')]:
            matrix = matrix_from_values(labels, pd)
            for row in range(2):
                for col in range(2):
                    self.assertEqual(matrix.payoff(labels[row], labels[col]), pd[row][col])
            with self.assertRaises(PayoffError):
                matrix.payoff('INVALID', labels[0])

    def test_alternator_self_play_is_independent(self):
        strategy = alternating()
        for number in range(1, 6):
            self.assertEqual(strategy(context(number)), strategy(context(number, seat=1)))
        self.assertEqual(strategy(context(1)), 'J')

    def test_tft_and_grim_use_only_match_history(self):
        tft = tit_for_tat()
        grim = grim_trigger()
        self.assertEqual(tft(context(3, ('F', 'J'))), 'J')
        self.assertEqual(grim(context(3, ('F', 'J'))), 'F')
        self.assertEqual(tft(context(1)), 'J')
        self.assertEqual(grim(context(1)), 'J')


if __name__ == '__main__':
    unittest.main()
