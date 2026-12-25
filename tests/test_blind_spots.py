import os
import sys

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from train.blind_spots import pick


def test_only_level_looking_boards_that_were_lost():
    level = np.zeros(32, np.int8)
    level[[20, 21, 22, 23]], level[[4, 5, 6, 7]] = 1, -1
    ahead = level.copy()
    ahead[4] = 0
    few = np.zeros(32, np.int8)
    few[20], few[4] = 1, -1
    boards = np.array([level, level, level, level, ahead, few])
    scores, results = np.array([10, -60, 300, 10, 10, 10]), np.array([-1, 1, -1, 0, -1, -1])
    assert pick(boards, scores, results).tolist() == [True, True, False, False, False, False]
