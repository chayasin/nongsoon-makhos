import unittest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from engine.makhos import MakhosState, P1, P1_MAN, P1_KING, P2_MAN, EMPTY

class TestMakhosRules(unittest.TestCase):
    def test_initial_board(self):
        state = MakhosState()
        # Count pieces
        p1_count = sum(1 for r in range(8) for c in range(8) if state.board[r][c] == P1_MAN)
        p2_count = sum(1 for r in range(8) for c in range(8) if state.board[r][c] == P2_MAN)
        self.assertEqual(p1_count, 8)
        self.assertEqual(p2_count, 8)
        self.assertEqual(state.current_player, P1)

    def test_forced_capture(self):
        # Set up a board where P1 HAS to jump
        state = MakhosState()
        # clear board
        state.board = [[EMPTY]*8 for _ in range(8)]
        state.board[5][2] = P1_MAN
        state.board[4][3] = P2_MAN
        
        # P1's turn
        state.current_player = P1
        moves = state.get_legal_moves()
        self.assertEqual(len(moves), 1)
        # Should jump from (5,2) to (3,4)
        self.assertEqual(moves[0][0], (5, 2))
        self.assertEqual(moves[0][-1], (3, 4))
        
    def test_king_promotion(self):
        state = MakhosState()
        state.board = [[EMPTY]*8 for _ in range(8)]
        state.board[1][2] = P1_MAN # 1 step away from promotion
        state.current_player = P1
        
        moves = state.get_legal_moves()
        state.make_move(moves[0]) # Move to arbitrary safe spot on row 0
        
        # Check if piece became king
        target_r, target_c = moves[0][-1]
        self.assertEqual(target_r, 0)
        self.assertEqual(state.board[target_r][target_c], P1_KING)

    def test_flying_king_capture(self):
        state = MakhosState()
        state.board = [[EMPTY]*8 for _ in range(8)]
        state.board[7][0] = P1_KING
        state.board[4][3] = P2_MAN
        state.current_player = P1
        
        moves = state.get_legal_moves()
        # MUST land on exactly (3,4) immediately behind the captured piece
        self.assertTrue(len(moves) == 1)
        self.assertEqual(moves[0][-1], (3, 4))

    def test_multi_jump(self):
        state = MakhosState()
        state.board = [[EMPTY]*8 for _ in range(8)]
        state.board[5][2] = P1_MAN
        state.board[4][3] = P2_MAN
        state.board[2][3] = P2_MAN
        
        state.current_player = P1
        moves = state.get_legal_moves()
        # Should jump (5,2)->(3,4)->(1,2)
        self.assertEqual(len(moves), 1)
        self.assertEqual(len(moves[0]), 3)
        self.assertEqual(moves[0][-1], (1, 2))

    def test_king_multi_jump_strict_landing(self):
        state = MakhosState()
        state.board = [[EMPTY]*8 for _ in range(8)]
        state.board[7][0] = P1_KING
        state.board[4][3] = P2_MAN
        state.board[2][5] = P2_MAN
        
        state.current_player = P1
        moves = state.get_legal_moves()
        # King flies 7,0 -> hits 4,3 -> MUST land 3,4. 
        # From 3,4 -> hits 2,5 -> MUST land 1,6.
        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][-1], (1, 6))
        self.assertEqual(len(moves[0]), 3)
        self.assertEqual(moves[0][1], (3, 4))

    def test_long_king_slide_is_not_a_capture(self):
        state = MakhosState()
        state.board = [[EMPTY]*8 for _ in range(8)]
        state.board[7][0] = P1_KING
        state.board[0][1] = P2_MAN
        state.moves_without_capture = 10
        state.make_move([(7, 0), (4, 3)])
        self.assertEqual(state.moves_without_capture, 11)
        self.assertGreater(len(state.state_history), 1)

if __name__ == "__main__":
    unittest.main()
