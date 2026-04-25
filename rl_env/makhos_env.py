import numpy as np
import gymnasium as gym
from gymnasium import spaces
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from engine.makhos import MakhosState, P1, P2

class MakhosEnv(gym.Env):
    """
    Gym environment for Thai Checkers (Makhos).
    Always presents the state from the perspective of the CURRENT PLAYER to moving UP (like P1).
    """
    metadata = {"render_modes": ["ansi"]}

    def __init__(self):
        super().__init__()
        # 32 squares, each can be: 0 (empty), 1 (my man), 2 (my king), -1 (opp man), -2 (opp king)
        # We will represent it as a flat array of shape (32,) for simple MLPs, 
        # or it can be decoded into (8,8) later for CNNs.
        self.observation_space = spaces.Box(low=-2, high=2, shape=(32,), dtype=np.int8)
        
        # Action space: Moving from any of the 32 squares to any of the 32 squares = 1024 possible actions.
        self.action_space = spaces.Discrete(1024)
        
        self.state = None
        self.reset()

    def coord_to_idx(self, r, c):
        return r * 4 + c // 2

    def idx_to_coord(self, idx):
        r = idx // 4
        c = (idx % 4) * 2 + (1 if r % 2 == 0 else 0)
        return (r, c)

    def _get_perspective_board(self):
        """Returns the 32-length vector from the perspective of the current player."""
        vec = np.zeros(32, dtype=np.int8)
        for r in range(8):
            for c in range(8):
                if (r + c) % 2 == 1:
                    idx = self.coord_to_idx(r, c)
                    val = self.state.board[r][c]
                    
                    if self.state.current_player == P2:
                        # Flip board: (r,c) maps to (7-r, 7-c)
                        flipped_r, flipped_c = 7 - r, 7 - c
                        flipped_idx = self.coord_to_idx(flipped_r, flipped_c)
                        vec[flipped_idx] = -val # P2's piece (-1) becomes (1)
                    else:
                        vec[idx] = val
        return vec

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = MakhosState()
        return self._get_perspective_board(), {"legal_moves": self.get_legal_action_mask()}

    def get_legal_action_mask(self):
        """
        Returns a boolean array of size 1024. True if the action is legal.
        """
        mask = np.zeros(1024, dtype=np.bool_)
        moves = self.state.get_legal_moves()
        
        for m in moves:
            src_r, src_c = m[0]
            dst_r, dst_c = m[-1]
            
            if self.state.current_player == P2:
                src_r, src_c = 7 - src_r, 7 - src_c
                dst_r, dst_c = 7 - dst_r, 7 - dst_c
                
            src_idx = self.coord_to_idx(src_r, src_c)
            dst_idx = self.coord_to_idx(dst_r, dst_c)
            
            action = src_idx * 32 + dst_idx
            mask[action] = True
            
        return mask

    def step(self, action):
        legal_mask = self.get_legal_action_mask()
        if not legal_mask[action]:
            # Invalid move, terminate and punish heavily
            return self._get_perspective_board(), -10.0, True, False, {"error": "illegal_move"}

        src_idx = action // 32
        dst_idx = action % 32
        
        src_r, src_c = self.idx_to_coord(src_idx)
        dst_r, dst_c = self.idx_to_coord(dst_idx)
        
        if self.state.current_player == P2:
            src_r, src_c = 7 - src_r, 7 - src_c
            dst_r, dst_c = 7 - dst_r, 7 - dst_c

        # Find the matching full trajectory from legal moves
        moves = self.state.get_legal_moves()
        chosen_move = None
        for m in moves:
            if m[0] == (src_r, src_c) and m[-1] == (dst_r, dst_c):
                chosen_move = m
                break
                
        if chosen_move is None:
            # Fallback (should theoretically never happen if mask is true)
            return self._get_perspective_board(), -10.0, True, False, {"error": "move_not_found"}

        player_who_moved = self.state.current_player
        self.state.make_move(chosen_move)

        is_over, winner = self.state.is_game_over()
        
        reward = 0.0
        if is_over:
            if winner == player_who_moved:
                reward = 1.0 # The player who made this move won
            elif winner == 0:
                reward = 0.0 # Draw
            else:
                reward = -1.0 # Actually structurally impossible to make a move and instantly lose unless suicide, but covered via zero sum logic
                
        info = {
            "legal_moves": self.get_legal_action_mask() if not is_over else np.zeros(1024, dtype=np.bool_),
            "current_player": self.state.current_player
        }
        
        return self._get_perspective_board(), reward, is_over, False, info

    def render(self):
        # ANSI render for debugging
        print(f"Current Player: {self.state.current_player}")
        for r in range(8):
            row_str = ""
            for c in range(8):
                if (r+c)%2 == 0:
                    row_str += "[ ]"
                else:
                    v = self.state.board[r][c]
                    if v == P1: row_str += " o "
                    elif v == P2: row_str += " x "
                    elif v == P1*2: row_str += " O "
                    elif v == P2*2: row_str += " X "
                    else: row_str += " . "
            print(row_str)
        print("-----------------")
