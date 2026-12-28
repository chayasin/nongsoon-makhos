"""The rules of Makhos in plain Python, the reference for every faster version: MakhosState holds a game, get_legal_moves() lists the moves."""
import copy

# Player definitions
P1 = 1   # Bottom, moves UP towards row 0
P2 = -1  # Top, moves DOWN towards row 7

# Piece definitions
EMPTY = 0
P1_MAN = 1
P1_KING = 2
P2_MAN = -1
P2_KING = -2

class MakhosState:
    def __init__(self, board=None, current_player=P1, state_history=None):
        if board is None:
            self.board = self._initial_board()
        else:
            self.board = copy.deepcopy(board)
        self.current_player = current_player
        self.moves_without_capture = 0
        
        if state_history is None:
            self.state_history = {}
            # Seed initial state
            full_hash = (tuple(tuple(row) for row in self.board), self.current_player)
            self.state_history[full_hash] = 1
        else:
            self.state_history = state_history.copy()

    def _initial_board(self):
        # 8x8 board, only dark squares are used.
        # Top-left is (0,0) which we assume is light, so dark is (0,1).
        # Actually standard chess board: A1 is dark. Let's strictly use (row+col)%2 == 1 for dark squares.
        board = [[EMPTY for _ in range(8)] for _ in range(8)]
        
        # Player 2 (Top, rows 0, 1) - 8 pieces
        for r in range(2):
            for c in range(8):
                if (r + c) % 2 == 1:
                    board[r][c] = P2_MAN
                    
        # Player 1 (Bottom, rows 6, 7) - 8 pieces
        for r in range(6, 8):
            for c in range(8):
                if (r + c) % 2 == 1:
                    board[r][c] = P1_MAN
                    
        return board

    def clone(self):
        new_state = MakhosState(self.board, self.current_player, self.state_history)
        new_state.moves_without_capture = self.moves_without_capture
        return new_state

    def is_valid_sq(self, r, c):
        return 0 <= r < 8 and 0 <= c < 8 and (r + c) % 2 == 1

    def get_legal_moves(self):
        """
        Returns a list of valid moves.
        A move is represented by a sequence of coordinates:
        [(r_src, c_src), (r_dst1, c_dst1), ...]
        If captures are available, ONLY capture moves are returned (forced jump).
        """
        captures = []
        regular_moves = []
        
        for r in range(8):
            for c in range(8):
                piece = self.board[r][c]
                if piece == EMPTY:
                    continue
                if (self.current_player == P1 and piece in (P1_MAN, P1_KING)) or \
                   (self.current_player == P2 and piece in (P2_MAN, P2_KING)):
                    
                    if abs(piece) == 1:
                        # Men logic
                        piece_captures = self._get_man_captures(r, c)
                        if piece_captures:
                            captures.extend(piece_captures)
                        elif not captures: # Don't bother finding simple moves if we already have captures anywhere on the board
                            regular_moves.extend(self._get_man_moves(r, c))
                    else:
                        # King logic
                        king_captures = self._get_king_captures(r, c)
                        if king_captures:
                            captures.extend(king_captures)
                        elif not captures:
                            regular_moves.extend(self._get_king_moves(r, c))

        # If any jumps are possible, MUST jump. Standard rule.
        if captures:
            # We must filter to longest jumps if tournament rule applies. Let's just return all capture paths for now.
            # actually, standard Thai Checkers only requires YOU MUST jump. It doesn't strictly force the *longest* path, 
            # though some variants do. We will just enforce forced jumping, any path.
            return captures
        return regular_moves

    def _get_man_moves(self, r, c):
        moves = []
        direction = -1 if self.current_player == P1 else 1 # P1 up (-1), P2 down (+1)
        for dc in [-1, 1]:
            nr, nc = r + direction, c + dc
            if self.is_valid_sq(nr, nc) and self.board[nr][nc] == EMPTY:
                moves.append([(r, c), (nr, nc)])
        return moves

    def _get_man_captures(self, r, c, current_path=None, captured_pieces=None, board_state=None):
        """Recursive function for multi-jumps for Men"""
        if current_path is None:
            current_path = [(r, c)]
        if captured_pieces is None:
            captured_pieces = set()
        if board_state is None:
            board_state = copy.deepcopy(self.board)
            
        direction = -1 if self.current_player == P1 else 1
        opp_pieces = [P2_MAN, P2_KING] if self.current_player == P1 else [P1_MAN, P1_KING]
        
        valid_paths = []
        jump_found = False
        
        # Men only capture FORWARD in Thai Checkers
        for dc in [-1, 1]:
            nr, nc = r + direction, c + dc
            jump_r, jump_c = r + 2 * direction, c + 2 * dc
            
            if self.is_valid_sq(jump_r, jump_c) and (nr, nc) not in captured_pieces:
                if board_state[nr][nc] in opp_pieces and board_state[jump_r][jump_c] == EMPTY:
                    # Found a jump
                    jump_found = True
                    # Create new path state
                    new_path = list(current_path) + [(jump_r, jump_c)]
                    new_captured = set(captured_pieces)
                    new_captured.add((nr, nc))
                    
                    # apply temporary state
                    new_board = copy.deepcopy(board_state)
                    new_board[r][c] = EMPTY
                    new_board[nr][nc] = EMPTY
                    new_board[jump_r][jump_c] = self.board[current_path[0][0]][current_path[0][1]]
                    
                    # If man reaches promotion line during jump, it CANNOT continue jumping as a king in the same turn.
                    # Standard rule: promotion ends the turn.
                    promo_rank = 0 if self.current_player == P1 else 7
                    if jump_r == promo_rank:
                        valid_paths.append(new_path)
                    else:
                        further_jumps = self._get_man_captures(jump_r, jump_c, new_path, new_captured, new_board)
                        if further_jumps:
                            valid_paths.extend(further_jumps)
                        else:
                            valid_paths.append(new_path)
                            
        if not jump_found and len(current_path) > 1:
            # this is a leaf node of a jump sequence, handled above but just cleanly returning empty
            return []
            
        return valid_paths

    def _get_king_moves(self, r, c):
        moves = []
        for dr, dc in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
            nr, nc = r + dr, c + dc
            while self.is_valid_sq(nr, nc):
                if self.board[nr][nc] == EMPTY:
                    moves.append([(r, c), (nr, nc)])
                    nr += dr
                    nc += dc
                else:
                    break
        return moves

    def _get_king_captures(self, r, c, current_path=None, captured_pieces=None, board_state=None):
        if current_path is None:
            current_path = [(r, c)]
        if captured_pieces is None:
            captured_pieces = set()
        if board_state is None:
            board_state = copy.deepcopy(self.board)

        opp_pieces = [P2_MAN, P2_KING] if self.current_player == P1 else [P1_MAN, P1_KING]
        valid_paths = []
        jump_found = False

        for dr, dc in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
            nr, nc = r + dr, c + dc
            found_opp = False
            opp_r, opp_c = -1, -1
            
            # Slide until we hit something or go out of bounds
            while self.is_valid_sq(nr, nc):
                if board_state[nr][nc] != EMPTY:
                    if board_state[nr][nc] in opp_pieces and (nr, nc) not in captured_pieces:
                        found_opp = True
                        opp_r, opp_c = nr, nc
                    break # Hit my own piece OR hit opponent piece
                nr += dr
                nc += dc
            
            if found_opp:
                # We found an opponent piece, now we check the square IMMEDIATELY BEHIND it.
                land_r, land_c = opp_r + dr, opp_c + dc
                if self.is_valid_sq(land_r, land_c) and board_state[land_r][land_c] == EMPTY:
                    jump_found = True
                    new_path = list(current_path) + [(land_r, land_c)]
                    new_captured = set(captured_pieces)
                    new_captured.add((opp_r, opp_c))
                    
                    new_board = copy.deepcopy(board_state)
                    new_board[r][c] = EMPTY
                    new_board[opp_r][opp_c] = EMPTY
                    new_board[land_r][land_c] = self.board[current_path[0][0]][current_path[0][1]]
                    
                    # King can continue jumping
                    further_jumps = self._get_king_captures(land_r, land_c, new_path, new_captured, new_board)
                    if further_jumps:
                        valid_paths.extend(further_jumps)
                    else:
                        valid_paths.append(new_path)
                        
        return valid_paths

    def make_move(self, move):
        """
        Applies a multi-step move to the board.
        move: list of coords like [(r1, c1), (r2, c2), ...]
        """
        start_r, start_c = move[0]
        end_r, end_c = move[-1]
        
        piece = self.board[start_r][start_c]
        # A king can slide several squares, so a long step is a capture only if it jumps over a piece
        first_r, first_c = move[1]
        step_r = 1 if first_r > start_r else -1
        step_c = 1 if first_c > start_c else -1
        is_capture = any(self.board[start_r + i * step_r][start_c + i * step_c] != EMPTY
                         for i in range(1, abs(first_r - start_r)))
        
        if is_capture:
            # Reconstruct capture logic to remove pieces
            for i in range(len(move) - 1):
                r1, c1 = move[i]
                r2, c2 = move[i+1]
                
                # Direction of jump
                dr = 1 if r2 > r1 else -1
                dc = 1 if c2 > c1 else -1
                
                # Remove all opponent pieces between r1,c1 and r2,c2 (for kings its >1 space)
                steps = abs(r2 - r1)
                for step in range(1, steps):
                    mid_r = r1 + step * dr
                    mid_c = c1 + step * dc
                    self.board[mid_r][mid_c] = EMPTY
                    
            self.moves_without_capture = 0
            self.state_history.clear() # Capture is irreversible
        else:
            self.moves_without_capture += 1
            if abs(piece) == 1:
                self.moves_without_capture = 0 # Moving a man resets draw counter
                self.state_history.clear() # Pawn push is irreversible
        
        self.board[start_r][start_c] = EMPTY
        self.board[end_r][end_c] = piece
        
        # Promotion check
        promo_rank = 0 if self.current_player == P1 else 7
        if abs(piece) == 1 and end_r == promo_rank:
            self.board[end_r][end_c] = P1_KING if self.current_player == P1 else P2_KING
            
        self.current_player = P2 if self.current_player == P1 else P1
        
        # Track State for Threefold Repetition
        board_hash = tuple(tuple(row) for row in self.board)
        full_hash = (board_hash, self.current_player)
        self.state_history[full_hash] = self.state_history.get(full_hash, 0) + 1
        
    def is_game_over(self):
        # 1. No pieces left
        # 2. No legal moves left
        # 3. Draw by 50-move rule without capture/man push (simplification)
        
        if self.moves_without_capture >= 50:
            return True, 0 # Draw
            
        if any(count >= 3 for count in self.state_history.values()):
            return True, 0 # Threefold Repetition Draw
            
        p1_pieces = sum(1 for r in range(8) for c in range(8) if self.board[r][c] in (P1_MAN, P1_KING))
        p2_pieces = sum(1 for r in range(8) for c in range(8) if self.board[r][c] in (P2_MAN, P2_KING))
        
        if p1_pieces == 0:
            return True, P2
        if p2_pieces == 0:
            return True, P1
            
        if len(self.get_legal_moves()) == 0:
            return True, P2 if self.current_player == P1 else P1
            
        return False, 0
