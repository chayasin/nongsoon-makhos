import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import re
from train.pgn_parser import parse_database, playok_to_coord, get_1024_action
from rl_env.makhos_env import MakhosEnv

master_games = parse_database()
game = master_games[0]
winner = game["winner"]
tokens = game["tokens"]

env = MakhosEnv()

for t, token in enumerate(tokens):
    is_p1_turn = (t % 2 == 0)
    current_player = 1 if is_p1_turn else -1
    
    pieces = re.split(r'[-x]', token)
    source_coord = playok_to_coord(pieces[0])
    target_coord = playok_to_coord(pieces[-1])
    
    legal_moves = env.state.get_legal_moves()
    action_1024, engine_path = get_1024_action(legal_moves, source_coord, target_coord)
    
    if engine_path is None:
        print(f"FAILED MOVE {t}: P{current_player}")
        print(f"Token: {token}")
        print("Source:", source_coord, "Target:", target_coord)
        print("Legal Moves:", legal_moves)
        break
    
    env.step(action_1024)
