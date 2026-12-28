"""Reads game files (squares 1 to 32). Skips draws and winners below 1350."""
import os
import re
import glob
from makhos.paths import DATA

def square_to_coord(n):
    """Maps a 1-32 square to our (row, col) matrix internally."""
    idx = int(n) - 1
    r = idx // 4
    c = (idx % 4) * 2
    if r % 2 == 0:
        c += 1
    return (r, c)

def get_1024_action(legal_moves, source, target):
    """Matches coordinates with our engine rules and spits out the 0-1023 Tensor Action Index."""
    for move in legal_moves:
        if move[0] == source and move[-1] == target:
            r1, c1 = move[0]
            r2, c2 = move[-1]
            source_idx = (r1 * 4) + (c1 // 2)
            target_idx = (r2 * 4) + (c2 // 2)
            return (source_idx * 32 + target_idx), move
    return -1, None

def parse_database(target_player=None):
    """Returns a massive list of tuple games: [(winner, [move1, move2...]), ...]"""
    data_dir = os.path.join(DATA, 'games_of_people')
    
    files = glob.glob(os.path.join(data_dir, "*.txt"))
    parsed_games = []
    
    for file in files:
        with open(file, 'r', encoding='utf-8') as f:
            content = f.read()
            # Split raw text into distinct match blocks using the [Event..] header anchor
            games_raw = content.split('[Event')
            
            for game_raw in games_raw:
                if not game_raw.strip():
                    continue
                    
                # Extract properties safely
                result_match = re.search(r'\[Result "(.*?)"\]', game_raw)
                white_elo_match = re.search(r'\[WhiteElo "(.*?)"\]', game_raw)
                black_elo_match = re.search(r'\[BlackElo "(.*?)"\]', game_raw)
                white_name_match = re.search(r'\[White "(.*?)"\]', game_raw)
                black_name_match = re.search(r'\[Black "(.*?)"\]', game_raw)
                
                if not result_match or not white_elo_match or not black_elo_match or not white_name_match or not black_name_match:
                    continue
                    
                result = result_match.group(1)
                
                # Exclude draws (1/2-1/2) instantly to avoid cloning non-winning lines!
                if result == "1/2-1/2":
                    continue
                    
                try:
                    white_elo = int(white_elo_match.group(1))
                    black_elo = int(black_elo_match.group(1))
                except:
                    continue
                
                winner_player = 1 if result == "1-0" else -1
                
                # Troll Filter: Only clone the game if the Winner was rated at least 1350!
                if winner_player == 1 and white_elo < 1350:
                    continue
                if winner_player == -1 and black_elo < 1350:
                    continue
                    
                # Personality Filter: If we only want a specific player's clone
                if target_player:
                    white_name = white_name_match.group(1)
                    black_name = black_name_match.group(1)
                    if winner_player == 1 and target_player.lower() not in white_name.lower():
                        continue
                    if winner_player == -1 and target_player.lower() not in black_name.lower():
                        continue
                
                # Extract the moves string by finding where the headers stop and the moves start "1. "
                moves_start = game_raw.find('1. ')
                if moves_start == -1:
                    continue
                    
                moves_string = game_raw[moves_start:]
                # Strip out trailing result tokens (1-0, 0-1) and newlines
                moves_string = re.sub(r'1-0|0-1|1/2-1/2', '', moves_string)
                moves_string = moves_string.replace('\n', ' ')
                
                # Use regex to find all formatted moves: 25-22 or 30x23x14
                tokens = re.findall(r'\d+(?:x\d+)+|\d+-\d+', moves_string)
                
                # To prevent loading disconnected random games (trolls or instant resignations), 
                # ensure game lasted at least 10 half-moves
                if len(tokens) >= 10:
                    parsed_games.append({
                        "winner": winner_player,
                        "tokens": tokens
                    })

    print(f"Total Master Games extracted after Troll & Draw Filters: {len(parsed_games)}")
    return parsed_games

def get_random_seeded_env(master_games, max_opening_moves=10):
    import random
    from makhos.neural.env import MakhosEnv
    
    if not master_games:
        return MakhosEnv()
        
    game = random.choice(master_games)
    env = MakhosEnv()
    
    # Pick a random number of opening moves to execute (4 to max_opening_moves)
    num_moves = random.randint(4, min(len(game["tokens"]) - 1, max_opening_moves))
    
    for t in range(num_moves):
        token = game["tokens"][t]
        pieces = re.split(r'[-x]', token)
        source_coord = square_to_coord(pieces[0])
        target_coord = square_to_coord(pieces[-1])
        
        legal_moves = env.state.get_legal_moves()
        _, engine_path = get_1024_action(legal_moves, source_coord, target_coord)
        
        if engine_path is None:
            # Fallback if string is disconnected
            break
            
        env.state.make_move(engine_path)
        
    return env
