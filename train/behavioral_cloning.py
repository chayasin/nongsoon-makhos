import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import re

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from rl_env.makhos_env import MakhosEnv
from models.net import MakhosNet
from train.pgn_parser import parse_database, playok_to_coord, get_1024_action

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
print('DEVICE:', DEVICE)

def train_behavioral_clone(target_player=None, epochs=10):
    print(f"Extracting PGN Datasets for '{target_player if target_player else 'All Masters Generic'}'...")
    master_games = parse_database(target_player)
    
    if len(master_games) == 0:
        print("No valid dataset found! Skipping...")
        return
        
    # Init Neural Net entirely
    model = MakhosNet().to(DEVICE)
    
    # Super high learning rate specifically for cloning memory!
    optimizer = optim.Adam(model.parameters(), lr=0.005) 
    criterion = nn.CrossEntropyLoss()
    
    print("\nStarting Behavioral Cloning on GPU...")
    model.train()
    
    for epoch in range(epochs):
        epoch_loss = 0
        total_moves = 0
        
        for g, game in enumerate(master_games):
            winner = game["winner"]
            tokens = game["tokens"]
            
            # Spin up a hidden board
            env = MakhosEnv()
            
            game_states = []
            game_actions = []
            
            valid_run = True
            
            for t, token in enumerate(tokens):
                is_p1_turn = (t % 2 == 0)
                current_player = 1 if is_p1_turn else -1
                
                # Get the flat state before making the move
                state_vector = env._get_perspective_board()
                
                # Parse move endpoints
                pieces = re.split(r'[-x]', token)
                source_coord = playok_to_coord(pieces[0])
                target_coord = playok_to_coord(pieces[-1])
                
                legal_moves = env.state.get_legal_moves()
                _, engine_path = get_1024_action(legal_moves, source_coord, target_coord)
                
                if engine_path is None:
                    # Rare rule-engine desync case (illegally recorded games or promotions tracking errors)
                    valid_run = False
                    break
                
                # AlphaZero is colorblind! We must flip the Human coordinate into the Network's Perspective.
                net_src_r, net_src_c = source_coord
                net_dst_r, net_dst_c = target_coord
                
                if current_player == -1:
                    net_src_r, net_src_c = 7 - net_src_r, 7 - net_src_c
                    net_dst_r, net_dst_c = 7 - net_dst_r, 7 - net_dst_c
                    
                src_idx = (net_src_r * 4) + (net_src_c // 2)
                dst_idx = (net_dst_r * 4) + (net_dst_c // 2)
                ai_action_1024 = src_idx * 32 + dst_idx
                
                # If THIS player is the WINNER we want to copy, save the state/action pairs
                if current_player == winner:
                    game_states.append(state_vector)
                    game_actions.append(ai_action_1024)
                
                # Physically make the move on the raw Engine board. 
                # (We evade env.step() so Gym doesn't mathematically double-flip the physical coordinates!)
                env.state.make_move(engine_path)
            
            # If the game was parsed completely successfully, blast it through the Net
            if valid_run and len(game_states) > 0:
                import numpy as np
                s_batch = torch.tensor(np.array(game_states), dtype=torch.float32).to(DEVICE)
                a_batch = torch.tensor(np.array(game_actions), dtype=torch.long).to(DEVICE)
                
                optimizer.zero_grad()
                policy_preds, _ = model(s_batch)
                
                # Calculate Error exclusively against what the Human Master chose
                loss = criterion(policy_preds, a_batch)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                total_moves += len(game_states)
                
        print(f"Epoch {epoch+1}/{epochs} | {target_player if target_player else 'Master'} Loss: {epoch_loss/len(master_games):.4f} (Moves Memorized: {total_moves})")
        
    save_name = f"makhos_cloned_{target_player}.pt" if target_player else "makhos_cloned_master.pt"
    print(f"\nSaving Cloned Brain to 'models/{save_name}'...")
    torch.save(model.state_dict(), f"models/{save_name}")
    print("Done!")

if __name__ == "__main__":
    import glob, os
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    data_dir = os.path.join(root_dir, 'data', 'playok')
    txt_files = glob.glob(os.path.join(data_dir, "*.txt"))
    
    # Branching AI Personalities (Generic + All Individual TXT files)
    personalities = [None] + [os.path.basename(f).replace('.txt', '') for f in txt_files]
    
    for p in personalities:
        print(f"\n====================================")
        print(f"SPINNING UP NEURAL CLONE FOR: {p if p else 'HYBRID MASTER'}")
        print(f"====================================")
        train_behavioral_clone(target_player=p)
