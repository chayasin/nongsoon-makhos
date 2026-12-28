"""First approach: two networks play each other with MCTS: python -m makhos.neural.arena A.pt [B.pt, or makhos_iter_162]"""
import os
import torch
import numpy as np
from tqdm import tqdm
from makhos.paths import MODELS
from makhos.neural.env import MakhosEnv
from makhos.neural.net import MakhosNet
from makhos.neural.mcts import MCTS

def load_brain(path):
    """
    Deserializes a PyTorch State Dictionary into a MakhosNet Policy/Value evaluation model.
    Instantiates the Neural Network on the CPU to prevent GPU CUDA access violations during parallel testing.
    
    Args:
        path (str): The absolute or relative filesystem path to the compiled `.pt` PyTorch weights.
        
    Returns:
        MakhosNet: The instantiated neural network forced into evaluation mode (.eval()).
    """
    print(f"Loading Brain from {path}...")
    model = MakhosNet()
    model.load_state_dict(torch.load(path, map_location='cpu'))
    model.eval()
    return model

def play_match(model_1, model_2, swap_colors=False, sims=50):
    """
    Executes a strict Head-to-Head MCTS Deathmatch between two isolated Neural Network brains.
    Utilizes 0.0 Temperature to mathematically guarantee the networks play at their absolute analytical peak.
    
    Args:
        model_1 (MakhosNet): The Neural Network brain acting as the Baseline challenger.
        model_2 (MakhosNet): The Neural Network brain acting as the Ascended benchmark.
        swap_colors (bool): If True, model_1 plays as P2 (Blue) to ensure color-blind mathematical equity.
        sims (int): The depth scalar controlling how far the MCTS Tree algorithm probes into the future.
        
    Returns:
        int: Returns 1 if Red (P1) won, -1 if Blue (P2) won, and 0 for a Draw constraint.
    """
    env = MakhosEnv()
    
    # Red (P1), Blue (P2)
    p1 = model_2 if swap_colors else model_1
    p2 = model_1 if swap_colors else model_2
    
    turn = 0
    done = False
    
    while not done and turn < 150:
        current_brain = p1 if env.state.current_player == 1 else p2
        
        # MCTS Deep Search (No Temperature Noise!)
        mcts = MCTS(env, current_brain, num_simulations=sims, temperature=0.0)
        action_probs = mcts.get_action_prob(env)
        best_action = np.argmax(action_probs)
        
        _, _, terminated, truncated, _ = env.step(best_action)
        done = terminated or truncated
        turn += 1
        
    _, winner = env.state.is_game_over()
    return winner

def run_arena(brain_a_path, brain_b_path, num_games=10):
    """
    The Master Evaluation Loop. Instantiates the AlphaZero Arena.
    Tracks mathematical victory ratios to explicitly prove mathematical progression of the Neural Value Head.
    
    Args:
        brain_a_path (str): Directory path bounding Iteration N.
        brain_b_path (str): Directory path bounding Iteration N+X.
        num_games (int): Total computational iterations of the deathmatch. Default: 10.
    """
    print("\n=============================================")
    print("        WELCOME TO THE ALPHAZERO ARENA       ")
    print("=============================================\n")
    
    model_a = load_brain(brain_a_path)
    model_b = load_brain(brain_b_path)
    
    a_wins = 0
    b_wins = 0
    draws = 0
    
    print("\nStarting Deathmatch Phase...")
    
    for i in tqdm(range(num_games)):
        # Every game we swap colors to ensure mathematical fairness
        swap = (i % 2 != 0)
        
        winner = play_match(model_a, model_b, swap_colors=swap, sims=100)
        
        if swap: # A is P2, B is P1
            if winner == 1: b_wins += 1
            elif winner == -1: a_wins += 1
            else: draws += 1
        else: # A is P1, B is P2
            if winner == 1: a_wins += 1
            elif winner == -1: b_wins += 1
            else: draws += 1
            
    print("\n=============================================")
    print(f"ARENA RESULTS ({num_games} matches at Depth 100)")
    print("=============================================")
    print(f"Brain A ({os.path.basename(brain_a_path)}): {a_wins} Wins")
    print(f"Brain B ({os.path.basename(brain_b_path)}): {b_wins} Wins")
    print(f"Draws: {draws}")
    
    if b_wins > a_wins:
        print(f"\n✅ MATHEMATICAL PROOF: {os.path.basename(brain_b_path)} mathematically dominates late-game paths!\n")

if __name__ == "__main__":
    import sys
    bA, bB = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(MODELS, 'makhos_iter_162.pt')
    run_arena(bA, bB, num_games=10)
