import copy
import numpy as np
import torch
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from rl_env.makhos_env import MakhosEnv
from models.net import MakhosNet
from train.mcts import MCTS
from engine import tablebase as tb

def generate_self_play_game(model_state_dict, num_simulations=50, max_turns=100, starting_env=None, use_tablebase=False):
    """
    Executes a single, isolated self-referential training match where the CPU plays against itself.
    Stores the visual state geometries alongside the MCTS theoretical action probabilities to build
    a reinforcement learning target dataset for the Neural Network.
    
    Args:
        model_state_dict (Dict): The serialized weights of the neural engine.
        num_simulations (int): Depth of the MCTS tree search during synthetic game generation.
        max_turns (int): Hard limit on turn count to safeguard against infinite cyclic tracking bugs.
        use_tablebase (bool): Stop once the endgame tablebase covers the position and use its exact result.
        
    Returns:
        tuple (states, policies, values): A vectorized target matrix used directly by PyTorch CrossEntropy/MSE layers.
    """
    torch.set_num_threads(1) # Parallelism comes from running many games at once
    model = MakhosNet()
    model.load_state_dict(model_state_dict)
    model.eval()
    
    if starting_env is not None:
        env = copy.deepcopy(starting_env)
    else:
        env = MakhosEnv()
    table = tb.load() if use_tablebase else None
    mcts = MCTS(env, model, num_simulations=num_simulations, temperature=1.0, tablebase=table)
    
    states = []
    policies = []
    current_players = []
    
    turns = 0
    done = False
    exact = None
    
    while not done and turns < max_turns:
        # Fuzzy Adaptive Temperature
        total_pieces = sum(1 for r in range(8) for c in range(8) if env.state.board[r][c] != 0)
        if turns < 20 or total_pieces >= 12:
            temp = 1.0
        elif turns < 40 or total_pieces >= 8:
            temp = 0.5
        else:
            temp = 0.1
            
        mcts.temperature = temp
        
        # MCTS needs a clone of the environment so it doesn't mutate the actual game state
        env_clone = copy.deepcopy(env)
        action_probs = mcts.get_action_prob(env_clone)
        
        # Store data from CURRENT perspective
        obs = env._get_perspective_board()
        states.append(obs)
        policies.append(action_probs)
        current_players.append(env.state.current_player)
        
        # Pick action based on probabilities
        action = np.random.choice(1024, p=action_probs)
        
        _, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        turns += 1
        if table is not None and not done:
            exact = tb.probe(table, env._get_perspective_board())
            done = exact is not None
        
    # Game over, assign values
    is_over, winner = env.state.is_game_over()
    if exact is not None:
        winner = exact * env.state.current_player
    
    values = []
    for p in current_players:
        if winner == 0:
            values.append(0.0) # draw
        elif winner == p:
            values.append(1.0) # win
        else:
            values.append(-1.0) # loss
            
    return states, policies, values

if __name__ == "__main__":
    test_model = MakhosNet()
    s, p, v = generate_self_play_game(test_model, num_simulations=10, max_turns=10)
    print(f"Generated a game with {len(s)} states.")
