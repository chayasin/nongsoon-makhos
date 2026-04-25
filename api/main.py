from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Tuple
import sys
import os
import glob
import torch
import copy
import random
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from engine.makhos import MakhosState
from rl_env.makhos_env import MakhosEnv
from train.mcts import MCTS
from models.net import MakhosNet

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
game_state = MakhosState()

# Dictionary to cache PyTorch models so we don't reload from disk every turn
loaded_models = {}

class MoveRequest(BaseModel):
    move: List[Tuple[int, int]]

class AIMoveRequest(BaseModel):
    model_name: str
    num_simulations: int = 200
    temperature: float = 0.0
    c_puct: float = 1.5

@app.get("/reset")
def reset_game():
    global game_state
    game_state = MakhosState()
    return get_state()

@app.get("/state")
def get_state():
    legal_moves = [[list(c) for c in m] for m in game_state.get_legal_moves()]
    is_over, winner = game_state.is_game_over()
    return {
        "board": game_state.board,
        "current_player": game_state.current_player,
        "is_game_over": is_over,
        "winner": winner,
        "legal_moves": legal_moves
    }

@app.get("/models")
def get_models():
    # Dynamically find all compiled Brain files
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    model_dir = os.path.join(root_dir, 'models')
    
    files = glob.glob(os.path.join(model_dir, "makhos_iter_*.pt")) + glob.glob(os.path.join(model_dir, "makhos_cloned_*.pt"))
    basenames = [os.path.basename(f) for f in files]
    
    # Sort them by iteration number logically
    import re
    def _sort_key(name):
        m = re.search(r'iter_(\d+)|cloned_(\d+)', name)
        return int(m.group(1) or m.group(2)) if m else -1
    basenames.sort(key=_sort_key)
    
    return ["Random"] + basenames

@app.post("/move")
def make_move(req: MoveRequest):
    global game_state
    intended_move = [tuple(pos) for pos in req.move]
    legal_moves = game_state.get_legal_moves()
    
    if intended_move not in legal_moves:
        raise HTTPException(status_code=400, detail="Illegal move")
        
    game_state.make_move(intended_move)
    return get_state()

@app.post("/ai-move")
def make_ai_move(req: AIMoveRequest):
    global game_state
    
    legal_moves = game_state.get_legal_moves()
    if not legal_moves:
        return get_state()
        
    if req.model_name == "Random":
        game_state.make_move(random.choice(legal_moves))
        return get_state()
        
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    model_path = os.path.join(root_dir, 'models', req.model_name)
    
    # Cache layer
    if req.model_name not in loaded_models:
        print(f"Server Caching new brain: {req.model_name}...")
        model = MakhosNet()
        try:
            # map_location='cpu' ensures we don't crash the GPU that is currently being used for training!
            model.load_state_dict(torch.load(model_path, map_location='cpu'))
            model.eval()
            loaded_models[req.model_name] = model
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to load model '{req.model_name}': {e}")
            
    model = loaded_models[req.model_name]
    
    # Bridge Engine -> MCTS Environment
    env = MakhosEnv()
    env.state = copy.deepcopy(game_state)
    
    # Bridging Web UI Engine Params -> MCTS Parameters
    if req.num_simulations <= 1:
        # RAW CLONE MODE: Completely bypass MCTS and its randomized Value Head. 
        # Directly extract the 'Book Move' imitation percentage.
        obs = env._get_perspective_board()
        obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            policy_logits, _ = model(obs_tensor)
        
        policy = torch.softmax(policy_logits, dim=-1).squeeze(0).numpy()
        legal_mask = env.get_legal_action_mask()
        policy = policy * legal_mask
        if np.sum(policy) > 0:
            best_action = int(np.argmax(policy))
        else:
            best_action = int(np.random.choice(np.where(legal_mask)[0]))
    else:
        mcts = MCTS(env, model, num_simulations=req.num_simulations, c_puct=req.c_puct, temperature=req.temperature)
        action_probs = mcts.get_action_prob(env)
        best_action = int(action_probs.argmax())
    
    # Use the Gym wrapper to safely execute the action and handle AI mathematical Perspective Un-flipping!
    try:
        env.step(best_action)
        game_state = env.state
        print(f"✅ AI successfully executed Master Policy (Action: {best_action}) perfectly!")
    except Exception as e:
        print(f"❌ WARNING: Environment step failed. Falling back to Random. {e}")
        game_state.make_move(random.choice(game_state.get_legal_moves()))
        
    return get_state()
