import sys
import os
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from rl_env.makhos_env import MakhosEnv

def test_random_agent():
    env = MakhosEnv()
    obs, info = env.reset()
    
    print("Testing Makhos Gym Environment with Random Agent")
    done = False
    
    steps = 0
    while not done and steps < 100:
        mask = info["legal_moves"]
        valid_actions = np.where(mask)[0]
        
        if len(valid_actions) == 0:
            print("No valid actions. Game over.")
            break
            
        action = np.random.choice(valid_actions)
        
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        steps += 1
        
    print(f"Finished episode in {steps} steps.")
    print(f"Final Reward: {reward}")
    env.render()
    
if __name__ == "__main__":
    test_random_agent()
