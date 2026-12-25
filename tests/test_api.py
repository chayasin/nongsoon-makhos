import os
import torch
import numpy as np

from makhos.paths import MODELS
from makhos.neural.env import MakhosEnv
from makhos.neural.net import MakhosNet

env = MakhosEnv()
# It's P1 turn
env.step(500) # (6, 5) -> (5, 4)

# It's now P2 turn
obs = env._get_perspective_board()
obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)

model = MakhosNet()
model.load_state_dict(torch.load(os.path.join(MODELS, 'makhos_cloned_master.pt'), map_location='cpu'))
model.eval()

with torch.no_grad():
    policy_logits, _ = model(obs_tensor)

policy = torch.softmax(policy_logits, dim=-1).squeeze(0).numpy()
legal_mask = env.get_legal_action_mask()
policy = policy * legal_mask

if np.sum(policy) > 0:
    best_action = int(np.argmax(policy))
else:
    best_action = int(np.random.choice(np.where(legal_mask)[0]))

try:
    env.step(best_action)
    print("SUCCESS: Valid move found and executed seamlessly. Action ID:", best_action)
except Exception as e:
    print("FAILED: Caught exception during execution:", e)
