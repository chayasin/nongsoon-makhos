"""First approach: MakhosNet, 32 numbers in, 1,024 move scores and a value out."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class MakhosNet(nn.Module):
    def __init__(self, hidden_dim=256):
        super(MakhosNet, self).__init__()
        
        # 32 inputs representing the state 
        # (could add historical states later, but we stick to 32 for basic)
        self.fc1 = nn.Linear(32, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, hidden_dim)
        
        # Policy Head (Outputs distribution over 1024 possible moves)
        self.policy_head = nn.Linear(hidden_dim, 1024)
        
        # Value Head (Outputs evaluation from [-1, 1])
        self.value_fc1 = nn.Linear(hidden_dim, 64)
        self.value_head = nn.Linear(64, 1)
        
    def forward(self, x):
        # x shape: (batch_size, 32)
        x = x.float()
        
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        
        # Policy output
        policy_logits = self.policy_head(x)
        
        # Value output
        v = F.relu(self.value_fc1(x))
        value = torch.tanh(self.value_head(v))
        
        return policy_logits, value
