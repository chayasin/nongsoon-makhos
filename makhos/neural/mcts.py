"""First approach: Monte Carlo tree search guided by a network (PUCT). Explorer and the web page can still use it."""
import numpy as np
import torch
import math
import copy

from makhos.engine.tablebase import probe

class MCTSNode:
    def __init__(self, state, current_player, parent=None, prior_p=1.0):
        self.state = state
        self.current_player = current_player
        self.parent = parent
        self.children = {} # action -> MCTSNode
        self.N = 0
        self.W = 0.0
        self.Q = 0.0
        self.P = prior_p

class MCTS:
    """
    Monte Carlo Tree Search (AlphaZero Variant)
    Injects computationally generated lookahead traversals combined with PyTorch Network probabilities 
    to empirically resolve Value Head paths before execution.
    """
    def __init__(self, env, model, num_simulations=50, c_puct=1.5, temperature=1.0, tablebase=None):
        self.env = env # Just used to instantiate specific states, not mutated directly
        self.model = model
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.temperature = temperature
        self.tablebase = tablebase # Exact endgame values replace the network when given
        self.model.eval()

    def get_action_prob(self, env_clone):
        """
        Executes N iterations of the Expansion/Evaluation core algorithm natively tracking 
        Prior (P) and Upper Confidence Bounds (Q) on valid coordinate masks.
        
        Args:
            env_clone (MakhosEnv): A duplicate non-mutating copy of the active environment state.
            
        Returns:
            np.ndarray: A flattened probability tensor mapped exactly against the 1024 Action Space.
        """
        root = MCTSNode(state=env_clone.state.clone(), current_player=env_clone.state.current_player)
        
        for _ in range(self.num_simulations):
            node = root
            # Create a throwaway environment state to simulate moves
            sim_env = copy.deepcopy(env_clone)
            
            # Selection
            while len(node.children) > 0:
                best_action = None
                best_ucb = -float('inf')
                for action, child in node.children.items():
                    u = self.c_puct * child.P * math.sqrt(node.N) / (1 + child.N)
                    ucb = child.Q + u
                    if ucb > best_ucb:
                        best_ucb = ucb
                        best_action = action
                action = best_action
                node = node.children[action]
                sim_env.step(action)
                
            # Expansion and Evaluation
            obs = sim_env._get_perspective_board()
            is_over, winner = sim_env.state.is_game_over()
            
            if is_over:
                # If game over, value is 1 if current player won, -1 if lost, 0 draw
                if winner == sim_env.state.current_player:
                    value = 1.0
                elif winner == 0:
                    value = 0.0
                else:
                    value = -1.0
            elif node is not root and self.tablebase is not None and (exact := probe(self.tablebase, obs)) is not None:
                value = float(exact)
            else:
                # Ask neural net
                obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0) # (1, 32)
                with torch.no_grad():
                    policy_logits, value_tensor = self.model(obs_tensor)
                
                value = value_tensor.item()
                policy = torch.softmax(policy_logits, dim=-1).squeeze(0).numpy()
                
                # Mask illegal moves
                legal_mask = sim_env.get_legal_action_mask()
                policy = policy * legal_mask
                policy_sum = np.sum(policy)
                if policy_sum > 0:
                    policy /= policy_sum # re-normalize
                else:
                    # If network outputs 0 for all valid moves (rare early training issue), fallback to uniform
                    policy = np.where(legal_mask, 1.0, 0.0)
                    policy /= np.sum(policy)
                    
                # Expand
                for a in range(1024):
                    if legal_mask[a]:
                        node.children[a] = MCTSNode(
                            state=None, # Save memory, we generate it on the fly during selection
                            current_player=sim_env.state.current_player, # Player who will play NEXT after 'a'
                            parent=node,
                            prior_p=policy[a]
                        )
                        
                # Apply Dirichlet noise to root to ensure exploration during training
                if node == root and self.temperature > 0:
                    valid_actions = list(node.children.keys())
                    if len(valid_actions) > 0:
                        noise = np.random.dirichlet([0.3] * len(valid_actions))
                        for idx, a in enumerate(valid_actions):
                            node.children[a].P = 0.75 * node.children[a].P + 0.25 * noise[idx]
                        
            # Backup
            # Value is from the perspective of the node.current_player.
            # As we go up the tree, if the player switches, the value negates.
            curr = node
            while curr is not None:
                curr.N += 1
                # If the player at this node is the one who evaluated the leaf, +value. If it's the opponent, -value.
                sign = 1 if curr.current_player == sim_env.state.current_player else -1
                curr.W += value * sign
                curr.Q = curr.W / curr.N
                curr = curr.parent
                
        # Calculate policy from root visit counts
        action_probs = np.zeros(1024)
        for action, child in root.children.items():
            action_probs[action] = child.N
            
        # Apply temperature
        if self.temperature == 0:
            best_a = np.argmax(action_probs)
            action_probs = np.zeros(1024)
            action_probs[best_a] = 1.0
        else:
            action_probs = action_probs ** (1.0 / self.temperature)
            action_probs /= np.sum(action_probs)
            
        return action_probs
