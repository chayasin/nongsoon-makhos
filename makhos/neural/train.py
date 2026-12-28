"""First approach: the training loop, games against itself and then a fit."""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import os
import glob
import re
import pickle
import collections
import concurrent.futures
from makhos.paths import MODELS
from makhos.neural.net import MakhosNet
from makhos.neural.selfplay import generate_self_play_game
from makhos.neural import curriculum
from makhos.engine import tablebase

# Use Metal Performance Shaders for Apple Silicon
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
BUFFER_FILE = os.path.join(MODELS, 'replay_buffer.pkl')
BUFFER_CAPACITY = 50000
SELFPLAY_WORKERS = 8
print('DEVICE:', DEVICE)

class MakhosDataset(Dataset):
    def __init__(self, data_list):
        self.data = data_list
        
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        s, p, v = self.data[idx]
        return (torch.tensor(s, dtype=torch.float32), 
                torch.tensor(p, dtype=torch.float32), 
                torch.tensor([v], dtype=torch.float32))

def train_iteration(model, optimizer, scheduler, dataloader, epochs=5):
    model.train()
    v_criterion = nn.MSELoss()
    
    for epoch in range(epochs):
        total_loss, v_loss_total, p_loss_total = 0, 0, 0
        
        for states, policies, values in dataloader:
            states, policies, values = states.to(DEVICE), policies.to(DEVICE), values.to(DEVICE)
            
            optimizer.zero_grad()
            pred_policies, pred_values = model(states)
            
            v_loss = v_criterion(pred_values, values)
            log_preds = torch.log_softmax(pred_policies, dim=1)
            p_loss = -torch.mean(torch.sum(policies * log_preds, dim=1))
            
            loss = v_loss + p_loss
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            v_loss_total += v_loss.item()
            p_loss_total += p_loss.item()
            
        print(f"  Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(dataloader):.4f} (V: {v_loss_total/len(dataloader):.4f}, P: {p_loss_total/len(dataloader):.4f}) | LR: {scheduler.get_last_lr()[0]:.6f}")

def run_training_pipeline(iterations=3, games_per_iteration=5, seed_probability=0.5,
                          midgame_probability=0.0, endgame_positions=0, warmup_games=0):
    """
    Args:
        midgame_probability (float): Share of games started from frequent middle-game boards.
        endgame_positions (int): Exact tablebase positions mixed into every iteration (0 disables).
        warmup_games (int): Extra games in the first iteration when there is no replay buffer yet.
    """
    print(f"Training on device: {DEVICE}")
    model = MakhosNet().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 🌟 NEW: Less aggressive LR Scheduler that decays slower
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.8)
    min_lr = 1e-5  # Hard floor for learning rate
    
    start_iter = 0
    saved_models = glob.glob(os.path.join(MODELS, 'makhos_iter_*.pt'))
    if saved_models:
        def _iter_num(path):
            m = re.search(r'iter_(\d+)\.pt$', path)
            return int(m.group(1)) if m else -1
        latest_model = max(saved_models, key=_iter_num)
        start_iter = _iter_num(latest_model) + 1
        print(f"RESUMING TRAINING: Loading previous brain from {latest_model}...")
        model.load_state_dict(torch.load(latest_model, map_location=DEVICE))
        
        # Fast-forward the scheduler to roughly match our iteration spot
        for _ in range(start_iter):
            scheduler.step()
            
        # Ensure we don't start with a dead learning rate
        for param_group in optimizer.param_groups:
            if param_group['lr'] < min_lr:
                param_group['lr'] = min_lr
    else:
        print("Starting training from scratch with a new random brain...")
        
    print(f"Pre-loading database of games for Seeded Self-Play...")
    from makhos.neural.pgn_parser import parse_database, get_random_seeded_env
    master_games = parse_database() if seed_probability > 0 else []
        
    # 🌟 NEW: Load or initialize Replay Buffer
    replay_buffer = collections.deque(maxlen=BUFFER_CAPACITY)
    if os.path.exists(BUFFER_FILE):
        with open(BUFFER_FILE, 'rb') as f:
            replay_buffer = pickle.load(f)
        print(f"Loaded existing Replay Buffer with {len(replay_buffer)} historical positions.")

    book, table = None, None
    if midgame_probability > 0:
        book = curriculum.load_midgame_book() if os.path.exists(curriculum.BOOK_PATH) else curriculum.build_midgame_book(model)
    if endgame_positions > 0:
        table = tablebase.load() if os.path.exists(tablebase.TABLE_PATH) else tablebase.build()
        print(f"Endgame accuracy before training: {curriculum.endgame_accuracy(model, table)}")

    # 🌟 NEW: CPU state dict for multiprocessing safe-transfer
    model_cpu = MakhosNet()
    
    for i in range(start_iter, start_iter + iterations):
        print(f"\n--- Training Iteration {i+1} ---")
        
        model_cpu.load_state_dict(model.state_dict())
        state_dict_cpu = model_cpu.state_dict()
        
        # 🌟 NEW: Multiprocessing Self-Play Generation
        games = games_per_iteration + (warmup_games if not replay_buffer else 0)
        print(f"Generating {games} games simultaneously via multiprocessing...")
        
        with concurrent.futures.ProcessPoolExecutor(max_workers=SELFPLAY_WORKERS) as executor:
            import random
            futures = []
            for _ in range(games):
                if book and random.random() < midgame_probability:
                    env = curriculum.sample_midgame_envs(book, 1)[0]
                    futures.append(executor.submit(generate_self_play_game, state_dict_cpu, 40, 60, env, table is not None))
                elif random.random() < seed_probability and master_games:
                    seeded_env = get_random_seeded_env(master_games, max_opening_moves=8)
                    futures.append(executor.submit(generate_self_play_game, state_dict_cpu, 40, 60, seeded_env, table is not None))
                else:
                    futures.append(executor.submit(generate_self_play_game, state_dict_cpu, 40, 60, None, table is not None))
            
            for g, future in enumerate(concurrent.futures.as_completed(futures)):
                s, p, v = future.result()
                # Unpack and push into buffer
                for idx in range(len(s)):
                    replay_buffer.append((s[idx], p[idx], v[idx]))
                print(f"  Game {g+1} finished ({len(s)} moves). Buffer size: {len(replay_buffer)}")
                
        # Save replay buffer
        with open(BUFFER_FILE, 'wb') as f:
            pickle.dump(replay_buffer, f)
            
        # Draw a batch from the memory pool (mix of new games and old games)
        samples = list(replay_buffer)
        if table is not None:
            # Fresh exact endgames every iteration, kept out of the replay buffer
            samples.extend(zip(*curriculum.sample_endgames(table, endgame_positions)[:3]))
        dataset = MakhosDataset(samples)
        dataloader = DataLoader(dataset, batch_size=128, shuffle=True) # Increased batch size for buffered massive data
        
        print(f"Training Neural Network on randomly sampled {len(dataset)} historical positions...")
        train_iteration(model, optimizer, scheduler, dataloader, epochs=10)
        scheduler.step()
        if table is not None:
            print(f"  Held-out endgame accuracy: {curriculum.endgame_accuracy(model, table)}")
        
        # Enforce minimum learning rate
        for param_group in optimizer.param_groups:
            if param_group['lr'] < min_lr:
                param_group['lr'] = min_lr
        
        torch.save(model.state_dict(), os.path.join(MODELS, f'makhos_iter_{i}.pt'))
        print(f"Saved models/makhos_iter_{i}.pt")

if __name__ == "__main__":
    run_training_pipeline()
