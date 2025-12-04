import torch
import torch.nn as nn
import torch.optim as optim
import requests
import os
import re
import time
from Mamba import Mamba
import gc

# --- Hyperparameters ---
D_MODEL = 128
N_LAYERS = 4
D_STATE = 16
D_CONV = 4
BATCH_SIZE = 16
SEQ_LEN = 64
LEARNING_RATE = 3e-4
MAX_STEPS = 2000
EVAL_INTERVAL = 200
EVAL_ITERS = 50
SAVE_PATH = "mamba_shakespeare.pth"

def get_shakespeare_data():
    file_path = 'input.txt'
    if not os.path.exists(file_path):
        print("Downloading Tiny Shakespeare dataset...")
        url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
        with open(file_path, 'w') as f:
            f.write(requests.get(url).text)
    
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    return text

class WordTokenizer:
    def __init__(self, text):
        print("Building Word Vocabulary")
        self.tokens = re.findall(r"\w+|[^\w\s]", text)
        
        self.vocab = sorted(list(set(self.tokens)))
        self.vocab_size = len(self.vocab)
        
        self.stoi = { word:i for i,word in enumerate(self.vocab) }
        self.itos = { i:word for i,word in enumerate(self.vocab) }
        
        print(f"Vocabulary built: {self.vocab_size} unique tokens.")
    
    def encode(self, text):
        tokens = re.findall(r"\w+|[^\w\s]", text)
        return torch.tensor([self.stoi[t] for t in tokens if t in self.stoi], dtype=torch.long)
    
    def decode(self, t):
        if isinstance(t, torch.Tensor):
            t = t.tolist()
        
        return ' '.join([self.itos[i] for i in t])


def get_batch(data, batch_size, seq_len, device):
    ix = torch.randint(len(data) - seq_len, (batch_size,))
    x = torch.stack([data[i:i+seq_len] for i in ix])
    y = torch.stack([data[i+1:i+seq_len+1] for i in ix])
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss(model, data_dict, batch_size, seq_len, device):
    out = {}
    model.eval()

    loss_fn = nn.CrossEntropyLoss()
    for split, data in data_dict.items():
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            X, Y = get_batch(data, batch_size, seq_len, device)
            logits = model(X)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), Y.reshape(-1))
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

def train_and_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")

    # 1. Prepare Data
    text = get_shakespeare_data()
    tokenizer = WordTokenizer(text)
    data_tensor = tokenizer.encode(text)
    
    # Split train/val
    n = int(0.9 * len(data_tensor))
    train_data = data_tensor[:n]
    val_data = data_tensor[n:]
    data_dict = {'train': train_data, 'val': val_data}
    
    print(f"Vocab Size: {tokenizer.vocab_size}")
    print(f"Train Characters: {len(train_data)}")
    print(f"Val Characters: {len(val_data)}")

    # 2. Initialize Model
    model = Mamba(
        vocab_size=tokenizer.vocab_size,
        n_layers=N_LAYERS,
        d_model=D_MODEL,
        d_state=D_STATE,
        d_conv=D_CONV
    ).to(device)
    
    print(f"Model Parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    # 3. Setup Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    print("\nStarting Training")
    start_time = time.time()
    
    for step in range(MAX_STEPS):
        
        # Periodic Evaluation (Test phase during training)
        if step % EVAL_INTERVAL == 0 or step == MAX_STEPS - 1:
            gc.collect()
            torch.cuda.empty_cache()

            losses = estimate_loss(model, data_dict, BATCH_SIZE, SEQ_LEN, device)
            print(f"Step {step}: Train Loss {losses['train']:.4f}, Val Loss {losses['val']:.4f}")

        # Training Step
        model.train()
        input_ids, targets = get_batch(train_data, BATCH_SIZE, SEQ_LEN, device)
        
        optimizer.zero_grad()
        logits = model(input_ids)
        loss = criterion(logits.reshape(-1, tokenizer.vocab_size), targets.reshape(-1))
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    print(f"Training Complete in {time.time() - start_time:.2f}s")
    
    # --- Save Model ---
    torch.save(model.state_dict(), SAVE_PATH)
    print(f"Model saved to {SAVE_PATH}")

    # 4. Final Testing & Generation
    print("\nFinal Test Evaluation")
    final_losses = estimate_loss(model, data_dict, BATCH_SIZE, SEQ_LEN, device)
    print(f"Final Validation Loss: {final_losses['val']:.4f}")

    print("\nGenerating Sample Text")
    model.eval()
    with torch.no_grad():
        context = torch.zeros((1, 1), dtype=torch.long, device=device) # Start with '\n'
        out = model.generate(context, max_new_tokens=300, temperature=1, top_k=50)
        decoded = tokenizer.decode(out[0])
        print(decoded)
        print()

if __name__ == "__main__":
    train_and_test()