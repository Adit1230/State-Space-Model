import torch
import torch.nn as nn
import time
import os
import matplotlib.pyplot as plt
import math
from Mamba import Mamba

# --- Configuration ---
CHECKPOINT_PATH = "mamba_shakespeare.pth"
D_MODEL = 128
N_LAYERS = 4
D_STATE = 16
BATCH_SIZE = 4
MAX_MEMORY = torch.cuda.get_device_properties(0).total_memory // (1024 ** 2)

SEQ_LENGTHS = [128, 512, 1024, 2048, 3072, 4096, 6144]

class ComparableTransformer(nn.Module):
    """
    A standard Transformer Decoder with comparable dimensions to our Mamba model.
    """
    def __init__(self, vocab_size, d_model, n_layers, n_head=4):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, 10000, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=n_head, 
            dim_feedforward=d_model*4, 
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        B, L = x.shape
        mask = torch.triu(torch.ones(L, L) * float('-inf'), diagonal=1).to(x.device)
        
        x = self.embedding(x) + self.pos_emb[:, :L, :]
        
        x = self.transformer(x, mask=mask, is_causal=True)
        
        return self.lm_head(x)

def get_model_size(model):
    return sum(p.numel() for p in model.parameters()) / 1e6

def benchmark_model(model, model_name, seq_lens, vocab_size, device):
    results = {
        "seq_len": [],
        "time_ms": [],
        "memory_mb": [],
        "throughput": []
    }
    
    model.eval()
    print(f"\n Benchmarking {model_name}")
    print(f"Params: {get_model_size(model):.2f}M")
    
    for seq_len in seq_lens:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            
            # Create dummy input
            x = torch.randint(0, vocab_size, (BATCH_SIZE, seq_len)).to(device)
            
            # Warmup (compile kernels)
            with torch.no_grad():
                _ = model(x)
            
            torch.cuda.synchronize()
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            
            start_event.record()
            
            # Run Benchmark
            with torch.no_grad():
                _ = model(x)
                
            end_event.record()
            torch.cuda.synchronize()
            
            # Measurements
            elapsed_time_ms = start_event.elapsed_time(end_event)
            peak_memory = torch.cuda.max_memory_allocated() / (1024 * 1024) # Convert to MB
            
            # Calculate Throughput
            total_tokens = BATCH_SIZE * seq_len
            tokens_per_sec = total_tokens / (elapsed_time_ms / 1000)
            
            print(f"Seq Len: {seq_len:<5} | Time: {elapsed_time_ms:.2f}ms | Mem: {peak_memory:.2f}MB | T/s: {tokens_per_sec:.0f}")
            
            results["seq_len"].append(seq_len)
            results["time_ms"].append(elapsed_time_ms)
            results["memory_mb"].append(peak_memory)
            results["throughput"].append(tokens_per_sec)
            
        except torch.cuda.OutOfMemoryError:
            print(f"OOM Error at Seq Len: {seq_len}. Stopping benchmark for {model_name} and continuing.")
            results["seq_len"].append(seq_len)
            results["memory_mb"].append(MAX_MEMORY)
            torch.cuda.empty_cache()
            break
        except Exception as e:
            print(f"Error at Seq Len {seq_len}: {e}")
            break
        
    return results

def run_comparison():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Benchmarking on: {device}")
    
    # Load Mamba & Determine Vocab Size
    print("Loading Mamba Checkpoint...")
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"Error: {CHECKPOINT_PATH} not found. Please run train_mamba.py first.")
        return

    # Load state dict to inspect vocab size
    state_dict = torch.load(CHECKPOINT_PATH, map_location=device)
    # Deduce vocab size from embedding weight shape (Vocab, D_Model)
    vocab_size = state_dict['embedding.weight'].shape[0]
    print(f"Detected Vocab Size: {vocab_size}")
    
    # Initialize Mamba
    mamba_model = Mamba(vocab_size, N_LAYERS, D_MODEL, D_STATE, d_conv=4).to(device)
    mamba_model.load_state_dict(state_dict)
    
    # Initialize Transformer
    transformer_model = ComparableTransformer(vocab_size, D_MODEL, N_LAYERS).to(device)
    
    # Run Benchmarks
    mamba_results = benchmark_model(mamba_model, "Mamba (ZOH+Scan)", SEQ_LENGTHS, vocab_size, device)
    transformer_results = benchmark_model(transformer_model, "Transformer (Attention)", SEQ_LENGTHS, vocab_size, device)

    # Visualization
    plot_results(mamba_results, transformer_results)

def plot_results(mamba_res, trans_res):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Memory Plot
    ax2.plot(mamba_res["seq_len"], mamba_res["memory_mb"], 'o-', label="Mamba", color="blue")
    ax2.plot(trans_res["seq_len"], trans_res["memory_mb"], 'x--', label="Transformer", color="orange")
    ax2.set_xlabel("Sequence Length")
    ax2.set_ylabel("Peak Memory (MB)")
    ax2.set_title("Memory Usage (Lower is Better)")
    ax2.legend()
    ax2.grid(True)

    if len(mamba_res["seq_len"]) > len(mamba_res["throughput"]):
        mamba_res["seq_len"] = mamba_res["seq_len"][:-1]
    if len(trans_res["seq_len"]) > len(trans_res["throughput"]):
        trans_res["seq_len"] = trans_res["seq_len"][:-1]

    # Throughput Plot
    ax1.plot(mamba_res["seq_len"], mamba_res["throughput"], 'o-', label="Mamba", color="blue")
    ax1.plot(trans_res["seq_len"], trans_res["throughput"], 'x--', label="Transformer", color="orange")
    ax1.set_xlabel("Sequence Length")
    ax1.set_ylabel("Throughput (Tokens/sec)")
    ax1.set_title("Inference Throughput (Higher is Better)")
    ax1.legend()
    ax1.grid(True)
    
    
    plt.tight_layout()
    plt.savefig("mamba_vs_transformer_benchmark.png")
    print("\nBenchmark plot saved to 'mamba_vs_transformer_benchmark.png'")

if __name__ == "__main__":
    run_comparison()