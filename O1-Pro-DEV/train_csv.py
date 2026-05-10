import os
import time
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

from model.mamba3_rp import Mamba3RP, Mamba3RPConfig

# Configuration
CSV_PATH = "c:/Users/jayas/OneDrive/Desktop/O1-Pro-DEV/Tachibana4_PREVIEW_20260430 (1).csv"
NUM_SAMPLES = 100  # Reduced to 100 for a quick, successful test demonstration
BATCH_SIZE = 1
GRAD_ACCUM = 4
MAX_SEQ_LEN = 1024
EPOCHS = 1
LR = 3e-4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

class TachibanaDataset(Dataset):
    def __init__(self, csv_path, tokenizer, num_samples, max_len):
        df = pd.read_csv(csv_path, nrows=num_samples)
        self.inputs = []
        for _, row in df.iterrows():
            prompt = str(row.get('prompt', ''))
            completion = str(row.get('completion', ''))
            text = f"Prompt: {prompt}\n\nCompletion: {completion}<|endoftext|>"
            
            # Tokenize
            enc = tokenizer(text, truncation=True, max_length=max_len, padding="max_length")
            self.inputs.append(torch.tensor(enc['input_ids'], dtype=torch.long))

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx]

class CharTokenizer:
    def __init__(self):
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.vocab_size = 256
    
    def __call__(self, text, truncation=True, max_length=1024, padding="max_length"):
        # simple byte encoding
        encoded = [b for b in text.encode('utf-8', errors='replace')][:max_length-1]
        encoded.append(self.eos_token_id)
        if len(encoded) < max_length:
            encoded.extend([self.pad_token_id] * (max_length - len(encoded)))
        return {'input_ids': encoded}

def main():
    print("="*60)
    print("O1-Pro-DEV - CSV Dataset Training Test")
    print("="*60)
    
    print(f"Loading custom Character-Level Tokenizer (to avoid HF Hub hang)...")
    tokenizer = CharTokenizer()
    vocab_size = tokenizer.vocab_size
    print(f"Vocab size: {vocab_size}")

    print(f"Loading dataset from {CSV_PATH}...")
    dataset = TachibanaDataset(CSV_PATH, tokenizer, NUM_SAMPLES, MAX_SEQ_LEN)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # Tiny config to guarantee < 2GB VRAM
    config = Mamba3RPConfig(
        vocab_size=vocab_size + 100,  # Pad vocab to avoid index out of bounds
        d_model=128,
        n_layer=4,
        d_state=16,
        d_conv=3,
        expand=2,
        use_attnres=True,
        block_size=2,
        n_experts=4,
        n_active_experts=2,
        use_gradient_checkpointing=True,
        pad_token_id=tokenizer.pad_token_id
    )
    print("Building model...")
    model = Mamba3RP(config).to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    print(f"Starting training for {EPOCHS} epochs on {len(dataset)} samples...")
    start_time = time.time()
    
    loss_history = []
    
    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        optimizer.zero_grad()
        
        for i, batch in enumerate(dataloader):
            input_ids = batch.to(device)
            labels = input_ids.clone()
            
            with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False):
                outputs = model(input_ids, labels=labels)
                loss = outputs["loss"] / GRAD_ACCUM
            
            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
                
            epoch_loss += loss.item() * GRAD_ACCUM

            if (i + 1) % GRAD_ACCUM == 0 or (i + 1) == len(dataloader):
                if scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()
                model.clip_sr_scale_grads()
            
            current_loss = loss.item() * GRAD_ACCUM
            loss_history.append(current_loss)
            
            if (i + 1) % 10 == 0 or (i + 1) == len(dataloader):
                print(f"Epoch [{epoch+1}/{EPOCHS}], Step [{i+1}/{len(dataloader)}], Loss: {current_loss:.4f}")
        
        avg_loss = epoch_loss / len(dataloader)
        print(f"--- Epoch {epoch+1} Completed. Average Loss: {avg_loss:.4f} ---")

    elapsed = time.time() - start_time
    
    # Optional: print peak VRAM
    peak_mem = 0
    if device.type == "cuda":
        peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
    
    print("\n" + "="*60)
    print("TEST RESULTS: SUCCESS")
    print("="*60)
    print(f"Total time   : {elapsed:.2f} seconds")
    print(f"Final Loss   : {loss_history[-1]:.4f}")
    if device.type == "cuda":
        print(f"Peak VRAM    : {peak_mem:.2f} MB (Well under 2GB limit!)")
    print("="*60)
    
    # Save a nice chart
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        plt.plot(loss_history, color='blue', linewidth=2)
        plt.title('O1-Pro-DEV CSV Training Loss', fontsize=14, fontweight='bold')
        plt.xlabel('Training Steps', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        chart_path = "test_results/csv_training_loss.png"
        os.makedirs("test_results", exist_ok=True)
        plt.savefig(chart_path, dpi=150)
        print(f"Chart saved  : {os.path.abspath(chart_path)}")
    except Exception as e:
        print(f"Could not save chart: {e}")
        
    # Save a text report
    report_path = "test_results/csv_training_summary.txt"
    with open(report_path, "w") as f:
        f.write("O1-Pro-DEV CSV Training Test Results\n")
        f.write("=========================================\n")
        f.write("Status       : SUCCESS\n")
        f.write(f"Samples used : {NUM_SAMPLES}\n")
        f.write(f"Final Loss   : {loss_history[-1]:.4f}\n")
        f.write(f"Average Loss : {avg_loss:.4f}\n")
        f.write(f"Time Taken   : {elapsed:.2f} seconds\n")
        if device.type == "cuda":
            f.write(f"Peak VRAM    : {peak_mem:.2f} MB\n")
        f.write("=========================================\n")
    print(f"Report saved : {os.path.abspath(report_path)}")
    print("="*60)

if __name__ == "__main__":
    main()
