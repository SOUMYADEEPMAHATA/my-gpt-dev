import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from bigram_hf import BigramConfig, BigramLanguageModel, CharTokenizer


# Hyperparameters
BATCH_SIZE = 64 # How many independent sequences to be processed in parallel.
BLOCK_SIZE = 256 # What is the maximum context length for predictions?
MAX_ITERS = 10000
EVAL_INTERVAL = 500
LEARNING_RATE = 3e-4
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
EVAL_ITERS = 200
N_HEADS= 6
N_LAYER = 6
N_EMBD = 384
DROPOUT = 0.2
# ------------
torch.manual_seed(1337)

#!wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt

# read the file
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# Unique chars from the text
chars = sorted(list(set(text)))
vocab_size = len(chars)

# Create Encoder/Decoder mapping
stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for i,ch in enumerate(chars)}
tokenizer = CharTokenizer(vocab=stoi)

# Creating the Encoder/Decoder
encode = tokenizer.encode
decode = tokenizer.decode

# Train/test data split
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# data loading
def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([data[i:i + BLOCK_SIZE] for i in ix])
    y = torch.stack([data[i+1:i +  BLOCK_SIZE + 1] for i in ix])
    x, y = x.to(DEVICE), y.to(DEVICE)
    return x,y


#  Loss Estimation
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            xb, yb = get_batch(split)
            outputs = model(xb, labels=yb)
            losses[k] = outputs.loss.item()
        out[split] = losses.mean()
    model.train()
    return out

config = BigramConfig(
    vocab_size=vocab_size,
    block_size=BLOCK_SIZE,
    n_embd=N_EMBD,
    n_head=N_HEADS,
    n_layer=N_LAYER,
    dropout=DROPOUT,
)
model = BigramLanguageModel(config)
m = model.to(DEVICE)

# Print a PyTorch optimizer
optimizer = torch.optim.AdamW(m.parameters(), lr=LEARNING_RATE)

if DEVICE == 'cuda':
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

training_started_utc = datetime.now(timezone.utc).isoformat()
training_start = time.perf_counter()
print(f'Training started on {DEVICE} for {MAX_ITERS} steps.', flush=True)
print('TRAINING_STARTED ' + json.dumps({
    'device': DEVICE,
    'steps': MAX_ITERS,
    'training_started_utc': training_started_utc,
}), flush=True)
for iter in range(MAX_ITERS):
    # every once in a while evaluate the loss on train and val sets
    if iter % EVAL_INTERVAL == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}", flush=True)

    # Sample a batch of data
    xb, yb = get_batch('train')

    # Evaluate the Loss
    outputs = m(xb, labels=yb)
    loss = outputs.loss
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

if DEVICE == 'cuda':
    torch.cuda.synchronize()

training_seconds = time.perf_counter() - training_start
training_finished_utc = datetime.now(timezone.utc).isoformat()
training_tokens = MAX_ITERS * BATCH_SIZE * BLOCK_SIZE
training_summary = {
    'device': DEVICE,
    'steps': MAX_ITERS,
    'tokens': training_tokens,
    'training_started_utc': training_started_utc,
    'training_finished_utc': training_finished_utc,
    'elapsed_seconds': training_seconds,
    'tokens_per_second': training_tokens / training_seconds,
    'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated() if DEVICE == 'cuda' else None,
    'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved() if DEVICE == 'cuda' else None,
}
print('TRAINING_SUMMARY ' + json.dumps(training_summary), flush=True)

m.eval()
model_dir = Path('huggingface_model')
m.save_pretrained(model_dir, safe_serialization=True)
tokenizer.save_pretrained(model_dir)
print(f'Saved Hugging Face model and tokenizer to {model_dir.resolve()}', flush=True)

# Generate from the model
context = torch.zeros((1,1), dtype=torch.long, device=DEVICE)

print(decode(m.generate(context, max_new_tokens=500, do_sample=True)[0].tolist()))
