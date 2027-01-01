import json
import time
from datetime import datetime, timezone

import torch
import torch.nn as nn
import torch.nn.functional as F


# Hyperparameters
BATCH_SIZE = 32 # How many independent sequences to be processed in parallel.
BLOCK_SIZE = 8 # What is the maximum context length for predictions?
MAX_ITERS = 5000
EVAL_INTERVAL = 500
LEARNING_RATE = 1e-3
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
EVAL_ITERS = 200
N_HEADS= 6
N_LAYER = 6
N_EMBD = 384
DROPOUT = 0.2
# ------------
n_embd = N_EMBD
block_size = BLOCK_SIZE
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

# Creating the Encoder/Decoder
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[it] for it in l])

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
            logits, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# Self-attention head
class Head(nn.Module):
    '''1 head of self-attention'''

    def __init__(self,n_embd, head_size, dropout):
        super().__init__()
        self.head_size = head_size
        self.key = nn.Linear(n_embd, head_size, bias= False)
        self.query = nn.Linear(n_embd, head_size, bias= False)
        self.value = nn.Linear(n_embd, head_size, bias= False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x)
        q = self.query(x)
        # Compute attention score ('affinities')
        wei = q @ k.transpose(-2, -1) * (self.head_size **-0.5) # (B,T,T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B,T,T)
        wei = F.softmax(wei, dim=-1) # (B,T,T)
        wei = self.dropout(wei)
        # perform the weighted agg of the values
        v = self.value(x) # (B,T,C)
        out = wei @ v  # (B,T,T) @ (B,T,T) -> (B,T,C)

        return out

# Multi-head attention (simplified)
class MultiHeadAttention(nn.Module):
    '''multiple heads of self-attention in parallel '''

    def __init__(self, n_embd, num_heads, head_size, dropout):
        super().__init__()
        self.heads = nn.ModuleList([Head(n_embd, head_size, dropout) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out


# Simple FFN
class FeedForward(nn.Module):
    """ a simple linear layer followed by a non-linearity """
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), ## d_ff = 4 * d_model
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

# Block
class Block(nn.Module):
    """ Transformer Block: communication followed by computation  """

    def __init__(self, n_embd, n_head, dropout):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_embd, n_head, head_size, dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x)) # Adding thge residual connections.
        x = x +  self.ffwd(self.ln2(x)) # Adding thge residual connections.
        return x

# Super Simple Bigram Model
class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size, block_size, n_embd, n_head, dropout, n_layer ):
        super().__init__()
        # each token directly reads off the logits for the next token form a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        #self.sa_head = MultiHeadAttention(4, n_embd//4) # apply one head of self-attention
        #self.ffwd = FeedForward(n_embd)
        #self.lm_head = nn.Linear(n_embd, vocab_size)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head, dropout=dropout) for _ in range(n_layer)])
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def __init__weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0, std=0.02)

    def forward(self, idx, targets=None):
        B,T = idx.shape
        # idx and targets are both (B,T) tensor of integers
        tok_emb = self.token_embedding_table(idx) # (Batch,Time,Channel)
        pos_emb = self.position_embedding_table(torch.arange(T, device=DEVICE)) # (T,C)
        x = tok_emb + pos_emb # (B,T,C)
        #x = self.sa_head(x) # apply one head of self-attention
        #x = self.ffwd(x)
        x = self.blocks(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            #print(logits.shape)
            targets = targets.view(B*T)
            #print(targets.shape)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B,T) array of indices
        for _ in range(max_new_tokens):
            # Crop idx
            idx_cond = idx[:, -block_size:]
            # get the predictions
            logits, loss = self(idx_cond)
            #print("generate logits.shape: ", logits.shape)
            # focus only on the last time step
            logits = logits[:, -1, :] # (B,C)
            #print("After focus on the last time step, logits.shape: ", logits.shape)
            # apply softmax to get probabilitiess
            probs = F.softmax(logits, dim=-1) # (B,C)
            # sample from the dist
            idx_next = torch.multinomial(probs, num_samples=1) # (B,1)
            idx = torch.cat((idx, idx_next), dim=1) # (B,T+1)
        return idx

model = BigramLanguageModel(vocab_size=vocab_size, block_size=BLOCK_SIZE, n_embd=N_EMBD, n_head=N_HEADS, dropout=DROPOUT, n_layer=N_LAYER)
m = model.to(DEVICE)

# Print a PyTorch optimizer
optimizer = torch.optim.AdamW(m.parameters(), lr=LEARNING_RATE)

if DEVICE == 'cuda':
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

training_started_utc = datetime.now(timezone.utc).isoformat()
training_start = time.perf_counter()
for iter in range(MAX_ITERS):
    # every once in a while evaluate the loss on train and val sets
    if iter % EVAL_INTERVAL == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # Sample a batch of data
    xb, yb = get_batch('train')

    # Evaluate the Loss
    logits, loss = m(xb, yb)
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
print('TRAINING_SUMMARY ' + json.dumps(training_summary))

# Generate from the model
context = torch.zeros((1,1), dtype=torch.long, device=DEVICE)

print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))
