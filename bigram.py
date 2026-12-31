import torch
import torch.nn as nn
import torch.nn.functional as F


# Hyperparameters
BATCH_SIZE = 32 # How many independent sequences to be processed in parallel.
BLOCK_SIZE = 8 # What is the maximum context length for predictions?
MAX_ITERS = 300000
EVAL_INTERVAL = 3000
LEARNING_RATE = 1e-3
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
EVAL_ITERS = 200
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



# Super Simple Bigram Model
class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        # each token directly reads off the logits for the next token form a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):

        # idx and targets are both (B,T) tensor of integers
        logits = self.token_embedding_table(idx) # (Batch,Time,Channel)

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
            # get the predictions
            logits, loss = self(idx)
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

model = BigramLanguageModel(vocab_size)
m = model.to(DEVICE)

# Print a PyTorch optimizer
optimizer = torch.optim.AdamW(m.parameters(), lr=LEARNING_RATE)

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

# Generate from the model
context = torch.zeros((1,1), dtype=torch.long, device=DEVICE)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))