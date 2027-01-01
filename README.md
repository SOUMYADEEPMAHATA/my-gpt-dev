# Character GPT

This project trains a small character-level causal language model with PyTorch. The training script can use CUDA when PyTorch detects a CUDA device. It saves the trained model and tokenizer in Hugging Face format.

## Set up

Install Python 3.14 or later and `uv`. Then install the project dependencies:

```bash
uv sync
```

The training script reads `input.txt` from the project directory. This file contains the [Tiny Shakespeare dataset](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt). The script uses the first 90% of the text for training and the remaining 10% for validation.

## Train and profile

Run the profiler from the project directory:

```bash
uv run python profile_training.py
```

The profiler runs `bigram-v6.py`, prints the selected device and periodic train and validation losses, and records NVIDIA GPU metrics when `nvidia-smi` can query a GPU. The default model settings use a batch size of 64, a context length of 256, and 10,000 training steps. The script evaluates every 500 steps.

The profiler creates a timestamped directory under `profile_runs/` with these files:

- `training.log` contains the training output and any traceback.
- `gpu_metrics.csv` contains timestamped, system-wide GPU utilization, memory, and power samples. The `during_training_loop` column is finalized when the process exits.
- `profile_summary.json` contains process time, the training summary when available, and profiler status.

## Recorded training run

The completed run recorded on 2027-01-01 used CUDA on an NVIDIA GeForce RTX 3070 Ti Laptop GPU. Training took 7,250.7 seconds (2 h 00 m 50.7 s) for 10,000 steps, processing 163,840,000 tokens at an average of 22,597 tokens per second. Peak CUDA allocated memory was 3.36 GiB.

Train and validation losses below are the 200-batch estimates printed every 500 steps. The lowest logged validation loss was 1.5059 at step 3,000. The last logged measurement is at step 9,500; training then continued through step 10,000.

| Step | Train loss | Validation loss |
| ---: | ---: | ---: |
| 0 | 4.1848 | 4.1897 |
| 500 | 1.7884 | 1.9522 |
| 1,000 | 1.4509 | 1.6634 |
| 1,500 | 1.3168 | 1.5742 |
| 2,000 | 1.2380 | 1.5311 |
| 2,500 | 1.1718 | 1.5226 |
| 3,000 | 1.1239 | 1.5059 |
| 3,500 | 1.0767 | 1.5316 |
| 4,000 | 1.0208 | 1.5324 |
| 4,500 | 0.9773 | 1.5337 |
| 5,000 | 0.9267 | 1.5589 |
| 5,500 | 0.8746 | 1.5799 |
| 6,000 | 0.8229 | 1.6048 |
| 6,500 | 0.7759 | 1.6321 |
| 7,000 | 0.7255 | 1.6944 |
| 7,500 | 0.6768 | 1.7231 |
| 8,000 | 0.6335 | 1.7588 |
| 8,500 | 0.5896 | 1.7885 |
| 9,000 | 0.5458 | 1.8281 |
| 9,500 | 0.5070 | 1.8792 |

After a successful training run, the script saves the model and tokenizer to `huggingface_model/`. A failed run does not save a completed model.

## Load the saved model

The model uses a custom character architecture and tokenizer. Load the local export with `trust_remote_code=True`:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "huggingface_model"
model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

prompt = "First Citizen:"
input_ids = tokenizer(prompt, return_tensors="pt").input_ids
output_ids = model.generate(input_ids, max_new_tokens=100, do_sample=True)
print(tokenizer.decode(output_ids[0]))
```

## Upload to the Hugging Face Hub

The trained model is available at [luxetveritas/BiGram-10M-Base](https://huggingface.co/luxetveritas/BiGram-10M-Base).

Log in, create a model repository, and upload the export directory. Replace the repository ID with your Hugging Face username and model name:

```bash
uv run hf auth login
uv run hf repos create YOUR_USERNAME/your-model-name --private
uv run hf upload YOUR_USERNAME/your-model-name ./huggingface_model .
```

If the repository already exists, skip the `hf repos create` command. The upload includes the custom model code needed by `trust_remote_code=True`.
