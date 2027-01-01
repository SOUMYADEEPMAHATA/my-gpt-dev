# Character GPT

This project trains a small character-level causal language model with PyTorch. The training script can use CUDA when PyTorch detects a CUDA device. It saves the trained model and tokenizer in Hugging Face format.

## Set up

Install Python 3.14 or later and `uv`. Then install the project dependencies:

```bash
uv sync
```

The training script reads `input.txt` from the project directory.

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

Log in, create a model repository, and upload the export directory. Replace the repository ID with your Hugging Face username and model name:

```bash
uv run hf auth login
uv run hf repos create YOUR_USERNAME/your-model-name --private
uv run hf upload YOUR_USERNAME/your-model-name ./huggingface_model .
```

If the repository already exists, skip the `hf repos create` command. The upload includes the custom model code needed by `trust_remote_code=True`.
