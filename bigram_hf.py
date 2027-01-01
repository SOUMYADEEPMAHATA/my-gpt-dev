import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, PretrainedConfig, PreTrainedModel, PreTrainedTokenizer
from transformers.modeling_outputs import CausalLMOutput


class BigramConfig(PretrainedConfig):
    model_type = 'char-gpt'

    def __init__(
        self,
        vocab_size=0,
        block_size=256,
        n_embd=384,
        n_head=6,
        n_layer=6,
        dropout=0.2,
        **kwargs,
    ):
        kwargs.setdefault('bos_token_id', 0)
        kwargs.setdefault('pad_token_id', 0)
        kwargs.setdefault('is_decoder', True)
        kwargs.setdefault('tie_word_embeddings', False)
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.max_position_embeddings = block_size
        self.n_embd = n_embd
        self.n_head = n_head
        self.n_layer = n_layer
        self.dropout = dropout
        self.use_cache = False


class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer(
            'causal_mask',
            torch.tril(torch.ones(block_size, block_size, dtype=torch.bool)),
        )
        self.dropout = nn.Dropout(dropout)
        self.scale = head_size ** -0.5

    def forward(self, x):
        _, time_steps, _ = x.shape
        keys = self.key(x)
        queries = self.query(x)
        weights = queries @ keys.transpose(-2, -1) * self.scale
        weights = weights.masked_fill(~self.causal_mask[:time_steps, :time_steps], float('-inf'))
        weights = self.dropout(F.softmax(weights, dim=-1))
        return weights @ self.value(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        if n_embd % n_head:
            raise ValueError('n_embd must be divisible by n_head')
        head_size = n_embd // n_head
        self.heads = nn.ModuleList([
            Head(n_embd, head_size, block_size, dropout) for _ in range(n_head)
        ])
        self.proj = nn.Linear(head_size * n_head, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([head(x) for head in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.sa = MultiHeadAttention(
            config.n_embd,
            config.n_head,
            config.block_size,
            config.dropout,
        )
        self.ffwd = FeedForward(config.n_embd, config.dropout)
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        return x + self.ffwd(self.ln2(x))


class BigramLanguageModel(PreTrainedModel, GenerationMixin):
    config_class = BigramConfig
    main_input_name = 'input_ids'
    _supports_cache_class = False

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding_table = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding_table = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)
        self.post_init()

    def forward(self, input_ids, labels=None, **kwargs):
        _, time_steps = input_ids.shape
        if time_steps > self.config.block_size:
            raise ValueError(f'input length {time_steps} exceeds block_size {self.config.block_size}')
        positions = torch.arange(time_steps, device=input_ids.device)
        x = self.token_embedding_table(input_ids) + self.position_embedding_table(positions)
        logits = self.lm_head(self.blocks(x))

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                labels.reshape(-1),
            )
        return CausalLMOutput(loss=loss, logits=logits)

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        return {'input_ids': input_ids[:, -self.config.block_size:]}


class CharTokenizer(PreTrainedTokenizer):
    vocab_files_names = {'vocab_file': 'vocab.json'}
    model_input_names = ['input_ids']

    def __init__(self, vocab_file=None, vocab=None, **kwargs):
        if vocab_file is not None:
            with open(vocab_file, encoding='utf-8') as file:
                vocab = json.load(file)
        if not vocab:
            raise ValueError('a non-empty character vocabulary is required')

        self.char_to_id = {str(char): int(token_id) for char, token_id in vocab.items()}
        self.id_to_char = {token_id: char for char, token_id in self.char_to_id.items()}
        unknown_token = self.id_to_char[min(self.id_to_char)]
        kwargs.setdefault('unk_token', unknown_token)
        super().__init__(**kwargs)

    @property
    def vocab_size(self):
        return len(self.char_to_id)

    def get_vocab(self):
        return dict(self.char_to_id)

    def _tokenize(self, text, **kwargs):
        return list(text)

    def _convert_token_to_id(self, token):
        return self.char_to_id.get(token, self.unk_token_id)

    def _convert_id_to_token(self, index):
        return self.id_to_char.get(index, self.unk_token)

    def convert_tokens_to_string(self, tokens):
        return ''.join(tokens)

    def save_vocabulary(self, save_directory, filename_prefix=None):
        path = Path(save_directory) / f'{filename_prefix + "-" if filename_prefix else ""}vocab.json'
        with path.open('w', encoding='utf-8') as file:
            json.dump(self.char_to_id, file, ensure_ascii=False, indent=2)
            file.write('\n')
        return (str(path),)


BigramConfig.register_for_auto_class()
BigramLanguageModel.register_for_auto_class('AutoModelForCausalLM')
CharTokenizer.register_for_auto_class('AutoTokenizer')
