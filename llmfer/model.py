from dataclasses import dataclass

import torch.nn.functional as F

import torch
from torch import nn

#The sizes of SmolLM2-135M
@dataclass
class ModelConfig:
    vocab_size: int = 49152
    hidden_size: int = 576
    intermediate_size: int = 1536
    num_layers: int = 30
    num_heads: int = 9
    num_kv_heads: int = 3
    norm_eps: float = 1e-5
    rope_theta: float = 100000.0
    max_positions: int = 8192


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x):
        mean_square = (x * x).mean(dim=-1, keepdim=True)
        x = x / torch.sqrt(mean_square + self.eps)

        return x * self.weight

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        hidden = gate * up
        return self.down_proj(hidden)

def build_rope(config,  max_positions):
    head_dim = config.hidden_size // config.num_heads
    steps = torch.arange(0, head_dim, 2).float()
    speeds = 1.0 / (config.rope_theta ** (steps / head_dim))
    positions = torch.arange(max_positions).float()
    angles = torch.outer(positions, speeds)

    return torch.cos(angles), torch.sin(angles)

def apply_rope(x, cos, sin):
    half = x.shape[-1] // 2
    a = x[..., :half]
    b = x[..., half:]

    new_a = a * cos - b * sin
    new_b = b * cos + a * sin

    return torch.cat([new_a, new_b], dim=-1)

def attend(q, k, v):
    head_dim = q.shape[-1]
    seq_len = q.shape[-2]

    scores = q @ k.transpose(-2, -1)
    scores /= head_dim ** 0.5

    allowed = torch.tril(torch.ones(seq_len, seq_len, device=q.device))
    scores = scores.masked_fill(allowed == 0, float("-inf"))

    weights = torch.softmax(scores, dim=-1)
    return weights @ v

class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.hidden_size // config.num_heads

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

    def forward(self, x, cos, sin, cache=None):
        batch, seq_len, hidden_size = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(batch, seq_len, self.num_heads, self.head_dim)
        k = k.view(batch, seq_len, self.num_kv_heads, self.head_dim)
        v = v.view(batch, seq_len, self.num_kv_heads, self.head_dim)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        start = 0
        if cache is not None:
            start = cache.length()

        q = apply_rope(q, cos[start:start + seq_len], sin[start:start + seq_len])
        k = apply_rope(k, cos[start:start + seq_len], sin[start:start + seq_len])

        if cache is not None:
            k, v = cache.update(k, v)

        group_size = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(group_size, dim=1)
        v = v.repeat_interleave(group_size, dim=1)

        out = attend(q, k, v)

        out = out.transpose(1, 2)
        out = out.reshape(batch, seq_len, hidden_size)

        return self.o_proj(out)

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.norm_eps)
        self.self_attn = Attention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.norm_eps)
        self.mlp = MLP(config)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache)
        x = x + self.mlp(self.post_attention_layernorm(x))

        return x

class Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Block(config) for _ in range(config.num_layers)])
        self.norm = RMSNorm(config.hidden_size, config.norm_eps)

        cos, sin = build_rope(config, config.max_positions)
        self.register_buffer('cos', cos, persistent=False)
        self.register_buffer('sin', sin, persistent=False)

    def forward(self, token_ids, caches=None):
        x = self.embed_tokens(token_ids)

        for i, layer in enumerate(self.layers):
            cache = None
            if caches is not None:
                cache = caches[i]

            x = layer(x, self.cos, self.sin, cache)

        x = self.norm(x)
        return x @ self.embed_tokens.weight.T


if __name__ == '__main__':
    config = ModelConfig()
    model = Model(config)

    token_ids = torch.tensor([[1, 2, 3, 4, 5]])
    scores = model(token_ids)
    print("shape:", scores.shape)

    total = sum(p.numel() for p in model.parameters())
    print("parameters:", total)



