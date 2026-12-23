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


if __name__ == '__main__':
    config = ModelConfig()
    cos, sin = build_rope(config, max_positions=100)

    q = torch.randn(64)
    k = torch.randn(64)

    def score(q_pos, k_pos):
        new_q = apply_rope(q, cos[q_pos], sin[q_pos])
        new_k = apply_rope(k, cos[k_pos], sin[k_pos])
        return (new_q @ new_k).item()

    print("positions 2 and 5:  ", score(2, 5))
    print("positions 10 and 13:", score(10, 13))
    print("positions 2 and 50: ", score(2, 50))



