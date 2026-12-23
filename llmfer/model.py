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

if __name__ == '__main__':
    config = ModelConfig()
    mlp = MLP(config)

    x = torch.randn(1, 5, config.hidden_size)

    print("input: ", x.shape)
    print("output:", mlp(x).shape)


