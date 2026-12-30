import torch
from llmfer.cache import LayerCache

from llmfer.generate import generate, generate_cached
from llmfer.model import Model, ModelConfig


def make_tiny_model():
    config = ModelConfig(
        vocab_size=100,
        hidden_size=64,
        intermediate_size=128,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        max_positions=64,
    )
    torch.manual_seed(0)
    return Model(config)


def test_cache_gives_same_tokens():
    model = make_tiny_model()
    prompt = torch.tensor([[1, 2, 3, 4, 5]])

    normal = generate(model, prompt, max_new_tokens=10)
    cached = generate_cached(model, prompt, max_new_tokens=10)

    assert torch.equal(normal, cached)

def test_cache_gives_same_scores():
    model = make_tiny_model()
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
    caches = [LayerCache() for _ in model.layers]

    with torch.no_grad():
        normal_scores = model(tokens)
        model(tokens[:, :5], caches)
        cached_scores = model(tokens[:, 5:], caches)

    assert torch.allclose(normal_scores[0, -1], cached_scores[0, -1], atol=1e-4)