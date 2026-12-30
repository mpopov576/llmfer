import torch

from llmfer.sampling import sample

SCORES = torch.tensor([1.0, 5.0, 4.0, 3.0])


def test_temperature_zero_picks_best():
    assert sample(SCORES, temperature=0) == 1


def test_top_k_blocks_bad_tokens():
    for i in range(200):
        assert sample(SCORES, top_k=2) in [1, 2]


def test_top_p_blocks_bad_tokens():
    for i in range(200):
        assert sample(SCORES, top_p=0.1) == 1


def test_default_settings_allow_every_token():
    picked = set()
    for i in range(2000):
        picked.add(sample(SCORES))
    assert picked == {0, 1, 2, 3}