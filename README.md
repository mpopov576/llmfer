# llmfer

A small LLM inference engine I'm building step by step to understand
how LLM serving works.

It currently runs SmolLM2-135M with the model written in plain PyTorch:
RMSNorm, RoPE, grouped-query attention and the MLP. Text is generated
greedily, with a KV cache.

## Run it

    python -m llmfer.generate

This generates text with and without the KV cache and checks that both
give the same tokens.

## KV cache
Each layer saves the keys and values of the tokens it has already seen,
so after the prompt only the newest token goes through the model.

For a 5-token prompt and 25 new tokens, the model processes 29 tokens
instead of 425.

## Correctness
- The logits are compared with the official Hugging Face model in float32.
  Biggest difference on a 5-token test prompt: 0.00017.
- Greedy generation gives the same 25 tokens as the official model.
- Generation with the KV cache gives the same tokens as without it.

To compare the logits:

    python compare.py


