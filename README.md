# llmfer

A small LLM inference engine I'm building step by step to understand
how LLM serving works.

It currently runs SmolLM2-135M with the model written in plain PyTorch:
RMSNorm, RoPE, grouped-query attention and the MLP.

## Correctness
The logits are compared with the official Hugging Face model in float32.
Biggest difference on a 5-token test prompt: 0.00017.

    python compare.py

## Roadmap
- [x] Model and pretrained weights
- [ ] Text generation
- [ ] KV cache
- [ ] Sampling
- [ ] Server
- [ ] GPU speed work (C++/CUDA)

