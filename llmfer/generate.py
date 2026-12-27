import torch
from transformers import AutoTokenizer

from llmfer.load import load_model, MODEL_NAME
from llmfer.cache import LayerCache
from llmfer.sampling import sample

def generate(model, token_ids, max_new_tokens):
    with torch.no_grad():
        for step in range(max_new_tokens):
            scores = model(token_ids)
            next_id = torch.argmax(scores[0, -1]).item()
            next_token = torch.tensor([[next_id]])
            token_ids = torch.cat((token_ids, next_token), dim=1)

    return token_ids

def generate_cached(model, token_ids, max_new_tokens, temperature=0, top_k=0, top_p=1.0):
    caches = [LayerCache() for _ in model.layers]
    new_tokens = token_ids

    with torch.no_grad():
        for step in range(max_new_tokens):
            scores = model(new_tokens, caches)
            next_id = sample(scores[0, -1], temperature, top_k, top_p)
            next_token = torch.tensor([[next_id]])
            token_ids = torch.cat((token_ids, next_token), dim=1)
            new_tokens = next_token

    return token_ids


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = load_model()

    token_ids = tokenizer("The capital of France is", return_tensors="pt").input_ids
    normal = generate(model, token_ids, max_new_tokens=25)
    cached = generate_cached(model, token_ids, max_new_tokens=25)
    sampled = generate_cached(model, token_ids, max_new_tokens=25, temperature=0.8, top_k=50, top_p=0.9)
    print("sampled:", tokenizer.decode(sampled[0]))
    print("normal:", normal[0].tolist())
    print("cached:", cached[0].tolist())
    print("same:", torch.equal(normal, cached))