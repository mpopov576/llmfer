import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "HuggingFaceTB/SmolLM2-135M"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)

prompt = "The capital of France is"
token_ids = tokenizer(prompt, return_tensors="pt").input_ids
print("prompt tokens:", token_ids)

with torch.no_grad():
    for step in range(25):
        logits = model(input_ids=token_ids, use_cache=False).logits
        next_id = torch.argmax(logits[0, -1]).item()
        next_token = torch.tensor([[next_id]])
        token_ids = torch.cat([token_ids, next_token], dim=1)


print("all tokens:", token_ids[0].tolist())
print("text:", tokenizer.decode(token_ids[0]))