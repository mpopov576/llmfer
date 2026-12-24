import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmfer.load import load_model, MODEL_NAME

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
token_ids = tokenizer("The capital of France is", return_tensors="pt").input_ids

official = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
mine = load_model()


with torch.no_grad():
    official_logits = official(token_ids).logits
    my_logits = mine(token_ids)

difference = (official_logits - my_logits).abs().max().item()
print("shapes:", official_logits.shape, my_logits.shape)
print("biggest difference:", difference)