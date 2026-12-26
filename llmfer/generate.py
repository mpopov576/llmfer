import torch
from transformers import AutoTokenizer

from llmfer.load import load_model, MODEL_NAME

def generate(model, token_ids, max_new_tokens):
    with torch.no_grad():
        for step in range(max_new_tokens):
            scores = model(token_ids)
            next_id = torch.argmax(scores[0, -1]).item()
            next_token = torch.tensor([[next_id]])
            token_ids = torch.cat((token_ids, next_token), dim=1)

    return token_ids


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = load_model()

    token_ids = tokenizer("The capital of France is", return_tensors="pt").input_ids
    result = generate(model, token_ids, max_new_tokens=25)
    print("all tokens:", result[0].tolist())
    print("text:", tokenizer.decode(result[0]))