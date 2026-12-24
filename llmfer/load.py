import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoTokenizer

from llmfer.model import Model, ModelConfig

MODEL_NAME = "HuggingFaceTB/SmolLM2-135M"

def load_model():
    path = hf_hub_download(MODEL_NAME, "model.safetensors")
    weights = load_file(path)

    renamed = {}

    for name, tensor in weights.items():
        new_name = name.removeprefix("model.")
        renamed[new_name] = tensor

    model = Model(ModelConfig())
    model.load_state_dict(renamed)

    return model

if __name__ == '__main__':
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = load_model()

    token_ids = tokenizer("The capital of France is", return_tensors="pt").input_ids
    with torch.no_grad():
        scores = model(token_ids)

    next_id = torch.argmax(scores[0, -1]).item()
    print("next token:", next_id, tokenizer.decode([next_id]))