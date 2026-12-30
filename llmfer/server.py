from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

from llmfer.generate import generate_cached
from llmfer.load import load_model, MODEL_NAME

app = FastAPI()
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = load_model()

class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)
    max_new_tokens: int = Field(default=50, ge=1, le=500)
    temperature: float = Field(default=0.8, ge=0)
    top_k: int = Field(default=50, ge=0, le=1000)
    top_p: float = Field(default=0.9, gt=0, le=1)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/generate")
def generate_text(request: GenerateRequest):
    token_ids = tokenizer(request.prompt, return_tensors="pt").input_ids
    prompt_length = token_ids.shape[1]

    result = generate_cached(
        model,
        token_ids,
        request.max_new_tokens,
        request.temperature,
        request.top_k,
        request.top_p
    )

    new_text = tokenizer.decode(result[0, prompt_length:])
    return {"text": new_text}