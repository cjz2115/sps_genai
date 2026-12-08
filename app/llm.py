import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
device = "cpu"  # MPS crashed on this Mac before, so use CPU only


def format_prompt(text):
    return "Question: " + text.strip() + "\nAnswer:"


def load_model(folder_name):
    path = os.path.join(MODEL_DIR, folder_name)
    tokenizer = AutoTokenizer.from_pretrained(path)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32)
    model.to(device)
    model.eval()
    return tokenizer, model


def generate_answer(tokenizer, model, start_word, length):
    inputs = tokenizer(format_prompt(start_word), return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            do_sample=True,
            top_k=50,
            max_new_tokens=length,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = out[0][inputs.input_ids.shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
