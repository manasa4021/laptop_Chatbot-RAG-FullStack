from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer
import requests

model = AutoModelForCausalLM.from_pretrained("vikhyatk/moondream2", trust_remote_code=True, torch_dtype="auto")

tokenizer = AutoTokenizer.from_pretrained(
    "vikhyatk/moondream2",
    trust_remote_code=True
)

# Attach tokenizer to model for easier access
model.tokenizer = tokenizer