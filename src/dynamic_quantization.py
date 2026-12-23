import os
import torch
from transformers import(AutoModelForSequenceClassification, AutoTokenizer)

model_name=( "distilbert/"
    "distilbert-base-uncased-finetuned-sst-2-english"
)

os.makedirs("models/original", exist_ok=True)
os.makedirs("models/dynamic_int8", exist_ok=True)

tokenizer=AutoTokenizer.from_pretrained(model_name)
model=AutoModelForSequenceClassification.from_pretrained(model_name)
model.eval()

quantized_model=torch.ao.quantization.quantize_dynamic(model,{torch.nn.Linear},dtype=torch.qint8)
quantized_model.eval()

torch.save(
    model.state_dict(),
    "models/original/model.pth"
)

torch.save(
    quantized_model.state_dict(),
    "models/dynamic_int8/model.pth"
)

model.to("cpu")

text="Artificial Intelligence is changing technology"

inputs=tokenizer(text,return_tensors="pt")

with torch.inference_mode():
    original_output=model(**inputs)
    quantized_output=quantized_model(**inputs)

print("Original logits:")
print(original_output.logits)

print("Quantized logits:")
print(quantized_output.logits)

print("Original predictions:")
print(model.config.id2label[original_output.logits.argmax(dim=-1).item()])

print("Quantized prediction:")
print(model.config.id2label[quantized_output.logits.argmax(dim=-1).item()])
