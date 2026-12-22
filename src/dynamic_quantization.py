import torch
from transformers import(AutoModelForSequenceClassification, AutoTokenizer)

model_name=( "distilbert/"
    "distilbert-base-uncased-finetuned-sst-2-english"
)

tokenizer=AutoTokenizer.from_pretrained(model_name)
model=AutoModelForSequenceClassification.from_pretrained(model_name)
model.eval()

model.to("cpu")

quantized_model=torch.ao.quantization.quantize_dynamic(model,{torch.nn.Linear},dtype=torch.qint8)
quantized_model.eval()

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
print(model.onfig.id2label[quantized_output.logits.argmax(dim=-1).item()])
