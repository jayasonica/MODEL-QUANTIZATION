import torch
import time
from transformers import(AutoTokenizer,AutoModelForSequenceClassification)

model_name=("distilbert/"
    "distilbert-base-uncased-finetuned-sst-2-english"
)

tokenizer=AutoTokenizer.from_pretrained(model_name)
model=AutoModelForSequenceClassification.from_pretrained(model_name)
model.eval()

text="This AI course is very useful and informative"

inputs=tokenizer(text,return_tensors="pt")
start=time.perf_counter()

with torch.inference_mode():
    outputs=model(**inputs)

end=time.perf_counter()

prediction=torch.argmax(outputs.logits,dim=-1).item()

print("Original prediction:",model.config.id2label[prediction])
import os

os.makedirs("models/original", exist_ok=True)

torch.save(model.state_dict(), "models/original/model.pth")