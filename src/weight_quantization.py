import torch

from transformers import (AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig)

model_name = "facebook/opt-125m"
quantization_config = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=quantization_config,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_name)

model.eval()

prompt = "Artificial intelligence is"

inputs = tokenizer(
    prompt,
    return_tensors="pt"
).to(model.device)

with torch.inference_mode():

    output = model.generate(
        **inputs,
        max_new_tokens=40,
        do_sample=False
    )

print(
    tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )
)
