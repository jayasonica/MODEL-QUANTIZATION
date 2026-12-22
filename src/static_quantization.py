
import torch
import torch.nn as nn

class SimpleModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.quant = torch.ao.quantization.QuantStub()
        self.fc1 = nn.Linear(10, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, 2)
        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.dequant(x)
        return x


model = SimpleModel()
model.eval()

supported = torch.backends.quantized.supported_engines

backend = next(
    (
        name for name in ["x86", "fbgemm", "qnnpack", "onednn"]
        if name in supported
    ),
    None
)

if backend is None:
    raise RuntimeError("No supported quantization backend found.")

torch.backends.quantized.engine = backend

print("Selected backend:", backend)
torch.backends.quantized.engine = backend

model.qconfig = torch.ao.quantization.get_default_qconfig(backend)

prepared_model = torch.ao.quantization.prepare(
    model,
    inplace=False
)

for _ in range(100):
    sample = torch.randn(1, 10)
    with torch.inference_mode():
        prepared_model(sample)

quantized_model = torch.ao.quantization.convert(
    prepared_model,
    inplace=False
)

test_input = torch.randn(1, 10)

with torch.inference_mode():
    output = quantized_model(test_input)

print("Quantized Output:")
print(output)
print("\nQuantized Model:")
print(quantized_model)

print("\nFC1 Weight Type:")
print(quantized_model.fc1.weight().dtype)

print("\nFC2 Weight Type:")
print(quantized_model.fc2.weight().dtype)

print("\nOutput Type:")
print(output.dtype)