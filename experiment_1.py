
import torch
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW

# Loading the pretrained model
MODEL_NAME = "distilbert/distilbert-base-uncased"

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

# Selecting the computing device ("CPU" or "GPU")
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model.to(device)

print("Device:", device)

# Freezing all parameters
for parameter in model.parameters():
    parameter.requires_grad = False

# Unfreeze/Selecting the classification head of DistilBERT (pre_classifier and classifier) for training
for parameter in model.pre_classifier.parameters():
    parameter.requires_grad = True

for parameter in model.classifier.parameters():
    parameter.requires_grad = True

# Counting parameters
total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("\nTotal parameters:", total_params)
print("Trainable parameters:", trainable_params)

print(
    "Trainable percentage:",
    round(trainable_params / total_params * 100, 2),
    "%"
)

# Displaying the trainable layers
print("\nTrainable layers:")

for name, parameter in model.named_parameters():
    if parameter.requires_grad:
        print(name)

# Creating optimizer
optimizer = AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=2e-5
)

print("\nOptimizer:", optimizer.__class__.__name__)
print("Learning rate:", optimizer.param_groups[0]["lr"])
