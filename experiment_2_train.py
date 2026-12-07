import torch
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW

MODEL_NAME = "distilbert/distilbert-base-uncased"

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model.to(device)
