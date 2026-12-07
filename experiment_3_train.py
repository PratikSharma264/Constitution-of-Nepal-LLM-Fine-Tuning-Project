
import time
import torch

from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from tqdm import tqdm

from data_preparation import train_loader, validation_loader
from evaluation import evaluate_model


MODEL_NAME = "distilbert/distilbert-base-uncased"

# First run: CPU
# Second run: change this to "cuda"
DEVICE = "cuda" #"cpu" 

EPOCHS = 3
LEARNING_RATE = 2e-5

# Reproducibility
torch.manual_seed(42)

if DEVICE == "cuda":
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    torch.cuda.manual_seed_all(42)

device = torch.device(DEVICE)

print("Using device:", device)

# Load a fresh pretrained model
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

model.to(device)

# All parameters are trainable
total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Total parameters:", total_params)
print("Trainable parameters:", trainable_params)

# Optimizer
optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

# Training
start_time = time.perf_counter()

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    progress_bar = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{EPOCHS}"
    )

    for batch in progress_bar:

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        progress_bar.set_postfix(
            loss=loss.item()
        )

    average_loss = total_loss / len(train_loader)

    print(
        f"Epoch {epoch + 1} Average Loss: "
        f"{average_loss:.4f}"
    )

# Finish timing
if device.type == "cuda":
    torch.cuda.synchronize()

end_time = time.perf_counter()

training_time = end_time - start_time

print("\nTraining completed.")
print(f"Training time: {training_time:.2f} seconds")

# Evaluation
validation_results = evaluate_model(
    model,
    validation_loader,
    device
)

# GPU memory measurement
if device.type == "cuda":
    peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 3)

    print(
        f"Peak GPU memory: {peak_memory:.2f} GB"
    )
