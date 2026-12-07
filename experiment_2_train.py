import torch
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from evaluation import evaluate_model
from data_preparation import train_loader, validation_loader

MODEL_NAME = "distilbert/distilbert-base-uncased"

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model.to(device)
print(device)

# Unlike in the experiment_1_train.py, we are not freezing the parameters here. We are training the entire model.
total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Total parameters:", total_params)
print("Trainable parameters:", trainable_params)

print(
    "Trainable percentage:",
    round(trainable_params / total_params * 100, 2),
    "%"
)

optimizer = AdamW(
    model.parameters(),
    lr=2e-5
)


# Same Training Loop as in experiment_1_train.py
from tqdm import tqdm

EPOCHS = 3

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


validation_results = evaluate_model(
    model,
    validation_loader,
    device
)