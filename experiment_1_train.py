import torch
from torch.optim import AdamW
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)


# 1. Load dataset
dataset = load_dataset("cornell-movie-review-data/rotten_tomatoes")

print(dataset)

# 2. Load tokenizer
MODEL_NAME = "distilbert/distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

# Freeze all parameters
for parameter in model.parameters():
    parameter.requires_grad = False

# Unfreeze classification head
for parameter in model.pre_classifier.parameters():
    parameter.requires_grad = True

for parameter in model.classifier.parameters():
    parameter.requires_grad = True


# 3. Display a sample
print("\nSample review:")
print(dataset["train"][0])

# 4. Tokenize the review
sample = tokenizer(
    dataset["train"][0]["text"],
    truncation=True,
    padding="max_length",
    max_length=128
)

print("\nTokenized output:")
print(sample)


# Inspect tokenization
print("\nOriginal text:")
print(dataset["train"][0]["text"])

# Convert IDs back into tokens
tokens = tokenizer.convert_ids_to_tokens(
    sample["input_ids"]
)

print("\nTokens:")
print(tokens)

# Print token IDs and attention masks together
print("\nToken inspection:")

for token, token_id, mask in zip(
    tokens,
    sample["input_ids"],
    sample["attention_mask"]
):
    print(
        f"Token: {token:15} "
        f"ID: {token_id:5} "
        f"Attention: {mask}"
    )

def tokenize_function(examples):
    '''This function is for tokenizing the entire dataset.'''
    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )


tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True
)

# Preparing labels and converting to Pytorch tensors
tokenized_dataset = tokenized_dataset.rename_column(
    "label",
    "labels"
)

tokenized_dataset.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "labels"]
)

# Creating DataLoaders for training, validation, and testing
from torch.utils.data import DataLoader

train_loader = DataLoader(
    tokenized_dataset["train"],
    batch_size=16,
    shuffle=True
)

validation_loader = DataLoader(
    tokenized_dataset["validation"],
    batch_size=16,
    shuffle=False
)

test_loader = DataLoader(
    tokenized_dataset["test"],
    batch_size=16,
    shuffle=False
)

# Verifying the DataLoader
batch = next(iter(train_loader))

print("Input IDs shape:", batch["input_ids"].shape)
print("Attention mask shape:", batch["attention_mask"].shape)
print("Labels shape:", batch["labels"].shape)

print("\nFirst review labels:")
print(batch["labels"])


# Training the model

# Preparing the model
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model.to(device)

optimizer = AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=2e-5
)

# Writing the training loop


EPOCHS = 3

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    progress_bar = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{EPOCHS}"
    )

    for batch in progress_bar:

        # Move batch to GPU
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        # Calculate loss
        loss = outputs.loss

        # Backpropagation
        loss.backward()

        # Update trainable parameters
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


# Model Evaluations
def evaluate_model(model, data_loader, device):

    # Set model to evaluation mode
    model.eval()

    all_predictions = []
    all_labels = []

    # Disable gradient calculations
    with torch.no_grad():

        for batch in data_loader:

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # Forward pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            # Get predicted class
            predictions = torch.argmax(
                outputs.logits,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.cpu().tolist()
            )

    # Calculate metrics
    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    print("\nEvaluation Results")
    print("------------------")

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            all_labels,
            all_predictions,
            target_names=["Negative", "Positive"],
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print(
        confusion_matrix(
            all_labels,
            all_predictions
        )
    )

    return accuracy, precision, recall, f1

# Evaluation on the validation set
validation_results = evaluate_model(
    model,
    validation_loader,
    device
)