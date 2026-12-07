
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader

MODEL_NAME = "distilbert/distilbert-base-uncased"

MAX_LENGTH = 128
BATCH_SIZE = 16

# Load dataset
dataset = load_dataset(
    "cornell-movie-review-data/rotten_tomatoes"
)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Tokenize dataset
def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )

tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True
)

# Rename label column for Hugging Face model
tokenized_dataset = tokenized_dataset.rename_column(
    "label",
    "labels"
)

# Convert dataset columns to PyTorch tensors
tokenized_dataset.set_format(
    type="torch",
    columns=[
        "input_ids",
        "attention_mask",
        "labels"
    ]
)

# Create DataLoaders
train_loader = DataLoader(
    tokenized_dataset["train"],
    batch_size=BATCH_SIZE,
    shuffle=True
)

validation_loader = DataLoader(
    tokenized_dataset["validation"],
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    tokenized_dataset["test"],
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Dataset preparation complete.")
print("Training batches:", len(train_loader))
print("Validation batches:", len(validation_loader))
print("Test batches:", len(test_loader))
