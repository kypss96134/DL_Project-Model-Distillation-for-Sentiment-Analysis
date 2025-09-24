# -*- coding: utf-8 -*-

# Importing necessary libraries
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    logging,
)
import evaluate
from collections import Counter

# Set logging level to warning to avoid excessive logs
logging.set_verbosity_warning()

# Use GPU if available, otherwise fallback to CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define constants for model and output directory
MODEL_NAME = "bert-base-uncased"
OUTPUT_DIR = "./teacher_sent140"

# Load the Sentiment140 dataset
raw_dataset = load_dataset("sentiment140")

# Filter dataset to only include positive (4) and negative (0) sentiment labels
raw_dataset = raw_dataset.filter(lambda x: x["sentiment"] in [0, 4])

# Print the columns of the training data and the first 3 examples
print(raw_dataset["train"].column_names)
for i in range(3):
    print(raw_dataset["train"][i])

# Check the class distribution in the training data
print(Counter(raw_dataset["train"]["sentiment"]))

# Load the pre-trained tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Define a function to preprocess and tokenize the text data
def preprocess(examples):
    return tokenizer(examples["text"], truncation=True)

# Tokenize the entire dataset and remove unnecessary columns
tokenized_dataset = raw_dataset.map(
    preprocess, batched=True,
    remove_columns=["date", "query", "user", "text"]
)

# Define a function to remap the sentiment labels (0 -> 0, 4 -> 1)
def remap_labels(examples):
    mapping = {0: 0, 4: 1}
    return {"label": mapping[examples["sentiment"]]}

# Apply the label remapping to the tokenized dataset
tokenized_dataset = tokenized_dataset.map(remap_labels, remove_columns=["sentiment"])

# Print the distribution of the new labels (after mapping)
print("After mapping training dataset labels:", Counter(tokenized_dataset["train"]["label"]))
print("After mapping testing dataset labels:", Counter(tokenized_dataset["test"]["label"]))

# Select a subset of 10,000 samples from the training data and shuffle the test data
train_dataset = tokenized_dataset["train"].shuffle(seed=42).select(range(10000))
eval_dataset = tokenized_dataset["test"].shuffle(seed=42)

# Initialize a data collator to pad batches dynamically during training
collator = DataCollatorWithPadding(tokenizer)

# Load the pre-trained teacher model (BERT for sequence classification)
teacher_model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=2
).to(device)

# Load the accuracy metric for evaluation
metric = evaluate.load("accuracy")

# Define a function to compute accuracy during evaluation
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(-1)  # Get predicted labels
    return metric.compute(predictions=preds, references=labels)

# Set up training arguments for the Trainer
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,               # Output directory to save model checkpoints
    per_device_train_batch_size=8,        # Batch size for training
    per_device_eval_batch_size=8,         # Batch size for evaluation
    evaluation_strategy="epoch",          # Evaluate at the end of each epoch
    save_strategy="epoch",                # Save model at the end of each epoch
    learning_rate=5e-6,                   # Learning rate for optimization
    num_train_epochs=40,                  # Number of training epochs
    load_best_model_at_end=True,          # Load the best model based on evaluation metric
    metric_for_best_model="accuracy",    # Use accuracy to determine the best model
    report_to="none",                     # Don't report to any dashboard (like TensorBoard)
    fp16=False,                           # Disable mixed precision (for compatibility)
)

# Initialize the Trainer with the model, training arguments, and datasets
trainer = Trainer(
    model=teacher_model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=collator,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

# Start training the model
trainer.train()

# Save the trained model and tokenizer
trainer.save_model(f"{OUTPUT_DIR}/final_teacher")
tokenizer.save_pretrained(f"{OUTPUT_DIR}/final_teacher")

# Print a message indicating that training is complete and where the model is saved
print("Training complete! Model saved to:", f"{OUTPUT_DIR}/final_teacher")
