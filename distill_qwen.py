#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import torch
from torch import nn
import evaluate
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    logging
)
import matplotlib.pyplot as plt

# Set logging verbosity and device (GPU or CPU)
logging.set_verbosity_warning()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paths and model hyperparameters
TEACHER_MODEL_PATH = "./qwen_lora_seqcls/final"
STUDENT_MODEL_ID = "Qwen/Qwen2.5-0.5B"
OUTPUT_DIR = "./student_qwen0.5b_distilled"
ALPHA = 0  # Cross-entropy loss weight (0 for using only distillation)
TEMPERATURE = 2.0  # Temperature for distillation
NUM_TRAIN = 50000  # Number of training samples

# Label mapping
label2id = {"negative": 0, "positive": 1}
id2label = {0: "negative", 1: "positive"}

# Load dataset and filter for binary sentiment labels
raw_ds = load_dataset("sentiment140")
raw_ds = raw_ds.filter(lambda x: x["sentiment"] in [0, 4])  # Binary classification: negative (0) or positive (4)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Preprocess function: Tokenize text and map sentiment to binary labels
def preprocess(example):
    tokenized = tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )
    tokenized["label"] = 1 if example["sentiment"] == 4 else 0
    return tokenized

# Tokenize the dataset and select a subset for training and evaluation
tokenized_ds = raw_ds.map(preprocess, remove_columns=["date", "query", "user", "text", "sentiment"])
train_ds = tokenized_ds["train"].shuffle(seed=42).select(range(NUM_TRAIN))
eval_ds = tokenized_ds["test"].shuffle(seed=42)

# Data collator for padding the input during batching
collator = DataCollatorWithPadding(tokenizer)

# Load teacher model (pre-trained)
teacher = AutoModelForSequenceClassification.from_pretrained(
    TEACHER_MODEL_PATH,
    trust_remote_code=True
).to(device)
teacher.eval()  # Set teacher model to evaluation mode

# Load student model (pre-trained)
student = AutoModelForSequenceClassification.from_pretrained(
    STUDENT_MODEL_ID,
    num_labels=2,
    trust_remote_code=True
).to(device)

# Distillation Trainer: Custom class to calculate distillation loss
class DistillTrainer(Trainer):
    def __init__(self, teacher_model: nn.Module, alpha: float, T: float, **kw):
        super().__init__(**kw)
        self.teacher = teacher_model
        self.alpha = alpha
        self.T = T
        self.kl = nn.KLDivLoss(reduction="batchmean")

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        
        # Teacher model's logits (no gradient calculation)
        with torch.no_grad():
            t_logits = self.teacher(**inputs).logits

        # Student model's logits
        outputs = model(**inputs)
        s_logits = outputs.logits
        
        # Cross-entropy loss for the student model
        ce_loss = nn.functional.cross_entropy(s_logits, labels)

        # Distillation loss (KL Divergence)
        t_logits /= self.T  # Apply temperature scaling
        s_logits /= self.T
        kl_loss = self.kl(
            nn.functional.log_softmax(s_logits, dim=-1),
            nn.functional.softmax(t_logits, dim=-1)
        ) * (self.T ** 2)

        # Total loss: weighted combination of CE and KL losses
        loss = self.alpha * ce_loss + (1 - self.alpha) * kl_loss
        return (loss, outputs) if return_outputs else loss

# Accuracy metric for evaluation
metric_acc = evaluate.load("accuracy")
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    return metric_acc.compute(predictions=preds, references=labels)

# Training arguments
args = TrainingArguments(
    output_dir=OUTPUT_DIR,  # Output directory
    per_device_train_batch_size=1,  # Batch size for training
    per_device_eval_batch_size=1,   # Batch size for evaluation
    learning_rate=2e-5,  # Learning rate
    eval_steps=100,      # Evaluate every 100 steps
    save_steps=100,      # Save every 100 steps
    max_steps=10000,     # Maximum training steps
    fp16=True,           # Use mixed precision for faster training (if supported)
    logging_dir=f"{OUTPUT_DIR}/logs",  # Directory for logs
    report_to="none"     # Disable reporting to external platforms (e.g., TensorBoard)
)

# Initialize the trainer
trainer = DistillTrainer(
    model=student,
    teacher_model=teacher,
    alpha=ALPHA,
    T=TEMPERATURE,
    args=args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    data_collator=collator,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics
)

# Start the training process
trainer.train()

# Extract logs for plotting
log_history = trainer.state.log_history
train_loss, eval_loss, eval_acc, epochs = [], [], [], []

for log in log_history:
    if 'loss' in log and 'epoch' in log:
        train_loss.append(log['loss'])
        epochs.append(log['epoch'])
    if 'eval_loss' in log:
        eval_loss.append(log['eval_loss'])
    if 'eval_accuracy' in log:
        eval_acc.append(log['eval_accuracy'])

# Plot training loss over epochs
plt.figure()
plt.plot(epochs[:len(train_loss)], train_loss, label='Train Loss')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss")
plt.legend()
plt.grid(True)
plt.savefig(f"{OUTPUT_DIR}/loss_curve.png")

# Plot evaluation accuracy over epochs
plt.figure()
plt.plot(epochs[:len(eval_acc)], eval_acc, label='Eval Accuracy', color='green')
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Evaluation Accuracy")
plt.legend()
plt.grid(True)
plt.savefig(f"{OUTPUT_DIR}/accuracy_curve.png")

# Save the final student model and tokenizer
trainer.save_model(f"{OUTPUT_DIR}/final_student_onlyce")
tokenizer.save_pretrained(f"{OUTPUT_DIR}/final_student_onlyce")

# Output the final saved model path
print(f"Save Model: {OUTPUT_DIR}")
