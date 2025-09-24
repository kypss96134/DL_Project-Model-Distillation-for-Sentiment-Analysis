#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import torch
from torch import nn
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    BertConfig,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    logging,
)
import evaluate

# Set up logging and device (GPU or CPU)
logging.set_verbosity_warning()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Constants
TEACHER_NAME = "./teacher_sent140/checkpoint-30000"  # Path to teacher model checkpoint
NUM_STU_LAYERS = 4  # Number of layers for student model
ALPHA = 0.5  # Weight for cross-entropy vs KL divergence loss
TEMPERATURE = 2.0  # Temperature for distillation
OUTPUT_DIR = "./student_sent140"  # Output directory for student model

# Load dataset
raw_ds = load_dataset("sentiment140")
raw_ds = raw_ds.filter(lambda x: x["sentiment"] in [0, 4])

# Tokenizer setup
tokenizer = AutoTokenizer.from_pretrained(TEACHER_NAME)

# Preprocess dataset
def preprocess(ex):
    return tokenizer(ex["text"], truncation=True)

tokenized = raw_ds.map(preprocess, batched=True, remove_columns=["date", "query", "user", "text"])

# Remap sentiment labels (0 -> 0, 4 -> 1)
def remap_label(examples):
    mapping = {0: 0, 4: 1}
    return {"label": mapping[examples["sentiment"]]}

tokenized = tokenized.map(remap_label, remove_columns=["sentiment"])

# Prepare train and eval datasets
train_ds = tokenized["train"].shuffle(seed=42).select(range(10000)) 
eval_ds  = tokenized["test"].shuffle(seed=42).select(range(300))

# Data collator for padding during batch creation
collator = DataCollatorWithPadding(tokenizer)

# Load the teacher model
teacher = AutoModelForSequenceClassification.from_pretrained(TEACHER_NAME, num_labels=2).to(device)
teacher.eval()  # Set teacher model to evaluation mode

# Build student model from teacher model
def build_student_from_teacher(teacher_model, num_layers: int):
    teacher_cfg = teacher_model.config
    stu_cfg = BertConfig.from_dict(teacher_cfg.to_dict())
    stu_cfg.num_hidden_layers = num_layers
    stu_cfg.num_labels = 2                
    student = AutoModelForSequenceClassification.from_config(stu_cfg)

    # Copy embeddings, pooler, and classifier layers from teacher model
    student.bert.embeddings.load_state_dict(teacher_model.bert.embeddings.state_dict())
    student.bert.pooler.load_state_dict(teacher_model.bert.pooler.state_dict())
    student.classifier.load_state_dict(teacher_model.classifier.state_dict())

    # Select layers to copy from teacher to student
    sel = torch.linspace(0, teacher_cfg.num_hidden_layers-1, num_layers).long()
    for i, idx in enumerate(sel):
        student.bert.encoder.layer[i].load_state_dict(
            teacher_model.bert.encoder.layer[idx.item()].state_dict()
        )
    return student

# Build student model with reduced number of layers
student = build_student_from_teacher(teacher, NUM_STU_LAYERS).to(device)

# Custom trainer for distillation
class DistillTrainer(Trainer):
    def __init__(self, teacher_model: nn.Module, alpha: float, T: float, **kw):
        super().__init__(**kw)
        self.teacher = teacher_model
        self.alpha = alpha
        self.T = T
        self.kl = nn.KLDivLoss(reduction="batchmean")

    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.pop("labels")
        
        # Get teacher model logits
        with torch.no_grad():
            t_logits = self.teacher(**inputs).logits

        # Get student model logits
        outputs = model(**inputs)
        s_logits = outputs.logits
        
        # Compute cross-entropy loss for student
        ce_loss = nn.functional.cross_entropy(s_logits, labels)

        # Apply temperature scaling and compute KL divergence loss
        t_logits /= self.T
        s_logits /= self.T
        kl_loss = self.kl(
            nn.functional.log_softmax(s_logits, dim=-1),
            nn.functional.softmax(t_logits, dim=-1)
        ) * (self.T ** 2)

        # Combined loss: weighted cross-entropy and KL divergence
        loss = self.alpha * ce_loss + (1 - self.alpha) * kl_loss
        return (loss, outputs) if return_outputs else loss

# Setup evaluation metric
metric_acc = evaluate.load("accuracy")
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    return metric_acc.compute(predictions=preds, references=labels)

# Training arguments
args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    learning_rate=5e-6,
    num_train_epochs=40,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    report_to="none",
    fp16=False,
)

# Initialize trainer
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
    compute_metrics=compute_metrics,
)

# Train the student model
trainer.train()

# Save the trained student model and tokenizer
trainer.save_model(f"{OUTPUT_DIR}/final_student")
tokenizer.save_pretrained(f"{OUTPUT_DIR}/final_student")

# Print completion message
print("Training complete, model saved at:", f"{OUTPUT_DIR}/final_student")
