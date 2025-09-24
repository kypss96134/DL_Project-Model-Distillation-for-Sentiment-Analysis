# Import necessary libraries
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, logging

# Set logging verbosity to warnings to avoid unnecessary logs
logging.set_verbosity_warning()

# Check if GPU is available, otherwise use CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define the path where the trained model is saved
MODEL_PATH = "./student_sent140/checkpoint-12500"  # Change to the path of your model

# Load the tokenizer and model from the saved checkpoint
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(device)
model.eval()  # Set the model to evaluation mode (disables dropout, etc.)

# Set the number of test samples
test_num = 1000

# Load the Sentiment140 dataset
data = load_dataset("sentiment140")

# Shuffle the dataset for randomness in evaluation
data = data.shuffle(seed=2)

# Define a function to make predictions for a given text
def predict(text):
    # Tokenize the input text and prepare it for the model
    inputs = tokenizer(text, padding=True, truncation=True, return_tensors="pt").to(device)
    
    # Perform prediction without tracking gradients (since we are not training)
    with torch.no_grad():
        # Get model output (logits)
        output = model(**inputs)
        logits = output.logits
        # Get predicted label (0 or 1) by finding the index of the maximum logit
        prediction = torch.argmax(logits, dim=-1)
    
    return prediction

# Initialize a variable to count the number of correct predictions
correct = 0

# Iterate over the first 'test_num' samples in the training set to test the model
for i in range(test_num):
    # Get the predicted label for the current text sample
    predicted_label = predict(data['train'][i]['text'])
    
    # Determine the true label (0 for negative, 1 for positive)
    true_label = 0 if data['train'][i]['sentiment'] == 0 else 1
    
    # If the prediction matches the true label, increment the correct count
    if predicted_label[0].item() == true_label:
        correct += 1

# Calculate and print the accuracy of the model
accuracy = correct / test_num
print(f"Model accuracy: {accuracy:.4f}")
