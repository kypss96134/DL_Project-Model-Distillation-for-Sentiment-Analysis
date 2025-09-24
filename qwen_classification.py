import torch
import time
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Define the path to the pre-trained model (replace with your own model path)
model_path = "Qwen/Qwen2.5-1.5B"  # Change to the path of your model

# Load the tokenizer and model from the pre-trained model path
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

# Set the pad_token if not set by the tokenizer (use eos_token as padding token if necessary)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load the model for sequence classification
# Use CUDA (GPU) for model inference, if available
model = AutoModelForSequenceClassification.from_pretrained(model_path, device_map="cuda").eval()

# Load the Sentiment140 dataset
raw_ds = load_dataset("sentiment140")

# Filter the dataset to include only positive (sentiment=4) and negative (sentiment=0) examples
raw_ds = raw_ds.filter(lambda x: x["sentiment"] in [0, 4])

# Function to preprocess each example (tokenize and label the data)
def preprocess(example):
    # Tokenize the text, ensuring it's padded and truncated to a maximum length
    tokenized = tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",  # Pad to a fixed length of 128 tokens
        max_length=128
    )
    
    # Assign a label: 1 for positive sentiment (sentiment == 4) and 0 for negative sentiment (sentiment == 0)
    tokenized["label"] = 1 if example["sentiment"] == 4 else 0
    return tokenized

# Apply the preprocessing function to the dataset and remove unnecessary columns
tokenized_ds = raw_ds.map(preprocess, remove_columns=["date", "query", "user", "text", "sentiment"])

# Select a subset of 10,000 samples from the training dataset for testing
test_ds = tokenized_ds["train"].shuffle(seed=32).select(range(10000))

# Initialize a variable to count correct predictions
correct = 0

# Record the start time to calculate inference time
start_time = time.time()

# Loop over each sample in the test dataset to make predictions
for i in range(len(test_ds)):
    # Get the input IDs and attention mask for the current sample
    input_ids = torch.tensor(test_ds[i]["input_ids"]).unsqueeze(0).to(model.device)
    attention_mask = torch.tensor(test_ds[i]["attention_mask"]).unsqueeze(0).to(model.device)
    true_label = test_ds[i]["label"]

    # Perform inference without calculating gradients (for faster computation)
    with torch.no_grad():
        # Pass the input through the model to get the logits (raw predictions)
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        
        # Get the predicted label (0 or 1) by selecting the index of the highest logit
        predicted_label = torch.argmax(logits, dim=-1).item()

    # Check if the prediction matches the true label and increment the correct count
    if predicted_label == true_label:
        correct += 1

    # Print the current sample's ground truth and predicted label
    print(f"[{i+1}/{len(test_ds)}]  GT: {true_label}  Pred: {predicted_label}")

# Record the end time to calculate the total inference time
end_time = time.time()

# Calculate the total time and average time per sample
total_time = end_time - start_time
avg_time = total_time / len(test_ds)

# Print the accuracy and timing results
print(f"Accuracy: {correct / len(test_ds):.2%}")
print(f"Total inference time: {total_time:.2f} seconds")
print(f"Avg. time per sample: {avg_time * 1000:.2f} ms")
