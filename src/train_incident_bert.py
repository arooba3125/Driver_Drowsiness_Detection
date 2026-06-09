# Import os for creating output directories and joining paths
import os
# Import pandas for loading CSV/XLSX incident datasets and saving label_map.json
import pandas as pd
# Import train_test_split for stratified 80/20 train/validation split
from sklearn.model_selection import train_test_split
# Import LabelEncoder to convert string class names to integer ids for the model
from sklearn.preprocessing import LabelEncoder

# Import PyTorch (required backend for Hugging Face Trainer in this script)
import torch
# Import Hugging Face Dataset for tokenized train/val sets
from datasets import Dataset
# Import transformers training stack: tokenizer, model, Trainer, TrainingArguments
from transformers import (
    AutoTokenizer,  # Loads DistilBERT word-piece tokenizer
    AutoModelForSequenceClassification,  # Sequence classification head on top of encoder
    TrainingArguments,  # Hyperparameters and checkpoint policy
    Trainer  # High-level training/eval loop
)
# Import Hugging Face evaluate library for accuracy and F1 during validation
import evaluate


# Base pretrained DistilBERT checkpoint to fine-tune on incident text
MODEL_NAME = "distilbert-base-uncased"
# Path to labeled incident examples (text + label columns)
DATA_PATH = "data/incidents.csv"
# Directory where fine-tuned model, tokenizer, and label_map.json will be saved
OUTPUT_DIR = "models/incident_bert_model"

# Load and normalize incident dataset from CSV or Excel into a clean DataFrame
def load_data(path):
    # Branch on file extension to pick the correct pandas reader
    if str(path).endswith(".csv"):
        # Read comma-separated incident file
        df = pd.read_csv(path)
    elif str(path).endswith(".xlsx"):
        # Read Excel workbook with text/label columns
        df = pd.read_excel(path)
    else:
        # Reject unsupported extensions early
        raise ValueError("Unsupported file format. Use .csv or .xlsx")

    # normalize column names — lowercase and strip whitespace for robust matching
    df.columns = [str(c).strip().lower() for c in df.columns]

    # auto-map common alternatives — build rename dict if standard names missing
    rename_map = {}
    if "text" not in df.columns:
        for c in ["sentence", "incident", "incident_text", "description", "input"]:
            if c in df.columns:
                # Map first matching alternate column to standard "text"
                rename_map[c] = "text"
                break
    if "label" not in df.columns:
        for c in ["class", "category", "target", "output"]:
            if c in df.columns:
                # Map first matching alternate column to standard "label"
                rename_map[c] = "label"
                break

    # Apply column renames if any alternative names were found
    if rename_map:
        df = df.rename(columns=rename_map)

    # Fail fast if required columns still missing after normalization
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError(f"Expected columns 'text' and 'label'. Found: {list(df.columns)}")

    # Coerce text and label to stripped strings; lowercase labels for consistency
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.lower()

    # Drop rows with missing text or label and reset index for clean splitting
    df = df.dropna(subset=["text", "label"]).reset_index(drop=True)
    return df

# Encode labels, split data, tokenize, and return torch-formatted Hugging Face datasets
def prepare_datasets(df, tokenizer):
    # Fit LabelEncoder on all unique label strings → integer class ids
    label_encoder = LabelEncoder()
    df["label_id"] = label_encoder.fit_transform(df["label"])

    # 80/20 stratified split so each class appears proportionally in train and val
    train_df, val_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["label_id"]  # 20% val, reproducible, class-balanced
    )

    # Convert pandas subsets to Hugging Face Dataset objects with "labels" column name
    train_ds = Dataset.from_pandas(train_df[["text", "label_id"]].rename(columns={"label_id": "labels"}))
    val_ds = Dataset.from_pandas(val_df[["text", "label_id"]].rename(columns={"label_id": "labels"}))

    # Tokenize all texts in batch mode with fixed max_length matching inference in incident_bert.py
    def tokenize_batch(batch):
        # Tokenize a batch of raw strings to input_ids + attention_mask
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=128)

    # Apply tokenization to entire train and validation sets
    train_ds = train_ds.map(tokenize_batch, batched=True)
    val_ds = val_ds.map(tokenize_batch, batched=True)

    # Keep only columns Trainer expects — drop raw text after tokenization
    keep_cols = ["input_ids", "attention_mask", "labels"]
    # Remove extra columns from train set (e.g. raw text)
    train_ds = train_ds.remove_columns([c for c in train_ds.column_names if c not in keep_cols])
    # Remove extra columns from validation set
    val_ds = val_ds.remove_columns([c for c in val_ds.column_names if c not in keep_cols])

    # Set format to PyTorch tensors for direct use by Trainer
    train_ds.set_format("torch")
    val_ds.set_format("torch")

    # Return datasets plus encoder needed to build label_map.json after training
    return train_ds, val_ds, label_encoder


# Metric function passed to Trainer — computes accuracy and macro F1 on validation set
def compute_metrics(eval_pred):
    # Load Hugging Face metric calculators by name
    acc = evaluate.load("accuracy")
    f1 = evaluate.load("f1")

    # eval_pred is (logits, labels) tuple from Trainer
    logits, labels = eval_pred
    # Predicted class = argmax over logit vector per example
    preds = logits.argmax(axis=-1)

    # Scalar accuracy across all validation examples
    accuracy = acc.compute(predictions=preds, references=labels)["accuracy"]
    # Macro F1 treats all classes equally — good for imbalanced incident labels
    macro_f1 = f1.compute(predictions=preds, references=labels, average="macro")["f1"]

    # Dict returned to Trainer for logging and best-model selection
    return {"accuracy": accuracy, "macro_f1": macro_f1}


# Orchestrate data load, fine-tuning, evaluation, and artifact export
def main():
    # Ensure output directory exists before Trainer writes checkpoints
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load and clean incident dataset
    df = load_data(DATA_PATH)

    # Load pretrained tokenizer matching MODEL_NAME
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # Build tokenized train/val sets and fitted LabelEncoder
    train_ds, val_ds, label_encoder = prepare_datasets(df, tokenizer)

    # Instantiate classification model with output head sized to number of unique labels
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,  # Start from pretrained DistilBERT weights
        num_labels=len(label_encoder.classes_)  # Output logits dimension = number of incident classes
    )

    # Hyperparameters and checkpoint strategy for fine-tuning
    args = TrainingArguments(
        output_dir=OUTPUT_DIR,  # Where checkpoints and final model are written
        eval_strategy="epoch",  # Run validation at end of each training epoch
        save_strategy="epoch",  # Save checkpoint each epoch for load_best_model_at_end
        logging_strategy="epoch",  # Log metrics once per epoch
        num_train_epochs=4,  # Number of full passes over training set
        learning_rate=2e-5,  # Standard small LR for BERT fine-tuning
        per_device_train_batch_size=8,  # Training batch size per GPU/CPU device
        per_device_eval_batch_size=8,  # Validation batch size per device
        weight_decay=0.01,  # L2 regularization to reduce overfitting
        load_best_model_at_end=True,  # Restore best checkpoint after training
        metric_for_best_model="macro_f1",  # Select best epoch by macro F1 score
        greater_is_better=True,  # Higher macro_f1 is better when comparing checkpoints
        report_to="none"  # Disable Weights & Biases / TensorBoard logging
    )

    # Hugging Face Trainer wraps training loop, evaluation, and checkpointing
    trainer = Trainer(
        model=model,  # DistilBERT classification model to fine-tune
        args=args,  # TrainingArguments defined above
        train_dataset=train_ds,  # Tokenized training examples
        eval_dataset=val_ds,  # Tokenized validation examples
        compute_metrics=compute_metrics  # Callback for accuracy and macro F1
    )

    # Run fine-tuning for num_train_epochs
    trainer.train()
    # Final evaluation on validation set after training completes
    metrics = trainer.evaluate()
    print("Evaluation:", metrics)

    # Save best model weights to OUTPUT_DIR (used by incident_bert.build_incident_analyzer)
    trainer.save_model(OUTPUT_DIR)
    # Save tokenizer alongside model so inference uses identical tokenization
    tokenizer.save_pretrained(OUTPUT_DIR)

    # Write label_map.json: int index → original label string for analyze_incident decoding
    label_map_path = os.path.join(OUTPUT_DIR, "label_map.json")
    label_map = {int(i): label for i, label in enumerate(label_encoder.classes_)}
    pd.Series(label_map).to_json(label_map_path)

    print(f"Model saved to: {OUTPUT_DIR}")
    print(f"Label map saved to: {label_map_path}")


# Run training pipeline when script is executed directly
if __name__ == "__main__":
    # Start full training pipeline from CLI
    main()
