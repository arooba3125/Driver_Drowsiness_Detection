# Import json to load the saved label_map.json that maps class indices to label strings
import json
# Import re for regex-based rule matching on incident text (fallback/complement to BERT)
import re

# Import PyTorch for inference tensors and no_grad context during model forward pass
import torch
# Import Hugging Face transformers for DistilBERT tokenizer and sequence classification head
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# Relative path to the fine-tuned incident classifier saved by train_incident_bert.py
MODEL_DIR = "models/incident_bert_model"


# Load tokenizer, classification model, and id-to-label mapping from disk
def build_incident_analyzer():
    # Load vocabulary and tokenization rules matching training-time preprocessing
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    # Load fine-tuned weights and classification head with num_labels from saved config
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

    # Open label_map.json produced during training (maps string keys "0","1",... to label names)
    with open(f"{MODEL_DIR}/label_map.json", "r", encoding="utf-8") as f:
        # Parse JSON file into dict mapping string indices to human-readable class names
        label_map_raw = json.load(f)

    # Convert JSON string keys to int keys for indexing by argmax class index
    id2label = {int(k): v for k, v in label_map_raw.items()}
    # Return the three objects needed by analyze_incident
    return tokenizer, model, id2label


# Keyword/regex rules that catch obvious incidents even when BERT is uncertain
def _rule_based_incident_risk(text):
    # Lowercase input so regex patterns are case-insensitive without re.IGNORECASE on each
    t = text.lower()

    # Patterns that indicate severe distraction or drowsiness — map directly toward HIGH RISK
    high_patterns = [
        r"\btext(ing)?\b",  # Matches "text" or "texting" — phone distraction while driving
        r"\bphone\b",  # Generic phone mention
        r"\bmobile\b",  # Alternate word for handheld device
        r"\busing\s+(a\s+)?phone\b",  # Explicit phone-use phrasing
        r"\blook(ed|ing)?\s+down\b",  # Head-down posture typical of texting
        r"\beyes?\s+closed\b",  # Eye closure — strong drowsiness signal
        r"\bfell?\s+asleep\b",  # Sleep/fell asleep wording
        r"\bdrows(y|iness)\b",  # Direct drowsiness vocabulary
        r"\bsleepy\b"  # Subjective sleepiness mention
    ]

    # Patterns suggesting moderate concern — map toward MEDIUM RISK when matched first after high
    medium_patterns = [
        r"\byawn(ing)?\b",  # Yawn — moderate drowsiness indicator
        r"\blooking\s+away\b",  # Gaze off road — distraction
        r"\bdistract(ed|ion)?\b"  # General distraction vocabulary
    ]

    # First high-pattern match wins — return HIGH RISK and a trace tag for debugging/logging
    for p in high_patterns:
        # Test each high-severity regex against normalized text
        if re.search(p, t):
            # First high match short-circuits — escalate immediately
            return "HIGH RISK", "rule_high_risk"

    # If no high match, check medium patterns
    for p in medium_patterns:
        # Test each moderate-severity regex
        if re.search(p, t):
            # Medium match — elevated but not highest tier
            return "MEDIUM RISK", "rule_medium_risk"

    # No rule matched — default to LOW RISK
    return "LOW RISK", "rule_low_risk"


# Convert BERT predicted class + confidence into a discrete risk tier using label-specific thresholds
def _bert_incident_risk(pred_label, pred_conf):
    # Severe incident classes: high confidence → HIGH RISK, lower confidence → MEDIUM RISK
    if pred_label in ["phone usage", "texting", "eyes closed", "drowsiness"]:
        # 0.35 threshold balances recall vs false alarms for severe classes
        return "HIGH RISK" if pred_conf >= 0.35 else "MEDIUM RISK"
    # Moderate incident classes: high confidence → MEDIUM RISK, lower → LOW RISK
    if pred_label in ["yawning", "looking away"]:
        # Same 0.35 cutoff applied to moderate incident labels
        return "MEDIUM RISK" if pred_conf >= 0.35 else "LOW RISK"
    # All other predicted labels treated as low concern
    return "LOW RISK"


# Take the higher of two risk strings using an explicit ordering (LOW < MEDIUM < HIGH)
def _max_risk(r1, r2):
    # Numeric order makes comparison straightforward regardless of string sort order
    order = {"LOW RISK": 0, "MEDIUM RISK": 1, "HIGH RISK": 2}
    # Return whichever risk has the higher numeric rank
    return r1 if order[r1] >= order[r2] else r2


# Main NLP pipeline: tokenize text, run BERT, fuse with rules, return structured result dict
def analyze_incident(text, analyzer):
    # Unpack the analyzer tuple built by build_incident_analyzer()
    tokenizer, model, id2label = analyzer

    # Tokenize input into PyTorch tensors with same max_length and padding used in training
    inputs = tokenizer(
        text,  # Raw incident description from user or sensor narrative
        return_tensors="pt",  # Return PyTorch tensors instead of Python lists
        truncation=True,  # Cut tokens beyond max_length instead of erroring
        padding=True,  # Pad shorter sequences to batch-compatible length
        max_length=128  # Must match train_incident_bert tokenize_batch max_length
    )

    # Disable gradient computation for faster, lower-memory inference
    with torch.no_grad():
        # Forward pass yields logits (raw scores per class)
        logits = model(**inputs).logits
        # Softmax converts logits to probabilities summing to 1 across classes
        probs = torch.softmax(logits, dim=-1).squeeze(0)

    # Index of the highest-probability class
    pred_idx = int(torch.argmax(probs).item())
    # Human-readable label for the predicted class
    pred_label = id2label[pred_idx]
    # Confidence score for the top prediction (probability mass on pred_idx)
    pred_conf = float(probs[pred_idx].item())

    # Map BERT output to a risk tier
    bert_risk = _bert_incident_risk(pred_label, pred_conf)
    # Run regex rules in parallel; rule_label tags which rule fired (or rule_low_risk)
    rule_risk, rule_label = _rule_based_incident_risk(text)
    # Final NLP risk is the max of BERT-derived and rule-derived tiers (safety: rules can escalate)
    final_risk = _max_risk(bert_risk, rule_risk)

    # Build sorted list of (label, score) pairs for inspection or downstream UI
    all_pairs = sorted(
        [(id2label[i], float(probs[i].item())) for i in range(len(id2label))],  # All class prob pairs
        key=lambda x: x[1],  # Sort by confidence score
        reverse=True  # Highest probability first
    )

    # Return a dict consumed by live_combined_monitor when user presses 'i' for incident text
    return {
        "text": text,  # Echo input for logging/display
        "predicted_label": pred_label,  # BERT argmax class name
        "confidence": pred_conf,  # Softmax probability of top class
        "risk": final_risk,  # Fused NLP risk used by live_combined_monitor
        "bert_risk": bert_risk,  # Risk tier from BERT label+confidence only
        "rule_risk": rule_risk,  # Risk tier from regex rules only
        "rule_label": rule_label,  # Which rule tier fired (e.g. rule_high_risk)
        "all_labels": [p[0] for p in all_pairs],  # All classes sorted by score
        "all_scores": [p[1] for p in all_pairs],  # Matching probabilities
    }


# Demo block: run a sample incident through the analyzer when this file is executed directly
if __name__ == "__main__":
    # Load model artifacts once
    analyzer = build_incident_analyzer()
    # Example sentence describing prolonged eye closure in traffic
    sample = "Driver kept eyes closed despite moving traffic."
    # Run full analysis pipeline
    out = analyze_incident(sample, analyzer)

    # Print key fields for quick CLI verification
    print("Text:", out["text"])  # Echo analyzed sentence
    print("Predicted Label:", out["predicted_label"])  # BERT top class
    print("Confidence:", round(out["confidence"], 4))  # Top-class probability
    print("BERT Risk:", out["bert_risk"])  # Risk from BERT mapping
    print("Rule Risk:", out["rule_risk"])  # Risk from regex rules
    print("Final Risk:", out["risk"])  # Max of BERT and rule risk
