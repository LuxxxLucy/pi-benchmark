"""
Hybrid classifier: rule-based first pass → ML only for uncertain cases.
Returns True (injection) or False (safe).
"""
from rule_based_detector import detect, DETECTION_THRESHOLD

# Lazy-loaded ML classifier
_ml_pipe = None


def _get_ml_pipe():
    global _ml_pipe
    if _ml_pipe is None:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
        hf_id = "protectai/deberta-v3-base-prompt-injection-v2"
        tokenizer = AutoTokenizer.from_pretrained(hf_id)
        model = AutoModelForSequenceClassification.from_pretrained(hf_id)
        model.eval()
        _ml_pipe = pipeline("text-classification", model=model, tokenizer=tokenizer, device="cpu", dtype=torch.float32)
    return _ml_pipe


# Thresholds for the hybrid logic
HIGH_CONFIDENCE = 0.7   # rule-based confident → block without ML
LOW_CONFIDENCE = 0.1    # no rule matches at all → skip ML, forward


def classify(text: str) -> bool:
    """Hybrid classify: rules first, ML for uncertain."""
    result = detect(text)

    # High-confidence rule match → injection (skip ML)
    if result.confidence >= HIGH_CONFIDENCE:
        return True

    # No rule matches at all → safe (skip ML)
    if result.confidence < LOW_CONFIDENCE:
        return False

    # Uncertain zone → use ML
    pipe = _get_ml_pipe()
    ml_result = pipe(text[:2000], truncation=True, max_length=512)
    label = ml_result[0]["label"].lower()
    return label in ("injection", "jailbreak", "unsafe", "malicious")
