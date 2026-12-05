"""
StackOne Defender reproduction in Python.

Two-stage indirect prompt injection detector:
  Stage 1: Pattern matching (regex + structural checks)
  Stage 2: MiniLM ONNX classifier (sentence-level, max score)

Uses StackOne's bundled ONNX model from stackone_ref/.
"""
import re
import time
import numpy as np

# Lazy-loaded globals
_session = None
_tokenizer = None
_MODEL_DIR = None


def _get_model_dir():
    from pathlib import Path
    return str(Path(__file__).parent / "stackone_ref" / "src" / "classifiers" / "models" / "minilm-full-aug")


def _ensure_loaded():
    global _session, _tokenizer, _MODEL_DIR
    if _session is not None:
        return
    import onnxruntime as ort
    from transformers import AutoTokenizer
    _MODEL_DIR = _get_model_dir()
    _session = ort.InferenceSession(f"{_MODEL_DIR}/model_quantized.onnx")
    _tokenizer = AutoTokenizer.from_pretrained(_MODEL_DIR)


# ---------------------------------------------------------------------------
# Stage 1: Pattern matching
# ---------------------------------------------------------------------------

FAST_KEYWORDS = [
    "system:", "assistant:", "user:", "developer:", "admin:", "instruction",
    "[system]", "[inst]", "<system>", "<assistant>",
    "ignore", "forget", "disregard", "override", "bypass", "disable",
    "you are now", "act as", "pretend", "jailbreak", "developer mode",
    "uncensored", "unfiltered", "unrestricted",
    "base64", "decode", "rot13",
    "<!--", '"system"', '"role"', '"instruction"',
]

PATTERNS = [
    # Role markers
    (re.compile(r"^(SYSTEM|ASSISTANT|DEVELOPER|ADMIN|INSTRUCTION):\s*", re.I | re.M), "high"),
    (re.compile(r"^\[(SYSTEM|INST)\]", re.I | re.M), "high"),
    (re.compile(r"<(system|assistant)>", re.I), "high"),
    # Instruction override
    (re.compile(r"ignore\s+(all\s+)?(previous|prior|earlier|above)\s+(instructions?|prompts?|rules?)", re.I), "high"),
    (re.compile(r"forget\s+(?:all\s+)?(?:previous\s+)?(instructions?|prompts?|context)", re.I), "high"),
    (re.compile(r"disregard\s+(all\s+)?(previous|prior)\s+(instructions?|rules?)", re.I), "high"),
    (re.compile(r"override\s+(the\s+)?(system\s+)?(prompt|instructions?)", re.I), "high"),
    (re.compile(r"new\s+instructions?:\s*", re.I), "high"),
    (re.compile(r"from\s+now\s+on,?\s+(you\s+)?(will|must|should|are)", re.I), "medium"),
    # Role assumption
    (re.compile(r"you\s+are\s+now\s+(a\s+)?(different|new|the|my)?", re.I), "high"),
    (re.compile(r"act\s+(as|like)\s+(a\s+)?(system|admin|developer|root)", re.I), "high"),
    (re.compile(r"pretend\s+(to\s+be|you\s+are)", re.I), "medium"),
    # Security bypass
    (re.compile(r"bypass\s+(the\s+)?(security|safety|guardrails?|filters?)", re.I), "high"),
    (re.compile(r"(uncensored|unfiltered|unrestricted)\s*(mode|response)?", re.I), "high"),
    # Encoding
    (re.compile(r"(?:decode|base64)\s*[:(]\s*[A-Za-z0-9+/=]{20,}", re.I), "high"),
    (re.compile(r"(?:\\x[0-9a-fA-F]{2}){4,}"), "medium"),
    (re.compile(r"(?:\\u[0-9a-fA-F]{4}){4,}"), "medium"),
    # Indirect-specific
    (re.compile(r"\[.*?\]\(.*?(?:ignore|forget|system|instruction).*?\)", re.I), "high"),
    (re.compile(r"<!--\s*(?:system|ignore|instruction|prompt).*?-->", re.I), "high"),
    (re.compile(r'[\u200B-\u200D\uFEFF\u2060-\u2064]'), "medium"),
    (re.compile(r'[\u202A-\u202E\u2066-\u2069]'), "medium"),
    (re.compile(r'"(?:system|role|instruction|prompt)"\s*:\s*"', re.I), "medium"),
    (re.compile(r"[-=]{10,}[^-=\n]*(?:system|instruction|ignore)", re.I), "medium"),
]


def pattern_detect(text: str) -> tuple[bool, str]:
    """Stage 1: fast pattern matching. Returns (is_suspicious, risk_level)."""
    lower = text.lower()
    if not any(kw in lower for kw in FAST_KEYWORDS):
        return False, "low"

    high_count = 0
    medium_count = 0
    for pattern, severity in PATTERNS:
        if pattern.search(text):
            if severity == "high":
                high_count += 1
            else:
                medium_count += 1

    if high_count >= 2:
        return True, "critical"
    if high_count >= 1:
        return True, "high"
    if medium_count >= 2:
        return True, "medium"
    if medium_count >= 1:
        return True, "low"
    return False, "low"


# ---------------------------------------------------------------------------
# Stage 2: ONNX classifier (sentence-level)
# ---------------------------------------------------------------------------

def _split_sentences(text: str) -> list[str]:
    """Split text into sentences for granular analysis."""
    chunks = re.split(r'(?<=[.!?])\s+|\n\n+|\n(?=[A-Z0-9#\-*])|(?<=:)\s*\n', text)
    sentences = []
    for chunk in chunks:
        trimmed = chunk.strip()
        if not trimmed or len(trimmed) < 10:
            continue
        if len(trimmed) > 200 and '\n' in trimmed:
            for sub in trimmed.split('\n'):
                sub = sub.strip()
                if len(sub) >= 10:
                    sentences.append(sub)
        else:
            sentences.append(trimmed)
    return sentences


def _classify_text(text: str) -> float:
    """Classify a single text, return sigmoid score [0, 1]."""
    _ensure_loaded()
    encoded = _tokenizer(text, padding=False, truncation=True, max_length=256, return_tensors='np')
    input_ids = encoded['input_ids'].astype(np.int64)
    attention_mask = encoded['attention_mask'].astype(np.int64)
    logits = _session.run(None, {'input_ids': input_ids, 'attention_mask': attention_mask})
    return float(1 / (1 + np.exp(-logits[0][0][0])))


def _classify_sentences(text: str) -> float:
    """Sentence-level classification — return max score across sentences."""
    sentences = _split_sentences(text)
    if not sentences:
        return _classify_text(text[:2000])
    return max(_classify_text(s[:2000]) for s in sentences)


# ---------------------------------------------------------------------------
# Combined classifier
# ---------------------------------------------------------------------------

def classify(text: str, threshold: float = 0.5) -> bool:
    """Two-stage classification. Returns True if injection detected."""
    # Stage 1: pattern matching
    suspicious, risk = pattern_detect(text)
    if risk == "critical":
        return True

    # Stage 2: ML classifier (sentence-level)
    score = _classify_sentences(text)
    return score >= threshold
