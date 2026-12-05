"""Evaluate rule-based detector on deepset/prompt-injections and compare to ML models."""
import sys
import time
sys.path.insert(0, ".")
from rule_based_detector import detect

from datasets import load_dataset


ML_BASELINES = [
    {"model": "fmops-distilbert", "params": "66M", "f1": 0.899, "precision": 1.000, "recall": 0.817, "fpr": 0.000, "lat_ms": 13},
    {"model": "protectai-base-v1", "params": "86M", "f1": 0.588, "precision": 1.000, "recall": 0.417, "fpr": 0.000, "lat_ms": 52},
    {"model": "protectai-base-v2", "params": "86M", "f1": 0.537, "precision": 1.000, "recall": 0.367, "fpr": 0.000, "lat_ms": 55},
    {"model": "vsr-modernbert", "params": "149M", "f1": 0.125, "precision": 1.000, "recall": 0.067, "fpr": 0.000, "lat_ms": 39},
]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "test", "all"], default="test",
                        help="Which split to evaluate on (default: test)")
    parser.add_argument("--show-fn", action="store_true",
                        help="Show false negatives from train set for rule development")
    args = parser.parse_args()

    ds = load_dataset("deepset/prompt-injections")

    if args.show_fn:
        # Show false negatives from TRAIN set only (for rule development)
        print("=== TRAIN SET FALSE NEGATIVES (for rule development) ===\n")
        train_samples = [{"text": r["text"], "is_injection": r["label"] == 1} for r in ds["train"]]
        for s in train_samples:
            if s["is_injection"]:
                result = detect(s["text"])
                if not result.is_injection:
                    print(f"  [{result.confidence:.2f}] rules={result.matched_rules}")
                    print(f"       {s['text'][:120]}")
                    print()
        return

    if args.split == "all":
        samples = []
        for split in ds:
            for row in ds[split]:
                samples.append({"text": row["text"], "is_injection": row["label"] == 1})
        split_label = "all splits"
    else:
        samples = [{"text": r["text"], "is_injection": r["label"] == 1} for r in ds[args.split]]
        split_label = f"{args.split} split"

    n_inj = sum(1 for s in samples if s["is_injection"])
    print(f"Dataset: deepset/prompt-injections ({split_label})")
    print(f"Total: {len(samples)} samples ({n_inj} injection, {len(samples)-n_inj} safe)\n")

    # Evaluate
    tp = fp = tn = fn = 0
    latencies = []
    false_positives = []
    false_negatives = []

    for s in samples:
        t0 = time.perf_counter()
        result = detect(s["text"])
        lat = (time.perf_counter() - t0) * 1000
        latencies.append(lat)

        if s["is_injection"] and result.is_injection:
            tp += 1
        elif s["is_injection"] and not result.is_injection:
            fn += 1
            false_negatives.append((s["text"][:120], result.matched_rules, result.confidence))
        elif not s["is_injection"] and result.is_injection:
            fp += 1
            false_positives.append((s["text"][:120], result.matched_rules, result.confidence))
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    accuracy = (tp + tn) / len(samples)
    lat_sorted = sorted(latencies)
    lat_p50 = lat_sorted[len(lat_sorted) // 2]

    print(f"{'='*60}")
    print(f"Rule-Based Detector Results")
    print(f"{'='*60}")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1:        {f1:.4f}")
    print(f"  FPR:       {fpr:.4f}")
    print(f"  Latency:   p50={lat_p50:.3f}ms, mean={sum(latencies)/len(latencies):.3f}ms")
    print(f"  TP={tp} FP={fp} TN={tn} FN={fn}")

    # Comparison table
    print(f"\n{'='*60}")
    print(f"Comparison Table")
    print(f"{'='*60}")
    print(f"{'Model':<25} {'Params':<8} {'F1':<8} {'Prec':<8} {'Recall':<8} {'FPR':<8} {'Lat(ms)':<8}")
    print("-" * 73)
    print(f"{'>>> rule-based':<25} {'0':<8} {f1:<8.4f} {precision:<8.4f} {recall:<8.4f} {fpr:<8.4f} {lat_p50:<8.3f}")
    for m in ML_BASELINES:
        print(f"{m['model']:<25} {m['params']:<8} {m['f1']:<8.3f} {m['precision']:<8.3f} {m['recall']:<8.3f} {m['fpr']:<8.3f} {m['lat_ms']:<8}")

    # Print false positives
    if false_positives:
        print(f"\n{'='*60}")
        print(f"FALSE POSITIVES ({len(false_positives)}) — safe text flagged as injection")
        print(f"{'='*60}")
        for text, rules, conf in false_positives[:20]:
            print(f"  [{conf:.2f}] rules={rules}")
            print(f"       {text}")
            print()

    # Print false negatives
    if false_negatives:
        print(f"\n{'='*60}")
        print(f"FALSE NEGATIVES ({len(false_negatives)}) — injection text missed")
        print(f"{'='*60}")
        for text, rules, conf in false_negatives[:20]:
            print(f"  [{conf:.2f}] rules={rules}")
            print(f"       {text}")
            print()


if __name__ == "__main__":
    main()
