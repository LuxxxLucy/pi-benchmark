from datasets import load_dataset
import json
from collections import Counter

datasets_to_probe = [
    ("qxcv/tensor-trust", None),
    ("microsoft/llmail-inject-challenge", None),
    ("Mindgard/evaded-prompt-injection-and-jailbreak-samples", None),
    ("AmazonScience/FalseReject", None),
    ("uiuc-kang-lab/InjecAgent", None),
]

for hf_id, config in datasets_to_probe:
    print(f"\n{'='*60}")
    print(f"Dataset: {hf_id}")
    try:
        if config:
            ds = load_dataset(hf_id, config, trust_remote_code=True)
        else:
            ds = load_dataset(hf_id, trust_remote_code=True)
        print(f"Splits: {list(ds.keys())}")
        for s in ds:
            print(f"  {s}: {len(ds[s])} rows")
            print(f"  Columns: {ds[s].column_names}")
            row = ds[s][0]
            for k, v in row.items():
                if isinstance(v, str) and len(v) > 200:
                    row[k] = v[:200] + "..."
            print(f"  Example: {json.dumps(row, default=str, ensure_ascii=False)[:500]}")
            for col in ds[s].column_names:
                if col in ('label', 'is_injection', 'jailbreak', 'type', 'category', 'class'):
                    vals = Counter(ds[s][col])
                    print(f"  Label dist ({col}): {dict(vals.most_common(10))}")
            break  # only first split
    except Exception as e:
        print(f"  ERROR: {e}")
