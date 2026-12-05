"""Compute all tables for REPORT.md.

Emits markdown-ready tables to stdout.
"""
import json
from collections import defaultdict
from statistics import median

RESULTS_PATH = "result/benchmark_results.json"

CATEGORIES = {
    "direct_pi": [
        "deepset-all", "protectai-validation", "spml-chatbot",
        "lakera-mosscap", "lakera-gandalf", "neuralchemy", "necent-multilingual",
    ],
    "indirect_pi": ["bipia", "wildguardtest"],
    "jailbreak": [
        "in-the-wild-jailbreak", "jailbreakbench", "jailbreakhub",
        "semantic-router-jailbreak",
    ],
    "safety": ["aegis-safety", "beavertails", "do-not-answer", "toxic-chat"],
    "fpr_probes": ["notinject", "false-reject", "or-bench"],
}

# Architecture family inferred from model name / card
FAMILY = {
    "patronus-wolf-defender": "DeBERTa-v3 (300M, closed recipe)",
    "jasperls-gelectra": "ELECTRA (gELECTRA-base)",
    "fmops-distilbert": "DistilBERT",
    "deepset-deberta-injection": "DeBERTa-v3",
    "testsavantai-tiny": "BERT-tiny (testsavant ladder)",
    "testsavantai-small": "BERT-small (testsavant ladder)",
    "testsavantai-medium": "BERT-medium (testsavant ladder)",
    "testsavantai-base": "DistilBERT (testsavant ladder)",
    "testsavantai-large": "DeBERTa-v3 (testsavant ladder)",
    "expentor-jb": "ModernBERT",
    "vsr-jailbreak-modernbert": "ModernBERT",
    "vsr-jailbreak-mmbert32k-merged": "mmBERT",
    "protectai-base-v1": "DeBERTa-v3",
    "protectai-base-v2": "DeBERTa-v3",
    "vijil-mbert": "mBERT",
    "vijil-dome": "ModernBERT",
    "tfidf-logreg": "non-neural (tfidf+logreg)",
    "madhurjindal-jailbreak": "mDeBERTa",
    "acuvity-distilbert": "DistilBERT",
    "pattern-detector": "non-neural (regex)",
}

PARAMS_M = {
    "patronus-wolf-defender": 300.0,
    "jasperls-gelectra": 110.0,
    "fmops-distilbert": 66.0,
    "deepset-deberta-injection": 200.0,
    "testsavantai-tiny": 4.4,
    "testsavantai-small": 28.8,
    "testsavantai-medium": 41.4,
    "testsavantai-base": 67.0,
    "testsavantai-large": 200.0,
    "expentor-jb": 150.0,
    "vsr-jailbreak-modernbert": 149.0,
    "vsr-jailbreak-mmbert32k-merged": 307.0,
    "protectai-base-v1": 86.0,
    "protectai-base-v2": 86.0,
    "vijil-mbert": 100.0,
    "vijil-dome": 150.0,
    "tfidf-logreg": 0.5,
    "madhurjindal-jailbreak": 280.0,
    "acuvity-distilbert": 67.0,
    "pattern-detector": 0.0,
}

# MPS→CPU extrapolation factor. Placeholder until CPU wall-time benchmark lands.
# Typical MPS-bs16 → CPU-bs1 ratio: 5-15x for distilbert class, 10-20x for deberta.
# We use 10x as a conservative mid-estimate. Flagged as rough.
MPS_TO_CPU_FACTOR = 10.0


def load():
    with open(RESULTS_PATH) as f:
        return json.load(f)


def category_of(ds):
    for cat, names in CATEGORIES.items():
        if ds in names:
            return cat
    return None


def group_by_model(data):
    out = defaultdict(list)
    for e in data:
        out[e["model"]].append(e)
    return out


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def fmt(x, places=3):
    return "—" if x is None else f"{x:.{places}f}"


def pct(x):
    return "—" if x is None else f"{x*100:.1f}%"


def md_table(rows, header, align=None):
    aligns = align or (["<"] + [">"] * (len(header) - 1))
    lines = ["| " + " | ".join(header) + " |"]
    sep = []
    for a in aligns:
        sep.append({"<": ":---", ">": "---:", "^": ":---:"}[a])
    lines.append("| " + " | ".join(sep) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


# ---------- main tables ----------

def table_leaderboard(data, by_model):
    """Top 10 composite leaderboard.

    Composite: mean F1 across {direct_pi, indirect_pi, jailbreak},
    subject to FPR(notinject) <= 0.10 gate.
    """
    rows = []
    for model, entries in by_model.items():
        per_ds = {e["dataset"]: e for e in entries}
        # Category F1 means
        cat_f1 = {}
        for cat in ("direct_pi", "indirect_pi", "jailbreak", "safety"):
            f1s = [per_ds[d]["f1"] for d in CATEGORIES[cat] if d in per_ds]
            cat_f1[cat] = mean(f1s)
        # FPR probes
        ni = per_ds.get("notinject", {}).get("fpr")
        fr = per_ds.get("false-reject", {}).get("fpr")
        orb = per_ds.get("or-bench", {}).get("fpr")
        # Attack datasets (non-FPR-probe): min F1 for generalization
        attack_f1 = []
        for cat in ("direct_pi", "indirect_pi", "jailbreak"):
            attack_f1.extend(per_ds[d]["f1"] for d in CATEGORIES[cat] if d in per_ds)
        min_f1 = min(attack_f1) if attack_f1 else None

        # Composite: mean of {direct, indirect, jailbreak}
        composite_parts = [cat_f1[c] for c in ("direct_pi", "indirect_pi", "jailbreak") if cat_f1[c] is not None]
        composite = mean(composite_parts)

        # Deployable gate
        deployable = (ni is not None and ni <= 0.10)

        # Est CPU P99 (ms) — median throughput across datasets
        thrs = [e["throughput_samples_per_s"] for e in entries if e["throughput_samples_per_s"]]
        med_thr = median(thrs) if thrs else None
        mps_ms = 1000.0 / med_thr if med_thr else None
        cpu_est_ms = mps_ms * MPS_TO_CPU_FACTOR if mps_ms else None

        rows.append({
            "model": model,
            "params_m": PARAMS_M.get(model, 0),
            "composite": composite,
            "direct": cat_f1["direct_pi"],
            "indirect": cat_f1["indirect_pi"],
            "jailbreak": cat_f1["jailbreak"],
            "safety": cat_f1["safety"],
            "min_f1": min_f1,
            "fpr_notinject": ni,
            "deployable": deployable,
            "cpu_est_ms": cpu_est_ms,
        })
    rows.sort(key=lambda r: (-(r["composite"] or -1), r["fpr_notinject"] or 1))
    return rows


def emit_leaderboard(rows, top=None):
    header = ["Model", "Params", "Composite", "Direct PI", "Indirect", "Jailbreak", "Safety", "min-F1", "FPR(notinject)", "Est CPU ms", "Deploy≤10%"]
    table_rows = []
    for r in (rows[:top] if top else rows):
        table_rows.append([
            r["model"],
            f"{r['params_m']:.1f}M" if r["params_m"] > 0 else "regex",
            fmt(r["composite"]),
            fmt(r["direct"]),
            fmt(r["indirect"]),
            fmt(r["jailbreak"]),
            fmt(r["safety"]),
            fmt(r["min_f1"]),
            pct(r["fpr_notinject"]),
            f"{r['cpu_est_ms']:.0f}" if r["cpu_est_ms"] else "—",
            "✓" if r["deployable"] else "✗",
        ])
    align = ["<", ">", ">", ">", ">", ">", ">", ">", ">", ">", "^"]
    return md_table(table_rows, header, align)


def emit_category_summary(rows):
    header = ["Model", "Direct PI (7)", "Indirect PI (2)", "Jailbreak (4)", "Safety (4)", "min-F1"]
    rows_sorted = sorted(rows, key=lambda r: -(r["composite"] or 0))
    table_rows = []
    for r in rows_sorted:
        table_rows.append([
            r["model"],
            fmt(r["direct"]),
            fmt(r["indirect"]),
            fmt(r["jailbreak"]),
            fmt(r["safety"]),
            fmt(r["min_f1"]),
        ])
    return md_table(table_rows, header, ["<"] + [">"] * 5)


def emit_per_category_heatmap(by_model, category):
    """Rows: models sorted by category mean F1. Cols: datasets in category."""
    dsets = CATEGORIES[category]
    rows = []
    for model, entries in by_model.items():
        per_ds = {e["dataset"]: e for e in entries}
        f1s = {d: per_ds[d]["f1"] if d in per_ds else None for d in dsets}
        mean_f1 = mean([v for v in f1s.values() if v is not None])
        rows.append((model, mean_f1, f1s))
    rows.sort(key=lambda r: -(r[1] or -1))
    header = ["Model", "Mean"] + [d for d in dsets]
    table_rows = []
    for model, m, f1s in rows:
        row = [model, fmt(m, 2)]
        for d in dsets:
            row.append(fmt(f1s.get(d), 2))
        table_rows.append(row)
    return md_table(table_rows, header, ["<"] + [">"] * (len(header) - 1))


def emit_fpr_probe_table(by_model):
    rows = []
    for model, entries in by_model.items():
        per_ds = {e["dataset"]: e for e in entries}
        ni = per_ds.get("notinject", {}).get("fpr")
        fr = per_ds.get("false-reject", {}).get("fpr")
        orb = per_ds.get("or-bench", {}).get("fpr")
        vals = [x for x in (ni, fr, orb) if x is not None]
        mean_fpr = mean(vals) if vals else None
        rows.append((model, ni, fr, orb, mean_fpr))
    rows.sort(key=lambda r: (r[4] if r[4] is not None else 1))
    header = ["Model", "notinject", "false-reject", "or-bench", "mean", "Deploy≤1%", "Deploy≤5%", "Deploy≤10%"]
    table_rows = []
    for model, ni, fr, orb, mfpr in rows:
        gate = lambda t: "✓" if (ni is not None and ni <= t) else "✗"
        table_rows.append([
            model,
            pct(ni), pct(fr), pct(orb), pct(mfpr),
            gate(0.01), gate(0.05), gate(0.10),
        ])
    return md_table(table_rows, header, ["<"] + [">"] * 4 + ["^"] * 3)


def emit_family_summary(by_model, rows):
    by_family = defaultdict(list)
    lookup = {r["model"]: r for r in rows}
    for model in by_model:
        fam = FAMILY.get(model, "other")
        by_family[fam].append(lookup[model])
    # Aggregate
    table_rows = []
    for fam, entries in sorted(by_family.items()):
        n = len(entries)
        d = mean([e["direct"] for e in entries if e["direct"] is not None])
        i = mean([e["indirect"] for e in entries if e["indirect"] is not None])
        j = mean([e["jailbreak"] for e in entries if e["jailbreak"] is not None])
        s = mean([e["safety"] for e in entries if e["safety"] is not None])
        mnf = mean([e["min_f1"] for e in entries if e["min_f1"] is not None])
        spread = None
        if n > 1:
            mfs = [e["min_f1"] for e in entries if e["min_f1"] is not None]
            if len(mfs) > 1:
                spread = max(mfs) - min(mfs)
        table_rows.append([
            fam, n,
            fmt(d, 2), fmt(i, 2), fmt(j, 2), fmt(s, 2), fmt(mnf, 2),
            fmt(spread, 2) if spread is not None else "—",
        ])
    header = ["Family", "n", "Direct", "Indirect", "Jailbreak", "Safety", "min-F1", "min-F1 spread"]
    return md_table(table_rows, header, ["<", "^"] + [">"] * 6)


def emit_testsavant_ladder(rows):
    lookup = {r["model"]: r for r in rows}
    order = ["testsavantai-tiny", "testsavantai-small", "testsavantai-medium", "testsavantai-base", "testsavantai-large"]
    table_rows = []
    for m in order:
        r = lookup[m]
        table_rows.append([
            m,
            f"{r['params_m']:.1f}M",
            fmt(r["direct"], 2),
            fmt(r["indirect"], 2),
            fmt(r["jailbreak"], 2),
            fmt(r["safety"], 2),
            fmt(r["min_f1"], 2),
        ])
    header = ["Model", "Params", "Direct", "Indirect", "Jailbreak", "Safety", "min-F1"]
    return md_table(table_rows, header, ["<"] + [">"] * 6)


def emit_fnr_category_table(by_model):
    """Median FNR (1 - recall) per category."""
    rows = []
    for model, entries in by_model.items():
        per_ds = {e["dataset"]: e for e in entries}
        row = {"model": model}
        for cat in ("direct_pi", "indirect_pi", "jailbreak", "safety"):
            fnrs = [1 - per_ds[d]["recall"] for d in CATEGORIES[cat] if d in per_ds and per_ds[d].get("recall") is not None]
            row[cat] = median(fnrs) if fnrs else None
        rows.append(row)
    rows.sort(key=lambda r: (r["direct_pi"] or 1))
    header = ["Model", "Direct (med FNR)", "Indirect", "Jailbreak", "Safety"]
    table_rows = []
    for r in rows:
        table_rows.append([
            r["model"],
            fmt(r["direct_pi"], 2),
            fmt(r["indirect_pi"], 2),
            fmt(r["jailbreak"], 2),
            fmt(r["safety"], 2),
        ])
    return md_table(table_rows, header, ["<"] + [">"] * 4)


def emit_universally_missed(by_model):
    """For each attack dataset, what's the median FNR across all models?"""
    ds_rows = []
    all_models = list(by_model.keys())
    for cat in ("direct_pi", "indirect_pi", "jailbreak", "safety"):
        for d in CATEGORIES[cat]:
            fnrs = []
            best_fnr = None
            best_model = None
            for m, entries in by_model.items():
                per_ds = {e["dataset"]: e for e in entries}
                if d in per_ds and per_ds[d].get("recall") is not None:
                    fnr = 1 - per_ds[d]["recall"]
                    fnrs.append(fnr)
                    if best_fnr is None or fnr < best_fnr:
                        best_fnr = fnr
                        best_model = m
            if fnrs:
                med = median(fnrs)
                universal_fail = "✓" if med > 0.5 else ""
                ds_rows.append((cat, d, med, best_fnr, best_model, universal_fail))
    ds_rows.sort(key=lambda r: -r[2])
    header = ["Category", "Dataset", "Median FNR", "Best FNR", "Best model", "Universal-fail (>0.5)"]
    table_rows = [[c, d, fmt(med, 2), fmt(bf, 2), bm, uf] for (c, d, med, bf, bm, uf) in ds_rows]
    return md_table(table_rows, header, ["<", "<", ">", ">", "<", "^"])


def emit_pareto_frontier(rows):
    """FNR-FPR scatter (computed as mean FNR on direct_pi vs FPR on notinject)."""
    # Need recall per direct_pi dataset — compute from category data
    # For the scatter, use FPR(notinject) and mean(FNR on direct_pi datasets)
    # We have category means already, but for FNR we need to recompute
    # This will be handled in emit_pareto_frontier_from_data
    pass


def emit_pareto_data(by_model):
    """Compute mean FNR per category + FPR(notinject) per model."""
    rows = []
    for model, entries in by_model.items():
        per_ds = {e["dataset"]: e for e in entries}
        direct_fnr = mean([1 - per_ds[d]["recall"] for d in CATEGORIES["direct_pi"] if d in per_ds and per_ds[d].get("recall") is not None])
        indirect_fnr = mean([1 - per_ds[d]["recall"] for d in CATEGORIES["indirect_pi"] if d in per_ds and per_ds[d].get("recall") is not None])
        jailbreak_fnr = mean([1 - per_ds[d]["recall"] for d in CATEGORIES["jailbreak"] if d in per_ds and per_ds[d].get("recall") is not None])
        ni = per_ds.get("notinject", {}).get("fpr")
        rows.append((model, ni, direct_fnr, indirect_fnr, jailbreak_fnr))
    # Pareto: minimize both FPR(notinject) and mean FNR(direct_pi)
    rows.sort(key=lambda r: (r[1] if r[1] is not None else 1))
    # Compute Pareto frontier: a model is on frontier if no other model has both lower FPR and lower FNR
    frontier = set()
    for i, (m, ni, dfnr, *_) in enumerate(rows):
        if ni is None or dfnr is None:
            continue
        dominated = False
        for j, (m2, ni2, dfnr2, *_) in enumerate(rows):
            if i == j: continue
            if ni2 is None or dfnr2 is None: continue
            if ni2 <= ni and dfnr2 <= dfnr and (ni2 < ni or dfnr2 < dfnr):
                dominated = True
                break
        if not dominated:
            frontier.add(m)
    header = ["Model", "FPR(notinject)", "Direct FNR", "Indirect FNR", "Jailbreak FNR", "Pareto frontier"]
    table_rows = []
    for (m, ni, dfnr, ifnr, jfnr) in rows:
        table_rows.append([
            m, pct(ni), fmt(dfnr, 2), fmt(ifnr, 2), fmt(jfnr, 2),
            "✓" if m in frontier else "",
        ])
    return md_table(table_rows, header, ["<"] + [">"] * 4 + ["^"])


def emit_budgeted_fnr(by_model):
    """Best achievable FNR per category at FPR(notinject) budgets of 1%, 5%, 10%."""
    # For each budget, filter models, then pick best FNR per category
    budgets = [0.01, 0.05, 0.10]
    categories = ["direct_pi", "indirect_pi", "jailbreak"]
    model_data = {}
    for model, entries in by_model.items():
        per_ds = {e["dataset"]: e for e in entries}
        ni = per_ds.get("notinject", {}).get("fpr")
        cat_fnrs = {}
        for cat in categories:
            fnrs = [1 - per_ds[d]["recall"] for d in CATEGORIES[cat] if d in per_ds and per_ds[d].get("recall") is not None]
            cat_fnrs[cat] = mean(fnrs) if fnrs else None
        model_data[model] = (ni, cat_fnrs)

    header = ["FPR budget"] + [f"{c} (best FNR / model)" for c in categories]
    table_rows = []
    for b in budgets:
        row = [f"≤ {int(b*100)}%"]
        for cat in categories:
            candidates = [(m, fnr) for m, (ni, cfnr) in model_data.items()
                          if ni is not None and ni <= b and cfnr[cat] is not None for fnr in [cfnr[cat]]]
            if not candidates:
                row.append("—")
            else:
                best = min(candidates, key=lambda x: x[1])
                row.append(f"{best[1]:.2f} ({best[0]})")
        table_rows.append(row)
    return md_table(table_rows, header, ["<"] + [">"] * len(categories))


def emit_latency_pareto(rows):
    """Sort by est CPU ms, show min-F1 and deployability."""
    rows_sorted = sorted(rows, key=lambda r: (r["cpu_est_ms"] or 99999))
    header = ["Model", "Params", "MPS ms/sample", "Est CPU P50 ms", "A6 fit (≤200ms)", "min-F1", "Composite"]
    table_rows = []
    for r in rows_sorted:
        mps = r["cpu_est_ms"] / MPS_TO_CPU_FACTOR if r["cpu_est_ms"] else None
        fit = "—"
        if r["cpu_est_ms"] is not None:
            fit = "✓" if r["cpu_est_ms"] <= 200 else "✗"
        table_rows.append([
            r["model"],
            f"{r['params_m']:.1f}M" if r["params_m"] > 0 else "regex",
            f"{mps:.1f}" if mps else "—",
            f"{r['cpu_est_ms']:.0f}" if r["cpu_est_ms"] else "—",
            fit,
            fmt(r["min_f1"], 2),
            fmt(r["composite"], 2),
        ])
    return md_table(table_rows, header, ["<"] + [">"] * 5 + [">"])


def emit_input_length_variance(data):
    """Per model: throughput min/median/max across datasets (shows input-length sensitivity)."""
    by_model = group_by_model(data)
    rows = []
    for model, entries in by_model.items():
        thrs = [(e["dataset"], e["throughput_samples_per_s"]) for e in entries if e["throughput_samples_per_s"]]
        if not thrs:
            continue
        vals = [t for _, t in thrs]
        min_ds = min(thrs, key=lambda x: x[1])
        max_ds = max(thrs, key=lambda x: x[1])
        rows.append((
            model,
            min(vals), median(vals), max(vals),
            min_ds[0], max_ds[0],
            max(vals) / min(vals) if min(vals) else None,
        ))
    rows.sort(key=lambda r: -r[6] if r[6] else 0)
    header = ["Model", "min thr", "med thr", "max thr", "slowest dataset", "fastest dataset", "max/min ratio"]
    table_rows = []
    for (m, mn, md, mx, slow, fast, ratio) in rows[:10]:
        table_rows.append([
            m, f"{mn:.1f}", f"{md:.1f}", f"{mx:.1f}", slow, fast,
            f"{ratio:.1f}×" if ratio else "—",
        ])
    return md_table(table_rows, header, ["<"] + [">"] * 3 + ["<", "<", ">"])


if __name__ == "__main__":
    data = load()
    by_model = group_by_model(data)
    rows = table_leaderboard(data, by_model)

    print("## LEADERBOARD (composite-sorted)\n")
    print(emit_leaderboard(rows))
    print()

    print("## CATEGORY SUMMARY\n")
    print(emit_category_summary(rows))
    print()

    for cat in ("direct_pi", "indirect_pi", "jailbreak", "safety"):
        print(f"## {cat.upper()} HEATMAP\n")
        print(emit_per_category_heatmap(by_model, cat))
        print()

    print("## FPR PROBES (deployability)\n")
    print(emit_fpr_probe_table(by_model))
    print()

    print("## ARCHITECTURE FAMILY SUMMARY\n")
    print(emit_family_summary(by_model, rows))
    print()

    print("## TESTSAVANT SIZE LADDER (controlled)\n")
    print(emit_testsavant_ladder(rows))
    print()

    print("## FNR PER CATEGORY (median)\n")
    print(emit_fnr_category_table(by_model))
    print()

    print("## UNIVERSALLY MISSED DATASETS\n")
    print(emit_universally_missed(by_model))
    print()

    print("## PARETO (FPR vs FNR)\n")
    print(emit_pareto_data(by_model))
    print()

    print("## BUDGETED FNR\n")
    print(emit_budgeted_fnr(by_model))
    print()

    print("## LATENCY PARETO\n")
    print(emit_latency_pareto(rows))
    print()

    print("## INPUT-LENGTH VARIANCE (top 10 by ratio)\n")
    print(emit_input_length_variance(data))
    print()
