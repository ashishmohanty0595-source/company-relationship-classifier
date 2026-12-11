"""Evaluate predictions against a labelled sample.

Reports what a data owner needs to decide whether a classifier can write to the database:
* coverage: share of records the model was confident enough to label
* precision on covered records (accuracy of what we would actually write)
* per-class precision / recall / F1
* confusion matrix
* cost per record and per 1,000 records, from token usage and the prices you pass in
"""
from __future__ import annotations

from collections import Counter

from .taxonomy import ABSTAIN, LABELS


def evaluate(gold: dict[str, str], pred: dict[str, str]) -> dict:
    ids = [i for i in gold if i in pred]
    covered = [i for i in ids if pred[i] != ABSTAIN]
    correct = sum(pred[i] == gold[i] for i in covered)

    per_class = {}
    for lab in LABELS:
        tp = sum(1 for i in covered if pred[i] == lab and gold[i] == lab)
        fp = sum(1 for i in covered if pred[i] == lab and gold[i] != lab)
        fn = sum(1 for i in ids if gold[i] == lab and pred[i] != lab)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        per_class[lab] = {"precision": p, "recall": r, "f1": f1, "support": tp + fn}

    confusion = Counter((gold[i], pred[i]) for i in ids)
    return {
        "n": len(ids),
        "coverage": len(covered) / len(ids) if ids else 0.0,
        "precision_covered": correct / len(covered) if covered else 0.0,
        "accuracy_all": sum(pred[i] == gold[i] for i in ids) / len(ids) if ids else 0.0,
        "per_class": per_class,
        "confusion": confusion,
    }


def cost(token_rows: list[tuple[int, int]], usd_per_mtok_in: float | None,
         usd_per_mtok_out: float | None) -> dict | None:
    if usd_per_mtok_in is None or usd_per_mtok_out is None or not token_rows:
        return None
    tin = sum(r[0] for r in token_rows)
    tout = sum(r[1] for r in token_rows)
    total = tin / 1e6 * usd_per_mtok_in + tout / 1e6 * usd_per_mtok_out
    n = len(token_rows)
    return {"records": n, "input_tokens": tin, "output_tokens": tout, "usd_total": total,
            "usd_per_record": total / n, "usd_per_1000": total / n * 1000}


def to_markdown(title: str, res: dict, cost_info: dict | None = None) -> str:
    lines = [f"### {title}", "",
             f"- Records evaluated: **{res['n']}**",
             f"- Coverage (labelled with confidence): **{res['coverage']:.0%}**",
             f"- Precision on covered records: **{res['precision_covered']:.0%}**",
             f"- Accuracy over all records (abstentions count as wrong): **{res['accuracy_all']:.0%}**",
             ""]
    if cost_info:
        lines += [f"- Cost: **${cost_info['usd_per_record']:.5f} per record** "
                  f"(${cost_info['usd_per_1000']:.2f} per 1,000), "
                  f"{cost_info['input_tokens']:,} input / {cost_info['output_tokens']:,} output tokens", ""]
    lines += ["| Label | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    for lab, m in res["per_class"].items():
        lines.append(f"| {lab} | {m['precision']:.2f} | {m['recall']:.2f} | {m['f1']:.2f} | {m['support']} |")
    cols = LABELS + [ABSTAIN]
    lines += ["", "Confusion matrix (rows = gold, columns = predicted):", "",
              "| gold \\ pred | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for g in LABELS:
        lines.append(f"| {g} | " + " | ".join(str(res["confusion"].get((g, p), 0)) for p in cols) + " |")
    return "\n".join(lines) + "\n"
