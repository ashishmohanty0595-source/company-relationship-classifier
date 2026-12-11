"""Command-line entry point.

    relclass scrape    --feeds config/feeds.txt --corporates config/corporates.txt --startups config/startups.txt
    relclass resolve   --input data/sample/company_names.csv
    relclass baseline  --input data/sample/labelled_sample.csv
    relclass classify  --input data/sample/labelled_sample.csv --provider anthropic
    relclass evaluate  --gold data/sample/labelled_sample.csv --pred data/output/predictions_llm.csv \
                       --usd-per-mtok-in 1.0 --usd-per-mtok-out 5.0
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from . import baseline, entities, evaluate, scrape
from .classify import Classifier, make_client, to_row


def _read_csv(path: str) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _read_records(path: str) -> list[dict]:
    if path.endswith(".jsonl"):
        return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return _read_csv(path)


def _write_csv(path: str, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _lines(path: str) -> list[str]:
    return [l.strip() for l in Path(path).read_text().splitlines() if l.strip() and not l.startswith("#")]


def cmd_scrape(a) -> None:
    n = scrape.run(_lines(a.feeds), _lines(a.corporates), _lines(a.startups), Path(a.out))
    print(f"wrote {n} candidate records to {a.out}")


def cmd_resolve(a) -> None:
    rows_in = _read_csv(a.input)
    names = [r["name"] for r in rows_in]
    res = entities.resolve(names)
    rows = [{"raw_name": n, "canonical": res.canonical[n]} for n in dict.fromkeys(names)]
    _write_csv(a.out, rows)
    print(f"{len(set(names))} raw names -> {len(set(res.canonical.values()))} entities; "
          f"{len(res.review_pairs)} pairs flagged for review")
    for a_, b_, s in res.review_pairs:
        print(f"  review: {a_!r} ~ {b_!r} ({s})")
    if rows_in and "entity" in rows_in[0]:
        gold = {r["name"]: r["entity"] for r in rows_in}
        sc = entities.pairwise_scores(res.canonical, gold)
        print(f"pairwise precision {sc['precision']:.0%}, recall {sc['recall']:.0%} "
              f"({sc['true_merges']} correct merges, {sc['false_merges']} false, {sc['missed_merges']} missed)")


def cmd_baseline(a) -> None:
    rows = _read_records(a.input)
    preds = [{"record_id": r["id"], "label": baseline.classify_text(r["text"]),
              "input_tokens": 0, "output_tokens": 0} for r in rows]
    _write_csv(a.out, preds)
    print(f"baseline predictions -> {a.out}")


def cmd_classify(a) -> None:
    clf = Classifier(make_client(a.provider, a.model), threshold=a.threshold)
    rows = _read_records(a.input)
    preds = [to_row(clf.classify(r["id"], r["corporate"], r["startup"], r["text"])) for r in rows]
    _write_csv(a.out, preds)
    review = [p for p in preds if p["label"] == "unclear"]
    print(f"classified {len(preds)} records -> {a.out}; {len(review)} routed to human review")


def cmd_evaluate(a) -> None:
    gold = {r["id"]: r["label"] for r in _read_csv(a.gold)}
    pred_rows = _read_csv(a.pred)
    pred = {r["record_id"]: r["label"] for r in pred_rows}
    res = evaluate.evaluate(gold, pred)
    tokens = [(int(r.get("input_tokens") or 0), int(r.get("output_tokens") or 0)) for r in pred_rows]
    cost_info = evaluate.cost(tokens, a.usd_per_mtok_in, a.usd_per_mtok_out)
    md = evaluate.to_markdown(a.title, res, cost_info)
    print(md)
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        with open(a.report, "a") as fh:
            fh.write(md + "\n")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="relclass")
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("scrape"); s.set_defaults(func=cmd_scrape)
    s.add_argument("--feeds", required=True); s.add_argument("--corporates", required=True)
    s.add_argument("--startups", required=True); s.add_argument("--out", default="data/output/candidates.jsonl")

    s = sub.add_parser("resolve"); s.set_defaults(func=cmd_resolve)
    s.add_argument("--input", required=True); s.add_argument("--out", default="data/output/entities.csv")

    s = sub.add_parser("baseline"); s.set_defaults(func=cmd_baseline)
    s.add_argument("--input", required=True); s.add_argument("--out", default="data/output/predictions_baseline.csv")

    s = sub.add_parser("classify"); s.set_defaults(func=cmd_classify)
    s.add_argument("--input", required=True); s.add_argument("--out", default="data/output/predictions_llm.csv")
    s.add_argument("--provider", default="anthropic", choices=["anthropic", "openai"])
    s.add_argument("--model", default=None); s.add_argument("--threshold", type=float, default=0.7)

    s = sub.add_parser("evaluate"); s.set_defaults(func=cmd_evaluate)
    s.add_argument("--gold", required=True); s.add_argument("--pred", required=True)
    s.add_argument("--title", default="Results"); s.add_argument("--report", default=None)
    s.add_argument("--usd-per-mtok-in", type=float, default=None)
    s.add_argument("--usd-per-mtok-out", type=float, default=None)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
