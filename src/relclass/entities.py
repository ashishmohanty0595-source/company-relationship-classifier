"""Company entity resolution: normalise names, block, fuzzy-match, cluster.

Approach
--------
1. Normalise: lowercase, strip accents and punctuation, drop legal suffixes
   (GmbH, AG, Inc, Ltd, SE, ...), collapse whitespace.
2. Block on the first 4 characters of the normalised name so we only compare
   plausible pairs (keeps it O(n * block size) instead of O(n^2)).
3. Score pairs with rapidfuzz token_sort_ratio; also match if one normalised
   name equals the other's domain stem.
4. Union-find over matched pairs -> clusters -> one canonical id per cluster.

Precision matters more than recall here: a false merge silently corrupts
relationship data, a missed merge only leaves a duplicate. Hence a high
threshold and a manual review band.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from rapidfuzz import fuzz

LEGAL_SUFFIXES = {
    "gmbh", "ag", "se", "kg", "kgaa", "ug", "mbh", "co", "inc", "incorporated", "corp",
    "corporation", "ltd", "limited", "llc", "plc", "sa", "sas", "sarl", "bv", "nv", "oy",
    "ab", "as", "spa", "srl", "aktiengesellschaft", "holding", "group", "the",
}

MATCH_THRESHOLD = 92   # auto-merge at or above
REVIEW_THRESHOLD = 85  # between review and match: send to human review


def normalise(name: str) -> str:
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    text = text.lower().replace("&", " and ")
    text = re.sub(r"https?://|www\.", "", text)
    text = re.sub(r"\.(com|de|io|ai|co|net|org|eu)\b", "", text)
    text = text.replace(".", "")  # "S.p.A." -> "spa", "Inc." -> "inc"
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    tokens = [t for t in text.split() if t not in LEGAL_SUFFIXES]
    return " ".join(tokens)


@dataclass
class Resolution:
    canonical: dict[str, str] = field(default_factory=dict)   # raw name -> canonical name
    review_pairs: list[tuple[str, str, float]] = field(default_factory=list)


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def resolve(names: list[str]) -> Resolution:
    """Cluster raw company names. The canonical name is the most frequent raw
    spelling in the cluster (ties broken by the shortest)."""
    uf = _UnionFind()
    norm = {n: normalise(n) for n in names}
    for n in names:
        uf.find(n)

    blocks: dict[str, list[str]] = {}
    for raw, nn in norm.items():
        if nn:
            # block on the first 4 characters so small typos still get compared
            blocks.setdefault(nn.split()[0][:4], []).append(raw)

    out = Resolution()
    seen: set[tuple[str, str]] = set()
    for members in blocks.values():
        uniq = sorted(set(members))
        for i, a in enumerate(uniq):
            for b in uniq[i + 1:]:
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                na, nb = norm[a], norm[b]
                score = 100.0 if na == nb else fuzz.token_sort_ratio(na, nb)
                if score >= MATCH_THRESHOLD:
                    uf.union(a, b)
                elif score >= REVIEW_THRESHOLD:
                    out.review_pairs.append((a, b, round(score, 1)))

    clusters: dict[str, list[str]] = {}
    for n in names:
        clusters.setdefault(uf.find(n), []).append(n)
    for members in clusters.values():
        counts: dict[str, int] = {}
        for m in members:
            counts[m] = counts.get(m, 0) + 1
        best = sorted(counts, key=lambda m: (-counts[m], len(m), m))[0]
        for m in members:
            out.canonical[m] = best
    return out


def pairwise_scores(pred: dict[str, str], gold: dict[str, str]) -> dict:
    """Pairwise precision/recall: a pair of raw names is positive if they share an entity."""
    names = sorted(set(pred) & set(gold))
    tp = fp = fn = 0
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            same_pred = pred[a] == pred[b]
            same_gold = gold[a] == gold[b]
            tp += same_pred and same_gold
            fp += same_pred and not same_gold
            fn += same_gold and not same_pred
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    return {"precision": precision, "recall": recall, "true_merges": tp, "false_merges": fp, "missed_merges": fn}
