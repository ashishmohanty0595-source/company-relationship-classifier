import json

import pytest

from relclass import baseline, entities, evaluate
from relclass.classify import Classifier, parse_response
from relclass.scrape import find_candidates, parse_feed
from relclass.taxonomy import ABSTAIN


# ---------- entity resolution ----------

def test_normalise_strips_legal_suffixes_and_domains():
    assert entities.normalise("NORDWERK Aktiengesellschaft") == "nordwerk"
    assert entities.normalise("Halden Chemicals GmbH") == "halden chemicals"
    assert entities.normalise("lumora.ai") == "lumora"


def test_resolve_merges_variants_but_not_distinct_companies():
    names = ["Nordwerk AG", "Nordwerk", "nordwerk.de", "Valtera Group", "Valtera Ventures"]
    res = entities.resolve(names)
    assert res.canonical["Nordwerk"] == res.canonical["nordwerk.de"] == res.canonical["Nordwerk AG"]
    # a corporate's venture arm is a different entity: must not be auto-merged
    assert res.canonical["Valtera Ventures"] != res.canonical["Valtera Group"]


# ---------- baseline ----------

@pytest.mark.parametrize("text,label", [
    ("X is in talks to acquire Y.", "mention"),
    ("X completed its acquisition of Y.", "acquisition"),
    ("X is running a pilot with Y.", "poc"),
    ("X led Y's Series A.", "investment"),
])
def test_baseline_rules(text, label):
    assert baseline.classify_text(text) == label


# ---------- LLM output parsing and abstention ----------

def test_parse_response_extracts_json_from_wrapped_text():
    out = parse_response('Here you go: {"label": "poc", "confidence": 0.9, "evidence": "pilot", "event_date": null}')
    assert out["label"] == "poc" and out["confidence"] == 0.9


def test_parse_response_rejects_unknown_label():
    with pytest.raises(ValueError):
        parse_response('{"label": "merger", "confidence": 0.9}')


class FakeClient:
    model = "fake-model"

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def complete(self, system, user):
        self.calls += 1
        return self.reply, 100, 20


def test_low_confidence_abstains_and_cache_avoids_second_call(tmp_path):
    client = FakeClient(json.dumps({"label": "partnership", "confidence": 0.4, "evidence": "", "event_date": None}))
    clf = Classifier(client, threshold=0.7, cache_path=tmp_path / "cache.jsonl")
    p1 = clf.classify("r1", "A", "B", "A and B teamed up.")
    p2 = clf.classify("r1", "A", "B", "A and B teamed up.")
    assert p1.label == ABSTAIN and p1.raw_label == "partnership"
    assert client.calls == 1 and p2.input_tokens == 0  # second call served from cache


def test_malformed_model_output_abstains(tmp_path):
    clf = Classifier(FakeClient("not json at all"), cache_path=None)
    assert clf.classify("r1", "A", "B", "text").label == ABSTAIN


# ---------- evaluation ----------

def test_evaluate_coverage_and_precision():
    gold = {"1": "poc", "2": "acquisition", "3": "mention", "4": "investment"}
    pred = {"1": "poc", "2": "acquisition", "3": "partnership", "4": ABSTAIN}
    res = evaluate.evaluate(gold, pred)
    assert res["coverage"] == 0.75
    assert res["precision_covered"] == pytest.approx(2 / 3)
    assert res["per_class"]["investment"]["recall"] == 0.0


def test_cost_per_record():
    c = evaluate.cost([(1000, 100), (1000, 100)], usd_per_mtok_in=1.0, usd_per_mtok_out=5.0)
    assert c["usd_per_record"] == pytest.approx((1000 * 1 + 100 * 5) / 1e6)


# ---------- scraping helpers (no network) ----------

def test_parse_feed_rss():
    xml = """<rss><channel><item><title>T</title><link>https://ex.com/a</link>
             <pubDate>Mon, 01 Dec 2025 10:00:00 GMT</pubDate></item></channel></rss>"""
    items = parse_feed(xml)
    assert items == [{"title": "T", "link": "https://ex.com/a", "published": "Mon, 01 Dec 2025 10:00:00 GMT"}]


def test_find_candidates_requires_both_companies_nearby():
    text = "Nordwerk AG reported results. It started a pilot with Gridnest. Unrelated sentence."
    found = find_candidates(text, ["Nordwerk AG"], ["Gridnest"], window=1)
    assert found and all("Gridnest" in s for _, _, s in found)
