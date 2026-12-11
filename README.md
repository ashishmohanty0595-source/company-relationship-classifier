# Company relationship classifier

Turning messy public text into **trusted relationship data** between corporates and technology companies: mention, partnership, pilot, implementation, investment or acquisition. Every record comes with a measured precision and a known cost per record.

I built this to show how I treat company data as a product: define the labels first, measure quality on a labelled sample, keep false positives out of the database, and know what every record costs.

## The problem

A data product that tracks which corporates work with which startups needs relationship records that are:

- **correct**: "in talks to acquire" is not an acquisition, and a pilot is not a rollout
- **deduplicated**: "Nordwerk AG", "NORDWERK Aktiengesellschaft" and "nordwerk.de" are one company
- **affordable**: classifying millions of news snippets has to cost cents, not euros, per thousand
- **honest about uncertainty**: records the model is unsure about go to a human, not to the database

## Pipeline

```mermaid
flowchart LR
  A[RSS / press-release feeds] -->|polite scraper| B[Candidate snippets<br/>both companies named]
  B --> C[Entity resolution<br/>normalise, block, fuzzy match]
  C --> D[LLM classifier<br/>JSON label, confidence, evidence, date]
  D -->|confidence >= threshold| E[(Relationship database)]
  D -->|below threshold or bad output| F[Human review queue]
  E --> G[Evaluation on labelled sample<br/>precision, coverage, cost per record]
```

| Step | Module | What it does |
|---|---|---|
| Scrape | `scrape.py` | Reads configured RSS / Atom feeds, respects `robots.txt`, rate-limits per host, extracts article text and keeps sentence windows where a watched corporate and startup are both named |
| Resolve | `entities.py` | Normalises names (case, accents, legal suffixes like GmbH / AG / Inc / S.p.A., domains), blocks on a short prefix, scores pairs with `rapidfuzz`, clusters with union-find. Pairs in a grey zone go to review instead of being merged |
| Classify | `classify.py` | Sends definitions and edge-case rules to an LLM (Anthropic or OpenAI), parses strict JSON, abstains below a confidence threshold, caches every response and records token usage |
| Baseline | `baseline.py` | Transparent keyword rules: the bar the LLM has to beat |
| Evaluate | `evaluate.py` | Coverage, precision on what would be written, per-class precision / recall / F1, confusion matrix, cost per record |

## Label definitions

| Label | Meaning |
|---|---|
| mention | Both named, no business relationship stated |
| partnership | Announced partnership or collaboration, no deployment |
| poc | Pilot, proof of concept or trial |
| implementation | Used in production, signed as customer, or rolled out beyond a pilot |
| investment | The corporate or its venture arm invested |
| acquisition | The corporate acquired, or signed to acquire, the startup |

Hard-case rules (also sent to the model, see `taxonomy.py`):

- Plans, talks, rumours and failed deals are at most a **mention**
- A pilot that led to a rollout is an **implementation**
- A corporate VC arm investing is an **investment**, not a partnership

## Results

All results below are on the sample data in `data/sample/`. **The companies in the sample are fictional**: I wrote 57 short news-style snippets covering every label plus deliberately hard cases (hedged deals, pilots that ended, spin-offs, third-party acquisitions), and labelled them myself.

### Entity resolution (35 raw names, 15 true companies)

- **Pairwise precision 100%, recall 81%**: 22 correct merges, 0 false merges, 5 missed
- Misses are deliberate trade-offs, e.g. "Lumora AI" vs "Lumora" and "Seaglass Bio" vs "Seaglass Biosciences": merging on a dropped word would also merge genuinely different companies
- Why precision first: a false merge silently attaches one company's deals to another; a missed merge only leaves a visible duplicate that a reviewer can fix

### Relationship classification

| Approach | Coverage | Precision on covered | Notes |
|---|---|---|---|
| Keyword baseline | 100% | 88% | Optimistic: I wrote the rules and the sample, so they share vocabulary. Weakest on `implementation` (recall 56%), where production use is described in many different ways |
| LLM classifier | run `make results` | run `make results` | Results and cost per record are written to `reports/results.md` |

Full per-class tables and confusion matrices are in [`reports/results.md`](reports/results.md).

## Design decisions and trade-offs

- **Precision over coverage.** A wrong "acquisition" in a product that feeds recommendations is worse than a missing one. The classifier abstains below a confidence threshold (default 0.7), and abstentions are counted in the report so coverage is never hidden.
- **What happens to records that can't be classified cleanly.** They are written to a review queue with the model's raw label, confidence and evidence quote, so a reviewer confirms in seconds instead of re-reading the article. Review decisions become new labelled examples.
- **Evidence and event dates.** The model must quote the sentence that supports its label and extract the event date when stated. That gives provenance for every record and correct event dating for signals.
- **Cost control.** Responses are cached on a hash of model + prompt version + input, so re-runs are free and results are reproducible. Snippets are sentence windows, not full articles, which keeps input tokens low. The report shows cost per record and per 1,000 records.
- **Versioned prompts.** Definitions live in one file (`taxonomy.py`) used by both the prompt and this README, and the prompt version is part of the cache key, so changing a definition triggers a clean re-run.
- **Polite scraping.** `robots.txt` is checked before every request, requests are rate-limited per host, and the scraper identifies itself.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
make install          # installs the package with the Anthropic SDK and pytest
make test             # 14 offline tests, no API key needed
make entities         # entity resolution on the sample, with precision / recall
make baseline         # keyword baseline predictions

export ANTHROPIC_API_KEY=...            # your key
make results PRICE_IN=<usd per M input tokens> PRICE_OUT=<usd per M output tokens>
```

To collect real candidates, add feeds to `config/feeds.txt` and company names to `config/corporates.txt` and `config/startups.txt`, then:

```bash
PYTHONPATH=src python -m relclass.cli scrape --feeds config/feeds.txt \
  --corporates config/corporates.txt --startups config/startups.txt
PYTHONPATH=src python -m relclass.cli classify --input data/output/candidates.jsonl
```

## What I would do next

- Label 200 to 300 real snippets with two annotators and report agreement, so the model's ceiling is known
- Tune the confidence threshold per label on a precision target (e.g. 95% for acquisitions)
- Add a second, cheaper pass: keyword baseline first, LLM only when the rules are unsure or disagree
- Track precision, coverage and cost monthly, and alert when a feed stops producing candidates

## Project layout

```
src/relclass/   taxonomy, scraping, entity resolution, classifier, baseline, evaluation, CLI
data/sample/    fictional labelled sample and company name variants (with gold entities)
config/         feeds and watchlists for real runs
tests/          offline tests for every step (mocked LLM, no network)
reports/        generated results
```
