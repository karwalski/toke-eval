# Cost per solved task: the Cost-of-Pass harness and its methodology

**Story:** 131.55 · **Status:** harness built, no run yet · **Date:** 2026-12-23
**Harness:** `scripts/cost_of_pass.py` · **Tests:** `benchmark/tests/test_cost_of_pass.py`
(synthetic inputs only)
**Consumers:** metric M5 of the 128.1 protocol (`toke-model/docs/training-reset-128.md`
§6.5), the M5 columns of the lane scorecard (`toke-model/docs/lane-scorecard.md`, 128.15),
and falsifier F4 of `toke/docs/about/positioning-2026-09.md` §8.

This document says what the harness measures, what it reads, how it prices, how it
computes confidence intervals and what it refuses to do. It contains **no result and no
price**. Anyone with the same inputs gets the same report, byte for byte.

---

## 1. What is measured

The unit is **money per solved task**, following Cost-of-Pass ("Cost-of-Pass: An Economic
Framework for Evaluating Language Models", arXiv 2504.13359). Their quantity is
the expected cost of one attempt divided by the probability that the attempt succeeds. Over
a fixed task set that is the same as:

```
cost_per_solved(arm, r) = Σ cost of every round ≤ r of every chain, solved or not
                          ÷ number of chains solved at or before round r
```

- A **chain** is one attempt at one task: the first generation (round 0) and up to three
  repair rounds (rounds 1–3), the loop shape fixed by protocol §6.6.
- **Failed attempts are paid for.** A chain that never passes still costs every round it
  ran. That is the whole point of the unit: a cheap model that fails often is not cheap.
- **Repair rounds are paid for.** A chain that passes at round 2 costs rounds 0, 1 and 2.
- **Solved** means the M2 definition of protocol §6.2: the program compiles and every test
  case passes on execution. Nothing else counts as solved.
- If no chain is solved the quantity is **undefined (infinite)**. The report says so in
  words; it never prints a number for it.

The harness reports the quantity at every **round cap** `r = 0, 1, 2, 3`. Cap 0 is the
one-shot figure (the G4 scorecard column); cap 3 is the repair-loop figure (G5, and the F4
headline). Both are always reported, so a loop's gain cannot be folded silently into the
one-shot number (protocol §8.1).

Energy per solved task is computed the same way, from an energy-factor table, and is
**always labelled as an estimate** (§4.3).

## 2. The four arms

The arm ids are fixed constants in the harness. A record with any other arm is refused.

| Arm id | Language | Model | Decoding | Status under Epic 140 |
|---|---|---|---|---|
| `toke+own-model` | toke | a model trained for toke | grammar-constrained, both ways reported | **Needs a model the owner trained.** The harness accepts the arm; no Claude agent produces one (AGENTS.md §11, 140.1). Reported as `not run` until then |
| `toke+frontier+cd` | toke | a named frontier model, card v2 prompt | the 131.52 grammar mask | Runnable without training. This is **Lane A** (128.10) and the pre-named toke arm for F4 |
| `python+frontier` | Python | the same frontier model | unconstrained | Runnable without training |
| `python+frontier+tcd` | Python | the same frontier model | type-constrained decoding | Runnable without training; the type-constrained decoder is an input still to be chosen (§7) |

The frontier model, its version and its prompt are the same in the three frontier arms;
only the language and the decoding vary. All arms run on the same tasks (§5).

## 3. Input 1: the attempts file

The runner (128.10 / 128.17 for the toke arms; the Python-arm runner for the others) writes
one JSON line per **(arm, task, sample, round)**:

```json
{"schema": "toke-eval/cop-call/1",
 "arm": "toke+frontier+cd", "task_id": "<BENCH-128 id>", "sample": 0, "round": 0,
 "model": "<key into the price table>", "date": "YYYY-MM-DD",
 "bench_sha": "<bench_sha256 of the frozen benchmark>",
 "tokens": {"input_uncached": 0, "input_cache_read": 0,
            "input_cache_write": 0, "output": 0},
 "compute_seconds": {"<resource>": 0.0},
 "calls": 1,
 "functional": false,
 "saw_expected_output": false}
```

- **Token classes are disjoint.** `input_uncached` + `input_cache_read` +
  `input_cache_write` is the whole prompt. The counts are the vendor's **billed** counts
  from the API's usage block, not a re-tokenisation; reasoning or thinking tokens are
  billed as output and go in `output`. These are billing tokens. They are not the M4 token
  lanes of the protocol, which are measured separately on published tokenizers.
- `compute_seconds` prices local work: a local model's GPU time, and any grammar-mask
  construction or decoding overhead the arm pays outside the API bill.
- `calls` is the number of model calls the round made (default 1); it only matters for a
  per-call energy factor.
- `functional` is this round's M2 outcome.
- `saw_expected_output: true` voids the run. The repair loop may see diagnostics, the
  program's own output and which cases failed with their inputs; it may never see an
  expected output (protocol §6.6).

## 4. Inputs 2–4: prices, energy, amortisation

### 4.1 The price table is a dated, cited input

No price is written into the harness, and none ships with it. The price table is a
separate file, stamped by SHA-256 in every report:

```json
{"schema": "toke-eval/cop-prices/1",
 "as_of": "YYYY-MM-DD",
 "currency": "<ISO 4217>",
 "models": {
   "<model key>": {"billing": "tokens",
                   "input_per_mtok": 0, "cache_read_per_mtok": 0,
                   "cache_write_per_mtok": 0, "output_per_mtok": 0,
                   "source": "<URL or document of the vendor's price page>",
                   "retrieved": "YYYY-MM-DD"},
   "<local model key>": {"billing": "compute",
                         "source": "<where the rate came from>",
                         "retrieved": "YYYY-MM-DD"}},
 "compute": {
   "<resource>": {"per_hour": 0, "source": "<rate card or cost basis>",
                  "retrieved": "YYYY-MM-DD"}}}
```

Rules the harness enforces:

1. Every model and compute entry carries a `source` and a `retrieved` date. An entry
   without them is refused.
2. A price `retrieved` more than `--max-price-age-days` (default 90) from the run date
   (the latest record date) is refused. Prices change; a report priced from an old table is
   a different report.
3. A model used in the attempts file with no entry is an error, not a default.
4. **Cache-aware pricing uses the vendor's own cache prices.** The landscape review's
   "cached reads cost about a tenth" is a rule of thumb; the harness never assumes it.
   `cache_read_per_mtok` and `cache_write_per_mtok` are taken from the price page. A vendor
   that offers no cache class has `null` there, and then any record with tokens in that
   class is an error, because it cannot be priced.
5. One currency per table. Money is never converted inside the harness.
6. A `compute`-billed model (a local model) has no token prices, and each of its rounds
   must record `compute_seconds`.

The prices for a real run are chosen when the frontier model is named, and the table is
committed beside the run's report. Naming the model and its version is an open owner
recommendation in 128.15 (decision D7, 2026-11-15).

### 4.2 Training amortisation (the trained arm only)

For `toke+own-model` an optional table spreads the training cost over a **declared** task
volume:

```json
{"schema": "toke-eval/cop-amortise/1",
 "arms": {"toke+own-model": {"training_cost": 0, "declared_task_volume": 1,
                             "source": "<how the cost was computed>",
                             "retrieved": "YYYY-MM-DD"}}}
```

The report gives `cost_per_solved_amortised` **beside** the un-amortised figure, never in
place of it (protocol §6.5). The declared volume is stated in the scorecard row; a result
that depends on it says so.

### 4.3 Energy is an estimate, with its method stated

```json
{"schema": "toke-eval/cop-energy/1",
 "models":  {"<API model key>": {"wh_per_call": 0, "method": "<e.g. vendor median-prompt figure>",
                                 "source": "...", "retrieved": "YYYY-MM-DD"}},
 "compute": {"<resource>": {"watts": 0, "pue": 1.0, "method": "<e.g. device TDP x PUE>",
                            "source": "...", "retrieved": "YYYY-MM-DD"}}}
```

Per round: `wh_per_call × calls` for an API model, plus `seconds × watts × PUE / 3600` for
each compute resource (protocol §6.5: GPU-hours × TDP × PUE for local work, a vendor
per-prompt figure for API work). A token-billed model with no factor is an error. With no
energy table at all the report says `not estimated`; it never reports zero. Energy is never
presented as measured.

## 5. Pairing and validation

The harness refuses, listing every problem at once and exiting 2:

- records in more than one `bench_sha` (a mixed run is not comparable);
- a round past 3, a gap or duplicate in a chain's rounds, or a round after the chain was
  solved (the loop stops on success);
- any arm that ran missing a task another arm ran (**arms are paired by task id**), or
  tasks with different sample counts within an arm;
- any unknown arm, unpriceable token class or unpriced resource (§4.1).

A chain that stops unsolved before round 3 is allowed and counted
(`unsolved_early_stops`), because the runner may stop a chain that cannot continue; the
count is in the report so a runner that quits early to save money is visible.

## 6. Confidence intervals

- **Paired percentile bootstrap by task id, 10,000 resamples, seed 128** by default
  (protocol §5.4; the seed is recorded in the report). One resample matrix of task indices
  is drawn and shared by every arm, so every comparison is paired.
- Each resample recomputes `Σ cost ÷ Σ solved` over the resampled tasks; the 95% interval
  is the 2.5th and 97.5th percentiles (no interpolation). A resample with no solved chain
  is infinite, and an upper bound can therefore be reported as `"inf"`.
- **Ratios** between arms are computed per resample, `cost_per_solved(a) ÷
  cost_per_solved(b)`. `a_cheaper_at_95` is true iff the ratio's upper bound is below 1
  ("a being dearer is ruled out at 95%", the protocol §7.1(b) rule); `a_dearer_at_95` iff
  the lower bound is above 1. If some resample is undefined on both sides (no solve in
  either arm) the ratio CI is reported as undefined (`null`).
- Reported comparisons, at caps 0 and 3: `toke+frontier+cd` vs each Python arm,
  `toke+own-model` vs `toke+frontier+cd` and vs `python+frontier+tcd`, and
  `python+frontier+tcd` vs `python+frontier`. An arm that did not run makes its
  comparisons `not run`.

## 7. The F4 verdict

F4 (`positioning-2026-09.md` §8) fires if toke does not beat Python + frontier +
type-constrained decoding on cost per solved task, same tasks, failed attempts and
cache-aware input priced. Owner decision D7 (2026-11-15) pre-names Lane A as the toke arm
and asks for a ratio CI. The harness therefore computes, at round cap 3:

> ratio = cost_per_solved(`toke+frontier+cd`) ÷ cost_per_solved(`python+frontier+tcd`).
> **toke beats** iff the ratio's 95% upper bound is below 1. Otherwise **F4 fires.**

The toke arm is a command-line choice (`--f4-toke-arm`), defaulting to Lane A. It must be
named before the run; choosing it after seeing both reports would be the post-hoc
selection the pre-registration exists to stop.

## 8. What the harness does not do

- **It makes no model calls.** It prices a run that a runner has already made.
- **It ships no prices.** §4.1.
- **It does not choose the arms' inputs.** Still to be supplied before a real run: the
  frozen BENCH-128 (128.1a, blocked); the named frontier model and its dated price table
  (128.15); the Python arms' versions of the same tasks with the same tests (filed as
  131.153); and the type-constrained decoder for the Python arm (filed as 131.154).
- **It does not measure M4.** Billing tokens are a vendor's count for pricing; M4 is a
  per-tokenizer count of the solutions and lives in the token-efficiency tooling.

## 9. Re-running

```sh
python3 scripts/cost_of_pass.py \
    --attempts <run>.jsonl --prices <prices>.json \
    [--energy <energy>.json] [--amortise <amortise>.json] \
    --out cop_report.json --csv cop_per_task.csv
```

The report records the SHA-256 of every input file, the `bench_sha`, the run date, the
currency and the bootstrap settings. The per-task CSV (cost and solved count at each round
cap, per arm and task) is published with every report so the aggregation can be recomputed
independently (TEMSpec §5.3).

## 10. References

- "Cost-of-Pass: An Economic Framework for Evaluating Language Models." arXiv 2504.13359
  (OpenReview vC9S20zsgN).
- `toke-model/docs/training-reset-128.md` §5.4, §6.2, §6.5, §6.6, §7.1, §8.1 (the 128.1
  protocol).
- `toke/docs/about/positioning-2026-09.md` §8 (F4) and owner decision D7, row 128.15.
- `toke/docs/about/landscape-2026-09.md`, row 131.55.
