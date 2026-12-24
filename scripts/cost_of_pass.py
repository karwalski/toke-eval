#!/usr/bin/env python3
"""Cost-of-Pass harness: cost and energy per solved task, four arms (story 131.55).

Methodology: docs/cost-of-pass.md. Accounting follows Cost-of-Pass (arXiv
2504.13359): the money spent on every attempt, failed ones and every repair
round included, divided by the number of tasks solved. Input is priced
cache-aware (uncached, cache-read and cache-write tokens are three separate
lines on the bill).

This script makes no model calls. It reads:

  --attempts  JSONL, one record per (arm, task, sample, round): the billable
              usage of that round and whether its program passed every test
              case (the M2 definition of the 128.1 protocol, section 6.2).
              A runner writes this file; the format is in the doc.
  --prices    a dated price table. Every price carries its own source and
              retrieval date. Nothing is priced from a default, and a price
              older than --max-price-age-days at the run date is refused.
  --energy    optional energy-factor table. Energy is always an estimate and
              is labelled with its method; without the table it is reported
              as not estimated, never as zero.
  --amortise  optional training amortisation for an arm whose model was
              trained for this purpose (reported beside, never instead of,
              the un-amortised figure).

Any input the accounting cannot price exactly is an error, not a guess: the
script lists every problem and exits 2.

Usage:
    python3 scripts/cost_of_pass.py --attempts run.jsonl --prices prices.json \\
        --out cop_report.json --csv cop_per_task.csv
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# The four arms of 131.55. Ids are fixed so a report can never mislabel an arm.
ARM_OWN_MODEL = "toke+own-model"
ARM_TOKE_CD = "toke+frontier+cd"
ARM_PY = "python+frontier"
ARM_PY_TCD = "python+frontier+tcd"
ARMS = (ARM_OWN_MODEL, ARM_TOKE_CD, ARM_PY, ARM_PY_TCD)

MAX_ROUND = 3  # repair-loop cap (128.1 section 6.6)
TOKEN_CLASSES = ("input_uncached", "input_cache_read", "input_cache_write", "output")
PRICE_FIELD = {
    "input_uncached": "input_per_mtok",
    "input_cache_read": "cache_read_per_mtok",
    "input_cache_write": "cache_write_per_mtok",
    "output": "output_per_mtok",
}
CALL_SCHEMA = "toke-eval/cop-call/1"
PRICE_SCHEMA = "toke-eval/cop-prices/1"
ENERGY_SCHEMA = "toke-eval/cop-energy/1"
AMORT_SCHEMA = "toke-eval/cop-amortise/1"
REPORT_SCHEMA = "toke-eval/cop-report/1"


class InputError(Exception):
    """Raised with every problem found, so one run reports them all."""

    def __init__(self, problems: list[str]):
        super().__init__("\n".join(problems))
        self.problems = problems


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _date(value: object, where: str, problems: list[str]) -> dt.date | None:
    if not isinstance(value, str):
        problems.append(f"{where}: date missing (want YYYY-MM-DD)")
        return None
    try:
        return dt.date.fromisoformat(value)
    except ValueError:
        problems.append(f"{where}: {value!r} is not a YYYY-MM-DD date")
        return None


def _number(value: object) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0)


def _cited(entry: dict, where: str, problems: list[str]) -> dt.date | None:
    src = entry.get("source")
    if not isinstance(src, str) or not src.strip():
        problems.append(f"{where}: no source (a price or factor must cite where it came from)")
    return _date(entry.get("retrieved"), f"{where}.retrieved", problems)


@dataclass
class Prices:
    currency: str
    as_of: dt.date
    models: dict[str, dict]
    compute: dict[str, dict]
    retrieved: dict[str, dt.date] = field(default_factory=dict)


def load_prices(path: Path) -> Prices:
    problems: list[str] = []
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputError([f"prices: cannot read {path}: {exc}"]) from exc
    if doc.get("schema") != PRICE_SCHEMA:
        problems.append(f"prices: schema must be {PRICE_SCHEMA!r}")
    currency = doc.get("currency")
    if not isinstance(currency, str) or not currency:
        problems.append("prices: currency missing (one currency per table)")
    as_of = _date(doc.get("as_of"), "prices.as_of", problems)
    models = doc.get("models") or {}
    compute = doc.get("compute") or {}
    if not isinstance(models, dict) or not isinstance(compute, dict):
        raise InputError(problems + ["prices: models and compute must be objects"])
    retrieved: dict[str, dt.date] = {}
    for name, entry in models.items():
        where = f"prices.models[{name!r}]"
        if not isinstance(entry, dict):
            problems.append(f"{where}: must be an object")
            continue
        got = _cited(entry, where, problems)
        if got:
            retrieved[f"model:{name}"] = got
        billing = entry.get("billing")
        if billing == "tokens":
            for req in ("input_per_mtok", "output_per_mtok"):
                if not _number(entry.get(req)):
                    problems.append(f"{where}.{req}: must be a non-negative number")
            for opt in ("cache_read_per_mtok", "cache_write_per_mtok"):
                val = entry.get(opt)
                if val is not None and not _number(val):
                    problems.append(f"{where}.{opt}: must be a non-negative number or null"
                                    " (null = the vendor offers no such class)")
        elif billing == "compute":
            for f in PRICE_FIELD.values():
                if entry.get(f) is not None:
                    problems.append(f"{where}.{f}: a compute-billed model has no token prices")
        else:
            problems.append(f"{where}.billing: must be 'tokens' or 'compute'")
    for name, entry in compute.items():
        where = f"prices.compute[{name!r}]"
        if not isinstance(entry, dict):
            problems.append(f"{where}: must be an object")
            continue
        got = _cited(entry, where, problems)
        if got:
            retrieved[f"compute:{name}"] = got
        if not _number(entry.get("per_hour")):
            problems.append(f"{where}.per_hour: must be a non-negative number")
    if problems:
        raise InputError(problems)
    return Prices(currency, as_of, models, compute, retrieved)  # type: ignore[arg-type]


@dataclass
class Energy:
    models: dict[str, dict]
    compute: dict[str, dict]


def load_energy(path: Path) -> Energy:
    problems: list[str] = []
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputError([f"energy: cannot read {path}: {exc}"]) from exc
    if doc.get("schema") != ENERGY_SCHEMA:
        problems.append(f"energy: schema must be {ENERGY_SCHEMA!r}")
    models = doc.get("models") or {}
    compute = doc.get("compute") or {}
    for name, entry in models.items():
        where = f"energy.models[{name!r}]"
        _cited(entry, where, problems)
        if not _number(entry.get("wh_per_call")):
            problems.append(f"{where}.wh_per_call: must be a non-negative number")
        if not isinstance(entry.get("method"), str) or not entry["method"]:
            problems.append(f"{where}.method: say how the figure was obtained")
    for name, entry in compute.items():
        where = f"energy.compute[{name!r}]"
        _cited(entry, where, problems)
        if not _number(entry.get("watts")):
            problems.append(f"{where}.watts: must be a non-negative number")
        pue = entry.get("pue")
        if not _number(pue) or pue < 1:
            problems.append(f"{where}.pue: must be a number >= 1")
        if not isinstance(entry.get("method"), str) or not entry["method"]:
            problems.append(f"{where}.method: say how the figure was obtained")
    if problems:
        raise InputError(problems)
    return Energy(models, compute)


def load_amortisation(path: Path) -> dict[str, dict]:
    problems: list[str] = []
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputError([f"amortise: cannot read {path}: {exc}"]) from exc
    if doc.get("schema") != AMORT_SCHEMA:
        problems.append(f"amortise: schema must be {AMORT_SCHEMA!r}")
    arms = doc.get("arms") or {}
    for arm, entry in arms.items():
        where = f"amortise.arms[{arm!r}]"
        if arm not in ARMS:
            problems.append(f"{where}: unknown arm")
        _cited(entry, where, problems)
        if not _number(entry.get("training_cost")):
            problems.append(f"{where}.training_cost: must be a non-negative number")
        vol = entry.get("declared_task_volume")
        if not isinstance(vol, int) or isinstance(vol, bool) or vol <= 0:
            problems.append(f"{where}.declared_task_volume: must be a positive integer")
    if problems:
        raise InputError(problems)
    return arms


@dataclass
class Round:
    arm: str
    task_id: str
    sample: int
    round: int
    model: str
    date: dt.date
    tokens: dict[str, int]
    compute_seconds: dict[str, float]
    calls: int
    functional: bool


def load_attempts(path: Path) -> tuple[list[Round], str]:
    problems: list[str] = []
    rounds: list[Round] = []
    bench_shas: set[str] = set()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise InputError([f"attempts: cannot read {path}: {exc}"]) from exc
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        where = f"attempts:{n}"
        before = len(problems)
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            problems.append(f"{where}: not JSON ({exc})")
            continue
        if rec.get("schema") != CALL_SCHEMA:
            problems.append(f"{where}: schema must be {CALL_SCHEMA!r}")
            continue
        if rec.get("saw_expected_output"):
            problems.append(f"{where}: the repair loop saw a test's expected output;"
                            " the run is void (128.1 section 6.6)")
        arm = rec.get("arm")
        if arm not in ARMS:
            problems.append(f"{where}: arm {arm!r} is not one of {', '.join(ARMS)}")
        task_id = rec.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            problems.append(f"{where}: task_id missing")
        sample = rec.get("sample", 0)
        rnd = rec.get("round")
        for name, val in (("sample", sample), ("round", rnd)):
            if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                problems.append(f"{where}: {name} must be a non-negative integer")
        if isinstance(rnd, int) and rnd > MAX_ROUND:
            problems.append(f"{where}: round {rnd} is past the repair cap of {MAX_ROUND}")
        model = rec.get("model")
        if not isinstance(model, str) or not model:
            problems.append(f"{where}: model missing")
        date = _date(rec.get("date"), f"{where}.date", problems)
        bench = rec.get("bench_sha")
        if not isinstance(bench, str) or not bench:
            problems.append(f"{where}: bench_sha missing")
        else:
            bench_shas.add(bench)
        functional = rec.get("functional")
        if not isinstance(functional, bool):
            problems.append(f"{where}: functional must be true or false")
        toks = rec.get("tokens") or {}
        unknown = set(toks) - set(TOKEN_CLASSES)
        if unknown:
            problems.append(f"{where}: unknown token classes {sorted(unknown)}")
        tokens = {}
        for cls in TOKEN_CLASSES:
            val = toks.get(cls, 0)
            if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                problems.append(f"{where}: tokens.{cls} must be a non-negative integer")
                val = 0
            tokens[cls] = val
        comp = rec.get("compute_seconds") or {}
        compute = {}
        for res, secs in comp.items():
            if not _number(secs):
                problems.append(f"{where}: compute_seconds[{res!r}] must be a non-negative number")
            else:
                compute[res] = float(secs)
        calls = rec.get("calls", 1)
        if not isinstance(calls, int) or isinstance(calls, bool) or calls < 1:
            problems.append(f"{where}: calls must be a positive integer")
            calls = 1
        if len(problems) > before:
            continue
        rounds.append(Round(arm, task_id, sample, rnd, model, date, tokens,  # type: ignore[arg-type]
                            compute, calls, functional))  # type: ignore[arg-type]
    if len(bench_shas) > 1:
        problems.append(f"attempts: records carry {len(bench_shas)} different bench_sha values;"
                        " a run on mixed benchmarks is not comparable")
    if not rounds and not problems:
        problems.append("attempts: no records")
    if problems:
        raise InputError(problems)
    return rounds, next(iter(bench_shas))


# ---------------------------------------------------------------------------
# Pricing
# ---------------------------------------------------------------------------


def price_round(r: Round, prices: Prices, problems: list[str]) -> dict[str, float]:
    """Cost of one round, by line item. Problems are appended, never guessed."""
    where = f"{r.arm}/{r.task_id}/s{r.sample}/r{r.round}"
    out = {cls: 0.0 for cls in TOKEN_CLASSES}
    out["compute"] = 0.0
    entry = prices.models.get(r.model)
    if entry is None:
        problems.append(f"{where}: model {r.model!r} has no entry in the price table")
        return out
    if entry["billing"] == "tokens":
        for cls in TOKEN_CLASSES:
            n = r.tokens[cls]
            rate = entry.get(PRICE_FIELD[cls])
            if rate is None:
                if n:
                    problems.append(f"{where}: {n} {cls} tokens but {r.model!r} has no"
                                    f" {PRICE_FIELD[cls]} price")
                continue
            out[cls] = n * rate / 1_000_000
    elif not r.compute_seconds:
        problems.append(f"{where}: {r.model!r} is compute-billed but the round records"
                        " no compute_seconds")
    for res, secs in r.compute_seconds.items():
        rate = prices.compute.get(res)
        if rate is None:
            problems.append(f"{where}: compute resource {res!r} has no entry in the price table")
            continue
        out["compute"] += secs * rate["per_hour"] / 3600
    return out


def energy_round(r: Round, energy: Energy, prices: Prices, problems: list[str]) -> float:
    """Estimated Wh for one round. A token-billed (API) model needs its own
    factor; a compute-billed (local) model is estimated from its compute time."""
    where = f"{r.arm}/{r.task_id}/s{r.sample}/r{r.round}"
    wh = 0.0
    entry = energy.models.get(r.model)
    billing = prices.models.get(r.model, {}).get("billing")
    if entry is None and billing == "tokens":
        problems.append(f"{where}: model {r.model!r} has no energy factor")
    elif entry is not None:
        wh += entry["wh_per_call"] * r.calls
    for res, secs in r.compute_seconds.items():
        fac = energy.compute.get(res)
        if fac is None:
            problems.append(f"{where}: compute resource {res!r} has no energy factor")
            continue
        wh += secs * fac["watts"] * fac["pue"] / 3600
    return wh


# ---------------------------------------------------------------------------
# Chains and per-task outcomes
# ---------------------------------------------------------------------------


@dataclass
class TaskOutcome:
    """One (arm, task): all its samples summed, at each round cap 0..3."""

    cost: list[float]          # cumulative money at round cap r
    solved: list[int]          # chains solved at or before round r
    chains: int
    energy: list[float] | None
    tokens: list[dict[str, int]]
    solved_round: list[int | None]  # per sample


def build_outcomes(rounds: list[Round], prices: Prices, energy: Energy | None,
                   max_price_age_days: int) -> tuple[dict[str, dict[str, TaskOutcome]], dict]:
    problems: list[str] = []
    run_date = max(r.date for r in rounds)
    for key, got in sorted(prices.retrieved.items()):
        gap = abs((run_date - got).days)
        if gap > max_price_age_days:
            problems.append(f"prices {key}: retrieved {got} is {gap} days from the run date"
                            f" {run_date} (limit {max_price_age_days})")
    chains: dict[tuple[str, str, int], list[Round]] = defaultdict(list)
    for r in rounds:
        chains[(r.arm, r.task_id, r.sample)].append(r)
    per: dict[str, dict[str, TaskOutcome]] = defaultdict(dict)
    early_stops: dict[str, int] = defaultdict(int)
    for (arm, task, sample), chain in sorted(chains.items()):
        chain.sort(key=lambda r: r.round)
        where = f"{arm}/{task}/s{sample}"
        idx = [r.round for r in chain]
        if idx != list(range(len(chain))):
            problems.append(f"{where}: rounds {idx} are not 0..n contiguous"
                            " (a missing or duplicate round cannot be priced)")
            continue
        solved_at = next((r.round for r in chain if r.functional), None)
        if solved_at is not None and solved_at != chain[-1].round:
            problems.append(f"{where}: solved at round {solved_at} but the loop continued"
                            f" to round {chain[-1].round}")
            continue
        if solved_at is None and chain[-1].round < MAX_ROUND:
            early_stops[arm] += 1
        out = per[arm].get(task)
        if out is None:
            out = TaskOutcome([0.0] * (MAX_ROUND + 1), [0] * (MAX_ROUND + 1), 0,
                              [0.0] * (MAX_ROUND + 1) if energy else None,
                              [{c: 0 for c in TOKEN_CLASSES} for _ in range(MAX_ROUND + 1)],
                              [])
            per[arm][task] = out
        out.chains += 1
        out.solved_round.append(solved_at)
        for r in chain:
            items = price_round(r, prices, problems)
            cost = sum(items.values())
            wh = energy_round(r, energy, prices, problems) if energy else 0.0
            for cap in range(r.round, MAX_ROUND + 1):
                out.cost[cap] += cost
                if out.energy is not None:
                    out.energy[cap] += wh
                for c in TOKEN_CLASSES:
                    out.tokens[cap][c] += r.tokens[c]
        if solved_at is not None:
            for cap in range(solved_at, MAX_ROUND + 1):
                out.solved[cap] += 1
    # Pairing: every arm that ran must cover the same tasks with the same samples.
    task_sets = {arm: set(t) for arm, t in per.items()}
    if task_sets:
        union = set().union(*task_sets.values())
        for arm, ts in sorted(task_sets.items()):
            missing = sorted(union - ts)
            if missing:
                problems.append(f"{arm}: {len(missing)} task(s) attempted by another arm are"
                                f" missing here (first: {missing[0]}); arms must be paired")
        for arm, outs in sorted(per.items()):
            counts = {o.chains for o in outs.values()}
            if len(counts) > 1:
                problems.append(f"{arm}: tasks carry different sample counts {sorted(counts)}")
    if problems:
        raise InputError(problems)
    return per, {"run_date": run_date.isoformat(), "unsolved_early_stops": dict(early_stops)}


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def _ratio(cost: np.ndarray, solved: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(solved > 0, cost / np.where(solved > 0, solved, 1), np.inf)


def _ci(values: np.ndarray) -> list[float | str] | None:
    if np.isnan(values).any():
        return None
    lo, hi = np.quantile(values, [0.025, 0.975], method="inverted_cdf")
    return [_num(lo), _num(hi)]


def _num(x: float) -> float | str:
    return "inf" if math.isinf(x) else float(x)


def bootstrap(per: dict[str, dict[str, TaskOutcome]], resamples: int, seed: int
              ) -> tuple[list[str], dict[str, dict[int, np.ndarray]]]:
    """Paired percentile bootstrap: one task-index matrix shared by every arm.

    Returns, per arm and round cap, the resampled cost-per-solved values.
    """
    tasks = sorted(next(iter(per.values())))
    n = len(tasks)
    rng = np.random.default_rng(seed)
    out: dict[str, dict[int, list[np.ndarray]]] = {
        arm: {cap: [] for cap in range(MAX_ROUND + 1)} for arm in per}
    arrays = {
        arm: {cap: (np.array([per[arm][t].cost[cap] for t in tasks]),
                    np.array([per[arm][t].solved[cap] for t in tasks], dtype=float))
              for cap in range(MAX_ROUND + 1)}
        for arm in per}
    done = 0
    while done < resamples:
        k = min(1000, resamples - done)
        idx = rng.integers(0, n, size=(k, n))
        for arm in per:
            for cap in range(MAX_ROUND + 1):
                c, s = arrays[arm][cap]
                out[arm][cap].append(_ratio(c[idx].sum(axis=1), s[idx].sum(axis=1)))
        done += k
    return tasks, {arm: {cap: np.concatenate(v) for cap, v in caps.items()}
                   for arm, caps in out.items()}


def _ratio_of_cops(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return a / b  # inf/inf -> nan (undefined), finite/inf -> 0, inf/finite -> inf


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def summarise(per: dict[str, dict[str, TaskOutcome]], boot: dict[str, dict[int, np.ndarray]],
              amort: dict[str, dict], meta: dict) -> dict:
    arms: dict[str, dict] = {}
    for arm in ARMS:
        if arm not in per:
            arms[arm] = {"status": "not run"}
            continue
        outs = per[arm].values()
        n_tasks = len(per[arm])
        n_chains = sum(o.chains for o in outs)
        caps = []
        for cap in range(MAX_ROUND + 1):
            cost = sum(o.cost[cap] for o in outs)
            solved = sum(o.solved[cap] for o in outs)
            tok = {c: sum(o.tokens[cap][c] for o in outs) for c in TOKEN_CLASSES}
            row: dict = {
                "round_cap": cap,
                "chains_solved": solved,
                "solve_rate": solved / n_chains,
                "cost_total": cost,
                "cost_per_chain": cost / n_chains,
                "cost_per_solved": cost / solved if solved else None,
                "cost_per_solved_ci95": _ci(boot[arm][cap]),
                "billed_tokens": tok,
                "billed_tokens_per_solved": ({c: v / solved for c, v in tok.items()}
                                             if solved else None),
            }
            if not solved:
                row["note"] = "no chain solved: cost per solved task is undefined (infinite)"
            first = next(iter(outs))
            if first.energy is not None:
                wh = sum(o.energy[cap] for o in outs)  # type: ignore[index]
                row["energy_wh_estimated"] = wh
                row["energy_wh_per_solved_estimated"] = wh / solved if solved else None
            if arm in amort:
                a = amort[arm]
                share = a["training_cost"] / a["declared_task_volume"] * n_tasks
                row["amortised_training_cost"] = share
                row["cost_per_solved_amortised"] = (cost + share) / solved if solved else None
            caps.append(row)
        arms[arm] = {
            "status": "run",
            "tasks": n_tasks,
            "chains": n_chains,
            "samples_per_task": n_chains // n_tasks,
            "unsolved_early_stops": meta["unsolved_early_stops"].get(arm, 0),
            "by_round_cap": caps,
        }
    return arms


def compare(boot: dict[str, dict[int, np.ndarray]], per: dict[str, dict[str, TaskOutcome]],
            a: str, b: str, cap: int) -> dict:
    if a not in per or b not in per:
        return {"a": a, "b": b, "round_cap": cap, "status": "not run"}
    ca = sum(o.cost[cap] for o in per[a].values())
    sa = sum(o.solved[cap] for o in per[a].values())
    cb = sum(o.cost[cap] for o in per[b].values())
    sb = sum(o.solved[cap] for o in per[b].values())
    point = None
    if sa and sb and cb:
        point = (ca / sa) / (cb / sb)
    ci = _ci(_ratio_of_cops(boot[a][cap], boot[b][cap]))
    upper_below_1 = ci is not None and not isinstance(ci[1], str) and ci[1] < 1
    lower_above_1 = ci is not None and (ci[0] == "inf" or (not isinstance(ci[0], str)
                                                           and ci[0] > 1))
    return {"a": a, "b": b, "round_cap": cap, "status": "run",
            "ratio_cost_per_solved": point, "ratio_ci95": ci,
            "a_cheaper_at_95": upper_below_1, "a_dearer_at_95": lower_above_1}


def run(attempts: Path, prices_path: Path, energy_path: Path | None,
        amort_path: Path | None, resamples: int, seed: int, max_price_age_days: int,
        f4_toke_arm: str) -> tuple[dict, dict[str, dict[str, TaskOutcome]]]:
    rounds, bench_sha = load_attempts(attempts)
    prices = load_prices(prices_path)
    energy = load_energy(energy_path) if energy_path else None
    amort = load_amortisation(amort_path) if amort_path else {}
    per, meta = build_outcomes(rounds, prices, energy, max_price_age_days)
    _, boot = bootstrap(per, resamples, seed)
    comparisons = [compare(boot, per, a, b, cap)
                   for a, b in ((ARM_TOKE_CD, ARM_PY_TCD), (ARM_TOKE_CD, ARM_PY),
                                (ARM_OWN_MODEL, ARM_TOKE_CD), (ARM_OWN_MODEL, ARM_PY_TCD),
                                (ARM_PY_TCD, ARM_PY))
                   for cap in (0, MAX_ROUND)]
    f4 = compare(boot, per, f4_toke_arm, ARM_PY_TCD, MAX_ROUND)
    if f4["status"] == "run":
        f4["verdict"] = ("toke beats python+frontier+tcd (ratio CI upper bound below 1)"
                         if f4["a_cheaper_at_95"] else
                         "F4 falsifier fires: toke does not beat python+frontier+tcd"
                         " at 95% on cost per solved task")
    report = {
        "schema": REPORT_SCHEMA,
        "inputs": {
            "attempts_sha256": _sha256(attempts),
            "prices_sha256": _sha256(prices_path),
            "prices_as_of": prices.as_of.isoformat(),
            "energy_sha256": _sha256(energy_path) if energy_path else None,
            "amortise_sha256": _sha256(amort_path) if amort_path else None,
            "bench_sha": bench_sha,
            "run_date": meta["run_date"],
            "currency": prices.currency,
            "bootstrap": {"resamples": resamples, "seed": seed,
                          "method": "percentile, paired by task_id"},
        },
        "energy": ("estimated; see each factor's method in the energy table"
                   if energy else "not estimated (no energy table given)"),
        "arms": summarise(per, boot, amort, meta),
        "comparisons": comparisons,
        "f4": {"toke_arm": f4_toke_arm, **f4},
    }
    return report, per


def write_csv(per: dict[str, dict[str, TaskOutcome]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "task_id", "chains", "solved_rounds",
                    *[f"cost_r{c}" for c in range(MAX_ROUND + 1)],
                    *[f"solved_r{c}" for c in range(MAX_ROUND + 1)]])
        for arm in ARMS:
            for task, o in sorted(per.get(arm, {}).items()):
                w.writerow([arm, task, o.chains,
                            ";".join("-" if s is None else str(s) for s in o.solved_round),
                            *[repr(c) for c in o.cost], *o.solved])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--attempts", type=Path, required=True)
    ap.add_argument("--prices", type=Path, required=True)
    ap.add_argument("--energy", type=Path)
    ap.add_argument("--amortise", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--resamples", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=128)
    ap.add_argument("--max-price-age-days", type=int, default=90)
    ap.add_argument("--f4-toke-arm", choices=(ARM_TOKE_CD, ARM_OWN_MODEL), default=ARM_TOKE_CD,
                    help="the toke arm F4 is judged on; pre-named before the run")
    args = ap.parse_args(argv)
    if args.resamples < 1:
        ap.error("--resamples must be positive")
    try:
        report, per = run(args.attempts, args.prices, args.energy, args.amortise,
                          args.resamples, args.seed, args.max_price_age_days, args.f4_toke_arm)
    except InputError as exc:
        print(f"cost_of_pass: {len(exc.problems)} problem(s); nothing was priced:",
              file=sys.stderr)
        for p in exc.problems:
            print(f"  {p}", file=sys.stderr)
        return 2
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    if args.csv:
        write_csv(per, args.csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
