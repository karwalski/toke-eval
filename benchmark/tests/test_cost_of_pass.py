"""Tests for scripts/cost_of_pass.py (story 131.55).

Every input is synthetic and made up here: invented model names, invented
prices with an invented source, invented task ids. No benchmark task, no model
call, no real price. The numbers below are chosen so each expected value can be
checked by hand.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "cost_of_pass.py"
_spec = importlib.util.spec_from_file_location("cost_of_pass", SCRIPT)
assert _spec is not None and _spec.loader is not None
cop = importlib.util.module_from_spec(_spec)
sys.modules["cost_of_pass"] = cop
_spec.loader.exec_module(cop)

SRC = "synthetic test fixture, not a real price"
DATE = "2027-01-10"
BENCH = "synthetic-bench-sha"


def prices(**over) -> dict:
    doc = {
        "schema": cop.PRICE_SCHEMA,
        "as_of": DATE,
        "currency": "XTS",  # ISO 4217 code reserved for testing
        "models": {
            "api-a": {"billing": "tokens", "input_per_mtok": 2.0,
                      "cache_read_per_mtok": 0.2, "cache_write_per_mtok": 2.5,
                      "output_per_mtok": 10.0, "source": SRC, "retrieved": DATE},
            "api-nocache": {"billing": "tokens", "input_per_mtok": 1.0,
                            "cache_read_per_mtok": None, "cache_write_per_mtok": None,
                            "output_per_mtok": 4.0, "source": SRC, "retrieved": DATE},
            "local-m": {"billing": "compute", "source": SRC, "retrieved": DATE},
        },
        "compute": {"gpu-x": {"per_hour": 3.6, "source": SRC, "retrieved": DATE}},
    }
    doc.update(over)
    return doc


def rec(arm, task, rnd, ok, model="api-a", sample=0, **kw) -> dict:
    r = {"schema": cop.CALL_SCHEMA, "arm": arm, "task_id": task, "sample": sample,
         "round": rnd, "model": model, "date": DATE, "bench_sha": BENCH,
         "functional": ok,
         "tokens": kw.pop("tokens", {"input_uncached": 1_000_000, "output": 100_000})}
    r.update(kw)
    return r


def write(tmp: Path, records: list[dict], price_doc: dict | None = None,
          energy: dict | None = None, amort: dict | None = None) -> dict[str, Path]:
    paths = {"attempts": tmp / "a.jsonl", "prices": tmp / "p.json"}
    paths["attempts"].write_text("".join(json.dumps(r) + "\n" for r in records))
    paths["prices"].write_text(json.dumps(price_doc or prices()))
    if energy is not None:
        paths["energy"] = tmp / "e.json"
        paths["energy"].write_text(json.dumps(energy))
    if amort is not None:
        paths["amortise"] = tmp / "m.json"
        paths["amortise"].write_text(json.dumps(amort))
    return paths


def go(paths: dict[str, Path], resamples: int = 200, **kw) -> dict:
    report, _ = cop.run(paths["attempts"], paths["prices"], paths.get("energy"),
                        paths.get("amortise"), resamples, 7, kw.get("age", 90),
                        kw.get("f4", cop.ARM_TOKE_CD))
    return report


# One round at api-a with the default tokens costs 2.0 + 1.0 = 3.0 XTS.
ROUND_COST = 3.0


def test_failed_attempts_and_repair_rounds_are_priced(tmp_path):
    # t1 solved at round 0; t2 solved at round 2; t3 never solved (rounds 0..3).
    rs = [rec(cop.ARM_TOKE_CD, "t1", 0, True)]
    rs += [rec(cop.ARM_TOKE_CD, "t2", i, i == 2) for i in range(3)]
    rs += [rec(cop.ARM_TOKE_CD, "t3", i, False) for i in range(4)]
    arm = go(write(tmp_path, rs))["arms"][cop.ARM_TOKE_CD]
    caps = arm["by_round_cap"]
    # Cap 0: every task's round 0 is paid, only t1 solved.
    assert caps[0]["cost_total"] == pytest.approx(3 * ROUND_COST)
    assert caps[0]["chains_solved"] == 1
    assert caps[0]["cost_per_solved"] == pytest.approx(3 * ROUND_COST)
    # Cap 3: all 8 rounds paid (t3's four failed rounds included), 2 solved.
    assert caps[3]["cost_total"] == pytest.approx(8 * ROUND_COST)
    assert caps[3]["chains_solved"] == 2
    assert caps[3]["cost_per_solved"] == pytest.approx(4 * ROUND_COST)
    assert [c["chains_solved"] for c in caps] == [1, 1, 2, 2]
    assert arm["unsolved_early_stops"] == 0


def test_cache_aware_input_pricing(tmp_path):
    toks = {"input_uncached": 100_000, "input_cache_read": 900_000,
            "input_cache_write": 200_000, "output": 50_000}
    rs = [rec(cop.ARM_PY, "t1", 0, True, tokens=toks)]
    cap0 = go(write(tmp_path, rs))["arms"][cop.ARM_PY]["by_round_cap"][0]
    want = 0.1 * 2.0 + 0.9 * 0.2 + 0.2 * 2.5 + 0.05 * 10.0
    assert cap0["cost_total"] == pytest.approx(want)
    assert cap0["billed_tokens"]["input_cache_read"] == 900_000


def test_cached_tokens_on_a_model_without_a_cache_price_are_refused(tmp_path):
    toks = {"input_uncached": 10, "input_cache_read": 5, "output": 1}
    rs = [rec(cop.ARM_PY, "t1", 0, True, model="api-nocache", tokens=toks)]
    with pytest.raises(cop.InputError, match="no cache_read_per_mtok price"):
        go(write(tmp_path, rs))


def test_compute_billed_local_model(tmp_path):
    rs = [rec(cop.ARM_OWN_MODEL, "t1", 0, False, model="local-m",
              compute_seconds={"gpu-x": 100}),
          rec(cop.ARM_OWN_MODEL, "t1", 1, True, model="local-m",
              compute_seconds={"gpu-x": 50})]
    caps = go(write(tmp_path, rs))["arms"][cop.ARM_OWN_MODEL]["by_round_cap"]
    assert caps[0]["cost_total"] == pytest.approx(0.1)
    assert caps[0]["cost_per_solved"] is None
    assert "undefined" in caps[0]["note"]
    assert caps[3]["cost_per_solved"] == pytest.approx(0.15)


def test_compute_billed_model_without_compute_time_is_refused(tmp_path):
    rs = [rec(cop.ARM_OWN_MODEL, "t1", 0, True, model="local-m")]
    with pytest.raises(cop.InputError, match="records no compute_seconds"):
        go(write(tmp_path, rs))


def test_unpriced_model_is_an_error_not_a_default(tmp_path):
    rs = [rec(cop.ARM_PY, "t1", 0, True, model="api-unknown")]
    with pytest.raises(cop.InputError, match="no entry in the price table"):
        go(write(tmp_path, rs))


def test_price_without_source_or_date_is_refused(tmp_path):
    doc = prices()
    del doc["models"]["api-a"]["source"]
    doc["models"]["api-nocache"]["retrieved"] = "last week"
    with pytest.raises(cop.InputError) as exc:
        go(write(tmp_path, [rec(cop.ARM_PY, "t1", 0, True)], doc))
    text = str(exc.value)
    assert "no source" in text and "not a YYYY-MM-DD date" in text


def test_stale_price_is_refused(tmp_path):
    doc = prices()
    doc["models"]["api-a"]["retrieved"] = "2026-01-01"
    with pytest.raises(cop.InputError, match="days from the run date"):
        go(write(tmp_path, [rec(cop.ARM_PY, "t1", 0, True)], doc))


def test_structural_errors_are_all_reported(tmp_path):
    rs = [rec(cop.ARM_PY, "t1", 0, True), rec(cop.ARM_PY, "t1", 1, False),  # past solve
          rec(cop.ARM_PY, "t2", 0, False), rec(cop.ARM_PY, "t2", 2, False),  # gap
          rec(cop.ARM_PY, "t3", 4, False),                                    # past cap
          rec("python+mystery", "t4", 0, False),                              # bad arm
          rec(cop.ARM_PY, "t5", 0, False, saw_expected_output=True)]          # void
    with pytest.raises(cop.InputError) as exc:
        go(write(tmp_path, rs))
    text = str(exc.value)
    for needle in ("past the repair cap", "is not one of", "run is void"):
        assert needle in text


def test_continue_after_solve_and_gap_are_refused(tmp_path):
    rs = [rec(cop.ARM_PY, "t1", 0, True), rec(cop.ARM_PY, "t1", 1, False),
          rec(cop.ARM_PY, "t2", 0, False), rec(cop.ARM_PY, "t2", 2, False)]
    with pytest.raises(cop.InputError) as exc:
        go(write(tmp_path, rs))
    assert "loop continued" in str(exc.value)
    assert "not 0..n contiguous" in str(exc.value)


def test_arms_must_be_paired(tmp_path):
    rs = [rec(cop.ARM_PY, "t1", 0, True), rec(cop.ARM_PY, "t2", 0, True),
          rec(cop.ARM_TOKE_CD, "t1", 0, True)]
    with pytest.raises(cop.InputError, match="arms must be paired"):
        go(write(tmp_path, rs))


def test_mixed_bench_sha_is_refused(tmp_path):
    rs = [rec(cop.ARM_PY, "t1", 0, True), rec(cop.ARM_PY, "t2", 0, True, bench_sha="other")]
    with pytest.raises(cop.InputError, match="different bench_sha"):
        go(write(tmp_path, rs))


def test_unsolved_early_stop_is_counted(tmp_path):
    rs = [rec(cop.ARM_PY, "t1", 0, False)]
    arm = go(write(tmp_path, rs))["arms"][cop.ARM_PY]
    assert arm["unsolved_early_stops"] == 1


def test_arm_not_run_is_reported_not_zero(tmp_path):
    report = go(write(tmp_path, [rec(cop.ARM_PY, "t1", 0, True)]))
    assert report["arms"][cop.ARM_OWN_MODEL] == {"status": "not run"}
    assert report["f4"]["status"] == "not run"


def _two_arm_run(tmp_path, toke_out: int, py_out: int, n: int = 40) -> dict:
    """toke and python arms solve the same tasks; only output tokens differ."""
    rs = []
    for i in range(n):
        ok = i % 4 != 0
        rs.append(rec(cop.ARM_TOKE_CD, f"t{i:03d}", 0, ok,
                      tokens={"input_uncached": 100_000, "output": toke_out}))
        rs.append(rec(cop.ARM_PY_TCD, f"t{i:03d}", 0, ok,
                      tokens={"input_uncached": 100_000, "output": py_out}))
    return go(write(tmp_path, rs), resamples=500)


def test_f4_and_paired_ratio_ci_when_toke_is_cheaper(tmp_path):
    report = _two_arm_run(tmp_path, toke_out=20_000, py_out=40_000)
    f4 = report["f4"]
    # per solved: (0.2 + 0.2) vs (0.2 + 0.4) -> ratio 2/3 exactly, in every resample
    assert f4["ratio_cost_per_solved"] == pytest.approx(2 / 3)
    assert f4["ratio_ci95"][0] == pytest.approx(2 / 3)
    assert f4["ratio_ci95"][1] == pytest.approx(2 / 3)
    assert f4["a_cheaper_at_95"] is True
    assert f4["verdict"].startswith("toke beats")


def test_f4_fires_when_toke_is_dearer(tmp_path):
    f4 = _two_arm_run(tmp_path, toke_out=40_000, py_out=20_000)["f4"]
    assert f4["a_cheaper_at_95"] is False
    assert f4["a_dearer_at_95"] is True
    assert f4["verdict"].startswith("F4 falsifier fires")


def test_ratio_ci_spans_one_when_arms_differ_only_by_noise(tmp_path):
    rs = []
    for i in range(60):
        rs.append(rec(cop.ARM_TOKE_CD, f"t{i:03d}", 0, i % 2 == 0))
        rs.append(rec(cop.ARM_PY_TCD, f"t{i:03d}", 0, i % 3 != 0))
    f4 = go(write(tmp_path, rs), resamples=2000)["f4"]
    lo, hi = f4["ratio_ci95"]
    assert lo < f4["ratio_cost_per_solved"] < hi
    assert f4["a_cheaper_at_95"] is False


def test_bootstrap_is_deterministic(tmp_path):
    rs = [rec(cop.ARM_PY, f"t{i}", 0, i % 3 == 0) for i in range(30)]
    paths = write(tmp_path, rs)
    a = go(paths)["arms"][cop.ARM_PY]["by_round_cap"][0]["cost_per_solved_ci95"]
    b = go(paths)["arms"][cop.ARM_PY]["by_round_cap"][0]["cost_per_solved_ci95"]
    assert a == b


def test_resample_with_no_solve_gives_infinite_upper_bound(tmp_path):
    # One solve in 40 tasks: some resamples contain no solve at all.
    rs = [rec(cop.ARM_PY, f"t{i:02d}", 0, i == 0) for i in range(40)]
    ci = go(write(tmp_path, rs), resamples=2000)["arms"][cop.ARM_PY][
        "by_round_cap"][0]["cost_per_solved_ci95"]
    assert ci[1] == "inf"


def test_multiple_samples_per_task(tmp_path):
    rs = [rec(cop.ARM_PY, "t1", 0, True, sample=0), rec(cop.ARM_PY, "t1", 0, False, sample=1)]
    arm = go(write(tmp_path, rs))["arms"][cop.ARM_PY]
    assert arm["samples_per_task"] == 2
    assert arm["by_round_cap"][0]["solve_rate"] == pytest.approx(0.5)
    assert arm["by_round_cap"][0]["cost_per_solved"] == pytest.approx(2 * ROUND_COST)


ENERGY = {
    "schema": cop.ENERGY_SCHEMA,
    "models": {"api-a": {"wh_per_call": 0.5, "method": "synthetic per-call figure",
                         "source": SRC, "retrieved": DATE}},
    "compute": {"gpu-x": {"watts": 360, "pue": 1.5, "method": "synthetic TDP x PUE",
                          "source": SRC, "retrieved": DATE}},
}


def test_energy_is_estimated_and_labelled(tmp_path):
    rs = [rec(cop.ARM_TOKE_CD, "t1", 0, True, calls=2, compute_seconds={"gpu-x": 10}),
          rec(cop.ARM_OWN_MODEL, "t1", 0, True, model="local-m",
              compute_seconds={"gpu-x": 100})]
    report = go(write(tmp_path, rs, energy=ENERGY))
    assert report["energy"].startswith("estimated")
    toke = report["arms"][cop.ARM_TOKE_CD]["by_round_cap"][0]
    assert toke["energy_wh_per_solved_estimated"] == pytest.approx(2 * 0.5 + 10 * 360 * 1.5 / 3600)
    own = report["arms"][cop.ARM_OWN_MODEL]["by_round_cap"][0]
    assert own["energy_wh_per_solved_estimated"] == pytest.approx(100 * 360 * 1.5 / 3600)


def test_energy_absent_is_not_zero(tmp_path):
    report = go(write(tmp_path, [rec(cop.ARM_PY, "t1", 0, True)]))
    assert report["energy"].startswith("not estimated")
    assert "energy_wh_estimated" not in report["arms"][cop.ARM_PY]["by_round_cap"][0]


def test_energy_factor_missing_for_api_model_is_refused(tmp_path):
    rs = [rec(cop.ARM_PY, "t1", 0, True, model="api-nocache")]
    with pytest.raises(cop.InputError, match="no energy factor"):
        go(write(tmp_path, rs, energy=ENERGY))


def test_amortisation_is_reported_beside_unamortised(tmp_path):
    rs = [rec(cop.ARM_OWN_MODEL, f"t{i}", 0, True, model="local-m",
              compute_seconds={"gpu-x": 10}) for i in range(4)]
    amort = {"schema": cop.AMORT_SCHEMA,
             "arms": {cop.ARM_OWN_MODEL: {"training_cost": 1000.0,
                                          "declared_task_volume": 100_000,
                                          "source": SRC, "retrieved": DATE}}}
    cap0 = go(write(tmp_path, rs, amort=amort))["arms"][cop.ARM_OWN_MODEL]["by_round_cap"][0]
    assert cap0["cost_per_solved"] == pytest.approx(0.01)
    assert cap0["cost_per_solved_amortised"] == pytest.approx(0.01 + 0.01)


def test_cli_writes_report_and_csv_and_exits_2_on_bad_input(tmp_path, capsys):
    rs = [rec(cop.ARM_PY, "t1", 0, False), rec(cop.ARM_PY, "t1", 1, True)]
    paths = write(tmp_path, rs)
    out, table = tmp_path / "r.json", tmp_path / "r.csv"
    rc = cop.main(["--attempts", str(paths["attempts"]), "--prices", str(paths["prices"]),
                   "--out", str(out), "--csv", str(table), "--resamples", "50"])
    assert rc == 0
    report = json.loads(out.read_text())
    assert report["inputs"]["bench_sha"] == BENCH
    assert report["inputs"]["bootstrap"]["method"] == "percentile, paired by task_id"
    lines = table.read_text().splitlines()
    assert lines[0].startswith("arm,task_id,chains,solved_rounds,cost_r0")
    assert lines[1].startswith(f"{cop.ARM_PY},t1,1,1,")
    bad = write(tmp_path, [rec(cop.ARM_PY, "t1", 0, True, model="nope")])
    rc = cop.main(["--attempts", str(bad["attempts"]), "--prices", str(bad["prices"])])
    assert rc == 2
    assert "nothing was priced" in capsys.readouterr().err
