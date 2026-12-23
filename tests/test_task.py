import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import baseline_trivial
from calibration import calibrate_response
from evaluate import Guard
from oracle import accept_prob, best_rates, rate_decider, value_matrix
from pricing_task import VISIBLE, _core, annuity, balance, loan_value, rules, run
from pricing_task.simulator import price_index

import build_pack


def test_annuity_balance_and_zero_margin():
    assert abs(balance(1000, 0.12, 12, 12)) < 1e-6          # к концу срока долг погашен
    assert abs(balance(1000, 0.0, 10, 10)) < 1e-9           # и при нулевой ставке
    P = np.ones(100)                                        # без инфляции
    ideal, cf = loan_value(1000, 0.12, 12, 0, P, 0.12, 0.5, 0)
    assert abs(ideal) < 1e-6 and abs(cf - ideal) < 1e-9     # ставка = фондированию -> нулевая маржа
    _, cf1 = loan_value(1000, 0.12, 12, 0, P, 0.12, 0.5, 1)  # дефолт в первом месяце
    assert abs(cf1 - (0.5 * 1000 - annuity(1000, 0.12, 12) * 12)) < 1e-6


def test_default_probability_scales_with_term():
    d = _core.ClientGenerator(1, 0, batch_size=300_000).batch()
    d["pd_term"] = np.minimum(d.pd * d.term / 12, 1)
    g = d.groupby("term").agg(obs=("default", "mean"), exp=("pd_term", "mean"))
    assert (g.obs - g.exp).abs().max() < 0.003
    dd = d[d.default]
    assert ((dd.months_to_default >= 1) & (dd.months_to_default <= dd.term)).all()
    assert (d.months_to_default[~d.default] == 0).all()
    q = np.histogram(dd[dd.term == 24].months_to_default, bins=[1, 7, 13, 19, 25])[0]
    assert (q / q.sum()).min() > 0.22                       # месяц дефолта примерно равномерен


def test_generator_is_deterministic():
    a, b = _core.scenario(5, 3), _core.scenario(5, 3)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(_core.scenario(5, 4))


def test_response_signs():
    base = dict(u_accept=0.5, pd_=0.05, lgd=0.4, amount=10_000.0)
    t0 = _core.threshold(**base)
    assert _core.threshold(**{**base, "pd_": 0.15}) > t0      # выше PD - менее чувствителен
    assert _core.threshold(**{**base, "lgd": 0.8}) > t0       # выше LGD - менее чувствителен
    assert _core.threshold(**{**base, "amount": 40_000.0}) < t0  # больше сумма - более чувствителен


def test_decide_sees_only_visible_fields():
    seen = []
    run(_core.scenario(1, 0), lambda c, s: seen.append((set(c), set(s))) or None, _core.threshold)
    assert seen and all(c == set(VISIBLE) and s == {"budget_left", "clients_left", "month"} for c, s in seen)


def test_budget_never_exceeded_and_invalid_offers_rejected():
    df = _core.scenario(1, 0)
    r = run(df, lambda c, s: (c["amount"], 0.30), _core.threshold, budget=500_000)   # запрос без учета остатка
    assert r["issued_volume"] <= 500_000 + 1e-6 and r["budget_left"] >= -1e-6
    assert r["invalid_offers"] > 0
    assert run(df, lambda c, s: (min(c["amount"], s["budget_left"]), 0.50), _core.threshold)["invalid_offers"] == df.shape[0]


def test_acceptance_matches_threshold():
    df = _core.scenario(1, 0).head(300)
    r = run(df, lambda c, s: (c["amount"], 0.20), _core.threshold, budget=1e12)
    ok = df.amount >= rules.MIN_AMOUNT
    assert r["issued"] == int((ok & (df.max_rate >= 0.20)).sum())     # согласны ровно те, чей порог не ниже ставки


def test_history_is_informative_and_independent_of_clients():
    h = _core.history(20_000)
    assert 0.30 < h.accepted.mean() < 0.40
    assert abs(np.corrcoef(h.rate, h.pd)[0, 1]) < 0.03 and abs(np.corrcoef(h.rate, np.log(h.amount))[0, 1]) < 0.03


def test_response_calibration_in_target_range():
    r = calibrate_response(lambda k0, sid: _core.ClientGenerator(11, sid, k0=k0).scenario(), [_core.K0], n_scen=3).iloc[0]
    assert 0.30 < r.hist_acc < 0.40 and r.accept_any < 0.10 and r.accept_none < 0.10


def test_budgets_ordered_and_binding_for_naive_strategy():
    b = rules.BUDGETS
    assert b["tight"] < b["medium"] < b["loose"] and rules.DEV_BUDGET == b["medium"]
    df = _core.scenario(21, 0)
    r = run(df, baseline_trivial.make_decide(), _core.threshold, budget=b["tight"])
    assert r["budget_left"] < 1_000 and r["stream_used"] < 0.8      # на тесном бюджете лимит реально исчерпывается


def test_room_between_naive_and_informed_strategy():
    # место для соревнования: оракул со статическим lambda заметно лучше тривиального baseline на среднем бюджете
    tr, orc = [], []
    for sid in range(3):
        g = _core.ClientGenerator(31, sid); df = g.scenario()
        rates = best_rates(value_matrix(df), accept_prob(g, df), 0.02)
        orc.append(run(df, rate_decider(rates), g.threshold, budget=rules.BUDGETS["medium"])["profit_real"])
        tr.append(run(df, baseline_trivial.make_decide(), g.threshold, budget=rules.BUDGETS["medium"])["profit_real"])
    assert np.mean(orc) > 1.15 * np.mean(tr)


def test_guard_turns_errors_and_timeouts_into_refusals():
    g = Guard(lambda c, s: 1 / 0, limit=10)
    assert g({}, {}) is None and g.errors == 1 and "ZeroDivisionError" in g.first_error
    g = Guard(lambda c, s: (float("nan"), 0.2), limit=10)
    assert g({}, {}) is None and g.errors == 1
    g = Guard(lambda c, s: (1000.0, 0.2), limit=-1)
    assert g({}, {}) is None and g.timed_out


def test_participant_pack_builds_and_matches_source(tmp_path):
    pack, zpath = build_pack.build(tmp_path)
    assert zpath.exists() and not (pack / "pricing_task" / "_core.py").exists()
    code = ("import pricing_task as pt, baseline_trivial as b;"
            "print(repr(pt.run_dev(b.make_decide(), 2)['profit_real']))")
    out = subprocess.run([sys.executable, "-c", code], cwd=pack, check=True, capture_output=True, text=True).stdout
    expected = _core.run_dev(baseline_trivial.make_decide(), 2)["profit_real"]
    assert float(out.strip().replace("np.float64(", "").rstrip(")")) == pytest.approx(expected)
    dev = pd.read_csv(pack / "data" / "dev_clients.csv")
    assert list(dev.columns) == VISIBLE + ["scenario_id"] and len(dev) == rules.N_DEV_SCENARIOS * rules.N_CLIENTS
