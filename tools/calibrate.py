"""Калибровка задачи: отклик клиента, бюджеты, baseline-ы. Запуск: python tools/calibrate.py
Результат печатается и записывается в docs/CALIBRATION.md. Занимает 2-3 минуты."""
import _path  # noqa: F401
from pathlib import Path

import numpy as np
import pandas as pd

import baseline_trivial
from calibration import calibrate_budget, calibrate_response
from oracle import GRID, accept_prob, best_rates, rate_decider, value_matrix
from pricing_task import _core, rules, run

CAL_SEED, HOLD_SEED = 300, 400          # сценарии для подбора и для оценки; не совпадают с dev/history/итоговыми
LAMS = (0, .01, .02, .03, .045, .06, .08, .10, .13)   # сетка цены бюджета (λ)


def md(df, fmt=3):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.{fmt}f}" if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(lines)


out = ["# Калибровка (результат tools/calibrate.py)\n"]

# --- 1. отклик клиента ---
resp = calibrate_response(lambda k0, sid: _core.ClientGenerator(CAL_SEED, sid, k0=k0).scenario(), [6, 7, 8, 9, 10])
out += ["## 1. Отклик клиента при разных k0 (5 сценариев)\n", md(resp),
        "\nhist_acc - доля согласий в истории при ставках U(0, 40%); accept_any - клиенты с порогом выше потолка ставки; "
        "accept_none - клиенты с порогом ниже 2%; median_thr - медианный порог. Рабочая цель: hist_acc 25-45%, accept_any до 10%.\n"]

# --- сценарии с оракульными таблицами ---
def prep(seed, n):
    S = []
    for sid in range(n):
        g = _core.ClientGenerator(seed, sid)
        df = g.scenario()
        S.append((df, g, value_matrix(df), accept_prob(g, df)))
    return S

cal, hold = prep(CAL_SEED, 20), prep(HOLD_SEED, 30)

# --- 2. структура оптимума при lam = 0 ---
d = pd.concat([df.assign(opt=best_rates(val, p, 0.0)) for df, _, val, p in cal[:5]])
ok = d.opt.notna(); dd = d[ok]
q = lambda m: dd[m].opt.mean()
struct = pd.DataFrame([dict(
    refused=1 - ok.mean(), at_ceiling=(dd.opt >= rules.R_MAX - 0.005).mean(), opt_median=dd.opt.median(),
    pd_low=q(dd.pd < dd.pd.quantile(.33)), pd_high=q(dd.pd > dd.pd.quantile(.67)),
    amount_low=q(dd.amount < dd.amount.quantile(.33)), amount_high=q(dd.amount > dd.amount.quantile(.67)),
    lgd_low=q(dd.lgd < .5), lgd_high=q(dd.lgd >= .5))])
out += ["\n## 2. Оптимальная ставка при λ = 0 (оракул, k0 = %.0f)\n" % _core.K0, md(struct),
        "\nat_ceiling - доля клиентов, у которых оптимум упирается в потолок; pd_/amount_/lgd_ low/high - средняя оптимальная ставка "
        "в нижней/верхней трети по признаку. refused = 0 означает, что без давления бюджета отказ не нужен: при таком фондировании "
        "любой клиент выгоден при какой-то ставке.\n"]

# --- 3. V_free и бюджеты ---
free = [run(df, rate_decider(best_rates(val, p, 0.0)), g.threshold, budget=1e12) for df, g, val, p in cal]
v_free = np.mean([r["issued_volume"] for r in free])
sug = {f"phi={phi}": float(round(phi * v_free, -5)) for phi in (0.3, 0.5, 0.7)}
out += ["\n## 3. Бюджеты\n",
        f"V_free (объем выдач оракула без ограничения бюджета) = {v_free / 1e6:.2f} млн; запрошено всего "
        f"{np.mean([df.amount.sum() for df, *_ in cal]) / 1e6:.2f} млн.\n",
        f"Предложенные бюджеты (round(phi * V_free, -5)): {sug}. В rules.BUDGETS сейчас: {rules.BUDGETS}.\n"]

# --- 4. baseline-ы на отложенных сценариях ---
def static_for(budget):
    prof = {l: np.mean([run(df, rate_decider(best_rates(val, p, l)), g.threshold, budget=budget)["profit_real"]
                        for df, g, val, p in cal]) for l in LAMS}
    return max(prof, key=prof.get)

lam_by_budget = {n: static_for(B) for n, B in rules.BUDGETS.items()}
tabs = []
for bname, B in rules.BUDGETS.items():
    L = lam_by_budget[bname]
    deciders = {
        "static_oracle": lambda i, L=L: rate_decider(best_rates(hold[i][2], hold[i][3], L)),
        "greedy_oracle": lambda i: rate_decider(best_rates(hold[i][2], hold[i][3], 0.0)),
        "trivial": lambda i: baseline_trivial.make_decide(),
        "flat_40": lambda i: (lambda c, s: (min(c["amount"], s["budget_left"]), rules.R_MAX)),
    }
    rows = []
    for name, f in deciders.items():
        rows.append(pd.DataFrame([run(hold[i][0], f(i), hold[i][1].threshold, budget=B) for i in range(len(hold))]).assign(strategy=name))
    base = rows[0].profit_real.to_numpy()
    for r in rows:
        diff = r.profit_real.to_numpy() - base
        tabs.append(dict(budget=bname, B=B, strategy=r.strategy.iloc[0], lam=L if "static" in r.strategy.iloc[0] else np.nan,
                         profit=r.profit_real.mean(), diff_vs_static=diff.mean(), se=diff.std(ddof=1) / np.sqrt(len(diff)),
                         pct_of_static=100 * r.profit_real.mean() / base.mean(), stream_used=r.stream_used.mean(),
                         budget_left_pct=100 * r.budget_left.mean() / B, invalid=r.invalid_offers.mean()))
bt = pd.DataFrame(tabs)
out += ["\n## 4. Baseline-ы на 30 отложенных сценариях (при текущих rules.BUDGETS)\n", md(bt, 2),
        "\nstatic_oracle - оракул со статическим λ (цена единицы бюджета), подобранным на сценариях для подбора; "
        "greedy_oracle - λ = 0; trivial - baseline из participant_files; flat_40 - всем запрошенная сумма под 40%. "
        "diff_vs_static - парная разность с static_oracle, se - ее стандартная ошибка по сценариям.\n"]

text = "\n".join(out)
print(text)
Path(__file__).resolve().parent.parent.joinpath("docs", "CALIBRATION.md").write_text(text, encoding="utf-8")
