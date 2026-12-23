import numpy as np
import pandas as pd

from pricing_task import run


def calibrate_response(make_df, k0_grid, n_scen=5, cap=0.40):
    """Как k0 меняет отклик. make_df(k0, sid) -> таблица сценария (нужна колонка max_rate)."""
    rows = []
    for k0 in k0_grid:
        thr = pd.concat([make_df(k0, s)["max_rate"] for s in range(n_scen)])
        rows.append(dict(
            k0=k0,
            hist_acc=(thr.clip(upper=cap) / cap).mean(),  # доля согласий в истории при ставке U(0, cap)
            accept_any=(thr > cap).mean(),                # согласны на любую допустимую ставку
            accept_none=(thr < 0.02).mean(),              # не согласны ни на какую разумную
            median_thr=thr.median()))
    return pd.DataFrame(rows)


def calibrate_budget(make_scen, deciders, budgets, n_scen=20, ref=None):
    """Сравнение стратегий при заданных бюджетах. make_scen(sid) -> (df, threshold);
    deciders = {имя: f(df) -> decide}; ref - база для парных разностей (по умолчанию первая)."""
    scen = [make_scen(s) for s in range(n_scen)]
    go = lambda name, B: pd.DataFrame([run(df, deciders[name](df), thr, budget=B) for df, thr in scen])
    ref = ref or next(iter(deciders))
    rows = []
    for bname, B in budgets.items():
        base = go(ref, B).profit_real
        for name in deciders:
            r = go(name, B)
            d = r.profit_real - base
            rows.append(dict(budget_name=bname, budget=B, strategy=name, profit=r.profit_real.mean(),
                             diff_vs_ref=d.mean(), se=d.std(ddof=1) / np.sqrt(len(d)),
                             stream_used=r.stream_used.mean(), budget_left=r.budget_left.mean(),
                             invalid=r.invalid_offers.mean()))
    return pd.DataFrame(rows)
