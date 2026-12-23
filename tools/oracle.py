"""Оракул: стратегии, знающие истинную функцию отклика. Нужны только организатору для калибровки."""
import numpy as np

from pricing_task import rules
from pricing_task.simulator import price_index

GRID = np.linspace(0.005, rules.R_MAX, 60)   # сетка ставок


def value_matrix(df, funding=rules.FUNDING, grid=GRID):
    """val[i, g]: ожидаемая реальная прибыль на единицу суммы при запрошенной сумме и ставке grid[g].
    (1 - PD_term) * без дефолта + PD_term * среднее по месяцу дефолта (месяцы равновероятны)."""
    P = price_index(int(df["arrival_month"].max()) + 30)
    n = len(df)
    out = np.empty((n, len(grid)))
    i_m, fm = grid / 12.0, funding / 12.0
    pd_, lgd = df["pd"].to_numpy(), df["lgd"].to_numpy()
    term, t0 = df["term"].to_numpy().astype(int), df["arrival_month"].to_numpy().astype(int)
    for j in range(n):
        T = term[j]
        disc = 1.0 / P[t0[j] + 1: t0[j] + T + 1]
        pmt = i_m / (1 - (1 + i_m) ** -T)
        pf = fm / (1 - (1 + fm) ** -T)
        fund = pf * disc.sum()
        ideal = pmt * disc.sum() - fund
        k = np.arange(0, T)
        cumd = np.concatenate([[0.0], np.cumsum(disc)[:-1]])
        grow = (1 + i_m)[:, None] ** k[None, :]
        bal = grow - pmt[:, None] * (grow - 1) / i_m[:, None]
        cf_def = pmt[:, None] * cumd[None, :] + (1 - lgd[j]) * bal * disc[None, :] - fund
        pdn = min(pd_[j] * T / 12.0, 1.0)
        out[j] = (1 - pdn) * ideal + pdn * cf_def.mean(axis=1)
    return out


def accept_prob(g, df, grid=GRID):
    k = g.k(df["pd"].to_numpy(), df["lgd"].to_numpy(), df["amount"].to_numpy())
    return np.exp(-(k[:, None] * grid[None, :]) ** g.a)


def best_rates(val, p, lam, grid=GRID):
    """Оптимальная ставка клиента при цене бюджета lam (nan - отказ): max p * (val - lam)."""
    v = p * (val - lam)
    j = v.argmax(axis=1)
    return np.where(v[np.arange(len(v)), j] > 0, grid[j], np.nan)


def rate_decider(rates):
    """decide по заранее посчитанным ставкам (по номеру клиента)."""
    def decide(c, s):
        r = rates[int(c["client_id"])]
        return None if np.isnan(r) else (min(c["amount"], s["budget_left"]), r)
    return decide
