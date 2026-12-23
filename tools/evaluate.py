"""Итоговая оценка решений на скрытых сценариях.

Пример: python tools/evaluate.py --seed 123456789 --n 100 solutions/ivanov.py solutions/petrov.py
Секретный --seed (скрытые сценарии) в репозитории не хранится: передавайте его при запуске.
Сценарии генерируются один раз и одинаковы для всех участников и бюджетов (общие случайные числа);
для каждого сценария вызывается make_decide() заново. Базовая стратегия baseline_trivial оценивается всегда.
Итоговый балл = среднее по бюджетам от средней реальной прибыли по сценариям."""
import _path  # noqa: F401
import argparse
import importlib.util
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

import baseline_trivial
from pricing_task import _core, rules, run


class Guard:
    """Оборачивает decide: ловит ошибки и некорректные ответы (считаются отказом), ограничивает время на сценарий."""

    def __init__(self, decide, limit):
        self.decide, self.limit = decide, limit
        self.elapsed, self.errors, self.timed_out, self.first_error = 0.0, 0, False, ""

    def __call__(self, client, state):
        if self.elapsed > self.limit:
            self.timed_out = True
            return None
        t = time.perf_counter()
        try:
            r = self.decide(client, state)
            if r is not None:
                amt, rate = r
                if not (math.isfinite(float(amt)) and math.isfinite(float(rate))):
                    raise ValueError(f"нечисловой оффер: {r!r}")
                r = (float(amt), float(rate))
        except Exception as e:  # noqa: BLE001
            self.errors += 1
            self.first_error = self.first_error or repr(e)
            r = None
        self.elapsed += time.perf_counter() - t
        return r


def load_factory(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.make_decide


def evaluate(factories, seed, n, budgets, time_limit):
    scenarios = [_core.ClientGenerator(seed, sid).scenario() for sid in range(n)]
    rows = []
    for name, factory in factories.items():
        for bname in budgets:
            for sid, df in enumerate(scenarios):
                try:
                    decide = Guard(factory(), time_limit)
                except Exception as e:  # noqa: BLE001
                    decide = Guard(lambda c, s: None, time_limit)
                    decide.errors, decide.first_error = 1, "make_decide: " + repr(e)
                res = run(df, decide, _core.threshold, budget=rules.BUDGETS[bname])
                rows.append(dict(participant=name, budget=bname, scenario=sid, profit=res["profit_real"],
                                 issued=res["issued"], invalid=res["invalid_offers"], errors=decide.errors,
                                 timed_out=decide.timed_out, seconds=decide.elapsed, first_error=decide.first_error))
    return pd.DataFrame(rows)


def summarize(res, n_boot=1000, seed=0):
    """Сводка: средняя прибыль по бюджетам, итоговый балл, парная разность с baseline и устойчивость места
    (бутстрап по сценариям: одни и те же выбранные сценарии для всех участников)."""
    piv = res.pivot_table(index=["budget", "scenario"], columns="participant", values="profit")
    budgets = list(piv.index.get_level_values("budget").unique())
    names = list(piv.columns)
    arr = np.stack([piv.xs(b, level="budget").sort_index().to_numpy() for b in budgets])  # (бюджеты, сценарии, участники)
    total = arr.mean(axis=1).mean(axis=0)                                                  # балл: среднее по бюджетам
    rng = np.random.default_rng(seed)
    S = arr.shape[1]
    ranks = np.empty((n_boot, len(names)))
    for b in range(n_boot):
        pick = rng.integers(0, S, S)
        means = arr[:, pick, :].mean(axis=1).mean(axis=0)
        ranks[b] = (-means).argsort().argsort() + 1
    base = names.index("baseline_trivial")
    out = []
    for j, nm in enumerate(names):
        d = (arr[:, :, j] - arr[:, :, base]).mean(axis=0)  # парная разность с baseline по сценариям
        r = res[res.participant == nm]
        out.append(dict(participant=nm, score=total[j],
                        **{f"profit_{bn}": arr[k, :, j].mean() for k, bn in enumerate(budgets)},
                        diff_vs_baseline=d.mean(), se=d.std(ddof=1) / np.sqrt(S) if S > 1 else np.nan,
                        mean_rank=ranks[:, j].mean(), p_first=(ranks[:, j] == 1).mean(),
                        invalid=int(r.invalid.sum()), errors=int(r.errors.sum()), timeouts=int(r.timed_out.sum()),
                        sec_per_scenario=r.seconds.mean()))
    return pd.DataFrame(out).sort_values("score", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("solutions", nargs="*", help="файлы solution.py участников")
    ap.add_argument("--seed", type=int, required=True, help="секретный base_seed скрытых сценариев")
    ap.add_argument("--n", type=int, default=100, help="сценариев на бюджет")
    ap.add_argument("--budgets", default=",".join(rules.BUDGETS))
    ap.add_argument("--time-limit", type=float, default=120.0, help="секунд на decide за сценарий")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    facts = {"baseline_trivial": baseline_trivial.make_decide}
    facts.update({Path(p).stem: load_factory(p) for p in a.solutions})
    res = evaluate(facts, a.seed, a.n, a.budgets.split(","), a.time_limit)
    summ = summarize(res)
    Path(a.out).mkdir(exist_ok=True)
    res.to_csv(Path(a.out) / "per_scenario.csv", index=False)
    summ.to_csv(Path(a.out) / "summary.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(summ.round(3).to_string(index=False))
