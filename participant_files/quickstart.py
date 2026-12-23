"""Быстрый старт: данные, прогон на dev-сценарии, baseline."""
import pandas as pd

import pricing_task as pt
import baseline_trivial

hist = pd.read_csv("data/history.csv")              # история офферов: pd, lgd, amount, term, rate, accepted
dev = pt.dev_clients(0)                              # клиенты dev-сценария 0 (то же есть в data/dev_clients.csv)
print(hist.shape, dev.shape, pt.rules.BUDGETS)

# прогон на dev-сценарии: возвращает отчет (словарь)
res = pt.run_dev(baseline_trivial.make_decide(), scenario_id=0, budget=pt.rules.BUDGETS["medium"])
print({k: round(float(v), 3) for k, v in res.items()})
