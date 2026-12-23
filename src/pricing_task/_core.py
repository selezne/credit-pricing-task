"""СКРЫТАЯ ЧАСТЬ: истинная функция отклика клиента и генератор сценариев.
В пакете для участников этот модуль поставляется только в скомпилированном виде (_core.pyc)."""
import numpy as np
import pandas as pd

from . import rules
from .simulator import VISIBLE, run

K0, A = 8.0, 1.5            # масштаб и форма отклика
DEV_SEED, HISTORY_SEED = 7101, 7102


def k(pd_, lgd, amount, k0=K0):
    """Чувствительность клиента к ставке: растет с суммой, падает с PD и с LGD."""
    return k0 * (amount / 10_000) ** 0.5 * np.exp(-3 * pd_ + (0.43 - lgd))


def threshold(u_accept, pd_, lgd, amount, k0=K0, a=A):
    """Максимальная ставка, на которую согласен клиент: P(согласие при ставке r) = exp(-(k*r)^a)."""
    return (-np.log(u_accept)) ** (1.0 / a) / k(pd_, lgd, amount, k0)


class ClientGenerator:
    TERMS = np.array(rules.TERMS)

    def __init__(self, base_seed, scenario_id, batch_size=rules.N_CLIENTS, k0=K0, a=A,
                 clients_per_month=rules.CLIENTS_PER_MONTH):
        # весь поток случайных чисел сценария определяется парой (base_seed, scenario_id)
        self.rng = np.random.default_rng([base_seed, scenario_id])
        self.batch_size, self.k0, self.a = batch_size, k0, a
        self.clients_per_month = clients_per_month
        self.n_issued = 0

    def k(self, pd_, lgd, amount):
        return k(pd_, lgd, amount, self.k0)

    def threshold(self, u_accept, pd_, lgd, amount):
        return threshold(u_accept, pd_, lgd, amount, self.k0, self.a)

    def batch(self):
        rng, n = self.rng, self.batch_size
        pd_ = rng.beta(1.5, 30, n)                                     # PD за 12 месяцев
        is_low = rng.random(n) < 0.55                                  # бимодальный LGD
        lgd = np.where(is_low, rng.beta(1.2, 8, n), rng.beta(6, 1.5, n))
        amount = rng.lognormal(np.log(10_000), 0.8, n)
        term = rng.choice(self.TERMS, n)
        u_accept = 1.0 - rng.random(n)                                 # в (0, 1]
        u_default = rng.random(n)
        pd_term = np.minimum(pd_ * term / 12, 1.0)                     # PD за срок договора
        default = u_default < pd_term
        months = np.where(default, np.minimum(np.floor(u_default * 12 / pd_).astype(int) + 1, term), 0)
        cid = np.arange(self.n_issued, self.n_issued + n)
        df = pd.DataFrame({
            "client_id": cid, "arrival_month": cid // self.clients_per_month,
            "pd": pd_, "lgd": lgd, "amount": amount, "term": term,
            "u_accept": u_accept, "max_rate": self.threshold(u_accept, pd_, lgd, amount),
            "default": default, "months_to_default": months,
        })
        self.n_issued += n
        return df

    def scenario(self):
        """Весь поток сценария одной таблицей."""
        return self.batch()


def scenario(base_seed, scenario_id):
    return ClientGenerator(base_seed, scenario_id).scenario()


def dev_clients(scenario_id):
    """Клиенты dev-сценария: только видимые поля, без исходов."""
    return scenario(DEV_SEED, scenario_id)[VISIBLE].copy()


def run_dev(decide, scenario_id=0, budget=rules.DEV_BUDGET):
    """Прогон вашей decide на dev-сценарии с настоящей функцией отклика."""
    return run(scenario(DEV_SEED, scenario_id), decide, threshold, budget=budget)


def history(n=20_000):
    """История офферов: ставка случайна и не зависит от клиента, оффер на запрошенную сумму."""
    parts, rate_rng, need = [], np.random.default_rng([HISTORY_SEED, 999]), n
    sid = 0
    while need > 0:
        df = scenario(HISTORY_SEED, sid)
        parts.append(df.head(need)); need -= len(parts[-1]); sid += 1
    h = pd.concat(parts, ignore_index=True)
    h["rate"] = rate_rng.uniform(0.0, rules.R_MAX, len(h))
    h["accepted"] = h["rate"] <= h["max_rate"]
    return h[["pd", "lgd", "amount", "term", "rate", "accepted"]]
