"""Тривиальный baseline: запрошенная сумма, ставка = база + премия за ожидаемые потери (PD * LGD)."""


def make_decide(base_rate=0.14, risk_mult=2.5, r_max=0.40, min_amount=1_000.0):
    def decide(client, state):
        amt = min(float(client["amount"]), float(state["budget_left"]))
        if amt < min_amount:
            return None
        rate = base_rate + risk_mult * float(client["pd"]) * float(client["lgd"])
        return None if rate > r_max else (amt, rate)
    return decide
