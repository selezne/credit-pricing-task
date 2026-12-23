"""Симулятор: правила выдачи и расчета прибыли. Открытый код - это и есть формальное описание правил."""
import numpy as np

from . import rules

VISIBLE = ["client_id", "arrival_month", "pd", "lgd", "amount", "term"]  # поля клиента, которые видит decide


def price_index(n_months, base=rules.INFLATION_BASE, amp=rules.INFLATION_AMP, period=rules.INFLATION_PERIOD):
    """Уровень цен P[m] в месяце m (P[0] = 1). Прогноз инфляции известен и точен."""
    m = np.arange(n_months)
    annual = base + amp * np.sin(2 * np.pi * m / period)
    return np.concatenate([[1.0], np.cumprod((1 + annual) ** (1 / 12))])


def annuity(amount, rate, term):
    """Ежемесячный платеж аннуитета: месячная ставка = годовая / 12."""
    i = rate / 12
    return amount / term if i == 0 else amount * i / (1 - (1 + i) ** -term)


def balance(amount, rate, term, k):
    """Остаток основного долга после k платежей."""
    i = rate / 12
    pmt = annuity(amount, rate, term)
    return amount - pmt * k if i == 0 else amount * (1 + i) ** k - pmt * ((1 + i) ** k - 1) / i


def loan_value(amt, r, term, t0, P, funding, lgd, m_def):
    """Реальная (дисконтированная на уровень цен P) прибыль банка по одной сделке.
    Возвращает (прибыль без дефолта, фактическая прибыль). m_def = 0 - дефолта нет.
    Платежи клиента приходят в месяцах t0+1 ... t0+term. Дефолт в месяце m: платежи 1..m-1
    получены, в месяце m банк получает (1 - LGD) * остаток долга и больше ничего.
    Фондирование - аннуитет на ту же сумму и срок по ставке funding, банк платит его всегда."""
    disc = 1.0 / P[t0 + 1: t0 + term + 1]
    pmt, pmt_f = annuity(amt, r, term), annuity(amt, funding, term)
    fund = pmt_f * disc.sum()
    ideal = pmt * disc.sum() - fund
    if m_def == 0:
        return ideal, ideal
    recovery = (1 - lgd) * balance(amt, r, term, m_def - 1) * disc[m_def - 1]
    return ideal, pmt * disc[:m_def - 1].sum() + recovery - fund


def run(df, decide, threshold, budget=rules.DEV_BUDGET, funding=rules.FUNDING,
        r_max=rules.R_MAX, min_amount=rules.MIN_AMOUNT):
    """Один прогон сценария.
    df         - таблица сценария (видимые поля + скрытые u_accept, default, months_to_default);
    decide     - функция decide(client, state) -> None (отказ) | (amount, rate);
    threshold  - threshold(u_accept, pd, lgd, amount) -> максимальная ставка, на которую клиент согласен;
    budget     - лимит суммарной выдачи, не возобновляется; поток останавливается, когда остаток < min_amount.
    Клиенты обрабатываются по порядку. Оффер допустим, если min_amount <= amount <= min(запрос, остаток)
    и 0 <= rate <= r_max; недопустимый оффер считается отказом (invalid_offers).
    Клиент соглашается, если rate <= threshold. Возвращает словарь с отчетом."""
    n = len(df)
    P = price_index(int(df["arrival_month"].max()) + 24 + 2)
    vis = {c: df[c].to_numpy() for c in VISIBLE}
    pd_, u = df["pd"].to_numpy(), df["u_accept"].to_numpy()
    dflt, mdef = df["default"].to_numpy(), df["months_to_default"].to_numpy()

    left = budget
    profit = interest = vol = rate_vol = pd_vol = 0.0
    rejected = declined = invalid = issued = defaults = processed = 0

    for i in range(n):
        if left < min_amount:
            break
        processed += 1
        client = {c: vis[c][i] for c in VISIBLE}
        offer = decide(client, {"budget_left": left, "clients_left": n - i,
                                "month": int(client["arrival_month"])})
        if offer is None:
            rejected += 1
            continue
        amt, r = offer
        if not (min_amount - 1e-9 <= amt <= min(client["amount"], left) + 1e-9 and 0.0 <= r <= r_max):
            invalid += 1
            continue
        if r > threshold(u[i], pd_[i], client["lgd"], amt):
            declined += 1
            continue

        m_def = int(mdef[i]) if dflt[i] else 0
        ideal, cf = loan_value(amt, r, int(client["term"]), int(client["arrival_month"]),
                               P, funding, client["lgd"], m_def)
        left -= amt
        issued += 1
        defaults += bool(dflt[i])
        profit += cf
        interest += ideal
        vol += amt
        rate_vol += amt * r
        pd_vol += amt * pd_[i]

    return {
        "profit_real": profit, "interest_real": interest, "default_loss_real": interest - profit,
        "issued": issued, "issued_volume": vol, "budget_left": left,
        "rejected_by_bank": rejected, "declined_by_client": declined, "invalid_offers": invalid,
        "defaults": defaults, "stream_used": processed / n,
        "avg_rate": rate_vol / vol if vol else np.nan, "avg_pd": pd_vol / vol if vol else np.nan,
    }
