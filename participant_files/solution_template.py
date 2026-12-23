"""Шаблон решения. Сдается один файл solution.py с функцией make_decide().

make_decide() вызывается заново на каждый сценарий и возвращает функцию decide, поэтому состояние
стратегии (счетчики, накопленная статистика) не переходит между сценариями. Обученные модели
загружайте на уровне модуля или внутри make_decide (один раз), а не внутри decide.
"""
import numpy as np  # noqa: F401


def make_decide():
    def decide(client, state):
        """client: client_id, arrival_month, pd (за 12 месяцев), lgd, amount (запрос), term (месяцы).
        state:  budget_left (остаток лимита), clients_left (сколько клиентов еще не обработано, включая текущего),
                month (текущий месяц потока).
        Вернуть None (отказ) или (amount, rate): сумма и годовая ставка."""
        return None

    return decide
