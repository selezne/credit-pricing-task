# Ценообразование и выдача кредитов при ограниченном лимите

Задача для соревнования DS-специалистов по кредитным рискам. Клиенты приходят по одному со своими PD, LGD, суммой и сроком; для каждого нужно решить, отказать или предложить сумму и годовую ставку. Клиент может не согласиться, лимит выдач ограничен, клиенты могут уйти в дефолт. Цель: максимизировать среднюю реальную прибыль (с учётом инфляции) на скрытых сценариях.

- **Для участников:** `docs/TASK.md` (становится README пакета).
- **Для организатора:** `docs/ORGANIZER.md` (сборка пакета, оценка, защита скрытой части), `docs/CALIBRATION.md` (результаты калибровки).

## Быстрый старт организатора

```bash
pip install -r requirements.txt
python -m pytest tests -q                      # тесты
python tools/calibrate.py                      # калибровка (2-3 минуты), пишет docs/CALIBRATION.md
python tools/build_pack.py                     # пакет для участников: dist/participant_pack_pyXY.zip
python tools/evaluate.py --seed SECRET --n 100 solutions/*.py   # оценка решений
```

Пакет собирается под минорную версию Python, которой запущена сборка: собирайте той версией, что у участников.

## Структура

```
src/pricing_task/   rules.py, simulator.py (открытые), _core.py (скрытая часть)
tools/              calibrate.py, oracle.py, calibration.py, build_pack.py, evaluate.py
participant_files/  шаблон решения, baseline, быстрый старт
docs/               TASK.md, ORGANIZER.md, CALIBRATION.md
tests/              тесты
```
