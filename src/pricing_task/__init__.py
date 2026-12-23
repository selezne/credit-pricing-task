from . import rules
from .simulator import VISIBLE, annuity, balance, loan_value, price_index, run

try:
    from ._core import dev_clients, run_dev
except ImportError as e:  # _core.pyc собран под другую минорную версию Python
    raise ImportError("pricing_task: скомпилированный модуль _core.pyc не подходит к этой версии Python; "
                      "нужна версия из файла PYTHON_VERSION.txt в пакете") from e

__all__ = ["rules", "VISIBLE", "annuity", "balance", "loan_value", "price_index", "run", "dev_clients", "run_dev"]
