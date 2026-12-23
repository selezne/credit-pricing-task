"""Сборка пакета для участников (скомпилированная часть, данные, документы) и его проверка.
Запуск: python tools/build_pack.py [--out dist]
ВАЖНО: .pyc привязан к минорной версии Python. Собирайте той версией, которая будет у участников
(например, python3.11 tools/build_pack.py), иначе _core.pyc у них не загрузится."""
import _path  # noqa: F401
import argparse
import py_compile
import re
import shutil
import tempfile
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "pricing_task"


def build(out, dev_k0=None, dev_a=None):
    out = Path(out)
    pack = out / "participant_pack"
    if pack.exists():
        shutil.rmtree(pack)
    (pack / "pricing_task").mkdir(parents=True)
    (pack / "data").mkdir()
    for f in ("__init__.py", "rules.py", "simulator.py"):
        shutil.copy(SRC / f, pack / "pricing_task" / f)
    # скрытая часть: только байт-код, без docstring (optimize=2), без пути к исходнику
    text = (SRC / "_core.py").read_text(encoding="utf-8")
    if dev_k0 is not None or dev_a is not None:
        # в пакет попадает отклик с другими параметрами: истинных K0 и A в нем нет, dev-оценка приблизительна
        from pricing_task import _core as true_core
        text, n = re.subn(r"^K0, A = .*$", f"K0, A = {dev_k0 or true_core.K0}, {dev_a or true_core.A}", text, flags=re.M)
        assert n == 1
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "_core.py").write_text(text, encoding="utf-8")
        py_compile.compile(str(Path(tmp) / "_core.py"), cfile=str(pack / "pricing_task" / "_core.pyc"),
                           dfile="_core", doraise=True, optimize=2)

    from pricing_task import _core, rules
    _core.history().to_csv(pack / "data" / "history.csv", index=False)
    import pandas as pd
    pd.concat([_core.dev_clients(s).assign(scenario_id=s) for s in range(rules.N_DEV_SCENARIOS)]) \
        .to_csv(pack / "data" / "dev_clients.csv", index=False)

    for f in ("baseline_trivial.py", "solution_template.py", "quickstart.py"):
        shutil.copy(ROOT / "participant_files" / f, pack / f)
    shutil.copy(ROOT / "docs" / "TASK.md", pack / "README.md")
    (pack / "PYTHON_VERSION.txt").write_text(f"{sys.version_info.major}.{sys.version_info.minor}\n")

    # проверка в чистом процессе: импорт, прогон, исходника скрытой части нет
    assert not (pack / "pricing_task" / "_core.py").exists()
    code = ("import pricing_task as pt, baseline_trivial as b;"
            "r = pt.run_dev(b.make_decide(), 0); assert r['issued'] > 0;"
            "d = pt.dev_clients(0); assert list(d.columns) == pt.VISIBLE;"
            "print('пакет работает: dev-прибыль baseline = %.0f' % r['profit_real'])")
    subprocess.run([sys.executable, "-c", code], cwd=pack, check=True)

    for d in pack.rglob("__pycache__"):
        shutil.rmtree(d)
    zpath = out / f"participant_pack_py{sys.version_info.major}{sys.version_info.minor}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(pack.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                z.write(p, Path("participant_pack") / p.relative_to(pack))
    return pack, zpath


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "dist"))
    ap.add_argument("--dev-k0", type=float, default=None, help="другой K0 для dev-отклика в пакете (истинный не попадет в пакет)")
    ap.add_argument("--dev-a", type=float, default=None, help="другой A для dev-отклика в пакете")
    a = ap.parse_args()
    pack, zpath = build(a.out, a.dev_k0, a.dev_a)
    print("пакет:", pack, "\nархив:", zpath)
