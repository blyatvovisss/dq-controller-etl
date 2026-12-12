"""Загрузка датасета MetroPT-3 (UCI ML Repository #791, CC BY 4.0).

Реальная телеметрия воздушного компрессора (APU) поезда метро Порту,
февраль–август 2020: 1 516 948 записей, 15 сигналов, ~208 МБ CSV.
Скрипт скачивает zip с UCI, распаковывает и конвертирует в компактный
data/metropt3.parquet (float32/int8); повторный запуск ничего не делает.

Запуск из корня репозитория:  python experiments/fetch_metropt.py
"""
from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = "https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip"
OUT = ROOT / "data" / "metropt3.parquet"

ANALOG = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs",
          "Oil_temperature", "Motor_current"]
# имена после нормализации; DV_eletric — опечатка в самом источнике
DIGITAL = ["COMP", "DV_eletric", "Towers", "MPG", "LPS",
           "Pressure_switch", "Oil_level", "Caudal_impulses"]


def main() -> None:
    if OUT.exists():
        print(f"{OUT} уже существует — пропускаю загрузку.")
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)

    print(f"Скачивание {URL} ...")

    def hook(blocks: int, bs: int, total: int) -> None:
        done = blocks * bs
        if total > 0 and blocks % 200 == 0:
            sys.stdout.write(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} МБ")
            sys.stdout.flush()

    tmp_zip, _ = urllib.request.urlretrieve(URL, reporthook=hook)
    print("\nРаспаковка и чтение CSV ...")
    with zipfile.ZipFile(tmp_zip) as z:
        csv_name = next(n for n in z.namelist() if n.endswith(".csv"))
        with z.open(csv_name) as f:
            df = pd.read_csv(io.TextIOWrapper(f, encoding="utf-8"))

    # нормализация: имена с пробелами -> с подчёркиванием, типы компактнее
    df.columns = [c.strip().replace(" ", "_").capitalize()
                  if " " in c.strip() else c.strip()
                  for c in df.columns]
    df = df.drop(columns=[c for c in ("Unnamed:_0", "index") if c in df],
                 errors="ignore")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    for c in ANALOG:
        df[c] = df[c].astype("float32")
    for c in DIGITAL:
        if c in df.columns:
            df[c] = df[c].astype("int8")

    df.to_parquet(OUT, index=False)
    print(f"Готово: {OUT} ({len(df):,} строк, {OUT.stat().st_size / 1e6:.1f} МБ)"
          .replace(",", " "))


if __name__ == "__main__":
    main()
