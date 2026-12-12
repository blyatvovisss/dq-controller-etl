"""CLI DQ-Controller: качественные ворота для CI/CD.

    python -m dq_controller.cli gate --data data.csv --rules rules.yaml \
        --min-validity 0.95 --junit report.xml

Режимы:
  жёсткий (по умолчанию) — exit 1 при любом блокирующем вердикте;
  мягкий (--quarantine)  — записи-нарушители отсекаются в карантинный файл
    (чистые опционально в --output), партия проходит; exit 1 остаётся
    только для аварийной партии (validity ниже --min-validity).

Exit-коды: 0 — проверки пройдены; 1 — нарушение порога качества;
2 — ошибка конфигурации/данных.
"""
from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from .engine import Severity
from .etl.pipeline import QualityPipeline, QualityPolicy
from .ingestion.connectors import read_any


def write_junit(path: str, dataset: str, results: list[dict]) -> None:
    """junit-совместимый отчёт: одно правило = один testcase."""
    n_fail = sum(1 for r in results if r["failures"])
    suite = ET.Element("testsuite", name=f"dq-gate.{dataset}",
                       tests=str(len(results)), failures=str(n_fail))
    for r in results:
        case = ET.SubElement(suite, "testcase", classname=dataset,
                             name=r["rule_id"])
        if r["failures"]:
            f = ET.SubElement(case, "failure",
                              message=f"{r['failures']} записей-нарушителей")
            f.text = r.get("detail", "")
    ET.ElementTree(suite).write(path, encoding="utf-8", xml_declaration=True)


def write_records(df, path: str) -> None:
    """Запись подмножества записей; формат по расширению."""
    p = Path(path)
    if p.suffix.lower() == ".csv":
        df.to_csv(p, index=False)
    elif p.suffix.lower() in (".parquet", ".pq"):
        df.to_parquet(p)
    else:
        raise ValueError(f"неподдерживаемый формат: {p.suffix}")


def cmd_gate(args: argparse.Namespace) -> int:
    try:
        policy = QualityPolicy(args.policy or ("quarantine" if args.quarantine else "strict"),
                               args.min_validity)
        pipeline = QualityPipeline.from_files(args.rules, policy, args.profile)
    except (ValueError, OSError) as e:
        print(f"[dq-gate] ошибка правил: {e}", file=sys.stderr)
        return 2
    try:
        ds = read_any(args.data, name=args.name)
    except Exception as e:
        print(f"[dq-gate] ошибка данных: {e}", file=sys.stderr)
        return 2

    decision = pipeline.evaluate(ds)
    result = decision.result
    rules = pipeline.engine.deterministic.rules
    ok = decision.accepted

    per_rule: dict[str, int] = {}
    for v in result.verdicts:
        per_rule[v.rule_id] = per_rule.get(v.rule_id, 0) + 1
    reported_rules = dict.fromkeys([*(r.rule_id for r in rules), *per_rule])
    rule_results = [{"rule_id": rid, "failures": per_rule.get(rid, 0)}
                    for rid in reported_rules]

    validity = result.metrics.validity
    blocking = [v for v in result.verdicts if v.severity >= Severity.ERROR]
    if args.quarantine:
        failed = (result.failed_mask & (policy.mode != "observe")).to_numpy()
        bad_df, clean_df = ds.records[failed], ds.records[~failed]
        write_records(bad_df, args.quarantine)
        if args.output:
            write_records(clean_df, args.output)
        print(f"[dq-gate] карантин: {len(bad_df)} записей -> "
              f"{args.quarantine}; чистых: {len(clean_df)}"
              + (f" -> {args.output}" if args.output else ""))

    print(f"[dq-gate] dataset={ds.name} records={len(ds.records)} "
          f"validity={validity:.4f} (min {args.min_validity}) "
          f"blocking_verdicts={len(blocking)} -> "
          f"{'PASSED' if ok else 'FAILED'}")
    for rid, cnt in sorted(per_rule.items(), key=lambda kv: -kv[1])[:10]:
        print(f"  {rid}: {cnt} нарушений")

    if args.junit:
        write_junit(args.junit, ds.name, rule_results)
        print(f"[dq-gate] junit-отчёт: {args.junit}")

    if args.db_url:
        from .storage.store import MetadataStore
        store = MetadataStore(args.db_url)
        n = store.save_verdicts(ds.name, result.verdicts)
        store.save_metrics(result.metrics)
        print(f"[dq-gate] в Metadata Store сохранено вердиктов: {n}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dq-controller")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate", help="качественные ворота для CI/CD")
    g.add_argument("--data", required=True, help="CSV/Parquet файл")
    g.add_argument("--rules", required=True, help="YAML-файл правил")
    g.add_argument("--min-validity", type=float, default=0.95)
    g.add_argument("--policy", choices=("strict", "quarantine", "observe"))
    g.add_argument("--profile", help="доверенный эталонный профиль")
    g.add_argument("--junit", default=None, help="путь для junit-отчёта")
    g.add_argument("--quarantine", default=None,
                   help="мягкий режим: CSV/Parquet для записей-нарушителей")
    g.add_argument("--output", default=None,
                   help="куда записать чистые записи (с --quarantine)")
    g.add_argument("--name", default=None,
                   help="имя набора данных (по умолчанию — имя файла)")
    g.add_argument("--db-url", default=None,
                   help="URL Metadata Store: сохранить вердикты и метрики")
    g.set_defaults(fn=cmd_gate)
    from .etl.commands import register_commands

    register_commands(sub)
    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except (ValueError, OSError) as exc:
        print(f"[dq-controller] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
