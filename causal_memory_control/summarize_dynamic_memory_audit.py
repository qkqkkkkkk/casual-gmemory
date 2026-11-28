"""Render the saved static/online audit and harmed cases as one Markdown report."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

SCHEMA = "dynamic-gmemory-error-audit-v1"
ORIGINS = {
    "initial_support": "初始支持库",
    "post_initial_or_updated": "后续新增或更新",
    "unknown": "来源未核实",
}
KINDS = {"trajectory": "轨迹", "insight": "Insight", "unknown": "类型缺失"}


def number(value, label=".3f"):
    return "—" if value is None else format(value, label)


def percent(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def share(count, total):
    return f"{percent(count / total if total else None)} ({count}/{total})"


def summary(stat):
    if not stat["n"]:
        return "— (n=0)"
    return (f"{stat['mean']:.3f} / {stat['median']:.3f} "
            f"[{stat['p10']:.3f}, {stat['p90']:.3f}] (n={stat['n']})")


def cell(value):
    return str(value).replace("|", "｜").replace("\n", " ")


def table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(map(cell, row)) + " |" for row in rows),
    ]


def policy_summary(distribution):
    settings = []
    for row in distribution["policy_settings"]:
        values = [f"{key}={row[key] if row[key] is not None else '不限'}"
                  for key in ("mode", "kappa", "delta", "max_drops") if key in row]
        settings.append(", ".join(values) or "旧日志缺少策略参数")
    return " / ".join(settings) or "—"


def distribution_rows(static, dynamic):
    def indicators(d):
        return [
            ("任务数", d["tasks"]),
            ("每题检索候选均值 / 中位数 [P10, P90]", summary(d["retrieved_count"])),
            ("每题删除均值 / 中位数 [P10, P90]", summary(d["dropped_count"])),
            ("有删除的任务比例", percent(d["task_drop_coverage"])),
            ("候选删除比例", percent(d["candidate_drop_rate"])),
            ("策略参数", policy_summary(d)),
        ]

    return [(label, value, other[1]) for (label, value), other in
            zip(indicators(static), indicators(dynamic), strict=True)]


def drop_rates_by_kind(static, dynamic):
    for key in sorted(set(static["by_type"]) | set(dynamic["by_type"])):
        values = []
        for side in (static, dynamic):
            row = side["by_type"].get(key)
            values.append(share(row["dropped"]["n"], row["all"]["n"]) if row else "—")
        yield (KINDS.get(key, key), *values)


def candidate_rows(static, dynamic):
    def composition(values, mapping):
        counts, total = values
        return [(name, share(counts.get(key, 0), total)) for key, name in mapping.items()]

    def indicators(d):
        success = d["trajectory_source_success"]
        return [
            ("候选出现次数", d["n"]),
            ("预测 U 均值 / 中位数 [P10, P90]", summary(d["u"])),
            ("预测 σ 均值 / 中位数 [P10, P90]", summary(d["sigma"])),
            *composition((d["memory_types"], d["n"]), KINDS),
            *composition((d["origins"], d["n"]), ORIGINS),
            ("来源任务成功率（有标签的轨迹）",
             f"{percent(success['rate'])} (n={success['known']})"),
        ]

    rows = []
    for group, title in (("all", "全部"), ("dropped", "实际删除"), ("retained", "保留")):
        rows.extend((title, label, value, other[1]) for (label, value), other in
                    zip(indicators(static[group]), indicators(dynamic[group]), strict=True))
    return rows


def has_drop(case):
    return any(candidate["drop"] for candidate in case["dynamic_candidates"])


def harmed_summary(audit, cases):
    rows = []
    for metric, effect in audit["online_effects"].items():
        harmed = [case for case in cases if case["metric_delta"][metric] < 0]
        if len(harmed) != effect["harmed"]:
            raise ValueError(f"{audit['dataset']}/{metric}: harmed list does not match the saved counts")
        with_drop = sum(has_drop(case) for case in harmed)
        same = sum(case["same_retrieval"] for case in harmed)
        same_and_drop = sum(case["same_retrieval"] and has_drop(case) for case in harmed)
        rows.append((metric, len(harmed), share(with_drop, effect["tasks_with_drop"]["n"]),
                     share(len(harmed) - with_drop, effect["tasks_without_drop"]["n"]),
                     same, same_and_drop, len(harmed) - same))
    return rows


def harmed_candidate_rows(cases):
    def selected(side, group):
        return [c for case in group for c in case.get(side) or () if c["drop"]]

    def means(rows, field):
        values = [c[field] for c in rows if c.get(field) is not None]
        return f"{number(statistics.mean(values) if values else None)} (n={len(values)})"

    result = []
    for key, title in (("static_candidates", "静态 ST"), ("dynamic_candidates", "动态 ST")):
        rows = selected(key, cases)
        counts = Counter(c["kind"] for c in rows)
        origins = Counter(c["origin"] for c in rows)
        result.append((title, sum(case.get(key) is not None for case in cases), len(rows),
                       means(rows, "u"), means(rows, "sigma"), share(counts["trajectory"], len(rows)),
                       share(counts["insight"], len(rows)), share(origins["post_initial_or_updated"], len(rows)),
                       share(origins["unknown"], len(rows))))
    return result


def case_rows(cases):
    def selections(case, key):
        candidates = case.get(key)
        if candidates is None:
            return "—"
        labels = [f"{KINDS.get(c['kind'], c['kind'])} #{c.get('retrieval_rank') or '—'} "
                  f"{c['memory_id']} · U={number(c.get('u'))}, σ={number(c.get('sigma'))} "
                  f"· {ORIGINS.get(c['origin'], c['origin'])}"
                  for c in candidates if c["drop"]]
        return "<br>".join(labels) if labels else "无"

    for case in cases:
        task = case.get("task") or {}
        title = task.get("task_main") or task.get("task") or "—"
        metric = " / ".join(f"{key} {100 * value:+.2f} pp" for key, value in case["metric_delta"].items()
                            if value < 0)
        static = " → ".join(number((case.get(key) or {}).get("success"), ".0f")
                            for key in ("original_static_always_use", "original_static_semantic_st"))
        yield (case["task_id"], title, metric, "相同" if case["same_retrieval"] else "不同",
               static, selections(case, "static_candidates"), selections(case, "dynamic_candidates"))


def render(audit, cases, directory):
    name = audit["dataset"]
    if len(cases) != audit["harmed_task_count"]:
        raise ValueError(f"{name}: audit.json and harmed_tasks.json must come from the same audit")
    matched = audit["matched_static_tasks"]
    static, dynamic = (audit["matched_tasks"][arm] for arm in ("static", "dynamic"))
    if static["tasks"] != matched or dynamic["tasks"] != matched:
        raise ValueError(f"{name}: saved matched task counts are inconsistent")
    lines = [f"# {name} · 静态与动态记忆审计", "",
             f"动态已完成 {audit['completed_tasks']}/{audit['registered_tasks']} 题。"
             f"静态与动态共同题目 {matched} 道。"
             f"动态 Always Use 与 ST 的检索集合指纹不同 {audit['different_retrieval_tasks']} 道。", "",
             "## 动态任务表现", ""]
    effects = []
    for metric, v in audit["online_effects"].items():
        lo, hi = (100 * b for b in v["grouped_bootstrap_95ci"])
        effects.append((metric, v["improved"], v["harmed"], v["ties"],
                        f"{100 * v['mean_delta']:+.2f}", f"[{lo:+.2f}, {hi:+.2f}]"))
    lines += table(("指标", "改善", "退步", "持平", "差值 (pp)", "分组 CI (pp)"), effects)
    if matched:
        lines += ["", "## 同题静态与动态对照", ""]
        lines += table(("指标", "静态 ST", "动态 ST"), distribution_rows(static, dynamic))
        lines += ["", "## 各类候选的删除率", ""]
        lines += table(("类型", "静态 ST", "动态 ST"), drop_rates_by_kind(static, dynamic))
        lines += ["", "## 候选分布", ""]
        lines += table(("候选组", "指标", "静态 ST", "动态 ST"), candidate_rows(static, dynamic))
    lines += ["", "## 动态退步题归类", "",
              "有删除和无删除两列的分母是各组所有动态任务。检索列比较动态 Always Use 与动态 ST 当题的门控前候选指纹。", ""]
    lines += table(("指标", "退步数", "当题有删除组的退步比例", "当题无删除组的退步比例",
                    "退步且检索相同", "退步且检索相同且有删除", "退步且检索不同"), harmed_summary(audit, cases))
    if name == "alfworld" and cases:
        lines += ["", "## ALFWorld 退步题的实际删除", ""]
        lines += table(("环境", "有候选记录的退步题", "删除数", "删除 U 均值", "删除 σ 均值",
                        "轨迹占比", "Insight 占比", "后续新增或更新占比", "来源未核实占比"),
                       harmed_candidate_rows(cases))
        lines += ["", "## ALFWorld 逐题", ""]
        lines += table(("任务 ID", "任务", "退步指标", "在线两分支检索", "静态成功 Always Use → ST", "静态 ST 删除",
                        "动态 ST 删除"), case_rows(cases))
    lines += ["", "候选按每次检索的出现计数。预测 U 和 σ 只统计有效预测。"
              "记忆来源按与支持库的内容匹配确定。— 表示该项缺少可统计数据。",
              "来源任务成功率只描述有标签的已检索轨迹，受检索阶段的成功轨迹筛选影响。",
              "在线任务差值和同题分布比较都是描述性的。各在线分支会独立更新记忆库。", "",
              f"输入文件 `{directory / 'audit.json'}` 和 `{directory / 'harmed_tasks.json'}`。", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_dirs", type=Path, nargs="+", help="Directories from experiment 2")
    parser.add_argument("--output", type=Path, help="Save the combined Markdown report")
    args = parser.parse_args(argv)
    reports = []
    for directory in args.audit_dirs:
        audit = json.loads((directory / "audit.json").read_text(encoding="utf-8"))
        if audit.get("schema") != SCHEMA:
            raise ValueError(f"expected a Dynamic Error Audit in {directory}")
        cases = json.loads((directory / "harmed_tasks.json").read_text(encoding="utf-8"))
        reports.append(render(audit, cases, directory))
    report = "\n---\n\n".join(reports)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")
    return report


if __name__ == "__main__":
    main()
