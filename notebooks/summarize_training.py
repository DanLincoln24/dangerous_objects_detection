"""Свести результаты фолдов и построить график сравнения."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev

from training_common import CONDITIONS, RUNS_DIR, VARIANTS, read_json


def save_table(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(runs, include_control, all_variants=False):
    variants = VARIANTS if all_variants else VARIANTS[:5 if include_control else 4]
    output = runs / "summary"
    output.mkdir(exist_ok=True)
    rows, classes, resources, missing = [], [], [], []
    for fold in range(1, 6):
        for variant in variants:
            path = runs / f"fold_{fold:02}" / variant / "metrics.json"
            if not path.is_file():
                missing.append({"fold": fold, "variant": variant})
                continue
            result = read_json(path)
            resources.append({"fold": fold, "variant": variant, **result["resources"]})
            clean = result["scores"]["clean"]
            for condition in CONDITIONS:
                score = result["scores"][condition]
                common = {"fold": fold, "variant": variant, "condition": condition}
                rows.append({**common, **{k: score[k] for k in ("map50_95", "map50", "precision", "recall")},
                             "map50_95_drop": clean["map50_95"] - score["map50_95"],
                             "map50_drop": clean["map50"] - score["map50"],
                             "recall_drop": clean["recall"] - score["recall"]})
                classes.extend({**common, "class_id": cls, **stats} for cls, stats in score["classes"].items())
    (output / "missing.txt").write_text(
        "".join(f'fold_{row["fold"]:02}/{row["variant"]}\n' for row in missing), encoding="utf-8")
    print(f"Готово: {len(resources)}/{5 * len(variants)}. Пропуски: {output / 'missing.txt'}")
    if not rows:
        return

    aggregate, deltas = [], []
    base = {(row["fold"], row["condition"]): row for row in rows if row["variant"] == "base"}
    for variant in variants:
        for condition in CONDITIONS:
            group = [row for row in rows if row["variant"] == variant and row["condition"] == condition]
            if not group:
                continue
            for metric in ("map50_95", "map50", "precision", "recall", "map50_95_drop", "map50_drop", "recall_drop"):
                values = [row[metric] for row in group]
                aggregate.append({"variant": variant, "condition": condition, "metric": metric,
                                  "folds": len(values), "mean": mean(values),
                                  "sd": stdev(values) if len(values) > 1 else None})
                if variant != "base" and metric in ("map50_95", "map50", "precision", "recall"):
                    for row in group:
                        baseline = base.get((row["fold"], condition))
                        if baseline is not None:
                            deltas.append({"fold": row["fold"], "variant": variant, "condition": condition,
                                           "metric": metric, "delta": row[metric] - baseline[metric]})
    paired_summary = []
    for key in sorted({(r["variant"], r["condition"], r["metric"]) for r in deltas}):
        values = [r["delta"] for r in deltas if (r["variant"], r["condition"], r["metric"]) == key]
        variant, condition, metric = key
        paired_summary.append({"variant": variant, "condition": condition, "metric": metric,
                               "paired_folds": len(values), "mean_delta": mean(values),
                               "sd_delta": stdev(values) if len(values) > 1 else None})
    for name, table in (("fold_scores", rows), ("by_class", classes), ("resources", resources),
                        ("mean_sd", aggregate), ("paired_deltas", deltas), ("paired_summary", paired_summary)):
        save_table(output / f"{name}.csv", table)
    (output / "limitations.txt").write_text(
        "Часть вырезок синтетики связана с исходными фото базы. Такие сцены оставлены в train "
        "по протоколу эксперимента. Это возможный источник утечки и ограничения интерпретации. "
        "При отсутствии фолдов статистика рассчитана по доступным запускам.\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(8, 4))
    for variant in variants:
        group = [row for row in aggregate if row["variant"] == variant and row["metric"] == "map50_95"]
        if group:
            axis.errorbar([row["condition"] for row in group], [row["mean"] for row in group],
                          yerr=[row["sd"] if row["sd"] is not None else math.nan for row in group],
                          marker="o", capsize=4, label=variant)
    axis.set(ylabel="mAP50–95", xlabel="Условия теста")
    axis.legend()
    fig.tight_layout()
    fig.savefig(output / "robustness.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS_DIR)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--all-variants", action="store_true", help="Свести все шесть вариантов")
    args = parser.parse_args()
    summarize(args.runs.resolve(), args.control, args.all_variants)
