"""Comparison + reports: put two or more scored runs side by side.

``compare_reports`` takes scored reports — one per model, or one per
prompt version — checks they cover the same dataset, and builds a
``ComparisonReport``: a table of metric means per run, the best run per
metric, and, when a dataset is passed, the same means broken down per
tag, so a model that wins overall but loses on math still shows up.

The report renders as JSON, Markdown, or a small standalone HTML page:

    comparison = compare_reports([report_a, report_b],
                                 labels=["model-a", "model-b"],
                                 dataset=load_dataset("datasets/math.jsonl"))
    comparison.save("runs/comparison.json")
    Path("runs/comparison.md").write_text(to_markdown(comparison))
    Path("runs/comparison.html").write_text(to_html(comparison))
"""

import html
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class ComparisonReport:
    """Everything one side-by-side comparison produced."""

    dataset: str
    compared_at: str
    labels: list = field(default_factory=list)
    means: dict = field(default_factory=dict)
    best: dict = field(default_factory=dict)
    tags: dict = field(default_factory=dict)
    case_counts: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "dataset": self.dataset,
            "compared_at": self.compared_at,
            "labels": self.labels,
            "means": self.means,
            "best": self.best,
            "tags": self.tags,
            "case_counts": self.case_counts,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(dataset=data["dataset"], compared_at=data["compared_at"],
                   labels=data["labels"], means=data["means"],
                   best=data["best"], tags=data.get("tags", {}),
                   case_counts=data.get("case_counts", {}))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _tag_means(report, case_ids):
    """Mean of each metric over the report's cases in ``case_ids``.

    Automatic scorers cover every case; the judge mean covers only the
    cases the judge actually scored.
    """
    totals = {}
    counts = {}
    for case in report.cases:
        if case.case_id not in case_ids:
            continue
        for name, value in case.scores.items():
            totals[name] = totals.get(name, 0.0) + value
            counts[name] = counts.get(name, 0) + 1
        if case.judge_score is not None:
            totals["judge"] = totals.get("judge", 0.0) + case.judge_score
            counts["judge"] = counts.get("judge", 0) + 1
    return {name: totals[name] / counts[name] for name in totals}


def compare_reports(reports, labels=None, dataset=None):
    """Compare two or more score reports over the same dataset.

    ``labels`` names each report in the tables (defaults to the report's
    model name) and must be unique. ``dataset`` enables the per-tag
    breakdowns; without it, the report has overall means only.
    """
    reports = list(reports)
    if len(reports) < 2:
        raise ValueError("comparison needs at least two reports")
    datasets = {r.dataset for r in reports}
    if len(datasets) > 1:
        raise ValueError("reports cover different datasets: "
                         + ", ".join(sorted(datasets)))
    labels = list(labels) if labels is not None else [r.model for r in reports]
    if len(labels) != len(reports):
        raise ValueError(f"{len(labels)} labels for {len(reports)} reports")
    if len(set(labels)) != len(labels):
        raise ValueError(f"labels must be unique: {', '.join(labels)}")

    means = {label: dict(r.means) for label, r in zip(labels, reports)}
    metrics = sorted({name for m in means.values() for name in m})
    best = {}
    for name in metrics:
        ranked = [(label, means[label][name])
                  for label in labels if name in means[label]]
        if ranked:
            best[name] = max(ranked, key=lambda pair: pair[1])[0]

    tags = {}
    if dataset is not None:
        for tag in dataset.tags():
            ids = {c.id for c in dataset.filter_by_tag(tag).cases}
            tags[tag] = {label: _tag_means(report, ids)
                         for label, report in zip(labels, reports)}

    return ComparisonReport(
        dataset=reports[0].dataset,
        compared_at=datetime.now(timezone.utc).isoformat(),
        labels=labels, means=means, best=best, tags=tags,
        case_counts={label: len(r.cases) for label, r in zip(labels, reports)})


def _format_value(value):
    return "—" if value is None else f"{value:.2f}"


def _means_rows(report, means_by_label, metrics):
    """Rows of a means table: (metric, [value per label], best label)."""
    rows = []
    for name in metrics:
        values = [means_by_label[label].get(name) for label in report.labels]
        rows.append((name, values, report.best.get(name)))
    return rows


def to_markdown(report):
    """Render the comparison as Markdown: means, then per-tag tables."""
    lines = [f"# Comparison — {report.dataset}", ""]
    lines.append("## Overall means")
    lines.append("")
    metrics = sorted({name for m in report.means.values() for name in m})
    lines.append("| metric | " + " | ".join(report.labels) + " |")
    lines.append("| --- | " + " | ".join("---" for _ in report.labels) + " |")
    for name, values, best in _means_rows(report, report.means, metrics):
        cells = []
        for label, value in zip(report.labels, values):
            cell = _format_value(value)
            if value is not None and label == best:
                cell += " ★"
            cells.append(cell)
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("★ marks the best run for that metric.")
    for tag, per_label in report.tags.items():
        lines.append("")
        lines.append(f"## Tag: {tag}")
        lines.append("")
        lines.append("| metric | " + " | ".join(report.labels) + " |")
        lines.append("| --- | " + " | ".join("---" for _ in report.labels) + " |")
        for name, values, _ in _means_rows(report, per_label, metrics):
            cells = [_format_value(v) for v in values]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def to_html(report):
    """Render the comparison as a small standalone HTML page."""
    metrics = sorted({name for m in report.means.values() for name in m})

    def table(means_by_label, mark_best):
        rows = ['<table><thead><tr><th>metric</th>'
                + "".join(f"<th>{html.escape(label)}</th>"
                          for label in report.labels)
                + "</tr></thead><tbody>"]
        for name, values, best in _means_rows(report, means_by_label, metrics):
            cells = []
            for label, value in zip(report.labels, values):
                cell = _format_value(value)
                if mark_best and value is not None and label == best:
                    cell += " ★"
                cells.append(f"<td>{cell}</td>")
            rows.append(f"<tr><td>{html.escape(name)}</td>"
                        + "".join(cells) + "</tr>")
        rows.append("</tbody></table>")
        return "\n".join(rows)

    sections = [f"<h1>Comparison — {html.escape(report.dataset)}</h1>",
                "<h2>Overall means</h2>", table(report.means, mark_best=True),
                "<p>★ marks the best run for that metric.</p>"]
    for tag, per_label in report.tags.items():
        sections.append(f"<h2>Tag: {html.escape(tag)}</h2>")
        sections.append(table(per_label, mark_best=False))
    body = "\n".join(sections)
    return ("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            f"<title>Comparison — {html.escape(report.dataset)}</title>\n"
            "<style>body{font-family:sans-serif;max-width:800px;margin:2em auto;"
            "padding:0 1em}table{border-collapse:collapse;width:100%}"
            "th,td{border:1px solid #ccc;padding:.4em .6em;text-align:left}"
            "th{background:#f0f0f0}</style>\n</head>\n<body>\n"
            + body + "\n</body>\n</html>\n")
