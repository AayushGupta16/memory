"""Results serialization and reporting.

Saves experiment results in multiple formats:
  - JSON: full structured data for programmatic access
  - CSV: retention matrices for easy spreadsheet import
  - TXT: human-readable summary report
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np


@dataclass
class MethodResult:
    method: str
    retention_matrix: list[list[float]]
    avg_retention: list[float]
    stage_results: list[dict]
    ref_ppls: list[float]


@dataclass
class ExperimentResults:
    """Complete results from a multi-stage experiment."""

    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    domains: list[str] = field(default_factory=list)
    baseline_ppls: dict[str, float] = field(default_factory=dict)
    ref_baseline_ppl: float = 0.0
    methods: dict[str, MethodResult] = field(default_factory=dict)
    config: dict = field(default_factory=dict)

    def save_all(self, output_dir: str | Path) -> None:
        """Save results in all formats."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        self._save_json(output_dir / "results.json")
        self._save_retention_csvs(output_dir)
        self._save_summary(output_dir / "summary.txt")
        self._save_comparison_csv(output_dir / "comparison.csv")

    def _save_json(self, path: Path) -> None:
        data = {
            "timestamp": self.timestamp,
            "domains": self.domains,
            "baseline_ppls": self.baseline_ppls,
            "ref_baseline_ppl": self.ref_baseline_ppl,
            "config": self.config,
            "methods": {},
        }
        for name, result in self.methods.items():
            data["methods"][name] = {
                "retention_matrix": result.retention_matrix,
                "avg_retention": result.avg_retention,
                "stage_results": result.stage_results,
                "ref_ppls": result.ref_ppls,
            }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def _save_retention_csvs(self, output_dir: Path) -> None:
        for method_name, result in self.methods.items():
            path = output_dir / f"retention_{method_name}.csv"
            matrix = result.retention_matrix
            with open(path, "w", newline="") as f:
                writer = csv.writer(f)
                header = ["after_stage"] + self.domains + ["avg_retention", "ref_ppl"]
                writer.writerow(header)
                for i, domain in enumerate(self.domains):
                    row = [f"{i+1}_{domain}"]
                    row.extend(f"{matrix[i][j]:.2f}" if j <= i else "" for j in range(len(self.domains)))
                    row.append(f"{result.avg_retention[i]:.2f}")
                    row.append(f"{result.ref_ppls[i]:.2f}" if i < len(result.ref_ppls) else "")
                    writer.writerow(row)

    def _save_comparison_csv(self, path: Path) -> None:
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            methods = list(self.methods.keys())
            header = ["stage", "domain"] + [f"{m}_avg_retention" for m in methods] + [f"{m}_ref_ppl" for m in methods]
            writer.writerow(header)
            for i, domain in enumerate(self.domains):
                row = [i + 1, domain]
                for m in methods:
                    row.append(f"{self.methods[m].avg_retention[i]:.2f}")
                for m in methods:
                    row.append(f"{self.methods[m].ref_ppls[i]:.2f}" if i < len(self.methods[m].ref_ppls) else "")
                writer.writerow(row)

    def _save_summary(self, path: Path) -> None:
        methods = list(self.methods.keys())
        lines = [
            f"SGN Experiment Results — {self.timestamp}",
            "=" * 70,
            "",
            f"Domains: {', '.join(self.domains)}",
            f"Methods: {', '.join(methods)}",
            "",
            "Baseline perplexities:",
        ]
        for d, ppl in self.baseline_ppls.items():
            lines.append(f"  {d:20s}: {ppl:.2f}")
        lines.append(f"  {'reference':20s}: {self.ref_baseline_ppl:.2f}")

        lines.append("")
        lines.append("Average retention (perplexity) per stage:")
        header = f"  {'Stage':<25}" + "".join(f"{m:>15}" for m in methods)
        lines.append(header)
        lines.append("  " + "-" * (25 + 15 * len(methods)))
        for i, domain in enumerate(self.domains):
            row = f"  After {i+1}. {domain:<18}"
            for m in methods:
                row += f"{self.methods[m].avg_retention[i]:>15.1f}"
            lines.append(row)

        lines.append("")
        lines.append("Reference perplexity per stage:")
        header = f"  {'Stage':<25}" + "".join(f"{m:>15}" for m in methods)
        lines.append(header)
        lines.append("  " + "-" * (25 + 15 * len(methods)))
        for i, domain in enumerate(self.domains):
            row = f"  After {i+1}. {domain:<18}"
            for m in methods:
                ref = self.methods[m].ref_ppls[i] if i < len(self.methods[m].ref_ppls) else float("nan")
                row += f"{ref:>15.1f}"
            lines.append(row)

        # Final stage comparison
        lines.append("")
        lines.append("Final stage retention comparison:")
        last = len(self.domains) - 1
        for m in methods:
            avg = self.methods[m].avg_retention[last]
            ref = self.methods[m].ref_ppls[last] if last < len(self.methods[m].ref_ppls) else float("nan")
            lines.append(f"  {m:15s}: avg_retention={avg:.1f}, ref_ppl={ref:.1f}")

        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
