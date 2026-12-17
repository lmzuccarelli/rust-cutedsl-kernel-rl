#!/usr/bin/env python3
"""Convert Nsight Compute (ncu) ``profile.txt`` reports to JSON.

The ncu "details" page is a collection of fixed-width metric tables.  This
script parses those tables and emits one JSON object per report in the form:

    {
      "vendor": "nvidia",
      "product": "NVIDIA-H200",
      "profiler": "ncu",
      "profiler_version": "...",
      "preset": "detailed",
      "metrics": [
        {"name": "...", "value": 1.23, "unit": "...", "source": "ncu",
         "kernel": "kernel_..."},
        ...
      ],
      "warnings": []
    }

A single report can contain metrics for several kernels (ncu appends one
kernel block after another), so the kernel name is stored on every metric.

Examples:
    # Convert one file next to the source (profile.txt -> profile.json)
    ./tools/ncu_profile_to_json.py path/to/profile.txt

    # Recursively convert a tree, writing JSON into a separate directory
    ./tools/ncu_profile_to_json.py replay-buffer-2026-11-13 \
        --out /tmp/ncu-json --product NVIDIA-H200

    # Emit a single JSON array (adds "source_file" to each object)
    ./tools/ncu_profile_to_json.py replay-buffer-2026-11-13 \
        --combined /tmp/all-profiles.json --product NVIDIA-H200

Only the Python standard library is required.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

# ncu separates the three metric columns with runs of dashes.
TABLE_BORDER_RE = re.compile(r"^\s*-{3,}(?:\s+-{3,}){2,}\s*$")
COLUMN_RE = re.compile(r"-+")
SECTION_RE = re.compile(r"^\s*Section:\s*(?P<section>.+?)\s*$")

# A kernel header looks like:
#   kernel_name (16, 16, 1)x(16, 16, 1), Context 1, Stream 7, Device 0, CC 8.6
# C++ kernel signatures can contain spaces and parentheses, so match the
# launch-configuration suffix rather than splitting on the first "(".
KERNEL_RE = re.compile(
    r"^\s+(?P<kernel>.+?)\s+"
    r"\(\d+,\s*\d+,\s*\d+\)x\(\d+,\s*\d+,\s*\d+\),\s*"
    r"Context\s+\d+,\s*Stream\s+\d+,\s*Device\s+\d+,\s*CC\s+[\d.]+"
)

WARNING_RE = re.compile(r"^\s*(?:WARNING|WRN|ERROR|ERR)\b\s*(?P<message>.*)$")

NON_NUMERIC_VALUES = {"", "-", "n/a", "N/A", "nan", "NaN", "inf", "Inf"}


def parse_number(text: str) -> float | None:
    """Return a JSON-safe float, or None when the cell is not numeric."""
    cleaned = text.strip().replace(",", "")
    if cleaned in NON_NUMERIC_VALUES:
        return None
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1].strip()
    try:
        value = float(cleaned)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return value


def table_columns(border: str) -> tuple[int, int, int] | None:
    """Return the start offsets of the name, unit and value columns."""
    spans = [(m.start(), m.end()) for m in COLUMN_RE.finditer(border)]
    if len(spans) < 3:
        return None
    return spans[0][0], spans[1][0], spans[2][0]


class ProfileParser:
    def __init__(
        self,
        text: str,
        include_non_numeric: bool = False,
        include_section: bool = False,
    ):
        self.lines = text.splitlines()
        self.include_non_numeric = include_non_numeric
        self.include_section = include_section
        self.metrics: list[dict[str, Any]] = []
        self.warnings: list[str] = []
        self.kernel_names: list[str] = []
        self._current_kernel: str | None = None
        self._current_section: str | None = None
        self._parse()

    def _add_metric(self, name: str, unit: str, raw_value: str) -> None:
        value = parse_number(raw_value)
        if value is None:
            if not self.include_non_numeric or not raw_value:
                return
            parsed_value: Any = raw_value
        else:
            parsed_value = value

        metric: dict[str, Any] = {
            "name": name,
            "value": parsed_value,
            "unit": unit,
            "source": "ncu",
            "kernel": self._current_kernel or "",
        }
        if self.include_section:
            metric["section"] = self._current_section or ""
        self.metrics.append(metric)

    def _parse_table(self, start: int) -> int:
        """Parse a metric table beginning at its top border line."""
        border = self.lines[start]
        columns = table_columns(border)
        if columns is None:
            return start + 1
        name_start, unit_start, value_start = columns

        # Skip the "Metric Name ..." header and the border below it.
        index = start + 1
        if index < len(self.lines) and "Metric Name" in self.lines[index]:
            index += 1
        if index < len(self.lines) and TABLE_BORDER_RE.match(self.lines[index]):
            index += 1

        while index < len(self.lines):
            line = self.lines[index]
            if TABLE_BORDER_RE.match(line) or SECTION_RE.match(line):
                break
            if not line.strip():
                break
            if line.lstrip().startswith(("OPT", "INF", "WRN", "WARNING")):
                break

            name = line[name_start:unit_start].strip()
            unit = line[unit_start:value_start].strip()
            raw_value = line[value_start:].strip()
            if name:
                self._add_metric(name, unit, raw_value)
            index += 1

        return index

    def _parse(self) -> None:
        index = 0
        while index < len(self.lines):
            line = self.lines[index]

            kernel_match = KERNEL_RE.match(line)
            if kernel_match:
                self._current_kernel = kernel_match.group("kernel").strip()
                self.kernel_names.append(self._current_kernel)
                index += 1
                continue

            section_match = SECTION_RE.match(line)
            if section_match:
                self._current_section = section_match.group("section").strip()
                index += 1
                continue

            warning_match = WARNING_RE.match(line)
            if warning_match:
                message = warning_match.group("message").strip()
                if message:
                    self.warnings.append(message)
                index += 1
                continue

            if (
                TABLE_BORDER_RE.match(line)
                and index + 1 < len(self.lines)
                and "Metric Name" in self.lines[index + 1]
            ):
                index = self._parse_table(index)
                continue

            index += 1


def normalize_product(name: str) -> str:
    """Turn ``NVIDIA H200`` into the ``NVIDIA-H200`` style used in the schema."""
    name = " ".join(name.split())
    return name.replace(" ", "-")


def detect_product() -> str:
    """Best-effort product name.  profile.txt itself does not contain it."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            result = subprocess.run(
                [
                    nvidia_smi,
                    "--query-gpu=name",
                    "--format=csv,noheader",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            first = result.stdout.strip().splitlines()[0].strip()
            if first:
                return normalize_product(first)
        except (OSError, IndexError, subprocess.SubprocessError):
            pass
    return "unknown"


def detect_profiler_version() -> str:
    """Best-effort ncu version.  profile.txt itself does not contain it."""
    candidates = [shutil.which("ncu"), "/usr/local/cuda/bin/ncu"]
    for candidate in candidates:
        if not candidate or not Path(candidate).exists():
            continue
        try:
            result = subprocess.run(
                [candidate, "--version"],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            output = result.stdout.strip() or result.stderr.strip()
            if output:
                return output
        except (OSError, subprocess.SubprocessError):
            continue
    return "unknown"


def convert_file(
    path: Path,
    *,
    product: str,
    preset: str,
    profiler_version: str,
    include_non_numeric: bool = False,
    include_section: bool = False,
) -> dict[str, Any]:
    parser = ProfileParser(
        path.read_text(encoding="utf-8", errors="replace"),
        include_non_numeric=include_non_numeric,
        include_section=include_section,
    )

    return {
        "vendor": "nvidia",
        "product": product,
        "profiler": "ncu",
        "profiler_version": profiler_version,
        "preset": preset,
        "metrics": parser.metrics,
        "warnings": parser.warnings,
    }


def collect_inputs(paths: Iterable[str], pattern: str) -> list[Path]:
    files: list[Path] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(sorted(path.rglob(pattern)))
        else:
            raise SystemExit(f"error: no such file or directory: {raw_path}")

    # De-duplicate while preserving order.
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in files:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    return unique


def common_parent(files: list[Path]) -> Path:
    parents = [str(path.resolve().parent) for path in files]
    return Path(os.path.commonpath(parents))


def write_json(path: Path, data: Any, indent: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=indent, ensure_ascii=False)
        handle.write("\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert Nsight Compute details-page profile.txt reports to JSON."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "By default each input file is converted next to its source as "
            "<stem>.json.\n"
            "Use --out DIR to mirror a directory tree into another location, "
            "or --combined FILE\nto write every report as one JSON array."
        ),
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        default=["."],
        help="Files or directories to scan (default: current directory).",
    )
    parser.add_argument(
        "-o",
        "--out",
        metavar="PATH",
        help=(
            "Output directory (or a .json file when converting a single "
            "input). Directory inputs are mirrored below it."
        ),
    )
    parser.add_argument(
        "--combined",
        metavar="FILE",
        help=(
            "Write all converted profiles to one JSON array. Each object gets "
            "a source_file field. Cannot be used with --out."
        ),
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="Print JSON to stdout instead of writing files (single input only).",
    )
    parser.add_argument(
        "--glob",
        default="profile.txt",
        metavar="PATTERN",
        help="Filename pattern used when scanning directories (default: profile.txt).",
    )
    parser.add_argument(
        "--product",
        default=None,
        help=(
            "GPU product name, e.g. NVIDIA-H200. Defaults to nvidia-smi, or "
            "'unknown' when no GPU is available."
        ),
    )
    parser.add_argument(
        "--preset",
        default="detailed",
        help="ncu preset/set name recorded in the JSON (default: detailed).",
    )
    parser.add_argument(
        "--profiler-version",
        default=None,
        help="Profiler version string. Defaults to `ncu --version`, or 'unknown'.",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indentation width (default: 2).",
    )
    parser.add_argument(
        "--include-non-numeric",
        action="store_true",
        help=(
            "Include string-valued metrics such as 'Function Cache "
            "Configuration' (skipped by default)."
        ),
    )
    parser.add_argument(
        "--include-section",
        action="store_true",
        help="Add the ncu section name to each metric object.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print a summary of written files.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.combined and args.out:
        raise SystemExit("error: --combined and --out cannot be used together")
    if args.stdout and args.combined:
        raise SystemExit("error: --stdout and --combined cannot be used together")

    files = collect_inputs(args.inputs, args.glob)
    if not files:
        raise SystemExit(
            f"error: no files matching {args.glob!r} found in the given inputs"
        )
    if args.stdout and len(files) != 1:
        raise SystemExit("error: --stdout requires exactly one input file")

    product = args.product or detect_product()
    profiler_version = args.profiler_version or detect_profiler_version()

    def convert(path: Path) -> dict[str, Any]:
        return convert_file(
            path,
            product=product,
            preset=args.preset,
            profiler_version=profiler_version,
            include_non_numeric=args.include_non_numeric,
            include_section=args.include_section,
        )

    if args.stdout:
        json.dump(convert(files[0]), sys.stdout, indent=args.indent, ensure_ascii=False)
        sys.stdout.write("\n")
        return 0

    if args.combined:
        combined = []
        for path in files:
            profile = convert(path)
            profile["source_file"] = path.as_posix()
            combined.append(profile)
        write_json(Path(args.combined), combined, args.indent)
        if not args.quiet:
            print(f"wrote {args.combined} ({len(files)} profiles)")
        return 0

    out_path = Path(args.out) if args.out else None
    out_is_file = (
        out_path is not None
        and len(files) == 1
        and out_path.suffix.lower() == ".json"
    )
    if out_path is not None and not out_is_file:
        if out_path.exists() and out_path.is_file():
            raise SystemExit(
                f"error: --out must be a directory for multiple inputs: {out_path}"
            )
        if out_path.suffix.lower() == ".json":
            raise SystemExit(
                "error: a .json --out path is only valid with exactly one input file"
            )

    destinations: list[tuple[Path, Path]] = []
    if out_is_file:
        destinations.append((files[0], out_path))
    elif out_path is not None:
        root = common_parent(files)
        for path in files:
            try:
                relative_parent = path.resolve().parent.relative_to(root)
            except ValueError:
                # Different drives / unrelated roots: fall back to the file
                # name instead of failing.
                relative_parent = Path()
            destination = out_path / relative_parent / f"{path.stem}.json"
            destinations.append((path, destination))
    else:
        destinations = [(path, path.with_suffix(".json")) for path in files]

    for source, destination in destinations:
        write_json(destination, convert(source), args.indent)
        if not args.quiet:
            print(f"{source} -> {destination}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
