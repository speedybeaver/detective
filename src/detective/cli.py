"""Command-line interface for detective."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from detective import __version__
from detective.config import DEFAULT_THRESHOLD, get_cache_dir
from detective.formats import FormatSpec, detect_format, get_format, list_formats
from detective.model import AIDetector, DocumentReport

console = Console()
err_console = Console(stderr=True)


def _score_style(prob: float, threshold: float) -> str:
    if prob >= max(threshold, 0.75):
        return "bold red"
    if prob >= threshold:
        return "bold yellow"
    if prob >= threshold * 0.6:
        return "cyan"
    return "bold green"


def _bar(prob: float, width: int = 20) -> str:
    filled = int(round(prob * width))
    return "█" * filled + "░" * (width - filled)


def _verdict_label(prob: float, threshold: float) -> str:
    return "AI-GENERATED" if prob >= threshold else "HUMAN"


def _report_to_dict(
    source: str,
    report: DocumentReport,
    elapsed_ms: float,
    fmt_name: str,
) -> dict:
    return {
        "source": source,
        "format": fmt_name,
        "overall_probability": round(report.overall_probability, 4),
        "verdict": "ai" if report.is_ai else "human",
        "threshold": report.threshold,
        "total_words": report.total_words,
        "total_tokens": report.total_tokens,
        "window_count": report.window_count,
        "inference_ms": round(elapsed_ms, 1),
        "paragraphs": [
            {
                "index": cs.chunk.index,
                "lines": [cs.chunk.start_line, cs.chunk.end_line],
                "words": cs.chunk.word_count,
                "tokens": cs.chunk.token_count,
                "probability": round(cs.probability, 4),
                "verdict": "ai" if cs.is_ai else "human",
                "preview": cs.chunk.text[:140],
            }
            for cs in report.chunks
        ],
    }


def _render_report(
    source: str,
    report: DocumentReport,
    elapsed_ms: float,
    *,
    fmt_name: str,
    show_paragraphs: bool = True,
    flagged_only: bool = False,
) -> None:
    pct = report.overall_probability * 100
    style = _score_style(report.overall_probability, report.threshold)
    verdict = _verdict_label(report.overall_probability, report.threshold)

    header = Text()
    header.append(f"{verdict} ", style=style)
    header.append(f"({pct:.1f}% AI)  ", style=style)
    header.append(_bar(report.overall_probability), style=style)
    header.append(
        f"\n{report.total_words} words · {report.total_tokens} tokens"
        f" · {report.window_count} window(s) · {fmt_name} · {elapsed_ms:.0f} ms",
        style="dim",
    )

    console.print(Panel(header, title=f"[bold]{source}[/bold]", expand=False))

    if not show_paragraphs or not report.chunks:
        return

    rows = [cs for cs in report.chunks if (cs.is_ai if flagged_only else True)]
    if not rows:
        console.print("[green]No paragraphs exceeded the AI threshold.[/green]")
        return

    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    table.add_column("#", justify="right", style="dim", width=3)
    table.add_column("Lines", justify="right", style="dim", width=7)
    table.add_column("AI %", justify="right", width=7)
    table.add_column("Meter", width=12)
    table.add_column("Preview", overflow="fold")

    for cs in rows:
        p_style = _score_style(cs.probability, report.threshold)
        line_range = (
            f"L{cs.chunk.start_line}"
            if cs.chunk.start_line == cs.chunk.end_line
            else f"L{cs.chunk.start_line}-{cs.chunk.end_line}"
        )
        preview = cs.chunk.text
        if len(preview) > 100:
            preview = preview[:97].rstrip() + "..."
        table.add_row(
            str(cs.chunk.index),
            line_range,
            Text(f"{cs.probability * 100:5.1f}%", style=p_style),
            Text(_bar(cs.probability, width=10), style=p_style),
            preview,
        )

    console.print(table)


def _build_parser() -> argparse.ArgumentParser:
    format_names = [f.name for f in list_formats()]
    parser = argparse.ArgumentParser(
        prog="detective",
        description="Lightweight local AI text detector using desklib/ai-text-detector-v1.01 (ONNX).",
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="File(s) to analyze. Omit or pass '-' to read from stdin.",
    )
    parser.add_argument(
        "-w",
        "--watch",
        action="store_true",
        help="Watch a single file and re-score live on every save.",
    )
    parser.add_argument(
        "-r",
        "--raw",
        action="store_true",
        help="Disable format-aware syntax stripping and score the raw file verbatim.",
    )
    parser.add_argument(
        "-f",
        "--format",
        choices=format_names,
        default=None,
        help=f"Force a specific format extractor (auto-detected by extension by default). Available: {', '.join(format_names)}.",
    )
    parser.add_argument(
        "--list-formats",
        action="store_true",
        help="List all supported file formats and their extensions, then exit.",
    )
    parser.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Probability threshold for AI classification (default: {DEFAULT_THRESHOLD}).",
    )
    parser.add_argument(
        "--no-paragraphs",
        action="store_true",
        help="Only show the overall document score.",
    )
    parser.add_argument(
        "--flagged-only",
        action="store_true",
        help="Only list paragraphs at or above the threshold.",
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=8,
        help="Minimum words for a paragraph to be scored individually (default: 8).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output machine-readable JSON.",
    )
    parser.add_argument(
        "--variant",
        choices=["int8", "fp16", "fp32"],
        default="int8",
        help="ONNX model precision variant (default: int8).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Number of CPU threads for ONNX Runtime.",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Run one-time export from desklib/ai-text-detector-v1.01 to ONNX and exit.",
    )
    parser.add_argument(
        "--export-variants",
        nargs="+",
        choices=["int8", "fp16", "fp32"],
        default=["int8"],
        help="Model variants to produce when running --export (default: int8).",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def _resolve_format(path: Path | None, args: argparse.Namespace) -> tuple[FormatSpec | None, str]:
    if args.raw:
        return None, "raw"
    if args.format:
        spec = get_format(args.format)
        return spec, (spec.name if spec else "raw")
    if path is not None:
        spec = detect_format(path)
        if spec is not None:
            return spec, spec.name
    return None, "plain"


def _run_once(
    detector: AIDetector,
    source: str,
    text: str,
    args: argparse.Namespace,
    *,
    path: Path | None = None,
) -> dict:
    fmt, fmt_name = _resolve_format(path, args)
    t0 = time.perf_counter()
    report = detector.analyze(
        text,
        threshold=args.threshold,
        fmt=fmt,
        include_paragraphs=not args.no_paragraphs,
        min_paragraph_words=args.min_words,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not args.as_json:
        _render_report(
            source,
            report,
            elapsed_ms,
            fmt_name=fmt_name,
            show_paragraphs=not args.no_paragraphs,
            flagged_only=args.flagged_only,
        )
    return _report_to_dict(source, report, elapsed_ms, fmt_name)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.list_formats:
        table = Table(title="Supported File Formats", box=None)
        table.add_column("Format", style="bold cyan")
        table.add_column("Extensions", style="green")
        table.add_column("Description")
        for spec in list_formats():
            table.add_row(spec.name, ", ".join(spec.extensions), spec.description)
        console.print(table)
        return 0

    if args.export:
        from detective.export import export_model

        try:
            export_model(
                cache_dir=get_cache_dir(),
                variants=tuple(args.export_variants),
                verify=True,
            )
            return 0
        except Exception as exc:
            err_console.print(f"[bold red]Export failed:[/bold red] {exc}")
            return 1

    try:
        detector = AIDetector(variant=args.variant, threads=args.threads)
    except FileNotFoundError as exc:
        err_console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1

    # Watch mode
    if args.watch:
        if len(args.files) != 1 or args.files[0] == "-":
            err_console.print("[bold red]--watch requires exactly one file path.[/bold red]")
            return 2
        target = Path(args.files[0]).expanduser().resolve()
        if not target.exists():
            err_console.print(f"[bold red]File not found:[/bold red] {target}")
            return 1

        from watchfiles import watch

        console.clear()
        _run_once(detector, str(target.name), target.read_text(encoding="utf-8"), args, path=target)
        console.print(f"\n[dim]Watching {target} — save file to re-score (Ctrl+C to stop)...[/dim]")
        try:
            for _ in watch(target):
                if not target.exists():
                    continue
                console.clear()
                _run_once(
                    detector,
                    str(target.name),
                    target.read_text(encoding="utf-8"),
                    args,
                    path=target,
                )
                console.print(f"\n[dim]Watching {target} — save file to re-score (Ctrl+C to stop)...[/dim]")
        except KeyboardInterrupt:
            return 0
        return 0

    # Stdin mode
    if not args.files or args.files == ["-"]:
        if sys.stdin.isatty():
            parser.print_help()
            return 2
        text = sys.stdin.read()
        result = _run_once(detector, "stdin", text, args)
        if args.as_json:
            print(json.dumps(result, indent=2))
        return 0

    # File(s) mode
    results: list[dict] = []
    exit_code = 0
    for file_arg in args.files:
        if file_arg == "-":
            text = sys.stdin.read()
            results.append(_run_once(detector, "stdin", text, args))
            continue
        path = Path(file_arg).expanduser()
        if not path.exists():
            err_console.print(f"[bold red]File not found:[/bold red] {file_arg}")
            exit_code = 1
            continue
        text = path.read_text(encoding="utf-8")
        results.append(_run_once(detector, str(path), text, args, path=path))

    if args.as_json:
        payload = results[0] if len(results) == 1 else results
        print(json.dumps(payload, indent=2))

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
