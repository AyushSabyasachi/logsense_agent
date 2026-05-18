"""
cli/interface.py
Rich-powered terminal UI for LogSense Agent.
Handles: banner, ingest progress, chat loop, agent response rendering.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from rich import box

from agent.react_agent import AgentResponse, LogSenseAgent
from ingestion.parser import load_log_directory
from retrieval.store import LogStore


console = Console()

_LEVEL_COLORS = {
    "ERROR":   "bold red",
    "WARNING": "bold yellow",
    "INFO":    "dim green",
    "DEBUG":   "dim cyan",
}

_SOURCE_COLORS = {
    "django":  "cyan",
    "celery":  "green",
    "docker":  "blue",
    "redis":   "magenta",
}

BANNER = """
[bold cyan] ██╗      ██████╗  ██████╗ ███████╗███████╗███╗   ██╗███████╗███████╗[/bold cyan]
[bold cyan] ██║     ██╔═══██╗██╔════╝ ██╔════╝██╔════╝████╗  ██║██╔════╝██╔════╝[/bold cyan]
[bold cyan] ██║     ██║   ██║██║  ███╗███████╗█████╗  ██╔██╗ ██║███████╗█████╗  [/bold cyan]
[bold cyan] ██║     ██║   ██║██║   ██║╚════██║██╔══╝  ██║╚██╗██║╚════██║██╔══╝  [/bold cyan]
[bold cyan] ███████╗╚██████╔╝╚██████╔╝███████║███████╗██║ ╚████║███████║███████╗[/bold cyan]
[bold cyan] ╚══════╝ ╚═════╝  ╚═════╝ ╚══════╝╚══════╝╚═╝  ╚═══╝╚══════╝╚══════╝[/bold cyan]

[dim]Intelligent API Log Analyzer & Debugging Agent[/dim]   [dim]v1.0  ·  Ollama + ChromaDB[/dim]
"""


def show_banner() -> None:
    console.print(BANNER)
    console.print(Rule(style="dim"))


def ingest_logs(log_dir: str, store: LogStore) -> None:
    """Parse log files and embed them into ChromaDB with a progress bar."""
    path = Path(log_dir)
    log_files = list(path.glob("*.log"))

    if not log_files:
        console.print(f"[yellow]No .log files found in {log_dir}[/yellow]")
        return

    console.print(f"\n[bold]Ingesting logs from:[/bold] [cyan]{log_dir}[/cyan]")

    # Step 1 – parse
    with console.status("[dim]Parsing log files...[/dim]"):
        chunks = load_log_directory(log_dir)

    if not chunks:
        console.print("[yellow]No log entries parsed.[/yellow]")
        return

    console.print(
        f"  [dim]Parsed[/dim] [bold]{len(chunks)}[/bold] [dim]events from "
        f"{len(log_files)} file(s)[/dim]"
    )

    # Step 2 – embed + store
    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=40),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    )

    added = [0]

    with progress:
        task = progress.add_task("[cyan]Embedding & storing...[/cyan]", total=len(chunks))

        def on_progress(done: int, total: int) -> None:
            progress.update(task, completed=done)

        added[0] = store.add_chunks(chunks, progress_cb=on_progress)
        progress.update(task, completed=len(chunks))

    console.print(
        f"\n[green]✓[/green] Stored [bold]{added[0]}[/bold] new chunks "
        f"([dim]{store.count()} total in vector store[/dim])\n"
    )

    # Summary table
    _print_ingest_summary(chunks)


def _print_ingest_summary(chunks) -> None:
    from collections import Counter
    level_counts: Counter = Counter()
    source_counts: Counter = Counter()
    for c in chunks:
        level_counts[c.level] += 1
        source_counts[c.source] += 1

    table = Table(title="Ingestion summary", box=box.SIMPLE_HEAD, show_header=True)
    table.add_column("Source",  style="bold")
    table.add_column("Chunks",  justify="right")
    table.add_column("Errors",  justify="right", style="red")
    table.add_column("Warnings",justify="right", style="yellow")

    from ingestion.parser import LogChunk
    by_src: dict = {}
    for c in chunks:
        by_src.setdefault(c.source, []).append(c)

    for src, src_chunks in sorted(by_src.items()):
        errors   = sum(1 for c in src_chunks if c.level == "ERROR")
        warnings = sum(1 for c in src_chunks if c.level == "WARNING")
        color = _SOURCE_COLORS.get(src, "white")
        table.add_row(
            f"[{color}]{src}[/{color}]",
            str(len(src_chunks)),
            str(errors)   if errors   else "[dim]-[/dim]",
            str(warnings) if warnings else "[dim]-[/dim]",
        )

    console.print(table)


# ── Chat loop ──────────────────────────────────────────────────────────────────

EXAMPLE_QUERIES = [
    "Why did the model upload fail at 10:26?",
    "What is the root cause of the Celery task failures?",
    "Show me all errors across all sources",
    "Was there a Redis issue? How did it affect the system?",
    "Give me a timeline of what went wrong between 10:26 and 10:30",
]

def start_chat(store: LogStore, model: str) -> None:
    """Interactive REPL — reads user queries, runs agent, prints results."""
    agent = LogSenseAgent(store=store, model=model)

    console.print(
        Panel(
            "\n".join(f"  [dim]{q}[/dim]" for q in EXAMPLE_QUERIES),
            title="[bold]Example queries[/bold]",
            border_style="dim",
            padding=(1, 2),
        )
    )
    console.print("\n[dim]Type [bold]exit[/bold] or [bold]quit[/bold] to stop."
                  "  Type [bold]clear[/bold] to wipe the vector store.[/dim]\n")

    while True:
        try:
            raw = console.input("[bold cyan]logsense>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not raw:
            continue
        if raw.lower() in ("exit", "quit"):
            console.print("[dim]Goodbye.[/dim]")
            break
        if raw.lower() == "clear":
            store.clear()
            console.print("[yellow]Vector store cleared.[/yellow]")
            continue

        _run_query(agent, raw)


def _run_query(agent: LogSenseAgent, query: str) -> None:
    console.print()
    start = time.time()

    with console.status(
        "[cyan]Thinking...[/cyan]", spinner="dots"
    ):
        response: AgentResponse = agent.run(query)

    elapsed = time.time() - start

    # Tool-call trace panel
    if response.tool_calls:
        _print_tool_trace(response)

    # Final answer
    console.print(
        Panel(
            Markdown(response.answer),
            title=f"[bold green]LogSense[/bold green]  "
                  f"[dim]{response.iterations} step(s) · {elapsed:.1f}s[/dim]",
            border_style="green",
            padding=(1, 2),
        )
    )
    console.print()


def _print_tool_trace(response: AgentResponse) -> None:
    """Print a compact table of the tool calls made."""
    table = Table(
        title="[dim]Tool calls[/dim]",
        box=box.SIMPLE,
        show_header=True,
        header_style="dim",
    )
    table.add_column("#",      width=3,  justify="right")
    table.add_column("Tool",   style="bold yellow", min_width=18)
    table.add_column("Args",   style="dim", min_width=30)
    table.add_column("Result", style="dim")

    for i, tc in enumerate(response.tool_calls, 1):
        args_str = ", ".join(f"{k}={v!r}" for k, v in tc.args.items())
        # Summarise result
        res = tc.result
        if isinstance(res, dict):
            if "count" in res:
                result_str = f"{res['count']} entries"
            elif "totals" in res:
                result_str = " | ".join(f"{k}:{v}" for k, v in res["totals"].items())
            elif "error" in res:
                result_str = f"[red]{res['error']}[/red]"
            else:
                result_str = "[dim]ok[/dim]"
        else:
            result_str = str(res)[:60]

        table.add_row(str(i), tc.name, args_str[:60], result_str)

    console.print(table)
