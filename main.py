"""
main.py
CLI entry point for LogSense Agent.

Usage:
  # Ingest all logs from a directory
  python main.py ingest --logs sample_logs/

  # Start the interactive chat
  python main.py chat

  # Ingest and immediately start chat
  python main.py ingest --logs sample_logs/ --chat

  # Use a different Ollama model
  python main.py chat --model mistral
"""
from __future__ import annotations

from typing import Optional
import typer

from cli.interface import show_banner, ingest_logs, start_chat, console
from retrieval.store import LogStore
import config

app = typer.Typer(
    name="logsense",
    help="Intelligent API Log Analyzer & Debugging Agent",
    add_completion=False,
    no_args_is_help=True,
)


def _check_ollama(model: str) -> bool:
    """Verify Ollama is running and the required models are available."""
    try:
        import ollama
        available = [m.model for m in ollama.list().models]
        missing = []
        for needed in [model, config.EMBED_MODEL]:
            if not any(needed in a for a in available):
                missing.append(needed)
        if missing:
            console.print(
                f"[yellow]⚠ Model(s) not found locally: {missing}\n"
                f"  Pull them with: ollama pull {missing[0]}[/yellow]"
            )
            return False
        return True
    except Exception as exc:
        console.print(
            f"[red]✗ Cannot connect to Ollama: {exc}\n"
            f"  Make sure Ollama is running: ollama serve[/red]"
        )
        return False


@app.command()
def ingest(
    logs: str = typer.Option(
        "sample_logs/",
        "--logs", "-l",
        help="Path to directory containing .log files.",
    ),
    chat: bool = typer.Option(
        False,
        "--chat", "-c",
        help="Start the chat interface after ingestion.",
    ),
    model: str = typer.Option(
        config.LLM_MODEL,
        "--model", "-m",
        help="Ollama LLM model name.",
    ),
) -> None:
    """Parse and embed log files into the local vector store."""
    show_banner()
    if not _check_ollama(model):
        raise typer.Exit(1)
    store = LogStore()
    ingest_logs(logs, store)
    if chat:
        start_chat(store, model)


@app.command()
def chat(
    model: str = typer.Option(
        config.LLM_MODEL,
        "--model", "-m",
        help="Ollama LLM model name (e.g. llama3.2, mistral, qwen2.5).",
    ),
) -> None:
    """Start the interactive debugging chat (requires prior ingestion)."""
    show_banner()
    if not _check_ollama(model):
        raise typer.Exit(1)
    store = LogStore()
    if store.count() == 0:
        console.print(
            "[yellow]Vector store is empty. Run 'python main.py ingest --logs sample_logs/' first.[/yellow]"
        )
        raise typer.Exit(1)
    console.print(
        f"[green]✓[/green] Loaded vector store — "
        f"[bold]{store.count()}[/bold] chunks available\n"
    )
    start_chat(store, model)


@app.command()
def status() -> None:
    """Show the current state of the vector store."""
    show_banner()
    store = LogStore()
    total = store.count()
    console.print(f"Vector store: [bold]{total}[/bold] chunks")
    if total > 0:
        counts = store.count_by_level()
        for level, n in sorted(counts.items()):
            from cli.interface import _LEVEL_COLORS
            color = _LEVEL_COLORS.get(level, "white")
            console.print(f"  [{color}]{level:<10}[/{color}] {n}")


if __name__ == "__main__":
    app()
