from __future__ import annotations

from pathlib import Path

import click

import titaninfra.config as _config

from .offline import run_eval
from .reporting import compare_summaries
from .tasks import DEFAULT_SCORERS

DIR = click.Path(path_type=Path, file_okay=False)
LOCAL = click.Path(path_type=Path, file_okay=False, exists=True)
POS = click.IntRange(min=1)
UNIT = click.FloatRange(0, 1, min_open=True)


@click.group()
def main():
    """Evaluate local checkpoints with native text encoders."""


@main.command()
@click.option("--checkpoint", required=True, type=LOCAL)
@click.option("--checkpoint-format", type=click.Choice(["hf", "dcp"]), default="hf")
@click.option("--family", required=True)
@click.option("--task", required=True, type=click.Choice(list(DEFAULT_SCORERS)))
@click.option("--data", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--output-dir", required=True, type=DIR)
@click.option("--tokenizer", type=LOCAL)
@click.option("--model-name")
@click.option("--hf-assets", type=LOCAL)
@click.option("--export-dir", type=DIR)
@click.option("--export-dtype", type=click.Choice(["float16", "float32", "bfloat16"]), default="bfloat16")
@click.option("--step", type=click.IntRange(min=0))
@click.option("--split", default="test")
@click.option("--limit", type=POS)
@click.option("--scorer", type=click.Choice(list(DEFAULT_SCORERS.values())))
@click.option("--temperature", type=click.FloatRange(min=0), default=0.0)
@click.option("--top-p", type=UNIT, default=1.0)
@click.option("--max-new-tokens", type=POS, default=1024)
@click.option("--max-model-len", type=POS)
@click.option("--seed", type=click.IntRange(min=0), default=0)
@click.option("--tensor-parallel-size", type=POS, default=1)
@click.option("--gpu-memory-utilization", type=UNIT, default=0.9)
@click.option("--dtype", default="auto")
@click.option("--trust-remote-code", is_flag=True)
def run(**kwargs):
    """Score one HF or DCP checkpoint. Use a new or empty output directory."""
    try:
        summary = run_eval(_config.EvalConfig(**kwargs))
    except (ValueError, ImportError, OSError, RuntimeError, KeyError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Accuracy: {summary['metrics']['accuracy']:.2%}")


@main.command()
@click.argument("summaries", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--output-dir", required=True, type=DIR)
def compare(summaries, output_dir):
    """Compare compatible summaries in step order."""
    try:
        compare_summaries(summaries, output_dir)
    except (ValueError, OSError, KeyError) as exc:
        raise click.ClickException(str(exc)) from exc
