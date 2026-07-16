"""``vision-ai`` command-line entry point (Typer). Every command delegates to a thin script module."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

app = typer.Typer(help="VisualRec2Layers — modular computer vision platform CLI")
console = Console()

DEFAULT_CONFIG_ROOT = Path(__file__).resolve().parents[1] / "config"


@app.command("run-image")
def run_image_command(
    image: Path = typer.Option(..., "--image", exists=True, help="Path to the input image"),
    pipeline: str = typer.Option(None, "--pipeline", help="Named pipeline from config/pipelines/*.yaml"),
    profile: str = typer.Option(None, "--profile", help="Named profile from config/profiles/*.yaml"),
    config_root: Path = typer.Option(DEFAULT_CONFIG_ROOT, "--config-root"),
) -> None:
    from vision_ai.scripts.run_image import run_image

    result = run_image(image, config_root, pipeline_name=pipeline, profile=profile)
    total_boxes = sum(len(r.boxes) for r in result.results.values())
    console.print(f"[bold green]run {result.run_id}[/] complete — {total_boxes} detections")
    if result.benchmark is not None:
        console.print(result.benchmark.to_dict())


@app.command("validate-config")
def validate_config_command(
    profile: str = typer.Option(None, "--profile"),
    config_root: Path = typer.Option(DEFAULT_CONFIG_ROOT, "--config-root"),
) -> None:
    from vision_ai.scripts.validate_config import validate_config

    validate_config(config_root, profile=profile)
    console.print("[bold green]configuration is valid[/]")


@app.command("download-weights")
def download_weights_command(
    detector: str = typer.Option(..., "--detector"),
    weights_root: Path = typer.Option(None, "--weights-root"),
) -> None:
    from vision_ai.core.model_registry import default_weights_root
    from vision_ai.scripts.download_weights import download_weights

    path = download_weights(weights_root or default_weights_root(), detector)
    console.print(f"[bold green]weights ready[/]: {path}")


@app.command("export-model")
def export_model_command(
    weights: Path = typer.Option(..., "--weights", exists=True),
    target_format: str = typer.Option(..., "--format", help="onnx | tensorrt | torchscript"),
    image_size: int = typer.Option(640, "--image-size"),
    half: bool = typer.Option(False, "--half"),
) -> None:
    from vision_ai.scripts.export_model import export_model

    path = export_model(weights, target_format, image_size=image_size, half=half)
    console.print(f"[bold green]exported[/]: {path}")


@app.command("benchmark")
def benchmark_command(
    image: Path = typer.Option(..., "--image", exists=True),
    pipeline: str = typer.Option(None, "--pipeline"),
    config_root: Path = typer.Option(DEFAULT_CONFIG_ROOT, "--config-root"),
) -> None:
    from vision_ai.scripts.benchmark_cli import run_benchmark

    report = run_benchmark(image, config_root, pipeline_name=pipeline)
    console.print(report.to_dict())


if __name__ == "__main__":
    app()
