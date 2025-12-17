"""Command-line interface for Video Transcript Analyzer."""

import sys
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from .core.config import get_settings, Settings
from .core.transcriber import VideoTranscriber, TranscriptResult
from .analyzers.trading import TradingAnalyzer
from .analyzers.japanese import JapaneseLanguageAnalyzer
from .utils.formatting import format_transcript, format_analysis_report
from .utils.export import export_to_json, export_to_srt, export_to_txt, export_analysis_report

console = Console()


def print_banner():
    """Print application banner."""
    banner = """
╔═══════════════════════════════════════════════════════════╗
║          VIDEO TRANSCRIPT ANALYZER                        ║
║   Transcribe • Analyze Trading • Learn Japanese           ║
╚═══════════════════════════════════════════════════════════╝
"""
    console.print(banner, style="bold blue")


@click.group()
@click.version_option(version="1.0.0")
def main():
    """Video Transcript Analyzer - Transcribe and analyze video content."""
    pass


@main.command()
@click.argument("source", type=str)
@click.option(
    "--output", "-o", type=click.Path(), help="Output file path for transcript"
)
@click.option(
    "--format",
    "-f",
    type=click.Choice(["json", "srt", "txt"]),
    default="json",
    help="Output format",
)
@click.option("--language", "-l", type=str, help="Language code (e.g., 'en', 'ja')")
@click.option(
    "--model",
    "-m",
    type=click.Choice(["tiny", "base", "small", "medium", "large"]),
    default="base",
    help="Whisper model size",
)
@click.option("--local/--api", default=True, help="Use local Whisper or API")
def transcribe(
    source: str,
    output: Optional[str],
    format: str,
    language: Optional[str],
    model: str,
    local: bool,
):
    """
    Transcribe a video or audio file.

    SOURCE can be a local file path or a URL (YouTube, etc.)
    """
    print_banner()

    settings = get_settings()
    settings.whisper_model = model
    settings.use_local_whisper = local

    transcriber = VideoTranscriber(settings)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Transcribing...", total=None)

        def progress_callback(current, total, start_time, end_time):
            progress.update(
                task,
                description=f"Processing chunk {current}/{total} ({start_time:.0f}s - {end_time:.0f}s)",
                completed=current,
                total=total,
            )

        try:
            # Check if source is URL or file
            if source.startswith(("http://", "https://", "www.")):
                console.print(f"📥 Downloading and transcribing from URL: {source}")
                result = transcriber.transcribe_url(source, language, progress_callback)
            else:
                file_path = Path(source)
                if not file_path.exists():
                    console.print(f"[red]Error: File not found: {source}[/red]")
                    sys.exit(1)
                console.print(f"📁 Transcribing file: {source}")
                result = transcriber.transcribe(file_path, language, progress_callback)

            progress.update(task, description="✅ Transcription complete!", completed=100, total=100)

        except Exception as e:
            console.print(f"[red]Error during transcription: {e}[/red]")
            sys.exit(1)

    # Display transcript
    console.print("\n")
    console.print(format_transcript(result))

    # Save output
    if output:
        output_path = Path(output)
        if format == "json":
            export_to_json(result, output_path)
        elif format == "srt":
            export_to_srt(result, output_path)
        elif format == "txt":
            export_to_txt(result, output_path)
        console.print(f"\n[green]✅ Saved to: {output_path}[/green]")
    else:
        # Auto-save to output directory
        output_dir = settings.ensure_output_dir()
        source_name = Path(source).stem if not source.startswith("http") else "video"
        output_path = output_dir / f"{source_name}_transcript.{format}"
        if format == "json":
            export_to_json(result, output_path)
        elif format == "srt":
            export_to_srt(result, output_path)
        elif format == "txt":
            export_to_txt(result, output_path)
        console.print(f"\n[green]✅ Saved to: {output_path}[/green]")


@main.command()
@click.argument("source", type=str)
@click.option("--output", "-o", type=click.Path(), help="Output file path for analysis")
@click.option("--format", "-f", type=click.Choice(["json", "txt", "md"]), default="txt", help="Output format")
@click.option("--language", "-l", type=str, help="Language code for transcription")
@click.option("--transcript-file", "-t", type=click.Path(exists=True), help="Use existing transcript file instead of transcribing")
def trading(
    source: str,
    output: Optional[str],
    format: str,
    language: Optional[str],
    transcript_file: Optional[str],
):
    """
    Analyze video for trading indicators and signals.

    SOURCE can be a video file, URL, or use --transcript-file for existing transcript.
    """
    print_banner()
    console.print("[bold]📈 Trading Analysis Mode[/bold]\n")

    settings = get_settings()

    # Get or create transcript
    if transcript_file:
        console.print(f"📄 Loading transcript from: {transcript_file}")
        import json
        with open(transcript_file, "r") as f:
            data = json.load(f)
        from .core.transcriber import TranscriptResult, TranscriptSegment
        transcript = TranscriptResult(
            text=data.get("text", ""),
            segments=[
                TranscriptSegment(**s) for s in data.get("segments", [])
            ],
            language=data.get("language", "en"),
            duration=data.get("duration", 0),
            source_file=data.get("source_file", transcript_file),
        )
    else:
        transcript = _transcribe_source(source, language, settings)

    # Analyze
    console.print("\n🔍 Analyzing for trading signals...")
    analyzer = TradingAnalyzer(settings)

    with console.status("[bold green]Analyzing transcript..."):
        result = analyzer.analyze(transcript)

    # Display results
    console.print("\n")
    report = format_analysis_report(result)
    console.print(report)

    # Save output
    output_path = _save_analysis(result, output, format, source, "trading", settings)
    console.print(f"\n[green]✅ Analysis saved to: {output_path}[/green]")


@main.command()
@click.argument("source", type=str)
@click.option("--output", "-o", type=click.Path(), help="Output file path for analysis")
@click.option("--format", "-f", type=click.Choice(["json", "txt", "md"]), default="txt", help="Output format")
@click.option("--transcript-file", "-t", type=click.Path(exists=True), help="Use existing transcript file")
def japanese(
    source: str,
    output: Optional[str],
    format: str,
    transcript_file: Optional[str],
):
    """
    Analyze Japanese conversation for language learning.

    SOURCE should be a video/audio with Japanese content.
    """
    print_banner()
    console.print("[bold]🇯🇵 Japanese Language Analysis Mode[/bold]\n")

    settings = get_settings()

    # Get or create transcript
    if transcript_file:
        console.print(f"📄 Loading transcript from: {transcript_file}")
        import json
        with open(transcript_file, "r") as f:
            data = json.load(f)
        from .core.transcriber import TranscriptResult, TranscriptSegment
        transcript = TranscriptResult(
            text=data.get("text", ""),
            segments=[
                TranscriptSegment(**s) for s in data.get("segments", [])
            ],
            language=data.get("language", "ja"),
            duration=data.get("duration", 0),
            source_file=data.get("source_file", transcript_file),
        )
    else:
        transcript = _transcribe_source(source, "ja", settings)

    # Analyze
    console.print("\n🔍 Analyzing Japanese content...")
    analyzer = JapaneseLanguageAnalyzer(settings)

    with console.status("[bold green]Analyzing Japanese conversation..."):
        result = analyzer.analyze(transcript)

    # Display results
    console.print("\n")
    report = format_analysis_report(result)
    console.print(report)

    # Save output
    output_path = _save_analysis(result, output, format, source, "japanese", settings)
    console.print(f"\n[green]✅ Analysis saved to: {output_path}[/green]")


@main.command()
@click.argument("source", type=str)
@click.option("--analysis", "-a", type=click.Choice(["trading", "japanese", "both"]), default="both", help="Type of analysis")
@click.option("--output-dir", "-o", type=click.Path(), help="Output directory")
@click.option("--language", "-l", type=str, help="Language code for transcription")
def analyze(
    source: str,
    analysis: str,
    output_dir: Optional[str],
    language: Optional[str],
):
    """
    Full analysis pipeline: transcribe and analyze.

    Runs transcription followed by specified analysis types.
    """
    print_banner()
    console.print("[bold]🎬 Full Analysis Pipeline[/bold]\n")

    settings = get_settings()
    if output_dir:
        settings.output_dir = Path(output_dir)

    # Transcribe
    transcript = _transcribe_source(source, language, settings)

    output_base = settings.ensure_output_dir()
    source_name = Path(source).stem if not source.startswith("http") else "video"

    # Save transcript
    transcript_path = output_base / f"{source_name}_transcript.json"
    export_to_json(transcript, transcript_path)
    console.print(f"[green]📝 Transcript saved: {transcript_path}[/green]\n")

    # Run analyses
    if analysis in ("trading", "both"):
        console.print("[bold]📈 Running Trading Analysis...[/bold]")
        trading_analyzer = TradingAnalyzer(settings)
        with console.status("[bold green]Analyzing..."):
            trading_result = trading_analyzer.analyze(transcript)
        report = format_analysis_report(trading_result)
        console.print(report)
        trading_path = output_base / f"{source_name}_trading_analysis.json"
        export_to_json(trading_result, trading_path)
        console.print(f"[green]✅ Trading analysis saved: {trading_path}[/green]\n")

    if analysis in ("japanese", "both"):
        console.print("[bold]🇯🇵 Running Japanese Analysis...[/bold]")
        japanese_analyzer = JapaneseLanguageAnalyzer(settings)
        with console.status("[bold green]Analyzing..."):
            japanese_result = japanese_analyzer.analyze(transcript)
        report = format_analysis_report(japanese_result)
        console.print(report)
        japanese_path = output_base / f"{source_name}_japanese_analysis.json"
        export_to_json(japanese_result, japanese_path)
        console.print(f"[green]✅ Japanese analysis saved: {japanese_path}[/green]\n")

    console.print("[bold green]🎉 Analysis complete![/bold green]")


@main.command()
def config():
    """Show current configuration."""
    print_banner()
    settings = get_settings()

    console.print("[bold]Current Configuration:[/bold]\n")
    console.print(f"  Whisper Model: {settings.whisper_model}")
    console.print(f"  Use Local Whisper: {settings.use_local_whisper}")
    console.print(f"  Analysis Provider: {settings.analysis_provider}")
    console.print(f"  Output Directory: {settings.output_dir}")
    console.print(f"  Chunk Size: {settings.chunk_size}s")
    console.print(f"  OpenAI Key Configured: {'✅' if settings.has_openai_key else '❌'}")
    console.print(f"  Anthropic Key Configured: {'✅' if settings.has_anthropic_key else '❌'}")


def _transcribe_source(source: str, language: Optional[str], settings: Settings) -> TranscriptResult:
    """Helper to transcribe a source (file or URL)."""
    transcriber = VideoTranscriber(settings)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Transcribing...", total=None)

        def progress_callback(current, total, start_time, end_time):
            progress.update(
                task,
                description=f"Processing chunk {current}/{total}",
                completed=current,
                total=total,
            )

        if source.startswith(("http://", "https://", "www.")):
            console.print(f"📥 Downloading from URL: {source}")
            result = transcriber.transcribe_url(source, language, progress_callback)
        else:
            file_path = Path(source)
            if not file_path.exists():
                console.print(f"[red]Error: File not found: {source}[/red]")
                sys.exit(1)
            console.print(f"📁 Transcribing: {source}")
            result = transcriber.transcribe(file_path, language, progress_callback)

        progress.update(task, description="✅ Complete!", completed=100, total=100)

    return result


def _save_analysis(result, output: Optional[str], format: str, source: str, analysis_type: str, settings: Settings) -> Path:
    """Helper to save analysis results."""
    if output:
        output_path = Path(output)
    else:
        output_dir = settings.ensure_output_dir()
        source_name = Path(source).stem if not source.startswith("http") else "video"
        output_path = output_dir / f"{source_name}_{analysis_type}_analysis.{format}"

    export_analysis_report(result, output_path, format)
    return output_path


if __name__ == "__main__":
    main()
