"""Export utilities for saving analysis results."""

import json
from pathlib import Path
from typing import Union

from ..core.transcriber import TranscriptResult
from ..analyzers.base import AnalysisResult


def export_to_json(
    data: Union[TranscriptResult, AnalysisResult, dict],
    output_path: Path,
    indent: int = 2,
) -> Path:
    """
    Export data to JSON file.

    Args:
        data: The data to export
        output_path: Output file path
        indent: JSON indentation level

    Returns:
        Path to the created file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if hasattr(data, "to_dict"):
        data = data.to_dict()

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)

    return output_path


def export_to_srt(transcript: TranscriptResult, output_path: Path) -> Path:
    """
    Export transcript to SRT subtitle format.

    Args:
        transcript: The transcript to export
        output_path: Output file path

    Returns:
        Path to the created file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    srt_content = transcript.to_srt()

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(srt_content)

    return output_path


def export_to_txt(transcript: TranscriptResult, output_path: Path, include_timestamps: bool = False) -> Path:
    """
    Export transcript to plain text.

    Args:
        transcript: The transcript to export
        output_path: Output file path
        include_timestamps: Whether to include timestamps

    Returns:
        Path to the created file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = []

    if include_timestamps and transcript.segments:
        for segment in transcript.segments:
            timestamp = _format_timestamp(segment.start)
            lines.append(f"[{timestamp}] {segment.text.strip()}")
    else:
        lines.append(transcript.text)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return output_path


def export_analysis_report(
    result: AnalysisResult,
    output_path: Path,
    format: str = "json",
) -> Path:
    """
    Export analysis result to file.

    Args:
        result: The analysis result to export
        output_path: Output file path
        format: Output format ('json', 'txt', 'md')

    Returns:
        Path to the created file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if format == "json":
        return export_to_json(result, output_path)
    elif format in ("txt", "md"):
        from .formatting import format_analysis_report

        report = format_analysis_report(result)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report)
        return output_path
    else:
        raise ValueError(f"Unsupported format: {format}")


def _format_timestamp(seconds: float) -> str:
    """Format timestamp as HH:MM:SS or MM:SS."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    else:
        return f"{minutes:02d}:{secs:02d}"
