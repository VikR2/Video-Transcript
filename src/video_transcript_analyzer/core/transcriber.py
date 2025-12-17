"""Video transcription using Whisper (local or API)."""

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import os

from .config import Settings, get_settings
from .video_processor import VideoProcessor


@dataclass
class TranscriptSegment:
    """A segment of transcribed text with timing information."""

    text: str
    start: float
    end: float
    confidence: float = 1.0

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "confidence": self.confidence,
        }


@dataclass
class TranscriptResult:
    """Complete transcription result."""

    text: str
    segments: list[TranscriptSegment] = field(default_factory=list)
    language: str = "en"
    duration: float = 0.0
    source_file: str = ""

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "segments": [s.to_dict() for s in self.segments],
            "language": self.language,
            "duration": self.duration,
            "source_file": self.source_file,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def save(self, output_path: Path):
        """Save transcript to file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(self.to_json())

    def to_srt(self) -> str:
        """Convert transcript to SRT subtitle format."""
        lines = []
        for i, segment in enumerate(self.segments, 1):
            start = self._format_srt_time(segment.start)
            end = self._format_srt_time(segment.end)
            lines.append(f"{i}")
            lines.append(f"{start} --> {end}")
            lines.append(segment.text.strip())
            lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _format_srt_time(seconds: float) -> str:
        """Format seconds to SRT timestamp (HH:MM:SS,mmm)."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

    def get_text_in_range(self, start: float, end: float) -> str:
        """Get transcript text within a time range."""
        texts = []
        for segment in self.segments:
            if segment.start >= start and segment.end <= end:
                texts.append(segment.text)
            elif segment.start < end and segment.end > start:
                texts.append(segment.text)
        return " ".join(texts)


class VideoTranscriber:
    """Transcribe video/audio files using Whisper."""

    def __init__(self, settings: Optional[Settings] = None):
        """
        Initialize transcriber.

        Args:
            settings: Application settings (uses defaults if not provided)
        """
        self.settings = settings or get_settings()
        self._whisper_model = None

    def _load_local_whisper(self):
        """Load local Whisper model."""
        if self._whisper_model is None:
            import whisper

            self._whisper_model = whisper.load_model(self.settings.whisper_model)
        return self._whisper_model

    def _transcribe_with_local_whisper(
        self, audio_path: Path, language: Optional[str] = None
    ) -> dict:
        """Transcribe using local Whisper model."""
        model = self._load_local_whisper()
        options = {"verbose": False}
        if language:
            options["language"] = language

        result = model.transcribe(str(audio_path), **options)
        return result

    def _transcribe_with_api(self, audio_path: Path, language: Optional[str] = None) -> dict:
        """Transcribe using OpenAI Whisper API."""
        from openai import OpenAI

        client = OpenAI(api_key=self.settings.openai_api_key)

        with open(audio_path, "rb") as audio_file:
            params = {
                "model": "whisper-1",
                "file": audio_file,
                "response_format": "verbose_json",
            }
            if language:
                params["language"] = language

            response = client.audio.transcriptions.create(**params)

        return {
            "text": response.text,
            "segments": [
                {
                    "text": seg.text,
                    "start": seg.start,
                    "end": seg.end,
                }
                for seg in (response.segments or [])
            ],
            "language": response.language,
        }

    def transcribe(
        self,
        file_path: Path | str,
        language: Optional[str] = None,
        progress_callback: Optional[callable] = None,
    ) -> TranscriptResult:
        """
        Transcribe a video or audio file.

        Args:
            file_path: Path to the media file
            language: Optional language code (e.g., 'en', 'ja')
            progress_callback: Optional callback for progress updates

        Returns:
            TranscriptResult with full transcript and segments
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        with VideoProcessor(
            sample_rate=self.settings.audio_sample_rate,
            chunk_size_seconds=self.settings.chunk_size,
        ) as processor:
            if not processor.is_supported(file_path):
                raise ValueError(f"Unsupported file format: {file_path.suffix}")

            duration = processor.get_duration(file_path)

            # For short videos, transcribe directly
            if duration <= self.settings.chunk_size:
                return self._transcribe_single(file_path, processor, language)

            # For long videos, use chunked transcription
            return self._transcribe_chunked(file_path, processor, language, progress_callback)

    def _transcribe_single(
        self, file_path: Path, processor: VideoProcessor, language: Optional[str]
    ) -> TranscriptResult:
        """Transcribe a single audio file without chunking."""
        audio_path = processor.prepare_audio(file_path)

        if self.settings.use_local_whisper:
            result = self._transcribe_with_local_whisper(audio_path, language)
        else:
            result = self._transcribe_with_api(audio_path, language)

        segments = [
            TranscriptSegment(
                text=seg["text"],
                start=seg["start"],
                end=seg["end"],
                confidence=seg.get("confidence", 1.0),
            )
            for seg in result.get("segments", [])
        ]

        return TranscriptResult(
            text=result["text"],
            segments=segments,
            language=result.get("language", language or "en"),
            duration=processor.get_duration(file_path),
            source_file=str(file_path),
        )

    def _transcribe_chunked(
        self,
        file_path: Path,
        processor: VideoProcessor,
        language: Optional[str],
        progress_callback: Optional[callable],
    ) -> TranscriptResult:
        """Transcribe a long audio file using chunks."""
        audio_path = processor.prepare_audio(file_path)
        all_segments = []
        all_text_parts = []
        detected_language = language

        total_chunks = sum(1 for _ in processor.chunk_audio(audio_path))

        # Reset generator
        chunks = list(processor.chunk_audio(audio_path))

        for i, (chunk_path, start_time, end_time) in enumerate(chunks):
            if progress_callback:
                progress_callback(i + 1, total_chunks, start_time, end_time)

            if self.settings.use_local_whisper:
                result = self._transcribe_with_local_whisper(chunk_path, language)
            else:
                result = self._transcribe_with_api(chunk_path, language)

            if detected_language is None:
                detected_language = result.get("language", "en")

            # Adjust segment times based on chunk offset
            for seg in result.get("segments", []):
                adjusted_segment = TranscriptSegment(
                    text=seg["text"],
                    start=seg["start"] + start_time,
                    end=seg["end"] + start_time,
                    confidence=seg.get("confidence", 1.0),
                )
                all_segments.append(adjusted_segment)

            all_text_parts.append(result["text"])

        # Merge overlapping segments
        merged_segments = self._merge_overlapping_segments(all_segments)

        return TranscriptResult(
            text=" ".join(all_text_parts),
            segments=merged_segments,
            language=detected_language or "en",
            duration=processor.get_duration(file_path),
            source_file=str(file_path),
        )

    def _merge_overlapping_segments(
        self, segments: list[TranscriptSegment]
    ) -> list[TranscriptSegment]:
        """Merge segments that overlap due to chunk boundaries."""
        if not segments:
            return []

        # Sort by start time
        sorted_segments = sorted(segments, key=lambda s: s.start)
        merged = [sorted_segments[0]]

        for current in sorted_segments[1:]:
            last = merged[-1]

            # Check for overlap
            if current.start <= last.end:
                # If texts are similar, skip the duplicate
                if self._texts_similar(last.text, current.text):
                    continue
                # Otherwise extend the last segment
                if current.end > last.end:
                    merged[-1] = TranscriptSegment(
                        text=last.text,
                        start=last.start,
                        end=current.end,
                        confidence=(last.confidence + current.confidence) / 2,
                    )
            else:
                merged.append(current)

        return merged

    @staticmethod
    def _texts_similar(text1: str, text2: str, threshold: float = 0.8) -> bool:
        """Check if two texts are similar enough to be considered duplicates."""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())

        if not words1 or not words2:
            return False

        intersection = len(words1 & words2)
        union = len(words1 | words2)

        return intersection / union >= threshold if union > 0 else False

    def transcribe_url(
        self,
        url: str,
        language: Optional[str] = None,
        progress_callback: Optional[callable] = None,
    ) -> TranscriptResult:
        """
        Download and transcribe a video from URL (YouTube, etc.).

        Args:
            url: Video URL
            language: Optional language code
            progress_callback: Optional progress callback

        Returns:
            TranscriptResult
        """
        import yt_dlp

        # Create temp directory for download
        with tempfile.TemporaryDirectory() as temp_dir:
            output_template = os.path.join(temp_dir, "video.%(ext)s")

            ydl_opts = {
                "format": "bestaudio/best",
                "outtmpl": output_template,
                "postprocessors": [
                    {
                        "key": "FFmpegExtractAudio",
                        "preferredcodec": "wav",
                        "preferredquality": "192",
                    }
                ],
            }

            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])

            # Find the downloaded file
            for file in Path(temp_dir).iterdir():
                if file.suffix in {".wav", ".mp3", ".m4a"}:
                    return self.transcribe(file, language, progress_callback)

            raise RuntimeError("Failed to download video from URL")
