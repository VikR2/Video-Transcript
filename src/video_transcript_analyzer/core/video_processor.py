"""Video processing utilities for extracting and chunking audio."""

import os
import tempfile
from pathlib import Path
from typing import Generator, Optional
import subprocess
import shutil

from pydub import AudioSegment


class VideoProcessor:
    """Process video files and extract audio for transcription."""

    SUPPORTED_VIDEO_FORMATS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".wmv", ".m4v"}
    SUPPORTED_AUDIO_FORMATS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".wma"}

    def __init__(self, sample_rate: int = 16000, chunk_size_seconds: int = 600):
        """
        Initialize video processor.

        Args:
            sample_rate: Target audio sample rate (16kHz recommended for Whisper)
            chunk_size_seconds: Size of audio chunks in seconds for long videos
        """
        self.sample_rate = sample_rate
        self.chunk_size_seconds = chunk_size_seconds
        self._temp_files: list[Path] = []

    def is_supported(self, file_path: Path) -> bool:
        """Check if the file format is supported."""
        suffix = file_path.suffix.lower()
        return suffix in self.SUPPORTED_VIDEO_FORMATS or suffix in self.SUPPORTED_AUDIO_FORMATS

    def is_video(self, file_path: Path) -> bool:
        """Check if file is a video format."""
        return file_path.suffix.lower() in self.SUPPORTED_VIDEO_FORMATS

    def is_audio(self, file_path: Path) -> bool:
        """Check if file is an audio format."""
        return file_path.suffix.lower() in self.SUPPORTED_AUDIO_FORMATS

    def get_duration(self, file_path: Path) -> float:
        """Get the duration of a video/audio file in seconds."""
        try:
            audio = AudioSegment.from_file(str(file_path))
            return len(audio) / 1000.0
        except Exception:
            # Fallback using ffprobe
            try:
                result = subprocess.run(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_entries",
                        "format=duration",
                        "-of",
                        "default=noprint_wrappers=1:nokey=1",
                        str(file_path),
                    ],
                    capture_output=True,
                    text=True,
                )
                return float(result.stdout.strip())
            except Exception:
                return 0.0

    def extract_audio(self, video_path: Path, output_path: Optional[Path] = None) -> Path:
        """
        Extract audio from video file.

        Args:
            video_path: Path to the video file
            output_path: Optional output path for audio file

        Returns:
            Path to the extracted audio file (WAV format)
        """
        if output_path is None:
            fd, temp_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            output_path = Path(temp_path)
            self._temp_files.append(output_path)

        # Use ffmpeg for extraction
        subprocess.run(
            [
                "ffmpeg",
                "-i",
                str(video_path),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                str(self.sample_rate),
                "-ac",
                "1",
                "-y",
                str(output_path),
            ],
            capture_output=True,
            check=True,
        )

        return output_path

    def convert_to_wav(self, audio_path: Path, output_path: Optional[Path] = None) -> Path:
        """
        Convert audio file to WAV format suitable for Whisper.

        Args:
            audio_path: Path to the audio file
            output_path: Optional output path

        Returns:
            Path to the converted WAV file
        """
        if output_path is None:
            fd, temp_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            output_path = Path(temp_path)
            self._temp_files.append(output_path)

        audio = AudioSegment.from_file(str(audio_path))
        audio = audio.set_frame_rate(self.sample_rate).set_channels(1)
        audio.export(str(output_path), format="wav")

        return output_path

    def prepare_audio(self, file_path: Path) -> Path:
        """
        Prepare any video/audio file for transcription.

        Args:
            file_path: Path to the media file

        Returns:
            Path to the prepared WAV audio file
        """
        if self.is_video(file_path):
            return self.extract_audio(file_path)
        elif self.is_audio(file_path):
            if file_path.suffix.lower() == ".wav":
                # Check if already correct format
                audio = AudioSegment.from_wav(str(file_path))
                if audio.frame_rate == self.sample_rate and audio.channels == 1:
                    return file_path
            return self.convert_to_wav(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")

    def chunk_audio(
        self, audio_path: Path, overlap_seconds: int = 5
    ) -> Generator[tuple[Path, float, float], None, None]:
        """
        Split audio file into chunks for processing long videos.

        Args:
            audio_path: Path to the audio file
            overlap_seconds: Overlap between chunks to avoid cutting words

        Yields:
            Tuple of (chunk_path, start_time, end_time)
        """
        audio = AudioSegment.from_file(str(audio_path))
        duration_ms = len(audio)
        chunk_size_ms = self.chunk_size_seconds * 1000
        overlap_ms = overlap_seconds * 1000

        start_ms = 0
        chunk_index = 0

        while start_ms < duration_ms:
            end_ms = min(start_ms + chunk_size_ms, duration_ms)
            chunk = audio[start_ms:end_ms]

            # Create temp file for chunk
            fd, temp_path = tempfile.mkstemp(suffix=f"_chunk{chunk_index}.wav")
            os.close(fd)
            chunk_path = Path(temp_path)
            self._temp_files.append(chunk_path)

            chunk.export(str(chunk_path), format="wav")

            yield chunk_path, start_ms / 1000.0, end_ms / 1000.0

            # Move start with overlap for smooth transitions
            start_ms = end_ms - overlap_ms if end_ms < duration_ms else duration_ms
            chunk_index += 1

    def cleanup(self):
        """Remove all temporary files created during processing."""
        for temp_file in self._temp_files:
            try:
                if temp_file.exists():
                    temp_file.unlink()
            except Exception:
                pass
        self._temp_files.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()
        return False
