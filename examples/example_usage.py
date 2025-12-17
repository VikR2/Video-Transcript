#!/usr/bin/env python3
"""Example usage of Video Transcript Analyzer."""

from pathlib import Path
import json

# Import the main components
from video_transcript_analyzer import (
    VideoTranscriber,
    TradingAnalyzer,
    JapaneseLanguageAnalyzer,
    Settings,
)
from video_transcript_analyzer.utils.formatting import format_analysis_report
from video_transcript_analyzer.utils.export import export_to_json, export_to_srt


def example_basic_transcription():
    """Example: Basic video transcription."""
    print("=" * 60)
    print("Example 1: Basic Transcription")
    print("=" * 60)

    # Initialize with default settings
    settings = Settings()
    transcriber = VideoTranscriber(settings)

    # Transcribe a video file
    # transcript = transcriber.transcribe("path/to/video.mp4")

    # Or transcribe from URL
    # transcript = transcriber.transcribe_url("https://youtube.com/watch?v=...")

    # For demo, we'll create a mock transcript
    from video_transcript_analyzer.core.transcriber import TranscriptResult, TranscriptSegment

    transcript = TranscriptResult(
        text="This is a sample transcript. Bitcoin is looking very bullish today. "
        "The RSI is showing oversold conditions and MACD is crossing up.",
        segments=[
            TranscriptSegment(text="This is a sample transcript.", start=0.0, end=3.0),
            TranscriptSegment(
                text="Bitcoin is looking very bullish today.", start=3.0, end=6.0
            ),
            TranscriptSegment(
                text="The RSI is showing oversold conditions and MACD is crossing up.",
                start=6.0,
                end=10.0,
            ),
        ],
        language="en",
        duration=10.0,
        source_file="example.mp4",
    )

    print(f"Transcript text: {transcript.text}")
    print(f"Duration: {transcript.duration}s")
    print(f"Segments: {len(transcript.segments)}")

    # Export to different formats
    # export_to_json(transcript, Path("output/transcript.json"))
    # export_to_srt(transcript, Path("output/transcript.srt"))

    return transcript


def example_trading_analysis(transcript):
    """Example: Trading signal extraction."""
    print("\n" + "=" * 60)
    print("Example 2: Trading Analysis")
    print("=" * 60)

    settings = Settings()
    analyzer = TradingAnalyzer(settings)

    # Quick signal extraction (no LLM needed)
    quick_signals = analyzer.get_quick_signals(transcript)
    print(f"\nQuick signals found: {len(quick_signals)}")
    for signal in quick_signals:
        print(f"  - {signal.signal_type.value}: {signal.asset}")

    # Full analysis (requires API key)
    # result = analyzer.analyze(transcript)
    # print(format_analysis_report(result))

    print("\nNote: Full analysis requires OpenAI or Anthropic API key")


def example_japanese_analysis():
    """Example: Japanese language learning analysis."""
    print("\n" + "=" * 60)
    print("Example 3: Japanese Language Analysis")
    print("=" * 60)

    from video_transcript_analyzer.core.transcriber import TranscriptResult

    # Sample Japanese transcript
    japanese_text = """
    私は日本語を勉強しています。
    昨日、友達と一緒に映画を見ました。
    とても面白かったです。
    来週は東京に行きます。
    """

    transcript = TranscriptResult(
        text=japanese_text,
        language="ja",
        duration=30.0,
        source_file="japanese_lesson.mp4",
    )

    settings = Settings()
    analyzer = JapaneseLanguageAnalyzer(settings)

    # Quick check (no LLM needed)
    quick_errors = analyzer.quick_check(japanese_text)
    print(f"\nQuick check errors: {len(quick_errors)}")
    for error in quick_errors:
        print(f"  - [{error.category.value}] {error.explanation}")

    # Extract vocabulary
    vocabulary = analyzer.extract_vocabulary(japanese_text)
    print(f"\nVocabulary extracted: {len(vocabulary)} words")
    for vocab in vocabulary[:5]:
        print(f"  - {vocab['word']}: {vocab.get('pos', 'N/A')}")

    # Full analysis (requires API key)
    # result = analyzer.analyze(transcript)
    # print(format_analysis_report(result))

    print("\nNote: Full analysis requires OpenAI or Anthropic API key")


def example_custom_settings():
    """Example: Using custom settings."""
    print("\n" + "=" * 60)
    print("Example 4: Custom Settings")
    print("=" * 60)

    # Create settings with custom values
    settings = Settings(
        whisper_model="medium",  # Use medium model for better accuracy
        use_local_whisper=True,  # Use local model
        analysis_provider="anthropic",  # Use Claude for analysis
        output_dir=Path("./custom_output"),
        chunk_size=300,  # 5-minute chunks for long videos
    )

    print(f"Whisper model: {settings.whisper_model}")
    print(f"Use local: {settings.use_local_whisper}")
    print(f"Analysis provider: {settings.analysis_provider}")
    print(f"Output dir: {settings.output_dir}")
    print(f"Chunk size: {settings.chunk_size}s")


def example_long_video_handling():
    """Example: Handling long videos."""
    print("\n" + "=" * 60)
    print("Example 5: Long Video Processing")
    print("=" * 60)

    print("""
    For long videos, the transcriber automatically:
    1. Extracts audio from video
    2. Chunks audio into manageable segments (default: 10 min)
    3. Transcribes each chunk
    4. Merges results with overlap handling

    Example:

    settings = Settings(chunk_size=600)  # 10-minute chunks
    transcriber = VideoTranscriber(settings)

    # Progress callback for monitoring
    def progress(current, total, start, end):
        print(f"Processing chunk {current}/{total} ({start:.0f}s - {end:.0f}s)")

    transcript = transcriber.transcribe(
        "3_hour_video.mp4",
        progress_callback=progress
    )
    """)


def main():
    """Run all examples."""
    print("Video Transcript Analyzer - Examples")
    print("=" * 60)

    # Run examples
    transcript = example_basic_transcription()
    example_trading_analysis(transcript)
    example_japanese_analysis()
    example_custom_settings()
    example_long_video_handling()

    print("\n" + "=" * 60)
    print("Examples complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
