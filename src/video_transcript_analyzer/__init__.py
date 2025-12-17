"""
Video Transcript Analyzer

A comprehensive video-to-transcript application with:
- Long-form video transcription support
- Trading indicator extraction
- Japanese language learning analysis
"""

__version__ = "1.0.0"
__author__ = "Video Transcript Team"

from .core.transcriber import VideoTranscriber
from .core.config import Settings
from .analyzers.trading import TradingAnalyzer
from .analyzers.japanese import JapaneseLanguageAnalyzer

__all__ = [
    "VideoTranscriber",
    "Settings",
    "TradingAnalyzer",
    "JapaneseLanguageAnalyzer",
]
