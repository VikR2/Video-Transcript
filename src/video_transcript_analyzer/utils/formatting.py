"""Formatting utilities for output display."""

from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown

from ..core.transcriber import TranscriptResult
from ..analyzers.base import AnalysisResult
from ..analyzers.trading import TradingAnalysisResult
from ..analyzers.japanese import JapaneseAnalysisResult


def format_transcript(
    transcript: TranscriptResult, show_timestamps: bool = True, console: Optional[Console] = None
) -> str:
    """
    Format transcript for display.

    Args:
        transcript: The transcript to format
        show_timestamps: Whether to include timestamps
        console: Optional Rich console for styled output

    Returns:
        Formatted string
    """
    if console is None:
        console = Console()

    lines = []
    lines.append(f"📹 Source: {transcript.source_file}")
    lines.append(f"🌐 Language: {transcript.language}")
    lines.append(f"⏱️  Duration: {_format_duration(transcript.duration)}")
    lines.append("")
    lines.append("=" * 60)
    lines.append("TRANSCRIPT")
    lines.append("=" * 60)
    lines.append("")

    if show_timestamps and transcript.segments:
        for segment in transcript.segments:
            timestamp = _format_timestamp(segment.start)
            lines.append(f"[{timestamp}] {segment.text.strip()}")
    else:
        lines.append(transcript.text)

    return "\n".join(lines)


def format_analysis_report(result: AnalysisResult, console: Optional[Console] = None) -> str:
    """
    Format analysis result for display.

    Args:
        result: The analysis result to format
        console: Optional Rich console for styled output

    Returns:
        Formatted string
    """
    if isinstance(result, TradingAnalysisResult):
        return _format_trading_report(result, console)
    elif isinstance(result, JapaneseAnalysisResult):
        return _format_japanese_report(result, console)
    else:
        return _format_generic_report(result, console)


def _format_trading_report(result: TradingAnalysisResult, console: Optional[Console]) -> str:
    """Format trading analysis report."""
    lines = []
    lines.append("=" * 60)
    lines.append("📈 TRADING ANALYSIS REPORT")
    lines.append("=" * 60)
    lines.append("")

    # Summary
    lines.append("## Summary")
    lines.append(result.summary)
    lines.append("")

    # Market Sentiment
    if result.market_sentiment:
        sentiment = result.market_sentiment
        emoji = {"bullish": "🟢", "bearish": "🔴", "neutral": "🟡"}.get(
            sentiment.overall.lower(), "⚪"
        )
        lines.append("## Market Sentiment")
        lines.append(f"{emoji} Overall: {sentiment.overall.upper()}")
        lines.append(f"   Confidence: {sentiment.confidence:.0%}")
        if sentiment.key_factors:
            lines.append("   Key Factors:")
            for factor in sentiment.key_factors:
                lines.append(f"   • {factor}")
        if sentiment.risks_mentioned:
            lines.append("   ⚠️  Risks:")
            for risk in sentiment.risks_mentioned:
                lines.append(f"   • {risk}")
        lines.append("")

    # Trading Signals
    if result.signals:
        lines.append("## Trading Signals")
        for i, signal in enumerate(result.signals, 1):
            signal_emoji = {
                "buy": "🟢 BUY",
                "sell": "🔴 SELL",
                "hold": "🟡 HOLD",
                "watch": "👀 WATCH",
                "avoid": "⛔ AVOID",
            }.get(signal.signal_type.value, signal.signal_type.value)

            lines.append(f"{i}. {signal_emoji} {signal.asset}")
            lines.append(f"   Confidence: {signal.confidence:.0%}")
            if signal.timeframe:
                lines.append(f"   Timeframe: {signal.timeframe}")
            if signal.indicators:
                lines.append(f"   Indicators: {', '.join(signal.indicators)}")
            if signal.price_targets:
                targets = signal.price_targets
                target_str = ", ".join(f"{k}: {v}" for k, v in targets.items() if v)
                if target_str:
                    lines.append(f"   Targets: {target_str}")
            if signal.context:
                lines.append(f"   Context: \"{signal.context[:100]}...\"")
            lines.append("")

    # Technical Indicators
    if result.indicators_mentioned:
        lines.append("## Technical Indicators Mentioned")
        for ind in result.indicators_mentioned:
            lines.append(f"• {ind.get('name', 'Unknown')}")
            if ind.get("value"):
                lines.append(f"  Value: {ind['value']}")
            if ind.get("interpretation"):
                lines.append(f"  Signal: {ind['interpretation']}")
        lines.append("")

    # Key Levels
    if result.key_levels:
        lines.append("## Key Price Levels")
        for asset, levels in result.key_levels.items():
            lines.append(f"### {asset}")
            for level_type, value in levels.items():
                if value:
                    lines.append(f"  {level_type}: {value}")
        lines.append("")

    # Recommendations
    if result.recommendations:
        lines.append("## Recommendations")
        for rec in result.recommendations:
            lines.append(f"• {rec}")
        lines.append("")

    # Disclaimer
    lines.append("---")
    lines.append("⚠️  DISCLAIMER: This analysis is for educational purposes only.")
    lines.append("   Not financial advice. Always do your own research.")

    return "\n".join(lines)


def _format_japanese_report(result: JapaneseAnalysisResult, console: Optional[Console]) -> str:
    """Format Japanese language analysis report."""
    lines = []
    lines.append("=" * 60)
    lines.append("🇯🇵 JAPANESE LANGUAGE ANALYSIS REPORT")
    lines.append("=" * 60)
    lines.append("")

    # Summary
    lines.append("## Summary")
    lines.append(result.summary)
    lines.append("")

    # Estimated Level
    level_descriptions = {
        "N5": "Beginner - Basic phrases and simple sentences",
        "N4": "Elementary - Basic grammar and common vocabulary",
        "N3": "Intermediate - Everyday situations and topics",
        "N2": "Upper Intermediate - Complex texts and abstract topics",
        "N1": "Advanced - Native-level comprehension",
    }
    lines.append("## Estimated JLPT Level")
    lines.append(f"📊 {result.estimated_level.value}")
    lines.append(f"   {level_descriptions.get(result.estimated_level.value, '')}")
    lines.append("")

    # Strengths
    if result.strengths:
        lines.append("## ✅ Strengths")
        for strength in result.strengths:
            lines.append(f"• {strength}")
        lines.append("")

    # Areas to Improve
    if result.areas_to_improve:
        lines.append("## 🔧 Areas to Improve")
        for area in result.areas_to_improve:
            lines.append(f"• {area}")
        lines.append("")

    # Error Summary
    error_summary = result.get_error_summary()
    if error_summary:
        lines.append("## 📝 Error Summary")
        for category, count in sorted(error_summary.items(), key=lambda x: x[1], reverse=True):
            lines.append(f"• {category}: {count} occurrence(s)")
        lines.append("")

    # Detailed Errors
    if result.all_errors:
        lines.append("## 🔍 Detailed Error Analysis")
        severity_order = {"major": 0, "moderate": 1, "minor": 2}
        sorted_errors = sorted(
            result.all_errors, key=lambda e: severity_order.get(e.severity, 3)
        )

        for i, error in enumerate(sorted_errors[:10], 1):  # Show top 10 errors
            severity_emoji = {"major": "🔴", "moderate": "🟡", "minor": "🟢"}.get(
                error.severity, "⚪"
            )
            lines.append(f"{i}. {severity_emoji} [{error.category.value.upper()}]")
            lines.append(f"   Original: {error.original}")
            lines.append(f"   Correction: {error.correction}")
            lines.append(f"   Explanation: {error.explanation}")
            lines.append("")

    # Grammar Points
    if result.grammar_summary:
        lines.append("## 📚 Grammar Points Covered")
        seen_patterns = set()
        for gp in result.grammar_summary:
            if gp.pattern not in seen_patterns:
                seen_patterns.add(gp.pattern)
                status = "✓" if gp.usage_correct else "✗"
                lines.append(f"• {status} {gp.pattern} ({gp.name}) - {gp.jlpt_level.value}")
                if not gp.usage_correct and gp.correct_usage:
                    lines.append(f"  → Correct: {gp.correct_usage}")
        lines.append("")

    # Vocabulary
    if result.vocabulary_list:
        lines.append("## 📖 Vocabulary Learned")
        seen_words = set()
        for vocab in result.vocabulary_list[:20]:  # Show top 20
            if vocab.word not in seen_words:
                seen_words.add(vocab.word)
                lines.append(f"• {vocab.word} ({vocab.reading}) - {vocab.meaning}")
                lines.append(f"  Level: {vocab.jlpt_level.value}")
        lines.append("")

    # Study Recommendations
    if result.study_recommendations:
        lines.append("## 📝 Study Recommendations")
        for i, rec in enumerate(result.study_recommendations, 1):
            lines.append(f"{i}. {rec}")
        lines.append("")

    # Conversation breakdown (if available)
    if result.conversation_turns:
        lines.append("## 💬 Conversation Breakdown")
        for turn in result.conversation_turns[:5]:  # Show first 5 turns
            lines.append(f"**{turn.speaker}**: {turn.text}")
            lines.append(f"  Translation: {turn.translation}")
            if turn.feedback:
                lines.append(f"  Feedback: {turn.feedback}")
            lines.append("")

    return "\n".join(lines)


def _format_generic_report(result: AnalysisResult, console: Optional[Console]) -> str:
    """Format generic analysis report."""
    lines = []
    lines.append("=" * 60)
    lines.append("ANALYSIS REPORT")
    lines.append("=" * 60)
    lines.append("")

    lines.append("## Summary")
    lines.append(result.summary)
    lines.append("")

    if result.recommendations:
        lines.append("## Recommendations")
        for rec in result.recommendations:
            lines.append(f"• {rec}")
        lines.append("")

    return "\n".join(lines)


def _format_duration(seconds: float) -> str:
    """Format duration in human-readable format."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)

    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


def _format_timestamp(seconds: float) -> str:
    """Format timestamp as HH:MM:SS or MM:SS."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    else:
        return f"{minutes:02d}:{secs:02d}"
