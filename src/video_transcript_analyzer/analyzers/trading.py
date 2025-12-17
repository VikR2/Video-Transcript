"""Trading indicator analyzer for extracting trading signals from transcripts."""

import json
import re
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum

from .base import BaseAnalyzer, AnalysisResult
from ..core.config import Settings
from ..core.transcriber import TranscriptResult


class SignalType(str, Enum):
    """Types of trading signals."""

    BUY = "buy"
    SELL = "sell"
    HOLD = "hold"
    WATCH = "watch"
    AVOID = "avoid"


class IndicatorType(str, Enum):
    """Types of technical indicators mentioned."""

    RSI = "RSI"
    MACD = "MACD"
    MOVING_AVERAGE = "Moving Average"
    BOLLINGER_BANDS = "Bollinger Bands"
    VOLUME = "Volume"
    SUPPORT_RESISTANCE = "Support/Resistance"
    FIBONACCI = "Fibonacci"
    TREND_LINE = "Trend Line"
    CANDLESTICK_PATTERN = "Candlestick Pattern"
    OTHER = "Other"


@dataclass
class TradingSignal:
    """A detected trading signal from the transcript."""

    signal_type: SignalType
    asset: str
    confidence: float
    timestamp: float
    context: str
    indicators: list[str] = field(default_factory=list)
    price_targets: dict[str, float] = field(default_factory=dict)
    timeframe: str = ""

    def to_dict(self) -> dict:
        return {
            "signal_type": self.signal_type.value,
            "asset": self.asset,
            "confidence": self.confidence,
            "timestamp": self.timestamp,
            "context": self.context,
            "indicators": self.indicators,
            "price_targets": self.price_targets,
            "timeframe": self.timeframe,
        }


@dataclass
class MarketSentiment:
    """Overall market sentiment extracted from transcript."""

    overall: str  # bullish, bearish, neutral
    confidence: float
    key_factors: list[str]
    risks_mentioned: list[str]

    def to_dict(self) -> dict:
        return {
            "overall": self.overall,
            "confidence": self.confidence,
            "key_factors": self.key_factors,
            "risks_mentioned": self.risks_mentioned,
        }


@dataclass
class TradingAnalysisResult(AnalysisResult):
    """Extended analysis result for trading analysis."""

    signals: list[TradingSignal] = field(default_factory=list)
    indicators_mentioned: list[dict] = field(default_factory=list)
    market_sentiment: Optional[MarketSentiment] = None
    assets_discussed: list[str] = field(default_factory=list)
    key_levels: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        base = super().to_dict()
        base.update(
            {
                "signals": [s.to_dict() for s in self.signals],
                "indicators_mentioned": self.indicators_mentioned,
                "market_sentiment": self.market_sentiment.to_dict()
                if self.market_sentiment
                else None,
                "assets_discussed": self.assets_discussed,
                "key_levels": self.key_levels,
            }
        )
        return base


class TradingAnalyzer(BaseAnalyzer):
    """
    Analyze transcripts for trading indicators and signals.

    This analyzer extracts:
    - Buy/sell signals mentioned in video content
    - Technical indicators discussed
    - Price targets and support/resistance levels
    - Market sentiment analysis
    - Asset-specific recommendations
    """

    TRADING_KEYWORDS = {
        "signals": [
            "buy",
            "sell",
            "long",
            "short",
            "bullish",
            "bearish",
            "entry",
            "exit",
            "position",
            "trade",
            "invest",
            "accumulate",
            "distribute",
        ],
        "indicators": [
            "rsi",
            "macd",
            "moving average",
            "ma",
            "ema",
            "sma",
            "bollinger",
            "volume",
            "support",
            "resistance",
            "fibonacci",
            "fib",
            "trend",
            "breakout",
            "breakdown",
            "divergence",
            "convergence",
            "overbought",
            "oversold",
            "momentum",
            "stochastic",
        ],
        "assets": [
            "bitcoin",
            "btc",
            "ethereum",
            "eth",
            "stock",
            "spy",
            "qqq",
            "nasdaq",
            "s&p",
            "dow",
            "forex",
            "gold",
            "silver",
            "oil",
            "crypto",
            "altcoin",
        ],
    }

    SYSTEM_PROMPT = """You are an expert financial analyst specializing in extracting trading signals and market indicators from video transcripts. Your task is to analyze the given transcript and extract:

1. TRADING SIGNALS: Any buy, sell, hold, watch, or avoid recommendations
2. TECHNICAL INDICATORS: Any technical analysis tools or indicators mentioned (RSI, MACD, Moving Averages, etc.)
3. PRICE LEVELS: Support, resistance, entry points, stop losses, take profit levels
4. MARKET SENTIMENT: Overall bullish/bearish/neutral sentiment with confidence level
5. RISK FACTORS: Any risks or warnings mentioned
6. TIMEFRAMES: Short-term, medium-term, or long-term outlook

Be precise and only extract information explicitly mentioned in the transcript. Do not make up signals or indicators.

IMPORTANT: Provide your response in valid JSON format with the following structure:
{
    "signals": [
        {
            "signal_type": "buy|sell|hold|watch|avoid",
            "asset": "asset name",
            "confidence": 0.0-1.0,
            "context": "relevant quote from transcript",
            "indicators": ["list of indicators supporting this signal"],
            "price_targets": {"entry": 0, "stop_loss": 0, "take_profit": 0},
            "timeframe": "short|medium|long"
        }
    ],
    "indicators_mentioned": [
        {
            "name": "indicator name",
            "value": "current value if mentioned",
            "interpretation": "bullish|bearish|neutral",
            "context": "relevant quote"
        }
    ],
    "market_sentiment": {
        "overall": "bullish|bearish|neutral",
        "confidence": 0.0-1.0,
        "key_factors": ["list of factors"],
        "risks_mentioned": ["list of risks"]
    },
    "assets_discussed": ["list of assets"],
    "key_levels": {
        "asset_name": {
            "support": 0,
            "resistance": 0,
            "current_price": 0
        }
    },
    "summary": "Brief summary of the trading analysis",
    "recommendations": ["List of actionable recommendations"]
}"""

    def __init__(self, settings: Optional[Settings] = None):
        super().__init__(settings)

    def analyze(self, transcript: TranscriptResult) -> TradingAnalysisResult:
        """
        Analyze transcript for trading indicators and signals.

        Args:
            transcript: The transcript to analyze

        Returns:
            TradingAnalysisResult with extracted trading information
        """
        # First, do a quick keyword scan to check relevance
        relevance_score = self._calculate_relevance(transcript.text)

        if relevance_score < 0.1:
            return TradingAnalysisResult(
                success=True,
                summary="This transcript does not appear to contain significant trading-related content.",
                details={"relevance_score": relevance_score},
                recommendations=[
                    "Consider analyzing a video with more trading-focused content"
                ],
            )

        # Use LLM for detailed analysis
        analysis = self._llm_analysis(transcript)

        return analysis

    def _calculate_relevance(self, text: str) -> float:
        """Calculate how relevant the text is to trading."""
        text_lower = text.lower()
        total_keywords = 0
        found_keywords = 0

        for category, keywords in self.TRADING_KEYWORDS.items():
            for keyword in keywords:
                total_keywords += 1
                if keyword in text_lower:
                    found_keywords += 1

        return found_keywords / total_keywords if total_keywords > 0 else 0

    def _llm_analysis(self, transcript: TranscriptResult) -> TradingAnalysisResult:
        """Use LLM for detailed trading analysis."""
        # Prepare the transcript for analysis
        # For very long transcripts, we may need to chunk
        max_chars = 50000
        text = transcript.text[:max_chars]
        if len(transcript.text) > max_chars:
            text += "\n\n[Transcript truncated for analysis...]"

        user_prompt = f"""Analyze the following video transcript for trading signals and indicators:

TRANSCRIPT:
{text}

VIDEO DURATION: {transcript.duration:.1f} seconds
LANGUAGE: {transcript.language}

Extract all trading-relevant information and provide your analysis in JSON format."""

        try:
            response = self._call_llm(self.SYSTEM_PROMPT, user_prompt)
            return self._parse_llm_response(response)
        except Exception as e:
            return TradingAnalysisResult(
                success=False,
                summary=f"Analysis failed: {str(e)}",
                details={"error": str(e)},
                recommendations=["Please check your API keys and try again"],
            )

    def _parse_llm_response(self, response: str) -> TradingAnalysisResult:
        """Parse the LLM response into a structured result."""
        try:
            # Extract JSON from response (it might be wrapped in markdown code blocks)
            json_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", response)
            if json_match:
                json_str = json_match.group(1)
            else:
                json_str = response

            data = json.loads(json_str)

            # Parse signals
            signals = []
            for sig_data in data.get("signals", []):
                try:
                    signal = TradingSignal(
                        signal_type=SignalType(sig_data.get("signal_type", "watch").lower()),
                        asset=sig_data.get("asset", "Unknown"),
                        confidence=float(sig_data.get("confidence", 0.5)),
                        timestamp=0.0,
                        context=sig_data.get("context", ""),
                        indicators=sig_data.get("indicators", []),
                        price_targets=sig_data.get("price_targets", {}),
                        timeframe=sig_data.get("timeframe", ""),
                    )
                    signals.append(signal)
                except (ValueError, KeyError):
                    continue

            # Parse market sentiment
            sentiment_data = data.get("market_sentiment", {})
            market_sentiment = None
            if sentiment_data:
                market_sentiment = MarketSentiment(
                    overall=sentiment_data.get("overall", "neutral"),
                    confidence=float(sentiment_data.get("confidence", 0.5)),
                    key_factors=sentiment_data.get("key_factors", []),
                    risks_mentioned=sentiment_data.get("risks_mentioned", []),
                )

            return TradingAnalysisResult(
                success=True,
                summary=data.get("summary", "Analysis complete"),
                details=data,
                recommendations=data.get("recommendations", []),
                signals=signals,
                indicators_mentioned=data.get("indicators_mentioned", []),
                market_sentiment=market_sentiment,
                assets_discussed=data.get("assets_discussed", []),
                key_levels=data.get("key_levels", {}),
            )

        except json.JSONDecodeError as e:
            return TradingAnalysisResult(
                success=False,
                summary="Failed to parse analysis response",
                details={"error": str(e), "raw_response": response[:500]},
                recommendations=["Try analyzing again or check the transcript content"],
            )

    def get_quick_signals(self, transcript: TranscriptResult) -> list[TradingSignal]:
        """
        Quick extraction of signals without full LLM analysis.

        Uses keyword matching for faster but less accurate results.
        """
        signals = []
        text_lower = transcript.text.lower()

        # Simple pattern matching for common signal phrases
        buy_patterns = [
            r"(buy|long|bullish on)\s+(\w+)",
            r"(\w+)\s+(looks? bullish|going up|breakout)",
            r"(accumulate|accumulating)\s+(\w+)",
        ]

        sell_patterns = [
            r"(sell|short|bearish on)\s+(\w+)",
            r"(\w+)\s+(looks? bearish|going down|breakdown)",
            r"(exit|exiting)\s+(\w+)",
        ]

        for pattern in buy_patterns:
            matches = re.findall(pattern, text_lower)
            for match in matches:
                asset = match[1] if len(match) > 1 else match[0]
                signals.append(
                    TradingSignal(
                        signal_type=SignalType.BUY,
                        asset=asset.upper(),
                        confidence=0.5,
                        timestamp=0.0,
                        context=f"Pattern match: {match}",
                    )
                )

        for pattern in sell_patterns:
            matches = re.findall(pattern, text_lower)
            for match in matches:
                asset = match[1] if len(match) > 1 else match[0]
                signals.append(
                    TradingSignal(
                        signal_type=SignalType.SELL,
                        asset=asset.upper(),
                        confidence=0.5,
                        timestamp=0.0,
                        context=f"Pattern match: {match}",
                    )
                )

        return signals
