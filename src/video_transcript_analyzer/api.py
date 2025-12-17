"""FastAPI server for Video Transcript Analyzer."""

import tempfile
import os
from pathlib import Path
from typing import Optional
import json

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .core.config import get_settings
from .core.transcriber import VideoTranscriber
from .analyzers.trading import TradingAnalyzer, TradingAnalysisResult
from .analyzers.japanese import JapaneseLanguageAnalyzer, JapaneseAnalysisResult

app = FastAPI(
    title="Video Transcript Analyzer API",
    description="API for transcribing videos and analyzing content for trading signals and language learning",
    version="1.0.0",
)


# Request/Response Models
class TranscribeRequest(BaseModel):
    """Request model for URL-based transcription."""
    url: str = Field(..., description="URL to video (YouTube, etc.)")
    language: Optional[str] = Field(None, description="Language code (e.g., 'en', 'ja')")


class TranscriptResponse(BaseModel):
    """Response model for transcription results."""
    text: str
    segments: list[dict]
    language: str
    duration: float
    source: str


class AnalysisRequest(BaseModel):
    """Request model for analysis."""
    text: str = Field(..., description="Transcript text to analyze")
    language: Optional[str] = Field("en", description="Language of the transcript")


class TradingAnalysisResponse(BaseModel):
    """Response model for trading analysis."""
    success: bool
    summary: str
    signals: list[dict]
    market_sentiment: Optional[dict]
    indicators_mentioned: list[dict]
    assets_discussed: list[str]
    recommendations: list[str]


class JapaneseAnalysisResponse(BaseModel):
    """Response model for Japanese analysis."""
    success: bool
    summary: str
    estimated_level: str
    strengths: list[str]
    areas_to_improve: list[str]
    errors: list[dict]
    grammar_points: list[dict]
    vocabulary: list[dict]
    study_recommendations: list[str]


# Endpoints
@app.get("/")
async def root():
    """API root - health check and info."""
    return {
        "name": "Video Transcript Analyzer API",
        "version": "1.0.0",
        "endpoints": {
            "/transcribe": "POST - Transcribe uploaded video/audio file",
            "/transcribe/url": "POST - Transcribe video from URL",
            "/analyze/trading": "POST - Analyze transcript for trading signals",
            "/analyze/japanese": "POST - Analyze Japanese transcript for language learning",
            "/analyze/full": "POST - Full pipeline: transcribe and analyze",
        },
    }


@app.post("/transcribe", response_model=TranscriptResponse)
async def transcribe_file(
    file: UploadFile = File(...),
    language: Optional[str] = Query(None, description="Language code"),
):
    """
    Transcribe an uploaded video or audio file.

    Supports: mp4, mkv, avi, mov, webm, mp3, wav, m4a, etc.
    """
    settings = get_settings()
    transcriber = VideoTranscriber(settings)

    # Save uploaded file temporarily
    suffix = Path(file.filename).suffix if file.filename else ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        result = transcriber.transcribe(tmp_path, language)
        return TranscriptResponse(
            text=result.text,
            segments=[s.to_dict() for s in result.segments],
            language=result.language,
            duration=result.duration,
            source=file.filename or "uploaded_file",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Cleanup
        if tmp_path.exists():
            tmp_path.unlink()


@app.post("/transcribe/url", response_model=TranscriptResponse)
async def transcribe_url(request: TranscribeRequest):
    """
    Transcribe a video from URL (YouTube, etc.).
    """
    settings = get_settings()
    transcriber = VideoTranscriber(settings)

    try:
        result = transcriber.transcribe_url(request.url, request.language)
        return TranscriptResponse(
            text=result.text,
            segments=[s.to_dict() for s in result.segments],
            language=result.language,
            duration=result.duration,
            source=request.url,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze/trading", response_model=TradingAnalysisResponse)
async def analyze_trading(request: AnalysisRequest):
    """
    Analyze transcript for trading indicators and signals.
    """
    settings = get_settings()
    analyzer = TradingAnalyzer(settings)

    # Create a minimal transcript result
    from .core.transcriber import TranscriptResult
    transcript = TranscriptResult(
        text=request.text,
        language=request.language or "en",
    )

    try:
        result = analyzer.analyze(transcript)
        return TradingAnalysisResponse(
            success=result.success,
            summary=result.summary,
            signals=[s.to_dict() for s in result.signals],
            market_sentiment=result.market_sentiment.to_dict() if result.market_sentiment else None,
            indicators_mentioned=result.indicators_mentioned,
            assets_discussed=result.assets_discussed,
            recommendations=result.recommendations,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze/japanese", response_model=JapaneseAnalysisResponse)
async def analyze_japanese(request: AnalysisRequest):
    """
    Analyze Japanese transcript for language learning feedback.
    """
    settings = get_settings()
    analyzer = JapaneseLanguageAnalyzer(settings)

    # Create a minimal transcript result
    from .core.transcriber import TranscriptResult
    transcript = TranscriptResult(
        text=request.text,
        language="ja",
    )

    try:
        result = analyzer.analyze(transcript)
        return JapaneseAnalysisResponse(
            success=result.success,
            summary=result.summary,
            estimated_level=result.estimated_level.value,
            strengths=result.strengths,
            areas_to_improve=result.areas_to_improve,
            errors=[e.to_dict() for e in result.all_errors],
            grammar_points=[g.to_dict() for g in result.grammar_summary],
            vocabulary=[v.to_dict() for v in result.vocabulary_list],
            study_recommendations=result.study_recommendations,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze/full")
async def analyze_full(
    file: UploadFile = File(...),
    language: Optional[str] = Query(None, description="Language code"),
    analysis_type: str = Query("both", description="Analysis type: trading, japanese, or both"),
):
    """
    Full analysis pipeline: transcribe and analyze in one request.
    """
    settings = get_settings()
    transcriber = VideoTranscriber(settings)

    # Save uploaded file temporarily
    suffix = Path(file.filename).suffix if file.filename else ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        # Transcribe
        transcript = transcriber.transcribe(tmp_path, language)

        response = {
            "transcript": {
                "text": transcript.text,
                "language": transcript.language,
                "duration": transcript.duration,
            }
        }

        # Run analyses
        if analysis_type in ("trading", "both"):
            trading_analyzer = TradingAnalyzer(settings)
            trading_result = trading_analyzer.analyze(transcript)
            response["trading_analysis"] = {
                "success": trading_result.success,
                "summary": trading_result.summary,
                "signals": [s.to_dict() for s in trading_result.signals],
                "market_sentiment": trading_result.market_sentiment.to_dict()
                if trading_result.market_sentiment
                else None,
                "recommendations": trading_result.recommendations,
            }

        if analysis_type in ("japanese", "both"):
            japanese_analyzer = JapaneseLanguageAnalyzer(settings)
            japanese_result = japanese_analyzer.analyze(transcript)
            response["japanese_analysis"] = {
                "success": japanese_result.success,
                "summary": japanese_result.summary,
                "estimated_level": japanese_result.estimated_level.value,
                "strengths": japanese_result.strengths,
                "areas_to_improve": japanese_result.areas_to_improve,
                "error_count": len(japanese_result.all_errors),
                "study_recommendations": japanese_result.study_recommendations,
            }

        return response

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Cleanup
        if tmp_path.exists():
            tmp_path.unlink()


def start_server(host: str = "0.0.0.0", port: int = 8000):
    """Start the API server."""
    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    start_server()
