# Video Transcript Analyzer

A comprehensive video-to-transcript application with advanced analysis capabilities for:
- **Long-form video transcription** - Supports videos of any length with intelligent chunking
- **Trading indicator extraction** - Analyze financial content for trading signals and market sentiment
- **Japanese language learning** - Get detailed feedback on Japanese conversation skills

## Features

### 📹 Video Transcription
- Supports all major video formats (MP4, MKV, AVI, MOV, WebM, etc.)
- Audio file support (MP3, WAV, M4A, etc.)
- YouTube and URL-based transcription via `yt-dlp`
- Long-form video support with automatic chunking
- Local Whisper models or OpenAI API
- SRT subtitle export

### 📈 Trading Analysis
- Extract buy/sell signals from financial videos
- Identify technical indicators (RSI, MACD, Moving Averages, etc.)
- Market sentiment analysis (bullish/bearish/neutral)
- Price target and key level extraction
- Risk factor identification
- Works with trading tutorials, market analysis videos, and financial news

### 🇯🇵 Japanese Language Learning
- Analyze Japanese conversation for errors
- Grammar pattern identification with JLPT levels
- Particle usage checking
- Conjugation verification
- Formality level assessment
- Vocabulary extraction with readings and meanings
- Personalized study recommendations
- Works with Japanese lessons, conversations, anime, drama, etc.

## Installation

### Prerequisites
- Python 3.10+
- FFmpeg (for video processing)

```bash
# Install FFmpeg (Ubuntu/Debian)
sudo apt-get install ffmpeg

# Install FFmpeg (macOS)
brew install ffmpeg
```

### Install the package

```bash
# Clone the repository
git clone https://github.com/yourusername/Video-Transcript.git
cd Video-Transcript

# Install dependencies
pip install -e .

# Or install from requirements
pip install -r requirements.txt
```

### Configuration

Copy the example environment file and configure your API keys:

```bash
cp .env.example .env
```

Edit `.env` with your settings:

```env
# For Whisper API (optional - can use local models)
OPENAI_API_KEY=your_openai_api_key

# For analysis (choose one)
ANTHROPIC_API_KEY=your_anthropic_api_key

# Whisper model: tiny, base, small, medium, large
WHISPER_MODEL=base

# Use local Whisper (true) or API (false)
USE_LOCAL_WHISPER=true

# Analysis provider: openai or anthropic
ANALYSIS_PROVIDER=openai
```

## Usage

### Command Line Interface

#### Basic Transcription

```bash
# Transcribe a local video file
vta transcribe video.mp4

# Transcribe from YouTube URL
vta transcribe "https://www.youtube.com/watch?v=..."

# Specify output format and language
vta transcribe video.mp4 -f srt -l en -o subtitles.srt

# Use a specific Whisper model
vta transcribe video.mp4 -m large
```

#### Trading Analysis

```bash
# Analyze a trading video
vta trading market_analysis.mp4

# Use existing transcript
vta trading --transcript-file transcript.json

# Output as JSON
vta trading video.mp4 -f json -o analysis.json
```

#### Japanese Language Analysis

```bash
# Analyze Japanese conversation
vta japanese japanese_lesson.mp4

# Analyze with existing transcript
vta japanese --transcript-file japanese_transcript.json
```

#### Full Analysis Pipeline

```bash
# Run both trading and Japanese analysis
vta analyze video.mp4 --analysis both

# Run only trading analysis
vta analyze video.mp4 --analysis trading

# Specify output directory
vta analyze video.mp4 -o ./results/
```

#### Check Configuration

```bash
vta config
```

### Python API

```python
from video_transcript_analyzer import (
    VideoTranscriber,
    TradingAnalyzer,
    JapaneseLanguageAnalyzer,
    Settings,
)

# Initialize with custom settings
settings = Settings(
    whisper_model="medium",
    use_local_whisper=True,
)

# Transcribe a video
transcriber = VideoTranscriber(settings)
transcript = transcriber.transcribe("video.mp4", language="en")

print(f"Duration: {transcript.duration}s")
print(f"Language: {transcript.language}")
print(f"Text: {transcript.text[:500]}...")

# Analyze for trading signals
trading_analyzer = TradingAnalyzer(settings)
trading_result = trading_analyzer.analyze(transcript)

print(f"Market Sentiment: {trading_result.market_sentiment.overall}")
for signal in trading_result.signals:
    print(f"  {signal.signal_type}: {signal.asset} ({signal.confidence:.0%})")

# Analyze Japanese content
japanese_analyzer = JapaneseLanguageAnalyzer(settings)
japanese_result = japanese_analyzer.analyze(transcript)

print(f"Estimated Level: {japanese_result.estimated_level}")
print(f"Errors Found: {len(japanese_result.all_errors)}")
for error in japanese_result.all_errors[:5]:
    print(f"  [{error.category}] {error.original} → {error.correction}")
```

### REST API

Start the API server:

```bash
# Using uvicorn directly
uvicorn video_transcript_analyzer.api:app --host 0.0.0.0 --port 8000

# Or using the module
python -m video_transcript_analyzer.api
```

#### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check and API info |
| `/transcribe` | POST | Upload and transcribe file |
| `/transcribe/url` | POST | Transcribe from URL |
| `/analyze/trading` | POST | Analyze text for trading signals |
| `/analyze/japanese` | POST | Analyze Japanese text |
| `/analyze/full` | POST | Full pipeline: transcribe + analyze |

#### Example API Calls

```bash
# Transcribe uploaded file
curl -X POST "http://localhost:8000/transcribe" \
  -F "file=@video.mp4" \
  -F "language=en"

# Transcribe from URL
curl -X POST "http://localhost:8000/transcribe/url" \
  -H "Content-Type: application/json" \
  -d '{"url": "https://youtube.com/...", "language": "en"}'

# Analyze for trading signals
curl -X POST "http://localhost:8000/analyze/trading" \
  -H "Content-Type: application/json" \
  -d '{"text": "Bitcoin is looking bullish...", "language": "en"}'

# Analyze Japanese text
curl -X POST "http://localhost:8000/analyze/japanese" \
  -H "Content-Type: application/json" \
  -d '{"text": "私は日本語を勉強しています"}'
```

## Output Examples

### Trading Analysis Output

```
📈 TRADING ANALYSIS REPORT

## Summary
The video discusses a bullish outlook for Bitcoin with key support at $40,000.

## Market Sentiment
🟢 Overall: BULLISH
   Confidence: 75%
   Key Factors:
   • Strong institutional buying
   • Breaking above resistance
   ⚠️ Risks:
   • Regulatory uncertainty

## Trading Signals
1. 🟢 BUY BTC
   Confidence: 80%
   Timeframe: medium
   Indicators: RSI, MACD
   Targets: entry: 42000, stop_loss: 39000, take_profit: 50000
```

### Japanese Analysis Output

```
🇯🇵 JAPANESE LANGUAGE ANALYSIS REPORT

## Estimated JLPT Level
📊 N4
   Elementary - Basic grammar and common vocabulary

## ✅ Strengths
• Good use of て-form connections
• Appropriate use of polite です/ます forms

## 🔧 Areas to Improve
• Particle usage (は vs が)
• Verb conjugation in conditional forms

## 📝 Error Summary
• particle: 3 occurrence(s)
• conjugation: 2 occurrence(s)

## 🔍 Detailed Error Analysis
1. 🟡 [PARTICLE]
   Original: 私が学生です
   Correction: 私は学生です
   Explanation: Use は for topic marker with です
```

## Project Structure

```
Video-Transcript/
├── src/
│   └── video_transcript_analyzer/
│       ├── __init__.py
│       ├── cli.py              # Command-line interface
│       ├── api.py              # FastAPI server
│       ├── core/
│       │   ├── config.py       # Settings management
│       │   ├── transcriber.py  # Video transcription
│       │   └── video_processor.py  # Audio extraction
│       ├── analyzers/
│       │   ├── base.py         # Base analyzer class
│       │   ├── trading.py      # Trading analysis
│       │   └── japanese.py     # Japanese learning
│       └── utils/
│           ├── formatting.py   # Output formatting
│           └── export.py       # File export
├── requirements.txt
├── pyproject.toml
├── .env.example
└── README.md
```

## Requirements

### Core Dependencies
- Python 3.10+
- FFmpeg
- OpenAI Whisper (local) or API
- OpenAI GPT-4 or Anthropic Claude for analysis

### Python Packages
See `requirements.txt` for full list:
- `openai-whisper` - Speech-to-text
- `openai` / `anthropic` - LLM analysis
- `moviepy`, `pydub` - Video/audio processing
- `yt-dlp` - YouTube downloading
- `fastapi`, `uvicorn` - REST API
- `rich`, `click` - CLI interface
- `fugashi`, `sudachipy` - Japanese text processing

## License

MIT License - see LICENSE file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request
