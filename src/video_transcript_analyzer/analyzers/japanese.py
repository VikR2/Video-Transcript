"""Japanese language learning analyzer for conversation analysis and feedback."""

import json
import re
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum

from .base import BaseAnalyzer, AnalysisResult
from ..core.config import Settings
from ..core.transcriber import TranscriptResult


class JLPTLevel(str, Enum):
    """JLPT (Japanese Language Proficiency Test) levels."""

    N5 = "N5"  # Beginner
    N4 = "N4"  # Elementary
    N3 = "N3"  # Intermediate
    N2 = "N2"  # Upper Intermediate
    N1 = "N1"  # Advanced


class ErrorCategory(str, Enum):
    """Categories of language errors."""

    GRAMMAR = "grammar"
    VOCABULARY = "vocabulary"
    PARTICLE = "particle"
    CONJUGATION = "conjugation"
    HONORIFIC = "honorific"
    WORD_ORDER = "word_order"
    FORMALITY = "formality"
    PRONUNCIATION = "pronunciation"
    CONTEXT = "context"
    NATURALNESS = "naturalness"


@dataclass
class GrammarPoint:
    """A grammar point identified in the transcript."""

    pattern: str
    name: str
    jlpt_level: JLPTLevel
    usage_correct: bool
    explanation: str
    example_from_text: str
    correct_usage: str = ""

    def to_dict(self) -> dict:
        return {
            "pattern": self.pattern,
            "name": self.name,
            "jlpt_level": self.jlpt_level.value,
            "usage_correct": self.usage_correct,
            "explanation": self.explanation,
            "example_from_text": self.example_from_text,
            "correct_usage": self.correct_usage,
        }


@dataclass
class VocabularyItem:
    """A vocabulary item found in the transcript."""

    word: str
    reading: str
    meaning: str
    jlpt_level: JLPTLevel
    context: str
    usage_notes: str = ""
    alternatives: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "word": self.word,
            "reading": self.reading,
            "meaning": self.meaning,
            "jlpt_level": self.jlpt_level.value,
            "context": self.context,
            "usage_notes": self.usage_notes,
            "alternatives": self.alternatives,
        }


@dataclass
class LanguageError:
    """An error or area for improvement identified."""

    category: ErrorCategory
    original: str
    correction: str
    explanation: str
    severity: str  # minor, moderate, major
    timestamp: float = 0.0

    def to_dict(self) -> dict:
        return {
            "category": self.category.value,
            "original": self.original,
            "correction": self.correction,
            "explanation": self.explanation,
            "severity": self.severity,
            "timestamp": self.timestamp,
        }


@dataclass
class ConversationTurn:
    """A turn in a conversation with analysis."""

    speaker: str
    text: str
    translation: str
    timestamp: float
    errors: list[LanguageError] = field(default_factory=list)
    grammar_points: list[GrammarPoint] = field(default_factory=list)
    vocabulary: list[VocabularyItem] = field(default_factory=list)
    feedback: str = ""

    def to_dict(self) -> dict:
        return {
            "speaker": self.speaker,
            "text": self.text,
            "translation": self.translation,
            "timestamp": self.timestamp,
            "errors": [e.to_dict() for e in self.errors],
            "grammar_points": [g.to_dict() for g in self.grammar_points],
            "vocabulary": [v.to_dict() for v in self.vocabulary],
            "feedback": self.feedback,
        }


@dataclass
class JapaneseAnalysisResult(AnalysisResult):
    """Extended analysis result for Japanese language learning."""

    conversation_turns: list[ConversationTurn] = field(default_factory=list)
    all_errors: list[LanguageError] = field(default_factory=list)
    grammar_summary: list[GrammarPoint] = field(default_factory=list)
    vocabulary_list: list[VocabularyItem] = field(default_factory=list)
    estimated_level: JLPTLevel = JLPTLevel.N5
    strengths: list[str] = field(default_factory=list)
    areas_to_improve: list[str] = field(default_factory=list)
    study_recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        base = super().to_dict()
        base.update(
            {
                "conversation_turns": [t.to_dict() for t in self.conversation_turns],
                "all_errors": [e.to_dict() for e in self.all_errors],
                "grammar_summary": [g.to_dict() for g in self.grammar_summary],
                "vocabulary_list": [v.to_dict() for v in self.vocabulary_list],
                "estimated_level": self.estimated_level.value,
                "strengths": self.strengths,
                "areas_to_improve": self.areas_to_improve,
                "study_recommendations": self.study_recommendations,
            }
        )
        return base

    def get_error_summary(self) -> dict[str, int]:
        """Get a summary of errors by category."""
        summary = {}
        for error in self.all_errors:
            category = error.category.value
            summary[category] = summary.get(category, 0) + 1
        return summary


class JapaneseLanguageAnalyzer(BaseAnalyzer):
    """
    Analyze Japanese conversations for language learning feedback.

    This analyzer:
    - Identifies grammar patterns and their correct usage
    - Detects vocabulary with JLPT level classification
    - Finds errors in particle usage, conjugation, formality
    - Provides detailed feedback on what went wrong
    - Suggests improvements and study recommendations
    - Works with Japanese text transcribed from video
    """

    SYSTEM_PROMPT = """You are an expert Japanese language teacher and linguist specializing in analyzing Japanese conversations for language learners. Your task is to analyze the given Japanese transcript and provide detailed feedback.

For each utterance or conversation turn, analyze:

1. GRAMMAR: Identify grammar patterns used, note if used correctly, explain any errors
2. PARTICLES: Check for correct particle usage (は, が, を, に, で, etc.)
3. CONJUGATION: Verify verb/adjective conjugations are correct
4. VOCABULARY: Note interesting vocabulary with readings, meanings, and JLPT levels
5. FORMALITY: Check if the formality level (casual/polite/honorific) is appropriate
6. NATURALNESS: Assess if the Japanese sounds natural vs. textbook/awkward
7. CONTEXT: Consider if expressions are used in appropriate contexts

Provide your response in valid JSON format:
{
    "conversation_turns": [
        {
            "speaker": "Speaker 1 or identified name",
            "text": "original Japanese text",
            "translation": "English translation",
            "timestamp": 0.0,
            "errors": [
                {
                    "category": "grammar|vocabulary|particle|conjugation|honorific|word_order|formality|pronunciation|context|naturalness",
                    "original": "the problematic part",
                    "correction": "the correct version",
                    "explanation": "why this is wrong and how to fix it",
                    "severity": "minor|moderate|major"
                }
            ],
            "grammar_points": [
                {
                    "pattern": "〜ている",
                    "name": "Progressive/State form",
                    "jlpt_level": "N5|N4|N3|N2|N1",
                    "usage_correct": true,
                    "explanation": "explanation of the grammar",
                    "example_from_text": "example from transcript"
                }
            ],
            "vocabulary": [
                {
                    "word": "単語",
                    "reading": "たんご",
                    "meaning": "vocabulary word",
                    "jlpt_level": "N5|N4|N3|N2|N1",
                    "context": "how it was used",
                    "usage_notes": "any usage notes",
                    "alternatives": ["synonym1", "synonym2"]
                }
            ],
            "feedback": "specific feedback for this turn"
        }
    ],
    "estimated_level": "N5|N4|N3|N2|N1",
    "strengths": ["list of things done well"],
    "areas_to_improve": ["specific areas needing work"],
    "study_recommendations": ["concrete study suggestions"],
    "summary": "overall summary of the conversation analysis"
}

Be encouraging but honest. Focus on the most important issues first. Provide actionable feedback that helps the learner improve."""

    def __init__(self, settings: Optional[Settings] = None):
        super().__init__(settings)
        self._morphological_analyzer = None

    def _get_morphological_analyzer(self):
        """Get Japanese morphological analyzer (lazy loading)."""
        if self._morphological_analyzer is None:
            try:
                import fugashi

                self._morphological_analyzer = fugashi.Tagger()
            except ImportError:
                pass
        return self._morphological_analyzer

    def analyze(self, transcript: TranscriptResult) -> JapaneseAnalysisResult:
        """
        Analyze Japanese transcript for language learning.

        Args:
            transcript: The transcript to analyze (should contain Japanese)

        Returns:
            JapaneseAnalysisResult with detailed feedback
        """
        # Check if transcript is likely Japanese
        if not self._is_japanese(transcript.text):
            return JapaneseAnalysisResult(
                success=False,
                summary="The transcript does not appear to contain Japanese text.",
                details={"language_detected": transcript.language},
                recommendations=["Please provide a video with Japanese audio content"],
            )

        # Perform basic morphological analysis
        morphological_info = self._analyze_morphology(transcript.text)

        # Use LLM for comprehensive analysis
        analysis = self._llm_analysis(transcript, morphological_info)

        return analysis

    def _is_japanese(self, text: str) -> bool:
        """Check if text contains Japanese characters."""
        # Check for hiragana, katakana, or kanji
        japanese_pattern = re.compile(
            r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FAF\u3400-\u4DBF]"
        )
        matches = japanese_pattern.findall(text)
        # Consider it Japanese if at least 10% of non-space characters are Japanese
        non_space = len(text.replace(" ", "").replace("\n", ""))
        return len(matches) / non_space > 0.1 if non_space > 0 else False

    def _analyze_morphology(self, text: str) -> dict:
        """Perform basic morphological analysis on Japanese text."""
        tagger = self._get_morphological_analyzer()
        if tagger is None:
            return {"available": False}

        try:
            words = []
            for word in tagger(text):
                if word.surface:
                    words.append(
                        {
                            "surface": word.surface,
                            "pos": word.pos if hasattr(word, "pos") else "",
                            "feature": str(word.feature) if hasattr(word, "feature") else "",
                        }
                    )

            # Count parts of speech
            pos_counts = {}
            for word in words:
                pos = word.get("pos", "unknown")
                if pos:
                    main_pos = pos.split(",")[0] if "," in str(pos) else str(pos)
                    pos_counts[main_pos] = pos_counts.get(main_pos, 0) + 1

            return {
                "available": True,
                "word_count": len(words),
                "pos_distribution": pos_counts,
                "sample_words": words[:50],  # First 50 words as sample
            }
        except Exception as e:
            return {"available": False, "error": str(e)}

    def _llm_analysis(
        self, transcript: TranscriptResult, morphological_info: dict
    ) -> JapaneseAnalysisResult:
        """Use LLM for comprehensive Japanese language analysis."""
        # Prepare context
        max_chars = 30000  # Shorter limit for detailed analysis
        text = transcript.text[:max_chars]
        if len(transcript.text) > max_chars:
            text += "\n\n[Transcript truncated...]"

        # Include morphological info if available
        morph_context = ""
        if morphological_info.get("available"):
            morph_context = f"""

MORPHOLOGICAL ANALYSIS:
- Total words: {morphological_info.get('word_count', 'N/A')}
- Part of speech distribution: {morphological_info.get('pos_distribution', {})}
"""

        user_prompt = f"""Analyze the following Japanese conversation transcript and provide detailed language learning feedback:

TRANSCRIPT:
{text}
{morph_context}
VIDEO DURATION: {transcript.duration:.1f} seconds

Please analyze this Japanese conversation in detail. Identify errors, explain grammar points, and provide feedback to help the speaker(s) improve their Japanese."""

        try:
            response = self._call_llm(self.SYSTEM_PROMPT, user_prompt)
            return self._parse_llm_response(response)
        except Exception as e:
            return JapaneseAnalysisResult(
                success=False,
                summary=f"Analysis failed: {str(e)}",
                details={"error": str(e)},
                recommendations=["Please check your API keys and try again"],
            )

    def _parse_llm_response(self, response: str) -> JapaneseAnalysisResult:
        """Parse the LLM response into a structured result."""
        try:
            # Extract JSON from response
            json_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", response)
            if json_match:
                json_str = json_match.group(1)
            else:
                json_str = response

            data = json.loads(json_str)

            # Parse conversation turns
            conversation_turns = []
            all_errors = []
            all_grammar = []
            all_vocabulary = []

            for turn_data in data.get("conversation_turns", []):
                errors = []
                for err in turn_data.get("errors", []):
                    try:
                        error = LanguageError(
                            category=ErrorCategory(err.get("category", "grammar").lower()),
                            original=err.get("original", ""),
                            correction=err.get("correction", ""),
                            explanation=err.get("explanation", ""),
                            severity=err.get("severity", "minor"),
                            timestamp=turn_data.get("timestamp", 0.0),
                        )
                        errors.append(error)
                        all_errors.append(error)
                    except (ValueError, KeyError):
                        continue

                grammar_points = []
                for gp in turn_data.get("grammar_points", []):
                    try:
                        grammar = GrammarPoint(
                            pattern=gp.get("pattern", ""),
                            name=gp.get("name", ""),
                            jlpt_level=JLPTLevel(gp.get("jlpt_level", "N5")),
                            usage_correct=gp.get("usage_correct", True),
                            explanation=gp.get("explanation", ""),
                            example_from_text=gp.get("example_from_text", ""),
                            correct_usage=gp.get("correct_usage", ""),
                        )
                        grammar_points.append(grammar)
                        all_grammar.append(grammar)
                    except (ValueError, KeyError):
                        continue

                vocabulary = []
                for voc in turn_data.get("vocabulary", []):
                    try:
                        vocab = VocabularyItem(
                            word=voc.get("word", ""),
                            reading=voc.get("reading", ""),
                            meaning=voc.get("meaning", ""),
                            jlpt_level=JLPTLevel(voc.get("jlpt_level", "N5")),
                            context=voc.get("context", ""),
                            usage_notes=voc.get("usage_notes", ""),
                            alternatives=voc.get("alternatives", []),
                        )
                        vocabulary.append(vocab)
                        all_vocabulary.append(vocab)
                    except (ValueError, KeyError):
                        continue

                turn = ConversationTurn(
                    speaker=turn_data.get("speaker", "Unknown"),
                    text=turn_data.get("text", ""),
                    translation=turn_data.get("translation", ""),
                    timestamp=turn_data.get("timestamp", 0.0),
                    errors=errors,
                    grammar_points=grammar_points,
                    vocabulary=vocabulary,
                    feedback=turn_data.get("feedback", ""),
                )
                conversation_turns.append(turn)

            # Parse estimated level
            try:
                estimated_level = JLPTLevel(data.get("estimated_level", "N5"))
            except ValueError:
                estimated_level = JLPTLevel.N5

            return JapaneseAnalysisResult(
                success=True,
                summary=data.get("summary", "Analysis complete"),
                details=data,
                recommendations=data.get("study_recommendations", []),
                conversation_turns=conversation_turns,
                all_errors=all_errors,
                grammar_summary=all_grammar,
                vocabulary_list=all_vocabulary,
                estimated_level=estimated_level,
                strengths=data.get("strengths", []),
                areas_to_improve=data.get("areas_to_improve", []),
                study_recommendations=data.get("study_recommendations", []),
            )

        except json.JSONDecodeError as e:
            return JapaneseAnalysisResult(
                success=False,
                summary="Failed to parse analysis response",
                details={"error": str(e), "raw_response": response[:500]},
                recommendations=["Try analyzing again or check the transcript content"],
            )

    def quick_check(self, text: str) -> list[LanguageError]:
        """
        Quick check for common Japanese errors without full LLM analysis.

        Uses pattern matching for rapid feedback.
        """
        errors = []

        # Common particle errors
        particle_patterns = [
            # は vs が confusion
            (r"私が(.{1,10})です", "私は{}です", "particle", "Use は for topic marker with です"),
            # に vs で confusion for locations
            (r"学校にします", "学校でします", "particle", "Use で for location of action"),
            # を with intransitive verbs
            (
                r"を歩く|を走る|を泳ぐ",
                "Remove を or change to appropriate particle",
                "particle",
                "These verbs don't take を",
            ),
        ]

        for pattern, correction, category, explanation in particle_patterns:
            if re.search(pattern, text):
                errors.append(
                    LanguageError(
                        category=ErrorCategory.PARTICLE,
                        original=pattern,
                        correction=correction,
                        explanation=explanation,
                        severity="moderate",
                    )
                )

        # Common formality mixing
        if "です" in text and "だ" in text:
            # Check if mixing in same sentence (rough heuristic)
            sentences = re.split(r"[。！？]", text)
            for sentence in sentences:
                if "です" in sentence and "だ" in sentence:
                    errors.append(
                        LanguageError(
                            category=ErrorCategory.FORMALITY,
                            original=sentence,
                            correction="Use consistent formality level",
                            explanation="Avoid mixing です/ます (polite) with だ/plain forms in the same sentence",
                            severity="minor",
                        )
                    )

        return errors

    def extract_vocabulary(self, text: str) -> list[dict]:
        """
        Extract vocabulary from text using morphological analysis.

        Returns list of unique content words with their readings.
        """
        tagger = self._get_morphological_analyzer()
        if tagger is None:
            return []

        vocabulary = {}
        try:
            for word in tagger(text):
                if word.surface and len(word.surface) > 1:
                    # Filter to content words (nouns, verbs, adjectives)
                    pos = str(word.pos) if hasattr(word, "pos") else ""
                    if any(p in pos for p in ["名詞", "動詞", "形容詞"]):
                        if word.surface not in vocabulary:
                            vocabulary[word.surface] = {
                                "word": word.surface,
                                "pos": pos,
                                "frequency": 1,
                            }
                        else:
                            vocabulary[word.surface]["frequency"] += 1
        except Exception:
            pass

        # Return sorted by frequency
        return sorted(vocabulary.values(), key=lambda x: x["frequency"], reverse=True)
