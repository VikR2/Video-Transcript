"""Base analyzer class for transcript analysis."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Any

from ..core.config import Settings, get_settings
from ..core.transcriber import TranscriptResult


@dataclass
class AnalysisResult:
    """Base class for analysis results."""

    success: bool
    summary: str
    details: dict[str, Any]
    recommendations: list[str]

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "summary": self.summary,
            "details": self.details,
            "recommendations": self.recommendations,
        }


class BaseAnalyzer(ABC):
    """Base class for transcript analyzers."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()

    @abstractmethod
    def analyze(self, transcript: TranscriptResult) -> AnalysisResult:
        """
        Analyze a transcript.

        Args:
            transcript: The transcript to analyze

        Returns:
            AnalysisResult with findings
        """
        pass

    def _get_llm_client(self):
        """Get the configured LLM client."""
        if self.settings.analysis_provider == "anthropic":
            from anthropic import Anthropic

            return Anthropic(api_key=self.settings.anthropic_api_key)
        else:
            from openai import OpenAI

            return OpenAI(api_key=self.settings.openai_api_key)

    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        """
        Call the configured LLM for analysis.

        Args:
            system_prompt: System message for context
            user_prompt: User message with the actual request

        Returns:
            LLM response text
        """
        if self.settings.analysis_provider == "anthropic":
            from anthropic import Anthropic

            client = Anthropic(api_key=self.settings.anthropic_api_key)
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=4096,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return response.content[0].text
        else:
            from openai import OpenAI

            client = OpenAI(api_key=self.settings.openai_api_key)
            response = client.chat.completions.create(
                model="gpt-4-turbo-preview",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=4096,
            )
            return response.choices[0].message.content
