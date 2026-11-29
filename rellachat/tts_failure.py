"""When the TTS stops working the agent goes mute: tell those errors apart from passing hiccups.

The incident this guards against: Cartesia answered every utterance with ``quota_exceeded``
(402, out of credits). The LLM kept replying in text, nothing was spoken, and after a few silent
contexts Pipecat marked the TTS unusable while the call stayed open in silence until the caller
hung up. ``classify_tts_error`` reads the ``ErrorFrame``s the pipeline worker reports
(``on_pipeline_error``) and says which ones leave the call without a voice, so ``VoiceCall`` can
end it and report why.

Fatal, for the TTS processor only:

* a quota error (``ErrorCategory.QUOTA``, ``quota_exceeded``, HTTP 402, "out of credits");
* rejected credentials (``AUTHENTICATION`` / ``AUTHORIZATION``, HTTP 401/403);
* any error after which the processor is no longer usable (e.g. several silent contexts in a row).

A single silent context, a rate limit or a server blip is not fatal: the next utterance may speak.
"""

import re
from dataclasses import dataclass
from typing import Any

from pipecat.frames.frames import ErrorFrame
from pipecat.utils.errors import ErrorCategory

# ``end_reason`` values reported to the API on ``ended``
TTS_QUOTA_EXCEEDED = "tts_quota_exceeded"
TTS_FAILED = "tts_failed"

# Characters of the provider's error kept in ``end_detail`` (the API stores up to 500)
DETAIL_MAX_CHARS = 300

# ElevenLabs closes its websocket with 1008 and ``quota_exceeded`` or "This request exceeds your
# quota ..." as the reason, and ``invalid_api_key`` / "Invalid API key" for rejected keys.
_QUOTA_PATTERN = re.compile(
    r"quota_exceeded|quota exceeded|exceeds your quota|out of credits"
    r"|insufficient (credits|quota)|\b402\b",
    re.IGNORECASE,
)
_AUTH_PATTERN = re.compile(
    r"\b40[13]\b|unauthorized|forbidden|invalid[ _]api[ _]key", re.IGNORECASE
)
_AUTH_CATEGORIES = frozenset({ErrorCategory.AUTHENTICATION, ErrorCategory.AUTHORIZATION})


@dataclass(frozen=True)
class TtsFailure:
    """Why the call lost its voice: an ``end_reason`` and a short provider detail."""

    reason: str
    detail: str


def _detail(provider: str, error: str) -> str:
    text = " ".join(str(error or "").split())
    return f"{provider}: {text}"[:DETAIL_MAX_CHARS]


def classify_tts_error(frame: ErrorFrame, tts: Any, provider: str) -> TtsFailure | None:
    """The failure ``frame`` means for the call's TTS, or None when the TTS may still speak.

    Args:
        frame: An error the pipeline worker reported.
        tts: The call's TTS processor; errors from any other processor are ignored.
        provider: The TTS provider's name (``cartesia``, ``elevenlabs``), for the detail.
    """
    if tts is None or frame.processor is not tts:
        return None
    text = str(frame.error or "")
    if frame.category is ErrorCategory.QUOTA or _QUOTA_PATTERN.search(text):
        return TtsFailure(TTS_QUOTA_EXCEEDED, _detail(provider, text))
    if frame.category in _AUTH_CATEGORIES or _AUTH_PATTERN.search(text):
        return TtsFailure(TTS_FAILED, _detail(provider, text))
    if not getattr(frame.processor, "is_usable", True):
        return TtsFailure(TTS_FAILED, _detail(provider, text))
    return None
