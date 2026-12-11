"""When the agent last spoke, so the call does not stack a hold phrase on top of what it just said."""

import time

from pipecat.frames.frames import BotStartedSpeakingFrame, BotStoppedSpeakingFrame
from pipecat.observers.base_observer import BaseObserver, FramePushed

# A hold phrase within this many seconds after the agent stopped speaking sounds like it never stops
RECENT_SPEECH_SECS = 3.0


class BotSpeech:
    """Whether the agent is speaking and when it last stopped."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self.speaking = False
        self.stopped_at: float | None = None

    def started(self) -> None:
        self.speaking = True

    def stopped(self) -> None:
        self.speaking = False
        self.stopped_at = self._clock()

    def spoke_recently(self, seconds: float = RECENT_SPEECH_SECS) -> bool:
        if self.speaking:
            return True
        return self.stopped_at is not None and self._clock() - self.stopped_at < seconds


class BotSpeechObserver(BaseObserver):
    """Feeds the output transport's bot speaking frames into a ``BotSpeech``."""

    def __init__(self, speech: BotSpeech, **kwargs):
        super().__init__(observe_every_push=False, **kwargs)
        self._speech = speech

    async def on_push_frame(self, data: FramePushed):
        if isinstance(data.frame, BotStartedSpeakingFrame):
            self._speech.started()
        elif isinstance(data.frame, BotStoppedSpeakingFrame):
            self._speech.stopped()
