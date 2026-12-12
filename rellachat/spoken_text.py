"""What the agent's voice actually says, apart from what the model wrote.

Applied only to the text sent to the TTS (a TTS text transform): the transcript and the model's
context keep the text as the model wrote it.

* :func:`say_times` reads clock times in words. ElevenLabs reads "10:00 a. m." letter by letter
  ("a punto eme"); it says "las diez de la mañana" right.
* :class:`SpokenTextGate` drops the text the model wrote in the same reply as a tool call, before
  it (narration such as "déjame revisar horarios"). ``BargeInRealtimeLLMService`` decides what to
  drop; the TTS asks the gate for each sentence it is about to speak.
"""

import re
from collections.abc import Awaitable, Callable

_UNITS = (
    "cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince "
    "dieciséis diecisiete dieciocho diecinueve veinte veintiuno veintidós veintitrés veinticuatro "
    "veinticinco veintiséis veintisiete veintiocho veintinueve"
).split()
_TENS = {3: "treinta", 4: "cuarenta", 5: "cincuenta"}
_HOURS = (
    "doce una dos tres cuatro cinco seis siete ocho nueve diez once doce".split()
)  # index = hour on a 12-hour clock, 0 and 12 both "doce"

# "10:00 a. m.", "3:30 p.m.", "10 am", "15:00", with an optional "la"/"las" before it. Minutes
# are two digits, so "2:1" (a score) is not a time; a bare number needs a. m. / p. m.
_TIME = re.compile(
    r"(?<![\w:])(?P<article>\b[Ll][Aa][Ss]?\s+)?"
    r"(?P<hour>[01]?\d|2[0-3])"
    r"(?::(?P<minute>[0-5]\d))?"
    r"(?:\s*(?P<meridiem>[AaPp])\.?\s?[Mm]\b\.?)?"
    r"(?![\w:])"
)


def _minutes(minute: int) -> str:
    if minute == 0:
        return ""
    if minute == 15:
        return " y cuarto"
    if minute == 30:
        return " y media"
    if minute < 30:
        return f" y {_UNITS[minute]}"
    tens, units = divmod(minute, 10)
    return f" y {_TENS[tens]}" + (f" y {_UNITS[units]}" if units else "")


def _day_part(hour24: int) -> str:
    if hour24 == 0:
        return " de la noche"
    if hour24 < 6:
        return " de la madrugada"
    if hour24 < 12:
        return " de la mañana"
    if hour24 == 12:
        return " del mediodía"
    if hour24 < 19:
        return " de la tarde"
    return " de la noche"


def _say_time(match: re.Match) -> str:
    minute_text, meridiem = match.group("minute"), match.group("meridiem")
    if minute_text is None and meridiem is None:
        return match.group(0)
    hour, minute = int(match.group("hour")), int(minute_text or 0)
    if meridiem is not None:
        if not 1 <= hour <= 12:
            return match.group(0)
        hour24 = hour % 12 + (12 if meridiem.lower() == "p" else 0)
        part = _day_part(hour24)
    else:
        hour24 = hour
        # "9:00" alone could be morning or night: say the hour, not the part of the day
        part = _day_part(hour24) if hour24 == 0 or hour24 >= 12 else ""
    hour12 = hour24 % 12
    article = "la" if hour12 == 1 else "las"
    written = match.group("article")
    if written and written[0].isupper():
        article = article.capitalize()
    return f"{article} {_HOURS[hour12]}{_minutes(minute)}{part}"


def say_times(text: str) -> str:
    """Rewrite clock times in Spanish text as they are said aloud."""
    return _TIME.sub(_say_time, text)


class SpokenTextGate:
    """Text the model wrote that the voice must not say, each piece dropped once."""

    # Pieces kept at most: a stale one (its reply was never spoken) must not linger forever
    MAX_PIECES = 4

    def __init__(self):
        self._pieces: list[str] = []

    def drop(self, text: str) -> None:
        """Keep ``text`` from being spoken, the next time the voice is about to say it."""
        text = text.strip()
        if text:
            self._pieces = [*self._pieces, text][-self.MAX_PIECES :]

    def clear(self) -> None:
        """Forget everything to drop: an interruption threw that text away already."""
        self._pieces = []

    def should_drop(self, sentence: str) -> bool:
        """Whether the voice must skip ``sentence``; a match is used up."""
        sentence = sentence.strip()
        if not sentence:
            return False
        for index, piece in enumerate(self._pieces):
            at = piece.find(sentence)
            if at < 0:
                continue
            rest = (piece[:at] + piece[at + len(sentence) :]).strip()
            if rest:
                self._pieces[index] = rest
            else:
                del self._pieces[index]
            return True
        return False


TextTransform = Callable[[str, str], Awaitable[str]]


def spoken_text_transform(gate: SpokenTextGate | None = None) -> TextTransform:
    """The TTS text transform: drop gated text, then say times in words."""

    async def transform(text: str, _text_type: str) -> str:
        if gate is not None and gate.should_drop(text):
            return ""
        return say_times(text)

    transform.gate = gate  # type: ignore[attr-defined]
    return transform
