import time
from dataclasses import dataclass, field


@dataclass
class TurnTiming:
    turn: int
    marks: dict[str, float] = field(default_factory=dict)

    def mark(self, name: str) -> None:
        self.marks.setdefault(name, time.perf_counter())

    def _delta(self, a: str, b: str) -> float | None:
        if a in self.marks and b in self.marks:
            return round((self.marks[b] - self.marks[a]) * 1000, 1)
        return None

    def summary(self) -> dict:
        return {
            "turn": self.turn,
            "eot_detect_ms": self._delta("speech_end", "eot"),
            "stt_ms": self._delta("stt_start", "stt_done"),
            "stt_overlap_ms": self._delta("stt_start", "eot"),
            "llm_first_token_ms": self._delta("llm_start", "llm_first_token"),
            "llm_total_ms": self._delta("llm_start", "llm_done"),
            "tts_first_audio_ms": self._delta("tts_start", "tts_first_audio"),
            "speech_end_to_first_audio_ms": self._delta("speech_end", "first_audio_sent"),
            "eot_to_first_audio_ms": self._delta("eot", "first_audio_sent"),
        }
