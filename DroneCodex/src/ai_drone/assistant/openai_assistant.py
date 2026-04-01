from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import sounddevice as sd
import soundfile as sf
from openai import OpenAI


LOGGER = logging.getLogger(__name__)


ASSISTANT_PROMPT = """You are the onboard assistant for a small companion-computer drone.
Return strict JSON with these keys:
- action: one of CHAT, STATUS, FOLLOW_START, FOLLOW_STOP, HOLD, LAND, RTL
- spoken_reply: short response for the pilot
- reason: one short sentence

Rules:
- If the user asks to follow them, use FOLLOW_START.
- If the user asks to stop following but stay nearby, use HOLD.
- If the user asks to land, use LAND.
- If the user asks to return home, use RTL.
- If the user asks for status, use STATUS.
- If the user is just talking, use CHAT.
- Keep spoken_reply under 28 words.
Only return JSON.
"""


@dataclass
class AssistantDecision:
    action: str
    spoken_reply: str
    reason: str


class OpenAIAssistant:
    def __init__(
        self,
        api_key: str,
        model: str,
        tts_model: str,
        tts_voice: str,
        stt_model: str,
        output_path: str,
        input_device: str = "",
        output_device: str = "",
    ) -> None:
        self.client = OpenAI(api_key=api_key) if api_key else None
        self.model = model
        self.tts_model = tts_model
        self.tts_voice = tts_voice
        self.stt_model = stt_model
        self.output_path = Path(output_path)
        self.input_device = self._normalize_device(input_device)
        self.output_device = self._normalize_device(output_device)

    def available(self) -> bool:
        return self.client is not None

    def decide(self, user_text: str, drone_state_summary: str) -> AssistantDecision:
        if not self.client:
            return AssistantDecision(
                action="CHAT",
                spoken_reply="OpenAI is not configured yet.",
                reason="Missing API key.",
            )

        response = self.client.responses.create(
            model=self.model,
            input=[
                {
                    "role": "system",
                    "content": ASSISTANT_PROMPT,
                },
                {
                    "role": "user",
                    "content": f"Drone state: {drone_state_summary}\nPilot: {user_text}",
                },
            ],
        )
        text = getattr(response, "output_text", "").strip()
        data = json.loads(text)
        return AssistantDecision(
            action=data.get("action", "CHAT"),
            spoken_reply=data.get("spoken_reply", "Okay."),
            reason=data.get("reason", ""),
        )

    def transcribe_file(self, file_path: str) -> str:
        if not self.client:
            raise RuntimeError("OpenAI is not configured")
        with open(file_path, "rb") as audio_file:
            transcript = self.client.audio.transcriptions.create(
                model=self.stt_model,
                file=audio_file,
            )
        return transcript.text.strip()

    def record_and_transcribe(self, seconds: int, sample_rate: int) -> str:
        temp_path = self.output_path.with_name("pilot_command.wav")
        LOGGER.info("Recording %.1f seconds of audio", seconds)
        audio = sd.rec(
            int(seconds * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
            device=self.input_device,
        )
        sd.wait()
        sf.write(temp_path, audio, sample_rate)
        return self.transcribe_file(str(temp_path))

    def speak(self, text: str) -> Path:
        if not self.client:
            raise RuntimeError("OpenAI is not configured")

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.client.audio.speech.with_streaming_response.create(
            model=self.tts_model,
            voice=self.tts_voice,
            input=text,
            instructions="Speak like a calm, concise field assistant.",
            response_format="wav",
        ) as response:
            response.stream_to_file(self.output_path)

        audio, sample_rate = sf.read(str(self.output_path), dtype="float32", always_2d=True)
        sd.play(audio, samplerate=sample_rate, device=self.output_device)
        sd.wait()
        return self.output_path

    @staticmethod
    def list_audio_devices() -> list[str]:
        devices = sd.query_devices()
        summaries = []
        for index, device in enumerate(devices):
            summaries.append(
                f"{index}: {device['name']} | in={device['max_input_channels']} out={device['max_output_channels']}"
            )
        return summaries

    @staticmethod
    def _normalize_device(value: str):
        stripped = value.strip()
        if not stripped:
            return None
        if stripped.isdigit():
            return int(stripped)
        return stripped
