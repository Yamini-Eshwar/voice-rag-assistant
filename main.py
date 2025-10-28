import asyncio
import os
import traceback
import numpy as np
import sounddevice as sd
import logging
from dotenv import load_dotenv

from agents.voice import AudioInput, VoicePipeline
from agents.voice.pipeline_config import VoicePipelineConfig
from agents.voice.model import TTSModelSettings, STTModelSettings

from my_workflow import MyWorkflow

# Constants
SAMPLE_RATE= 24000
CHANNELS = 1
RECORD_SECONDS = 5
VOICE_NAME = "alloy"

# Load environment variables
load_dotenv()
if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY is missing - add it to your .env")

# Quiet noisy SDK/network logs (show only warnings and above)
for _name in (
    "openai",
    "openai._base_client",
    "httpx",
    "httpcore",
):
    logging.getLogger(_name).setLevel(logging.WARNING)
logging.getLogger().setLevel(logging.WARNING)

# Function to record audio
def record_audio() -> np.ndarray:
    print(f"[MIC] Speak now.. ({RECORD_SECONDS}S)")
    recording = sd.rec(int(RECORD_SECONDS * SAMPLE_RATE),
                        samplerate=SAMPLE_RATE,
                        channels=CHANNELS,
                        dtype=np.int16)
    sd.wait()
    return recording.flatten()

# Main asynchronous function
async def main():
    # Ensure output device is set (optional but helps on Windows)
    try:
        sd.default.device = (None, sd.query_devices(kind='output')['index'])
    except Exception:
        pass
    pipeline = VoicePipeline(
        workflow=MyWorkflow(on_start=lambda t: print(f"[STT] {t!r}")),
        stt_model="whisper-1", 
        tts_model="tts-1",
        config=VoicePipelineConfig(
            stt_settings=STTModelSettings(
                turn_detection={"type": "webrtc", "silence_timeout_ms": 600}
            ),
        )
    )

    player = sd.OutputStream(samplerate=SAMPLE_RATE,
                             channels=CHANNELS,
                             dtype='float32')

    player.start()

    try:
        while True:
            # Record user input 
            audio_data = record_audio()
            audio_input = AudioInput(buffer=audio_data)

            # Run the pipeline
            result = await pipeline.run(audio_input)

            # Stream and play the response
            wrote_any = False
            async for event in result.stream():
                if event.type == "voice_stream_event_audio":
                    chunk = event.data
                    if isinstance(chunk, (bytes, bytearray)):
                        # Decode 16-bit PCM bytes to float32 [-1, 1]
                        chunk = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
                    elif isinstance(chunk, np.ndarray):
                        if chunk.dtype == np.int16:
                            chunk = chunk.astype(np.float32) / 32768.0
                        elif chunk.dtype != np.float32:
                            chunk = chunk.astype(np.float32)
                    # Ensure shape matches channels
                    if chunk.ndim == 1 and CHANNELS > 1:
                        chunk = np.repeat(chunk[:, None], CHANNELS, axis=1)
                    if chunk.ndim == 2 and chunk.shape[1] != CHANNELS:
                        # Downmix to mono
                        chunk = chunk.mean(axis=1).astype(np.float32)
                        if CHANNELS > 1:
                            chunk = np.repeat(chunk[:, None], CHANNELS, axis=1)
                    player.write(chunk)
                    wrote_any = True
                elif event.type == "voice_stream_event_text":
                    # Print assistant text content only
                    try:
                        print(f"Assistant: {event.data}")
                    except Exception:
                        pass
                elif event.type == "voice_stream_event_error":
                    print(f"[ERROR] {event.code}: {event.message}")
            # If stream yielded but nothing was written (edge cases), fallback play last buffer
            if not wrote_any:
                # Attempt to fetch any buffered final audio
                try:
                    final = await result.final_audio()
                    if isinstance(final, (bytes, bytearray)):
                        final_arr = np.frombuffer(final, dtype=np.int16).astype(np.float32) / 32768.0
                        sd.play(final_arr, SAMPLE_RATE); sd.wait()
                except Exception:
                    pass
    except KeyboardInterrupt:
        print("⏹ Stopped by user.")
    except Exception as exc:
        print("‼️ Fatal error:", exc)
        traceback.print_exc()
    finally:
        player.stop(); player.close()

if __name__== "__main__":
    asyncio.run(main())
