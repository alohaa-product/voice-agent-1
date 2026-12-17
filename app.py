import os
import json
import audioop
import asyncio
import subprocess
import numpy as np
import edge_tts
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from anthropic import AsyncAnthropic
from faster_whisper import WhisperModel

load_dotenv()

app = FastAPI()

# Replace "abc" in .env locally or in Railway Variables
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "abc")
claude = AsyncAnthropic(api_key=ANTHROPIC_API_KEY)
CLAUDE_MODEL = "claude-haiku-4-5-20251001"

print("Loading local Whisper STT model...")
stt_model = WhisperModel("tiny.en", device="cpu", compute_type="int8")

SYSTEM_PROMPT = (
    "You are a helpful, concise voice assistant on a phone call. "
    "Keep every response under 2 short sentences. Never use markdown, bullet points, or emojis."
)


@app.get("/")
async def health():
    return {"status": "Alohaa Claude Voice Bot running", "model": CLAUDE_MODEL}


def transcribe_mulaw(mulaw_bytes: bytes) -> str:
    """Converts 8kHz mulaw binary phone audio to 16kHz PCM and transcribes locally."""
    pcm_8k = audioop.ulaw2lin(mulaw_bytes, 2)
    pcm_16k, _ = audioop.ratecv(pcm_8k, 2, 1, 8000, 16000, None)
    audio_np = np.frombuffer(pcm_16k, dtype=np.int16).astype(np.float32) / 32768.0
    segments, _ = stt_model.transcribe(audio_np, beam_size=1, language="en")
    return " ".join([seg.text for seg in segments]).strip()


async def text_to_mulaw_bytes(text: str) -> bytes:
    """Generates speech via Edge-TTS and converts to raw 8kHz mulaw bytes."""
    communicate = edge_tts.Communicate(text, "en-US-AriaNeural")
    mp3_bytes = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            mp3_bytes.extend(chunk["data"])

    process = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-i", "pipe:0",
        "-ar", "8000",
        "-ac", "1",
        "-f", "mulaw",
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    mulaw_out, _ = await process.communicate(input=bytes(mp3_bytes))
    return mulaw_out


async def send_mulaw_in_frames(ws: WebSocket, mulaw_bytes: bytes, frame_size: int = 160):
    """Sends raw mulaw audio in 160-byte (20ms at 8kHz) binary WebSocket frames."""
    for i in range(0, len(mulaw_bytes), frame_size):
        frame = mulaw_bytes[i : i + frame_size]
        if frame:
            await ws.send_bytes(frame)
            await asyncio.sleep(0.02)


@app.websocket("/media")
async def alohaa_media_stream(websocket: WebSocket):
    await websocket.accept()
    print("Alohaa connected to /media")

    call_id = None
    chat_history = []
    audio_buffer = bytearray()
    silence_chunks = 0

    try:
        while True:
            message = await websocket.receive()

            if message["type"] == "websocket.disconnect":
                break

            # 1. Raw binary audio frame from Alohaa (when data_format="binary")
            if "bytes" in message and message["bytes"] is not None:
                chunk = message["bytes"]
                pcm_chunk = audioop.ulaw2lin(chunk, 2)
                rms = audioop.rms(pcm_chunk, 2)

                if rms > 400:
                    audio_buffer.extend(chunk)
                    silence_chunks = 0
                elif len(audio_buffer) > 0:
                    audio_buffer.extend(chunk)
                    silence_chunks += 1

                    # ~0.8s of silence (40 frames x 20ms) triggers response
                    if silence_chunks >= 40:
                        phrase_bytes = bytes(audio_buffer)
                        audio_buffer.clear()
                        silence_chunks = 0

                        if len(phrase_bytes) < 4000:
                            continue

                        transcript = await asyncio.to_thread(transcribe_mulaw, phrase_bytes)
                        if not transcript:
                            continue

                        print(f"Caller: {transcript}")
                        chat_history.append({"role": "user", "content": transcript})

                        # Optional interrupt signal before speaking
                        if call_id:
                            await websocket.send_json({"event": "interrupt", "callId": call_id})

                        response = await claude.messages.create(
                            model=CLAUDE_MODEL,
                            max_tokens=150,
                            system=SYSTEM_PROMPT,
                            messages=chat_history,
                        )
                        reply = response.content[0].text
                        print(f"Claude: {reply}")
                        chat_history.append({"role": "assistant", "content": reply})

                        mulaw_audio = await text_to_mulaw_bytes(reply)
                        if mulaw_audio:
                            await send_mulaw_in_frames(websocket, mulaw_audio)

            # 2. JSON control frame from Alohaa
            elif "text" in message and message["text"] is not None:
                data = json.loads(message["text"])
                event = data.get("event")

                if event == "connected":
                    call_id = data.get("callId")
                    print(f"Call registered: {call_id} | Mobile: {data.get('mobileNo')}")
                    # Confirm registration (required within 10 seconds)
                    await websocket.send_json({"event": "connected"})
                    # Emit pickup once bot is ready (for incoming calls)
                    if call_id:
                        await websocket.send_json({"event": "pickup", "callId": call_id})

                elif event == "start":
                    call_id = data.get("callId", call_id)
                    print(f"Call started: {call_id}")

                elif event == "dtmf":
                    print(f"DTMF key pressed: {data.get('dtmfKey')}")

    except WebSocketDisconnect:
        print(f"Alohaa disconnected (callId={call_id})")
    except Exception as e:
        print(f"WebSocket error: {e}")