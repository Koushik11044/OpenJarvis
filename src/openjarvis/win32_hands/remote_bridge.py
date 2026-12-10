"""Opt-In Telegram Remote Phone Bridge for J.A.R.V.I.S. (text, voice notes & approval buttons)."""

from __future__ import annotations

import asyncio
import io
import logging
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

logger = logging.getLogger("jarvis.remote_bridge")


def decode_audio_to_wav_16k_mono(raw_bytes: bytes) -> bytes:
    """Decode OGG/Opus or arbitrary audio bytes into 16 kHz mono s16 PCM WAV in-process via PyAV."""
    if not raw_bytes:
        return b""
    try:
        import av

        out_pcm = bytearray()
        with av.open(io.BytesIO(raw_bytes), mode="r") as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if audio_streams:
                resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
                for frame in container.decode(audio_streams[0]):
                    for rf in resampler.resample(frame):
                        arr = rf.to_ndarray()
                        out_pcm.extend(arr.tobytes())
                for rf in resampler.resample(None):
                    arr = rf.to_ndarray()
                    out_pcm.extend(arr.tobytes())
        if out_pcm:
            wav_buf = io.BytesIO()
            with wave.open(wav_buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(bytes(out_pcm))
            return wav_buf.getvalue()
    except Exception as exc:
        logger.debug("PyAV audio decode fallback triggered: %s", exc)

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        try:
            with tempfile.TemporaryDirectory() as tmpd:
                src_path = Path(tmpd) / "voice.ogg"
                wav_path = Path(tmpd) / "voice.wav"
                src_path.write_bytes(raw_bytes)
                subprocess.run(
                    [
                        ffmpeg,
                        "-y",
                        "-i",
                        str(src_path),
                        "-ar",
                        "16000",
                        "-ac",
                        "1",
                        str(wav_path),
                    ],
                    capture_output=True,
                    timeout=15.0,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
                    check=False,
                )
                if wav_path.exists():
                    return wav_path.read_bytes()
        except Exception:
            pass
    return raw_bytes


class TelegramRemoteBridge:
    """Inert unless BOTH `TELEGRAM_BOT_TOKEN` and `TELEGRAM_ALLOWED_USER_ID` are set."""

    def __init__(
        self,
        config: Any,
        orchestrator: Any,
        bus: Any,
        *,
        stt: Any | None = None,
    ) -> None:
        self.config = config
        self.orchestrator = orchestrator
        self.bus = bus
        self.stt = stt
        self._app: Any | None = None
        self._running = False
        self._sub_attached = False

    @property
    def bot_token(self) -> str:
        return (getattr(self.config, "telegram_bot_token", "") or "").strip()

    @property
    def allowed_user_id(self) -> str:
        return (getattr(self.config, "telegram_allowed_user_id", "") or "").strip()

    def is_configured(self) -> bool:
        return bool(self.bot_token and self.allowed_user_id)

    def is_authorized(self, user_id: int | str | None) -> bool:
        expected = self.allowed_user_id
        if not expected or user_id is None:
            return False
        return str(user_id).strip() == expected

    @property
    def is_active(self) -> bool:
        return bool(self._running and self._app is not None)

    async def _on_bus_event(self, event: dict[str, Any]) -> None:
        if not self._running or self._app is None:
            return
        if event.get("type") != "approval_request":
            return
        aid = str(event.get("approval_id") or "")
        summary = str(
            event.get("summary") or event.get("tool_name") or "Action requires approval"
        )
        if not aid or not self.allowed_user_id:
            return
        try:
            from telegram import InlineKeyboardButton, InlineKeyboardMarkup

            kb = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton(
                            "✅ Approve", callback_data=f"approve:{aid}"
                        ),
                        InlineKeyboardButton("✖ Cancel", callback_data=f"deny:{aid}"),
                    ]
                ]
            )
            await self._app.bot.send_message(
                chat_id=int(self.allowed_user_id),
                text=f"⚠ Approval Required:\n{summary[:600]}",
                reply_markup=kb,
            )
        except Exception as exc:
            logger.debug("Telegram approval push skipped: %s", exc)

    async def _reply_chunked(self, message_obj: Any, text: str) -> None:
        clean = (text or "Done, Sir.").strip() or "Done, Sir."
        for i in range(0, len(clean), 3900):
            await message_obj.reply_text(clean[i : i + 3900])

    async def send_notification(self, title: str, message: str) -> bool:
        """Push a secret-scrubbed proactive alert to the paired Telegram user."""
        if not self._running or self._app is None or not self.allowed_user_id:
            return False
        try:
            from openjarvis.security.desktop_guard import DesktopSecurityGuard

            guard = DesktopSecurityGuard()
            clean_title = guard.scrub_outbound_text(
                str(title or "J.A.R.V.I.S. Alert")
            ).strip()
            clean_msg = guard.scrub_outbound_text(str(message or "")).strip()
            body = f"🔔 {clean_title}\n{clean_msg[:3500]}".strip()
            await self._app.bot.send_message(
                chat_id=int(self.allowed_user_id),
                text=body,
            )
            return True
        except Exception as exc:
            logger.debug("Telegram notification push skipped: %s", exc)
            return False

    async def start(self) -> bool:
        if not self.is_configured() or self._running:
            return False
        try:
            from telegram import Update
            from telegram.ext import (
                Application,
                CallbackQueryHandler,
                ContextTypes,
                MessageHandler,
                filters,
            )
        except Exception as exc:
            logger.debug("python-telegram-bot unavailable: %s", exc)
            return False

        app = Application.builder().token(self.bot_token).build()

        async def _handle_text(
            update: Update, context: ContextTypes.DEFAULT_TYPE
        ) -> None:
            user = update.effective_user
            if not user or not self.is_authorized(user.id) or not update.message:
                return
            txt = (update.message.text or "").strip()
            if not txt:
                return
            reply = await self.orchestrator.handle_user_input(
                txt,
                channel="telegram",
                session_id="telegram",
                speak_reply=False,
            )
            await self._reply_chunked(update.message, reply)

        async def _handle_voice(
            update: Update, context: ContextTypes.DEFAULT_TYPE
        ) -> None:
            user = update.effective_user
            if not user or not self.is_authorized(user.id) or not update.message:
                return
            voice_obj = update.message.voice or update.message.audio
            if voice_obj is None:
                return
            if self.stt is None:
                await update.message.reply_text(
                    "STT engine is unavailable offline, Sir."
                )
                return
            tg_file = await context.bot.get_file(voice_obj.file_id)
            with tempfile.TemporaryDirectory() as tmpd:
                ogg_path = Path(tmpd) / "voice.ogg"
                await tg_file.download_to_drive(custom_path=str(ogg_path))
                raw_bytes = await asyncio.to_thread(
                    decode_audio_to_wav_16k_mono, ogg_path.read_bytes()
                )
                transcript = await self.stt.transcribe_wav(raw_bytes)
            if not transcript.strip():
                await update.message.reply_text(
                    "Couldn't catch a clear voice command, Sir."
                )
                return
            reply = await self.orchestrator.handle_user_input(
                transcript,
                channel="telegram",
                session_id="telegram",
                speak_reply=False,
            )
            await self._reply_chunked(update.message, f'🗣 "{transcript}"\n\n{reply}')

        async def _handle_callback(
            update: Update, context: ContextTypes.DEFAULT_TYPE
        ) -> None:
            q = update.callback_query
            user = update.effective_user
            if q is None or not user or not self.is_authorized(user.id):
                return
            await q.answer()
            data = str(q.data or "")
            if data.startswith("approve:"):
                aid = data.split(":", 1)[1]
                await self.orchestrator.gate.resolve(aid, True)
                await q.edit_message_text("✅ Approved remotely, Sir.")
            elif data.startswith("deny:"):
                aid = data.split(":", 1)[1]
                await self.orchestrator.gate.resolve(aid, False)
                await q.edit_message_text("✖ Cancelled remotely, Sir.")

        app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, _handle_text))
        app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, _handle_voice))
        app.add_handler(CallbackQueryHandler(_handle_callback))

        await app.initialize()
        await app.start()
        if app.updater is not None:
            await app.updater.start_polling(drop_pending_updates=True)
        self._app = app
        self._running = True
        if not self._sub_attached and hasattr(self.bus, "subscribe"):
            self.bus.subscribe(self._on_bus_event)
            self._sub_attached = True
        logger.info(
            "Telegram Remote Phone Bridge active for user %s", self.allowed_user_id
        )
        return True

    async def stop(self) -> None:
        self._running = False
        app = self._app
        self._app = None
        if app is None:
            return
        try:
            if app.updater is not None and getattr(app.updater, "running", False):
                await app.updater.stop()
            await app.stop()
            await app.shutdown()
        except Exception as exc:
            logger.debug("Telegram bridge shutdown note: %s", exc)


__all__ = ["TelegramRemoteBridge", "decode_audio_to_wav_16k_mono"]
