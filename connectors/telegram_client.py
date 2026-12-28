"""Telegram Bot API connector for digest delivery and inline approval callbacks."""

from __future__ import annotations

import time
from typing import Any

import httpx

TELEGRAM_MAX_MESSAGE_LEN = 4000


class TelegramClient:
    """HTTP wrapper around the Telegram Bot API with inline-button approval support."""

    def __init__(self, bot_token: str, chat_id: str, timeout: float = 15.0) -> None:
        self.bot_token = bot_token.strip()
        self.chat_id = chat_id.strip()
        self.timeout = timeout
        self._base_url = f"https://api.telegram.org/bot{self.bot_token}"

    @property
    def is_configured(self) -> bool:
        """Return True when both credentials are present."""
        return bool(self.bot_token and self.chat_id)

    def send_message(self, text: str, parse_mode: str | None = None) -> bool:
        """Send a message to the configured Telegram chat, chunking if oversized.

        Returns True on success, or False when credentials are missing.
        Raises httpx.HTTPStatusError on API failures.
        """
        if not self.is_configured:
            return False

        chunks = [
            text[i : i + TELEGRAM_MAX_MESSAGE_LEN]
            for i in range(0, len(text), TELEGRAM_MAX_MESSAGE_LEN)
        ] or [text]

        with httpx.Client(timeout=self.timeout) as client:
            for chunk in chunks:
                payload: dict[str, Any] = {
                    "chat_id": self.chat_id,
                    "text": chunk,
                    "disable_web_page_preview": True,
                }
                if parse_mode:
                    payload["parse_mode"] = parse_mode

                response = client.post(f"{self._base_url}/sendMessage", json=payload)
                response.raise_for_status()
        return True

    def request_approval(
        self,
        run_id: str,
        prompt_text: str,
        timeout_seconds: int = 300,
        poll_interval: float = 2.0,
    ) -> bool | None:
        """Send an inline Approve/Reject prompt and wait for the user's tap.

        Returns True if approved, False if rejected, or None on timeout/unconfigured.
        """
        if not self.is_configured:
            return None

        approve_data = f"approve:{run_id}"
        reject_data = f"reject:{run_id}"
        reply_markup = {
            "inline_keyboard": [
                [
                    {"text": "Approve Trash", "callback_data": approve_data},
                    {"text": "Reject", "callback_data": reject_data},
                ]
            ]
        }

        with httpx.Client(timeout=self.timeout) as client:
            # Flush stale updates before starting the poll loop.
            offset = 0
            init_resp = client.get(f"{self._base_url}/getUpdates", params={"timeout": 0})
            if init_resp.is_success:
                updates = init_resp.json().get("result", [])
                if updates:
                    offset = updates[-1]["update_id"] + 1

            send_resp = client.post(
                f"{self._base_url}/sendMessage",
                json={
                    "chat_id": self.chat_id,
                    "text": prompt_text[:TELEGRAM_MAX_MESSAGE_LEN],
                    "reply_markup": reply_markup,
                    "disable_web_page_preview": True,
                },
            )
            send_resp.raise_for_status()

            deadline = time.monotonic() + timeout_seconds
            while time.monotonic() < deadline:
                poll_resp = client.get(
                    f"{self._base_url}/getUpdates",
                    params={"offset": offset, "timeout": 10},
                )
                if poll_resp.is_success:
                    for update in poll_resp.json().get("result", []):
                        offset = update["update_id"] + 1
                        callback = update.get("callback_query")
                        if not callback:
                            continue
                        data = callback.get("data", "")
                        callback_id = callback.get("id")
                        if data not in {approve_data, reject_data}:
                            continue
                        approved = data == approve_data
                        if callback_id:
                            client.post(
                                f"{self._base_url}/answerCallbackQuery",
                                json={
                                    "callback_query_id": callback_id,
                                    "text": "Approved." if approved else "Rejected.",
                                },
                            )
                        return approved
                time.sleep(poll_interval)
        return None
