"""
tick_stream.py
The tick recorder's OWN Upstox market-data connection (Market Data Feed V3,
"full" mode). Entirely separate from the bot's feed: its own socket, its own
stock list, no history calls, nothing shared with trading.

Upstox allows 2 connections per user and 1,500 full-mode instruments combined,
so this uses the second connection and counts against the shared key budget —
tick_recorder.limits() accounts for both before it lets a stock be added.

Contract: `ingest(message, key_to_symbol)` is called on the SDK's thread for
every raw message and must not block (the recorder just queues it).
"""
from __future__ import annotations

from typing import Callable


class UpstoxTickStream:
    def __init__(self, token: str, ingest: Callable) -> None:
        self.token = token
        self.ingest = ingest
        self.connected = False
        self.error = ""
        self._streamer = None
        self._map: dict[str, str] = {}

    def start(self, key_to_symbol: dict[str, str]) -> None:
        """Open the socket subscribed to these instrument keys. Non-blocking:
        the SDK connects on its own thread, so `connected` flips on `open`."""
        import upstox_client  # type: ignore

        self._map = dict(key_to_symbol)
        cfg = upstox_client.Configuration()
        cfg.access_token = self.token
        s = upstox_client.MarketDataStreamerV3(
            upstox_client.ApiClient(cfg),
            instrumentKeys=list(self._map), mode="full")
        s.auto_reconnect(True, 5, 60)
        s.on("open", self._on_open)
        s.on("message", self._on_message)
        s.on("error", self._on_error)
        s.on("close", self._on_close)
        self._streamer = s
        s.connect()

    def update(self, key_to_symbol: dict[str, str]) -> None:
        """Change the subscription without reconnecting."""
        old, new = set(self._map), set(key_to_symbol)
        self._map = dict(key_to_symbol)           # map first: new ticks resolve
        s = self._streamer
        if s is None:
            return
        # The SDK re-subscribes from this set after a reconnect.
        s.subscriptions["full"] = set(new)
        if not self.connected:
            return
        removed, added = list(old - new), list(new - old)
        if removed:
            s.unsubscribe(removed)
        if added:
            s.subscribe(added, "full")

    def stop(self) -> None:
        s, self._streamer = self._streamer, None
        self.connected = False
        if s is None:
            return
        try:
            s.auto_reconnect(False)
        except Exception:
            pass
        try:
            s.disconnect()
        except Exception:
            pass

    # -- SDK events (run on its thread) ------------------------------------- #
    def _on_open(self, *a) -> None:
        self.connected = True
        self.error = ""

    def _on_close(self, *a) -> None:
        self.connected = False

    def _on_error(self, err=None, *a) -> None:
        self.error = str(err)[:300] if err is not None else "connection error"

    def _on_message(self, message) -> None:
        self.ingest(message, self._map)
