"""Access codes for the job API: making them, storing only a slow hash, checking them, and slowing down guessing.

Author: Sidhaarth Shree

A code is a long random string (64 letters and digits by default, at least 32 characters when a person picks their
own). The server stores only `name:scrypt$N$r$p$salt$hash`, so a copied access file does not reveal any code and is
slow to attack even for a code a person chose. Older `name:<sha256 hex>` lines are still read.

Checking a code costs one scrypt run per stored code (about 0.1 s), so wrong codes are rate limited: after
MAX_FAILS wrong codes from one address within WINDOW_S seconds that address gets 429 for LOCK_S seconds, and after
MAX_GLOBAL_FAILS wrong codes from anywhere every new code waits. A code that was accepted once is remembered in
memory (as its SHA-256), so polling does not run scrypt again and is never slowed by someone else's guessing.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import string
import threading
import time
from collections import deque
from typing import Deque, Dict, Optional

ALPHABET = string.ascii_letters + string.digits
DEFAULT_LENGTH = 64          # about 381 bits of randomness
MIN_LENGTH = 32              # a code a person types in themselves
MAX_LENGTH = 256             # longer codes are refused before any hashing
SCRYPT_N, SCRYPT_R, SCRYPT_P = 2 ** 15, 8, 1
_MAXMEM = 256 * 1024 * 1024

MAX_FAILS, WINDOW_S, LOCK_S = 5, 900, 900
MAX_GLOBAL_FAILS = 100


class TooManyAttempts(Exception):
    """Too many wrong codes; the caller should answer 429."""


def new_code(length: int = DEFAULT_LENGTH) -> str:
    return "".join(secrets.choice(ALPHABET) for _ in range(max(MIN_LENGTH, length)))


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def hash_code(code: str) -> str:
    """The stored form of a code: scrypt with a random salt."""
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(code.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, maxmem=_MAXMEM, dklen=32)
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${_b64(salt)}${_b64(dk)}"


def valid_stored(stored: str) -> bool:
    if stored.startswith("scrypt$"):
        parts = stored.split("$")
        try:
            n, r, p = int(parts[1]), int(parts[2]), int(parts[3])
            return len(parts) == 6 and 2 <= n <= 2 ** 20 and n & (n - 1) == 0 and 1 <= r <= 32 and 1 <= p <= 4 \
                and len(_unb64(parts[4])) >= 16 and len(_unb64(parts[5])) == 32
        except (ValueError, IndexError):
            return False
    return len(stored) == 64 and all(c in "0123456789abcdef" for c in stored)


def matches(code: str, stored: str) -> bool:
    if stored.startswith("scrypt$"):
        _, n, r, p, salt, want = stored.split("$")
        got = hashlib.scrypt(code.encode(), salt=_unb64(salt), n=int(n), r=int(r), p=int(p), maxmem=_MAXMEM,
                             dklen=32)
        return hmac.compare_digest(got, _unb64(want))
    return hmac.compare_digest(hashlib.sha256(code.encode()).hexdigest(), stored)


class Gate:
    """Checks codes against the stored hashes ({stored: name}) and limits guessing."""

    def __init__(self, access: Dict[str, str], clock=time.monotonic):
        self.access = dict(access)
        self.clock = clock
        self._known: Dict[str, str] = {}           # sha256 of an accepted code -> name (memory only)
        self._fails: Dict[str, Deque[float]] = {}
        self._locked: Dict[str, float] = {}
        self._global: Deque[float] = deque()
        self._lock = threading.Lock()

    def _blocked(self, client: str, now: float) -> bool:
        if self._locked.get(client, 0) > now:
            return True
        while self._global and self._global[0] < now - WINDOW_S:
            self._global.popleft()
        return len(self._global) >= MAX_GLOBAL_FAILS

    def _fail(self, client: str, now: float) -> None:
        q = self._fails.setdefault(client, deque())
        while q and q[0] < now - WINDOW_S:
            q.popleft()
        q.append(now)
        self._global.append(now)
        if len(q) >= MAX_FAILS:
            self._locked[client] = now + LOCK_S
            q.clear()
        if len(self._fails) > 10000:  # forget old addresses so memory stays small
            self._fails = {k: v for k, v in self._fails.items() if v and v[-1] > now - WINDOW_S}
            self._locked = {k: t for k, t in self._locked.items() if t > now}

    def check(self, code: Optional[str], client: str) -> Optional[str]:
        """The name behind the code, or None when it is wrong. Raises TooManyAttempts when the caller must wait."""
        code = (code or "").strip()
        if not code:
            return None
        key = hashlib.sha256(code.encode()).hexdigest()
        with self._lock:
            name = self._known.get(key)
            if name is not None:
                return name
            now = self.clock()
            if self._blocked(client, now):
                raise TooManyAttempts()
        found = None
        if len(code) <= MAX_LENGTH:
            for stored, who in self.access.items():
                if matches(code, stored) and found is None:
                    found = who
        with self._lock:
            if found is None:
                self._fail(client, self.clock())
                return None
            self._known[key] = found
            return found
