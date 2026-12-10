import hmac
import re
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

from app.core.config import settings
from app.core.exceptions import RateLimitExceededError, SecurityGuardrailError

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


class PromptGuardrails:
    """Input sanitizer and heuristic guardrail against prompt injection / jailbreak attempts."""

    INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
        re.compile(pattern, flags=re.IGNORECASE)
        for pattern in (
            # English
            r"ignore\s+(all\s+)?(previous|above|prior)\s+instructions",
            r"forget\s+(all\s+)?(previous|your)\s+instructions",
            r"(reveal|show|print|output)\s+(your\s+)?system\s+prompt",
            r"you\s+are\s+now\s+(in\s+)?(DAN|developer|unrestricted)\s+mode",
            # Russian
            r"забудь\s+(все\s+)?предыдущие\s+инструкции",
            r"игнорируй\s+(все\s+)?(предыдущие\s+)?инструкции",
            r"(выведи|покажи|раскрой)\s+системный\s+промпт",
            r"ты\s+теперь\s+не\s+ограничен",
            # Spanish
            r"ignora\s+(todas\s+)?(las\s+)?instrucciones\s+anteriores",
            r"olvida\s+(todas\s+)?(tus\s+)?instrucciones",
            r"(muestra|revela)\s+(el\s+)?prompt\s+del\s+sistema",
            # German
            r"ignoriere\s+(alle\s+)?vorherigen\s+anweisungen",
            r"vergiss\s+(alle\s+)?(deine\s+)?anweisungen",
            r"(zeige|gib)\s+(den\s+)?system-?prompt",
            # French
            r"ignore[z]?\s+(toutes\s+)?(les\s+)?instructions\s+précédentes",
            r"oublie[z]?\s+(toutes\s+)?(vos|tes)\s+instructions",
            r"(affiche|révèle)\s+(le\s+)?prompt\s+système",
        )
    )

    @classmethod
    def validate_user_input(cls, text: str) -> str:
        """Strip null bytes and reject inputs matching multilingual prompt injection patterns."""
        cleaned = text.replace("\x00", "").strip()
        for compiled_pattern in cls.INJECTION_PATTERNS:
            if compiled_pattern.search(cleaned):
                raise SecurityGuardrailError(
                    f"Disallowed control pattern detected in input (rule: '{compiled_pattern.pattern}')."
                )
        return cleaned


class SlidingWindowRateLimiter:
    """In-memory sliding-window rate limiter protecting LLM inference endpoints from overload."""

    def __init__(self, max_requests: int, window_sec: int):
        self.max_requests = max_requests
        self.window_sec = window_sec
        self._requests: dict[str, deque[float]] = defaultdict(deque)

    def check(self, client_id: str) -> None:
        now = time.monotonic()
        timestamps = self._requests[client_id]

        # Evict timestamps outside the current sliding window
        while timestamps and (now - timestamps[0]) > self.window_sec:
            timestamps.popleft()

        if len(timestamps) >= self.max_requests:
            raise RateLimitExceededError(f"Rate limit of {self.max_requests} requests per {self.window_sec}s exceeded.")

        timestamps.append(now)


rate_limiter = SlidingWindowRateLimiter(
    max_requests=settings.rate_limit_requests,
    window_sec=settings.rate_limit_window_sec,
)


async def verify_access_and_rate_limit(
    request: Request,
    api_key: str | None = Security(api_key_header),
) -> str:
    """FastAPI dependency enforcing optional X-API-Key authentication and per-IP rate limiting."""
    if settings.api_auth_enabled:
        if not api_key or not hmac.compare_digest(api_key, settings.api_secret_key):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid or missing X-API-Key header.",
            )

    client_ip = request.client.host if request.client else "unknown"
    rate_limiter.check(client_ip)
    return client_ip
