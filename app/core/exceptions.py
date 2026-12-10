class NexusBaseError(Exception):
    """Base domain exception for the NexusAI platform."""

    def __init__(self, message: str, status_code: int = 500):
        self.message = message
        self.status_code = status_code
        super().__init__(self.message)


class SecurityGuardrailError(NexusBaseError):
    """Raised when input fails security guardrails (e.g., prompt injection detected)."""

    def __init__(self, message: str = "Request blocked by security policy (Prompt Injection detected)."):
        super().__init__(message=message, status_code=400)


class RateLimitExceededError(NexusBaseError):
    """Raised when a client exceeds the allowed request rate limit."""

    def __init__(self, message: str = "Rate limit exceeded. Please try again later."):
        super().__init__(message=message, status_code=429)


class LLMGenerationError(NexusBaseError):
    """Raised when LLM inference fails or structured output validation retries are exhausted."""

    def __init__(self, message: str):
        super().__init__(message=message, status_code=502)


class ResourceNotFoundError(NexusBaseError):
    """Raised when a requested task profile, document, or database record is not found."""

    def __init__(self, message: str):
        super().__init__(message=message, status_code=404)
