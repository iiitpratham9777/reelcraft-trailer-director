"""Error taxonomy. Retry policy is decided by *type*, never by message sniffing."""
import subprocess


class TrailerError(Exception):
    pass


class RetryableError(TrailerError):
    """Transient: timeouts, killed subprocess, resource exhaustion."""


class FatalError(TrailerError):
    """Deterministic: retrying the identical call cannot succeed."""


class CorruptVideoError(FatalError): ...
class UnsupportedCodecError(FatalError): ...
class SchemaValidationError(FatalError): ...
class UpstreamMissingError(FatalError): ...
class ModelLoadError(RetryableError): ...
class ResourceExhausted(RetryableError): ...
class AlreadyRunning(TrailerError): ...


_RETRYABLE_BUILTINS = (TimeoutError, ConnectionError, subprocess.TimeoutExpired, MemoryError)


def is_retryable(exc: BaseException) -> bool:
    """Unknown exceptions are FATAL on purpose: a bug should surface, not retry 100x."""
    if isinstance(exc, FatalError):
        return False
    return isinstance(exc, (RetryableError, *_RETRYABLE_BUILTINS))
