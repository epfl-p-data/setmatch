"""Custom exceptions for the setmatch package."""


class SetmatchError(Exception):
    """Base exception for all setmatch errors."""


class ValidationError(SetmatchError):
    """Raised when input data fails validation."""


class InferenceError(SetmatchError):
    """Raised when inference cannot be performed."""


class ConstraintError(SetmatchError):
    """Raised when hard constraints contradict each other (a cannot-link
    pair inside a must-link group) — no partition can satisfy both."""
