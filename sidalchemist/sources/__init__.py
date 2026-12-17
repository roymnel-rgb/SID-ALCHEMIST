from . import archive, local, online, spotify  # noqa: F401  (registers the adapters)
from .base import ADAPTERS, Context, NeedsAuthorization, SourceAdapter, SourceError, Track, adapter_for, fetch, register

__all__ = ["ADAPTERS", "Context", "NeedsAuthorization", "SourceAdapter", "SourceError", "Track",
           "adapter_for", "fetch", "register"]
