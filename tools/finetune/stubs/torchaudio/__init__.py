"""Minimal stand-in: DeepFilterNet's df.io imports torchaudio at module level; file I/O is not used here."""
def _na(*a, **k):
    raise NotImplementedError("torchaudio stub")
load = save = info = _na
from . import functional  # noqa: E402,F401
