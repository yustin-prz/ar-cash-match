from __future__ import annotations


def get_matcher(name: str, **kwargs):
    if name == "baseline":
        from .baseline import BaselineMatcher
        return BaselineMatcher()
    if name == "claude":
        from .claude import ClaudeMatcher
        return ClaudeMatcher(**kwargs)
    raise ValueError(f"unknown matcher {name!r} (use 'baseline' or 'claude')")
