"""Shared prompt templates used by teacher and student pipelines."""
from __future__ import annotations

OUTDOOR_POS_PROMPTS: tuple[str, ...] = (
    "a real outdoor photograph",
    "a photo taken outside",
    "an outdoor scene captured with a camera",
    "a real-world outdoor photo of nature, a city, or a landscape",
)

OUTDOOR_NEG_PROMPTS: tuple[str, ...] = (
    "a painting, drawing, or illustration",
    "digital artwork or graphic design",
    "an indoor photograph",
    "a map, diagram, or historical illustration",
)


def get_outdoor_prompt_sets() -> tuple[list[str], list[str]]:
    """Return mutable copies of shared prompt sets."""
    return list(OUTDOOR_POS_PROMPTS), list(OUTDOOR_NEG_PROMPTS)
