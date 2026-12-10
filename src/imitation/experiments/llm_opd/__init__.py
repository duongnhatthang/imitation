"""Minimal LLM on-policy distillation switching and runtime benchmark suite."""

from imitation.experiments.llm_opd.data import (
    MathExample,
    MathSplits,
    deduplicate_train_against_eval,
    extract_boxed_answer,
    verify_math_answer,
)

__all__ = [
    "MathExample",
    "MathSplits",
    "deduplicate_train_against_eval",
    "extract_boxed_answer",
    "verify_math_answer",
]
