"""Dataset loading, decontamination, chat templating, and math verification."""

import random
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

HENDRYCKS_SUBJECTS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)

PROMPT_INSTRUCTION = (
    "Solve the following math problem step by step. "
    "Put your final answer inside \\boxed{}.\n\nProblem:\n"
)


@dataclass(frozen=True)
class MathExample:
    """Single math problem with canonical ground-truth answer."""

    problem_id: str
    problem: str
    answer: str
    subject: str
    level: str


@dataclass
class MathSplits:
    """Disjoint prompt pools for warm-start SFT, OPD training, and evaluation."""

    warmstart_pool: List[MathExample]
    opd_pool: List[MathExample]
    eval_500: List[MathExample]
    kl_probe: List[MathExample]
    n_train_raw: int
    n_dedup_removed: int


def normalize_problem_text(text: str) -> str:
    """Normalize whitespace and casing for deduplication checks."""
    return re.sub(r"\s+", " ", text.strip().lower())


def char_ngrams(text: str, n: int = 13) -> Set[str]:
    """Return character n-grams of normalized text."""
    norm = normalize_problem_text(text)
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def deduplicate_train_against_eval(
    train_items: Sequence[MathExample],
    eval_items: Sequence[MathExample],
    ngram_n: int = 13,
) -> Tuple[List[MathExample], int]:
    """Remove training items matching eval items by exact text or 13-gram overlap."""
    eval_exact = {normalize_problem_text(item.problem) for item in eval_items}
    eval_ngrams: Set[str] = set()
    for item in eval_items:
        eval_ngrams.update(char_ngrams(item.problem, n=ngram_n))

    kept: List[MathExample] = []
    removed = 0
    for item in train_items:
        norm = normalize_problem_text(item.problem)
        if norm in eval_exact:
            removed += 1
            continue
        item_ngrams = char_ngrams(norm, n=ngram_n)
        if item_ngrams and len(item_ngrams & eval_ngrams) >= max(
            3, int(0.5 * len(item_ngrams))
        ):
            removed += 1
            continue
        kept.append(item)
    return kept, removed


def extract_boxed_answer(text: str) -> Optional[str]:
    """Extract content of the last balanced \\boxed{...} or \\fbox{...}."""
    matches = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    idx = start
    while idx < len(text) and depth > 0:
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        idx += 1
    if depth != 0:
        return None
    return text[start : idx - 1].strip()


def _fallback_normalize_answer(ans: str) -> str:
    """Normalize simple LaTeX answer strings when symbolic parse fails."""
    s = ans.strip()
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\left", "").replace("\\right", "")
    if s.startswith("\\text{") and s.endswith("}"):
        s = s[len("\\text{") : -1]
    s = re.sub(r"\\dfrac\b", r"\\frac", s)
    s = re.sub(r"\\tfrac\b", r"\\frac", s)
    s = re.sub(r"\s+", "", s)
    return s


def verify_math_answer(prediction: str, ground_truth: str) -> Tuple[bool, bool]:
    """Verify prediction against ground_truth.

    Returns:
        Tuple of (is_correct, has_boxed).
    """
    boxed = extract_boxed_answer(prediction)
    has_boxed = boxed is not None
    if not has_boxed:
        return False, False
    pred_expr = boxed or ""
    gt_expr = ground_truth.strip()
    if _fallback_normalize_answer(pred_expr) == _fallback_normalize_answer(gt_expr):
        return True, True
    try:
        from math_verify import parse, verify  # type: ignore

        parsed_gt = parse(f"${gt_expr}$")
        parsed_pred = parse(f"${pred_expr}$")
        if verify(parsed_gt, parsed_pred):
            return True, True
        parsed_gt_raw = parse(gt_expr)
        parsed_pred_raw = parse(pred_expr)
        return bool(verify(parsed_gt_raw, parsed_pred_raw)), True
    except Exception:
        return False, True


def load_and_split_math(
    seed: int = 42,
    warmstart_pool_size: int = 3000,
    kl_probe_size: int = 128,
) -> MathSplits:
    """Load MATH train + MATH-500, deduplicate, and return disjoint splits."""
    from datasets import load_dataset  # type: ignore

    eval_ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    eval_500: List[MathExample] = []
    for idx, row in enumerate(eval_ds):
        ans = str(row.get("answer") or extract_boxed_answer(row["solution"]) or "")
        eval_500.append(
            MathExample(
                problem_id=str(row.get("unique_id", f"math500_{idx}")),
                problem=str(row["problem"]),
                answer=ans,
                subject=str(row.get("subject", "")),
                level=str(row.get("level", "")),
            )
        )

    train_raw: List[MathExample] = []
    for subject in HENDRYCKS_SUBJECTS:
        sub_ds = load_dataset("EleutherAI/hendrycks_math", subject, split="train")
        for idx, row in enumerate(sub_ds):
            ans = extract_boxed_answer(str(row["solution"]))
            if not ans:
                continue
            train_raw.append(
                MathExample(
                    problem_id=f"{subject}_train_{idx}",
                    problem=str(row["problem"]),
                    answer=ans,
                    subject=str(row.get("type", subject)),
                    level=str(row.get("level", "")),
                )
            )

    deduped, removed = deduplicate_train_against_eval(train_raw, eval_500, ngram_n=13)
    rng = random.Random(seed)
    shuffled = list(deduped)
    rng.shuffle(shuffled)
    if warmstart_pool_size >= len(shuffled):
        raise ValueError(
            f"warmstart_pool_size={warmstart_pool_size} >= deduped size={len(shuffled)}"
        )
    warmstart_pool = shuffled[:warmstart_pool_size]
    opd_pool = shuffled[warmstart_pool_size:]
    probe_rng = random.Random(seed + 1)
    probe_candidates = list(eval_500)
    probe_rng.shuffle(probe_candidates)
    kl_probe = probe_candidates[: min(kl_probe_size, len(probe_candidates))]
    return MathSplits(
        warmstart_pool=warmstart_pool,
        opd_pool=opd_pool,
        eval_500=eval_500,
        kl_probe=kl_probe,
        n_train_raw=len(train_raw),
        n_dedup_removed=removed,
    )


def build_chat_prompt_ids(
    tokenizer: Any, problem: str, max_prompt_tokens: int = 2048
) -> List[int]:
    """Render a single-template non-thinking chat prompt directly to token IDs."""
    messages = [{"role": "user", "content": PROMPT_INSTRUCTION + problem}]
    try:
        ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )
    if hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    token_ids = [int(tok) for tok in ids]
    if max_prompt_tokens > 32 and len(token_ids) > max_prompt_tokens:
        # Preserve the assistant generation prompt suffix if an extreme prompt overflows
        suffix_keep = 16
        token_ids = (
            token_ids[: max_prompt_tokens - suffix_keep] + token_ids[-suffix_keep:]
        )
    return token_ids


def build_prompt_id_cache(
    tokenizer: Any,
    examples: Iterable[MathExample],
    max_prompt_tokens: int = 2048,
) -> Dict[str, List[int]]:
    """Pre-tokenize examples once so sampler, teacher, and trainer share exact IDs."""
    return {
        ex.problem_id: build_chat_prompt_ids(
            tokenizer, ex.problem, max_prompt_tokens=max_prompt_tokens
        )
        for ex in examples
    }
