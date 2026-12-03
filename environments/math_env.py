"""Hendrycks Competition MATH environment for pure binary {0, 1} RLVR training.

Loads `DigitalLearningGmbH/MATH-lighteval` (7,500 competition math train problems)
and verifies answers with balanced-brace `\\boxed{...}` extraction + `math_verify`.
Accepts `<answer>...</answer>` (preferred) with balanced `\\boxed{...}` fallback so
reward measures pure mathematical correctness without format-tag gaming.
"""

import re
from datasets import load_dataset
from math_verify import ExprExtractionConfig, LatexExtractionConfig, StringExtractionConfig, parse, verify

from .base import BaseEnvironment


def extract_last_boxed(text: str):
    """Extract the content of the last balanced \\boxed{...} expression."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def extract_model_answer(text: str):
    """Extract answer from <answer>...</answer> (preferred) or last balanced \\boxed{...}."""
    m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    has_tags = m is not None
    if has_tags:
        ans = m.group(1).strip()
        # Unwrap \boxed{...} if the model placed it inside <answer>
        inner = extract_last_boxed(ans)
        return (inner if inner is not None else ans), True
    boxed = extract_last_boxed(text)
    return boxed, False


def verify_math(pred: str, gold: str) -> bool:
    if not pred or not gold:
        return False
    pred_s, gold_s = str(pred).strip(), str(gold).strip()
    if pred_s == gold_s:
        return True
    cfgs = [LatexExtractionConfig(), ExprExtractionConfig(), StringExtractionConfig()]
    try:
        gp = parse(gold_s, extraction_mode="first_match", extraction_config=cfgs)
        ap = parse(pred_s, extraction_mode="first_match", extraction_config=cfgs)
        if len(gp) > 0 and len(ap) > 0:
            return bool(verify(ap, gp))
    except Exception:
        pass
    return False


class MathEnvironment(BaseEnvironment):
    def __init__(self, config: dict):
        self.config = config
        self.env_cfg = config.get("environment", {})
        self.dataset_name = self.env_cfg.get("dataset_name", "DigitalLearningGmbH/MATH-lighteval")
        self.max_level = self.env_cfg.get("max_level", 5)

    def get_system_prompt(self):
        return self.config.get("system_prompt", "")

    def get_dataset(self, config: dict):
        seed = config.get("seed", 43)
        ds = load_dataset(self.dataset_name, split="train")
        rows = []
        for ex in ds:
            lvl_str = str(ex.get("level", "Level 3"))
            m = re.search(r"(\d+)", lvl_str)
            lvl = int(m.group(1)) if m else 3
            if lvl > self.max_level:
                continue
            gold = extract_last_boxed(ex["solution"])
            if not gold:
                continue
            rows.append({
                "prompt": [{"role": "user", "content": ex["problem"]}],
                "ground_truth": gold,
                "level": lvl,
                "subject": ex.get("type", ""),
            })
        from datasets import Dataset
        out = Dataset.from_list(rows).shuffle(seed=seed)
        print(f"[MathEnvironment] Loaded {len(out)} train problems from {self.dataset_name} (max_level={self.max_level}, seed={seed})")
        return out

    def get_val_dataset(self, config: dict):
        return None

    def correctness_reward(self, completions, ground_truth, **kwargs):
        rewards = []
        for comp, gold in zip(completions, ground_truth):
            if isinstance(comp, list):
                text = comp[0]["content"] if comp else ""
            else:
                text = str(comp)
            pred, _ = extract_model_answer(text)
            rewards.append(1.0 if verify_math(pred, gold) else 0.0)
        return rewards

    def get_reward_functions(self):
        return [self.correctness_reward]
