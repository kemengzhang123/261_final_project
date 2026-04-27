from __future__ import annotations

from collections import OrderedDict


PROMPT_STYLES = OrderedDict(
    {
        "vanilla_short": {
            "use_ocr": False,
            "template": (
                "Answer the question about the image.\n"
                "Return only the final answer.\n"
                "Keep the answer short, usually one to three words.\n"
                "Question: {question}"
            ),
        },
        "ocr_constrained": {
            "use_ocr": True,
            "template": (
                "Answer the question about the image.\n"
                "You may use the OCR tokens if they are helpful.\n"
                "If the answer is visible text, copy it exactly from the image or OCR evidence when possible.\n"
                "Return only the final answer.\n"
                "Question: {question}\n"
                "OCR Tokens: {ocr_tokens}"
            ),
        },
        "ocr_reasoned_short": {
            "use_ocr": True,
            "template": (
                "Solve the question using both the image and OCR tokens.\n"
                "First identify the most relevant visual or text evidence silently.\n"
                "Then return only the final short answer.\n"
                "Do not explain your reasoning.\n"
                "Question: {question}\n"
                "OCR Tokens: {ocr_tokens}"
            ),
        },
        "evidence_selection": {
            "use_ocr": True,
            "template": (
                "Select the OCR evidence most relevant to the question, then answer.\n"
                "Prefer text copied exactly when the question asks for a brand, number, label, date, or name.\n"
                "If OCR tokens are noisy, use the image to disambiguate.\n"
                "Return only the final answer.\n"
                "Question: {question}\n"
                "OCR Tokens: {ocr_tokens}"
            ),
        },
        "fewshot_ocr": {
            "use_ocr": True,
            "template": (
                "Use the image and OCR tokens to answer the question.\n"
                "Return only the final answer.\n\n"
                "Example:\n"
                "Question: what brand of phone?\n"
                "OCR Tokens: NOKIA, E71\n"
                "Answer: nokia\n\n"
                "Question: {question}\n"
                "OCR Tokens: {ocr_tokens}"
            ),
        },
    }
)


def prompt_uses_ocr(prompt_style: str) -> bool:
    return bool(PROMPT_STYLES[prompt_style]["use_ocr"])


def format_ocr_tokens(ocr_tokens: list[str], max_tokens: int) -> str:
    cleaned: list[str] = []
    seen: set[str] = set()
    for token in ocr_tokens:
        token = " ".join(str(token).split()).strip()
        if not token:
            continue
        lowered = token.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        cleaned.append(token)
        if len(cleaned) >= max_tokens:
            break
    return ", ".join(cleaned) if cleaned else "[NO OCR TOKENS]"


def build_prompt(question: str, ocr_tokens: list[str], prompt_style: str, max_ocr_tokens: int = 60) -> str:
    if prompt_style not in PROMPT_STYLES:
        known = ", ".join(PROMPT_STYLES.keys())
        raise KeyError(f"Unknown prompt style {prompt_style!r}. Known styles: {known}")
    template = PROMPT_STYLES[prompt_style]["template"]
    return template.format(
        question=question.strip(),
        ocr_tokens=format_ocr_tokens(ocr_tokens, max_ocr_tokens),
    )

