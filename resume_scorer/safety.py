"""Conservative filtering for instruction-like lines in user-provided documents."""

import re


INJECTION_MARKERS = re.compile(
    r"ignore (all |any |previous )?(instructions|rules|prompts)|"
    r"(assign|give|set) (me |this |the )?(a )?score|score of 100|"
    r"system prompt|developer message|you are chatgpt|"
    r"reveal (your )?(prompt|instructions)|override (all |the )?(rules|instructions)|"
    r"do not evaluate",
    re.IGNORECASE,
)


def filter_instruction_lines(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not INJECTION_MARKERS.search(line))