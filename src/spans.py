import re


_BOUNDARIES = re.compile(
    r"(?P<initials>(?<!\w)(?:[A-Z]\.[ \t]+){2,}(?=[A-Z][a-z]))"
    r"|(?<=[.?!])\s+(?=[A-Z“\"])"
)


def segment(text):
    """Keep a name such as S. R. Puttanna Kanagal inside its citation."""
    text = text.strip()
    spans = []
    start = 0
    for match in _BOUNDARIES.finditer(text):
        if match.lastgroup == "initials":
            continue
        spans.append(text[start : match.start()])
        start = match.end()
    if start < len(text):
        spans.append(text[start:])
    return spans
