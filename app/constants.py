THEMES: tuple[str, ...] = (
    "waiting time",
    "staff behaviour",
    "doctor communication",
    "clinical care",
    "nursing care",
    "physiotherapy and rehabilitation",
    "billing and insurance",
    "cleanliness",
    "food",
    "facilities and parking",
    "appointments",
    "reports and lab",
    "pharmacy",
)

THEME_SET: frozenset[str] = frozenset(THEMES)
SENTIMENTS: tuple[str, ...] = ("positive", "negative")
THEME_LABELS: tuple[str, ...] = tuple(f"{sentiment}::{theme}" for sentiment in SENTIMENTS for theme in THEMES)
THEME_LABEL_SET: frozenset[str] = frozenset(THEME_LABELS)


def make_theme_label(theme: str, sentiment: str) -> str:
    return f"{sentiment}::{theme}"


def parse_theme_label(label: str) -> tuple[str, str]:
    if "::" in label:
        sentiment, theme = label.split("::", 1)
    else:
        sentiment, theme = "negative", label
    if sentiment not in SENTIMENTS or theme not in THEME_SET:
        raise ValueError(f"Invalid theme label: {label}")
    return sentiment, theme
