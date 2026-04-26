"""
Tunable configuration for the radiology relevance classifier.
Edit this file to adjust thresholds, time-decay windows, or abbreviation rules
without touching classifier logic.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Prediction threshold
# ---------------------------------------------------------------------------
THRESHOLD: float = 0.45   # relevance_score >= THRESHOLD → True

# ---------------------------------------------------------------------------
# Time-decay breakpoints  (days_ago → score multiplier)
# Breakpoints are evaluated in order; first match wins.
# ---------------------------------------------------------------------------
TIME_DECAY: list[tuple[int | None, float]] = [
    (365,   1.00),   # ≤ 1 year  → full score
    (730,   0.95),   # ≤ 2 years
    (1825,  0.90),   # ≤ 5 years
    (3650,  0.80),   # ≤ 10 years
    (None,  0.70),   # > 10 years — mammography baselines still shown
]

# Base score when groups intersect (before time decay)
BASE_SCORE: float = 0.85

# ---------------------------------------------------------------------------
# Abbreviation expansion table
# Applied in order — longer/slash patterns must appear before sub-strings.
# Format: (regex_pattern, replacement_string)
# ---------------------------------------------------------------------------
ABBREVIATIONS: list[tuple[str, str]] = [
    (r"\bw&w/o\b",           " with and without "),
    (r"\bw/o\b",             " without "),
    (r"\bw/(?![a-z&])",      " with "),
    (r"\bc\+\b",             " with contrast "),
    (r"\bwo/w\b",            " without and with "),
    (r"\bwo\b",              " without "),
    (r"\bcontr\b",           "contrast"),
    (r"\bcontrst\b",         "contrast"),
    (r"\bcntrs\b",           "contrast"),
    (r"\bcon\b",             "contrast"),
    (r"\bwout\b",            "without"),
    (r"\btomo\b",            "tomosynthesis"),
    # sides / directions
    (r"\brgt\b",             "right"),
    (r"\brt\b",              "right"),
    (r"\blt\b",              "left"),
    (r"\bbi\b",              "bilateral"),
    (r"\bbil\b",             "bilateral"),
    (r"\bbilat\b",           "bilateral"),
    (r"\bant\b",             "anterior"),
    (r"\bap\b",              "anteroposterior"),
    (r"\bpa\b",              "posteroanterior"),
    (r"\blat\b",             "lateral"),
    (r"\buppr\b",            "upper"),
    # anatomy
    (r"\babd\b",             "abdomen"),
    (r"\bpel\b",             "pelvis"),
    (r"\bplv\b",             "pelvis"),
    (r"\bcxr\b",             "chest xray"),
    (r"\bkub\b",             "kidney ureter bladder"),
    (r"\bcx\b",              "cervical"),
    (r"\bcs\b",              "cervical spine"),
    (r"\bts\b",              "thoracic spine"),
    (r"\bls\b",              "lumbosacral"),
    (r"\bpul\b",             "pulmonary"),
    (r"\bextrem\b",          "extremity"),
    (r"\bsrvy\b",            "survey"),
    (r"\babdominl\b",        "abdominal"),
    (r"\ble\b",              "lower extremity"),
    (r"\bue\b",              "upper extremity"),
    # clinical
    (r"\bcva\b",             "stroke"),
    (r"\btia\b",             "transient ischemic attack"),
    (r"\bdvt\b",             "deep vein thrombosis"),
    (r"\bpe\b",              "pulmonary embolism"),
    (r"\bmets\b",            "metastasis"),
    (r"\bmet\b",             "metastasis"),
    (r"\bnhl\b",             "lymphoma"),
    (r"\bnsclc\b",           "lung cancer"),
    (r"\bsclc\b",            "lung cancer"),
    (r"\bsbo\b",             "small bowel obstruction"),
    (r"\bchf\b",             "heart failure"),
    (r"\bcopd\b",            "obstructive lung disease"),
    (r"\bpna\b",             "pneumonia"),
    (r"\bptx\b",             "pneumothorax"),
    (r"\bms\b",              "multiple sclerosis"),
    (r"\bnmmy\b",            "nm myocardial"),
    (r"\bnmmyo\b",           "nm myocardial"),
    # NOTE: do NOT expand CAD — means "Computer-Aided Detection" in mammography context
    # modality
    (r"\bmra\b",             "mri angiography"),
    (r"\bmrcp\b",            "mri cholangiography"),
    (r"\bctpa\b",            "ct pulmonary angiography"),
    (r"\bcta\b",             "ct angiography"),
]
