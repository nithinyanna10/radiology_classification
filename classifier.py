"""
Radiology prior exam relevance classifier.
Predict whether a prior study is relevant for comparison with the current study.

Architecture: comparison-group — each study maps to one or more semantic group
labels; two studies are relevant iff their group sets intersect, with a small
set of explicit asymmetric cross-group rules and gentle time decay.

Configuration (thresholds, time-decay windows, abbreviation rules) lives in
config.py so it can be tuned without touching classifier logic.
"""
from __future__ import annotations

import re
from datetime import datetime, date
from typing import Optional

from config import ABBREVIATIONS, BASE_SCORE, THRESHOLD, TIME_DECAY

# ---------------------------------------------------------------------------
# Normalisation — compile abbreviation patterns once at import
# ---------------------------------------------------------------------------

_ABBREV = [(re.compile(pat), rep) for pat, rep in ABBREVIATIONS]
_PUNCT_RE = re.compile(r"[_\-/\\,;:()\[\]{}^|&]")
_SPACE_RE  = re.compile(r"\s+")


def normalize_description(desc: str) -> str:
    if not desc:
        return ""
    text = desc.lower().strip()
    # Replace underscore first — Python \w treats _ as word char, breaking \b matching
    text = text.replace("_", " ")
    for pat, rep in _ABBREV:
        text = pat.sub(rep, text)
    text = _PUNCT_RE.sub(" ", text)
    text = _SPACE_RE.sub(" ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Comparison-group detection
# ---------------------------------------------------------------------------

# --- Breast imaging ---
_BREAST_RE = re.compile(
    r"\bmam\b|\bmammo\b|"
    r"\bmammograph|"
    r"\bseed\s+locali|"
    r"\b(?:mammogram|tomosynthesis|dbm|"
    r"digital\s+screener|combo.?hd|r2\s+mammog|"
    r"breast|axilla|dx\s+bilateral|"
    r"ultrasound\s+bilat\s+screen|us\s+bilat\s+screen|"
    r"ultrasound\s+(?:bilateral|left|right|lt|rt)\s+(?:screen|diag)|"
    r"us\s+(?:bilateral|left|right|lt|rt)\s+(?:screen|diag)|"
    r"bilateral\s+screen|standard\s+screening)\b"
)
# Sentinel-node injection step — NOT a breast imaging study
_LYMPH_INJECT_RE = re.compile(r"\blymphocnt\b|\bsentinel.*\binj\b|\bbreast\s+inj\b")

# --- Cardiac ---
_CARDIAC_RE = re.compile(
    r"\btransthorac|\btransesoph|\bmyocard|"
    r"\b(?:echo|tte|tee|coronary|"
    r"myo\s*perf|nm\s*myo|nm\s+myocardial|stress\s+spect|spect\s+rest|"
    r"cardiac|definity|chemo\s*tte|ffr|"
    r"calc\s*screen|calcium\s*scor|coronary\s*calc|"
    r"ct\s+coronary|ct\s+angi.*coronary|cta\s+coronary|coronary\s+artery|"
    r"ct\s+angiogram\s*,?\s*coronary|pericardial|"
    r"myo\s+perf\s+str|str.*rest\s+spec|rest.*str|heart\s+failure)\b"
)

# --- DXA / bone density ---
_DXA_RE = re.compile(
    r"\b(?:dxa|dexa|bone\s+density|densitom|osteoporos|appendicular\s+skeleton)\b"
)

# --- Brain / intracranial (transcranial removed — TCD routes to vascular) ---
_BRAIN_RE = re.compile(
    r"\bpituitar|"
    r"\b(?:brain|intracranial|cerebr|cerebral|cranial|cranium|head|"
    r"sella|iac|orbits?|neuro\s*onco)\b"
)

# --- Neck ---
_NECK_RE = re.compile(
    r"\bhead\s+and\s+neck\b|\bhead\s*[/&]\s*neck\b|"
    r"\b(?:neck|thyroid|parathyroid|salivary|parotid|"
    r"soft\s+tissue\s+neck|neck\s+soft|carotid|supraclavicular)\b"
)

# --- Whole-body oncology / nuclear ---
_WHOLE_BODY_RE = re.compile(
    r"\b(?:whole\s*body|total\s*body|full\s*body|"
    r"skull\s+to\s+thigh|skull\s*thigh|skullthigh|"
    r"bone\s+scan|nm\s+bone\s+scan|"
    r"headneck\s*body|head\s*neck\s*body|"
    r"piflu|fdg|f18|f-18|skull.*thigh|thigh.*skull)\b"
)

# --- GI / fluoroscopy ---
_GI_RE = re.compile(
    r"\b(?:barium|esophagram|esophageal|upper\s+gi|gi\s+series|"
    r"fluoroscop|cookie\s+swallow|modified\s+barium|small\s+bowel\s+follow|"
    r"sbft|double\s+contrast|single\s+contrast\s+gi|"
    r"gastric\s+empty|gastric\s+emptying|defecography|"
    r"swallow\s+study|air\s+contrast|contrast\s+enema)\b"
)

# --- Chest / pulmonary (checked AFTER spine) ---
_CHEST_RE = re.compile(
    r"\bmediastin|"
    r"\b(?:chest|thorax|thoracic|lung|pulmonary|pleural|"
    r"ribs?|sternum|pneumo|hila|xray|thoracentesis|"
    r"frontal\s+view|frontal\s+and\s+lateral|"
    r"chest\s+\d+|view\s+frontal)\b"
)
_CAP_RE = re.compile(r"\bcap\b")   # CAP = Chest-Abdomen-Pelvis

# --- Abdomen ---
_ABDOMEN_RE = re.compile(
    r"\benterograph|\bcholang|\bcolonograph|"
    r"\b(?:abdomen|abdominal|liver|spleen|pancrea(?:s|tic|titis)?|gallbladder|biliary|"
    r"kidneys?|renal|adrenal|bowel|colon|appendix|stomach|"
    r"mesentery|peritoneal|retroperitoneal|hepatic|"
    r"kidney\s+ureter|abdom|colic|"
    r"paracentesis|nephrostomy|gastric|gastroenter|"
    r"small\s+bowel|duodenum|jejun|ileum|ileitis)\b"
)

# --- Pelvis ---
_PELVIS_RE = re.compile(
    r"\btransvaginal?\b|\bendovaginal?\b|\bgynecolog|"
    r"\b(?:pelvis|pelvic|bladder|uterus|ovari(?:an|es)?|prostate|prostatic|rectum|sigmoid|"
    r"sacroiliac|pelvic\s+mass|uterine)\b"
)

# --- Peripheral vascular (includes transcranial Doppler — not comparable to brain MRI/CT) ---
_VASC_PERIPH_RE = re.compile(
    r"\b(?:venous\s+imaging|venous\s+doppler|arterial\s+doppler|"
    r"deep\s+vein|doppler\s+lower|doppler\s+upper|"
    r"upper\s+extremity\s+venous|lower\s+extremity\s+venous|"
    r"le\s+venous|ue\s+venous|fistulogram|"
    r"venous\s+study|up\s+venous|"
    r"doppler\s+(?:le|ue)|vas\s+venous|"
    r"vasc\s+venous|transcranial\s+doppler)\b"
)

# --- Spine ---
_SPINE_C_RE   = re.compile(
    r"\b(?:cervical\s+spine|spine\s+cervical|c.?spine|cervicl\s+spine|"
    r"cerv\s+spine|cervical\s+cord|cervical\s+vertebr)\b")
_SPINE_T_RE   = re.compile(
    r"\b(?:thoracic\s+spine|spine\s+thoracic|t.?spine|thorac\s+spine|thoracic\s+cord)\b")
_SPINE_L_RE   = re.compile(
    r"\b(?:lumbar|lumbosacral|l.?spine|lumbar\s+spine|spine\s+lumbar|sacrum|coccyx)\b")
_SPINE_GEN_RE = re.compile(r"\b(?:spine|spinal|vertebr|scoliosis\s+survey|full\s+spine)\b")

# --- Extremity (joint + side) ---
_EXT_JOINTS = {
    "shoulder": re.compile(r"\b(?:shoulder|scapula|acromi)\b"),
    "clavicle": re.compile(r"\bclavicle\b"),
    "humerus":  re.compile(r"\bhumerus\b"),
    "elbow":    re.compile(r"\belbow\b"),
    "forearm":  re.compile(r"\bforearm\b"),
    "wrist":    re.compile(r"\bwrist\b"),
    "hand":     re.compile(r"\bhand\b"),
    "finger":   re.compile(r"\bfinger\b"),
    "thumb":    re.compile(r"\bthumb\b"),
    "hip":      re.compile(r"\bhip\b"),
    "femur":    re.compile(r"\bfemur\b"),
    "knee":     re.compile(r"\bknee\b"),
    "tibia":    re.compile(r"\btibia\b"),
    "fibula":   re.compile(r"\bfibula\b"),
    "arm":      re.compile(r"\bupper\b.*\bextremity\b"),
    "leg":      re.compile(r"\blower\b.*\bextremity\b|\blower\s+leg\b"),
    "ankle":    re.compile(r"\bankle\b"),
    "foot":     re.compile(r"\bfoot\b|\bfeet\b"),
    "toe":      re.compile(r"\btoe\b"),
}

_SIDE_RIGHT_RE = re.compile(r"\b(?:right|rt)\b")
_SIDE_LEFT_RE  = re.compile(r"\b(?:left|lt)\b")
_SIDE_BILAT_RE = re.compile(r"\b(?:bilateral|bilat|bi)\b")


def _extract_spine_groups(norm: str) -> set[str]:
    groups: set[str] = set()
    if _SPINE_C_RE.search(norm): groups.add("spine_c")
    if _SPINE_T_RE.search(norm): groups.add("spine_t")
    if _SPINE_L_RE.search(norm): groups.add("spine_l")
    if not groups and _SPINE_GEN_RE.search(norm):
        groups = {"spine_c", "spine_t", "spine_l"}
    return groups


def _extract_extremity_groups(norm: str) -> set[str]:
    side = "bi"
    if _SIDE_BILAT_RE.search(norm):
        side = "bi"
    elif _SIDE_RIGHT_RE.search(norm) and not _SIDE_LEFT_RE.search(norm):
        side = "rt"
    elif _SIDE_LEFT_RE.search(norm) and not _SIDE_RIGHT_RE.search(norm):
        side = "lt"
    joints = [j for j, pat in _EXT_JOINTS.items() if pat.search(norm)]
    return {f"extremity_{j}_{side}" for j in joints}


def extract_study_groups(desc: str) -> set[str]:
    """Map a study description to its set of comparison-group labels."""
    norm = normalize_description(desc)

    if _LYMPH_INJECT_RE.search(norm):
        return set()

    if _VASC_PERIPH_RE.search(norm):
        return {"vascular_peripheral"}

    if _BREAST_RE.search(norm):
        return {"breast"}

    if _CARDIAC_RE.search(norm):
        return {"cardiac"}

    if _DXA_RE.search(norm):
        return {"dxa"}

    # "head and neck" must resolve to neck before brain sees "head"
    if _NECK_RE.search(norm) and re.search(r"\bhead\s+and\s+neck\b|\bhead\s*[/&]\s*neck\b", norm):
        return {"neck"}

    if _BRAIN_RE.search(norm):
        return {"brain"}

    if _NECK_RE.search(norm):
        return {"neck"}

    if _WHOLE_BODY_RE.search(norm):
        return {"whole_body"}

    if _GI_RE.search(norm):
        return {"gi"}

    spine = _extract_spine_groups(norm)
    if spine:
        return spine

    if _CHEST_RE.search(norm):
        return {"chest"}

    groups: set[str] = set()
    if _ABDOMEN_RE.search(norm): groups.add("abdomen")
    if _PELVIS_RE.search(norm):  groups.add("pelvis")
    if _CAP_RE.search(norm):
        groups.update({"chest", "abdomen", "pelvis"})
    if groups:
        return groups

    ext = _extract_extremity_groups(norm)
    if ext:
        return ext

    return set()


# ---------------------------------------------------------------------------
# Modality extraction
# ---------------------------------------------------------------------------

_MODALITY_PATTERNS: list[tuple[str, list[str]]] = [
    ("PET", [r"\bpet\b", r"\bpositron\b", r"\bpiflu\b", r"\bfdg\b", r"\bf18\b"]),
    ("NM",  [r"\bnm\b", r"\bnuclear\b", r"\bscintigraph\b", r"\bspect\b",
             r"\bbone\s+scan\b", r"\bthyroid\s+scan\b", r"\bgallium\b",
             r"\bindium\b", r"\bmibg\b", r"\bv.?q\b", r"\bnm\s*myo\b",
             r"\bmyo\s*perf\b", r"\bmyocard"]),
    ("MG",  [r"\bmam\b", r"\bmammo\b", r"\bmammograph", r"\bmammogram\b",
             r"\btomosynthesis\b", r"\bdbm\b", r"\bdigital\s+breast\b",
             r"\bdigital\s+screener\b", r"\bcombo.?hd\b"]),
    ("US",  [r"\bus\b", r"\bultrasound\b", r"\becho\b", r"\bsonograph\b",
             r"\bdoppler\b", r"\bechocardiograph\b", r"\bvas\b"]),
    ("MRI", [r"\bmri\b", r"\bmagnetic\s+resonance\b", r"\bflair\b",
             r"\bdwi\b", r"\badc\b", r"\bmrcp\b", r"\bmri\s+angiograph"]),
    ("CT",  [r"\bct\b", r"\bcat\s+scan\b", r"\bcomputed\s+tomograph\b",
             r"\bctpa\b", r"\bct\s+angi"]),
    ("XR",  [r"\bxr\b", r"\bx.?ray\b", r"\bradiograph\b", r"\bplain\s+film\b",
             r"\bfluoroscop\b", r"\bfluoro\b", r"\bkub\b",
             r"\b\d+\s*view\b", r"\bfrontal\s+view\b",
             r"\bap.*lateral\b", r"\bpa.*lateral\b", r"\bxray\b"]),
    ("DXA", [r"\bdxa\b", r"\bdexa\b", r"\bbone\s+density\b", r"\bdensitom"]),
    ("ANGIO",[r"\bangiograph\b", r"\barteriograph\b", r"\bvenograph\b", r"\bdsa\b"]),
    ("IR",  [r"\binterventional\b", r"\bbiopsy\b", r"\bdrainage\b",
             r"\bablation\b", r"\bemboliz\b"]),
]


def extract_modality(desc: str) -> str:
    norm = normalize_description(desc)
    for modality, patterns in _MODALITY_PATTERNS:
        for pat in patterns:
            if re.search(pat, norm):
                return modality
    return "UNKNOWN"


# ---------------------------------------------------------------------------
# Body-region extraction (compatibility wrapper)
# ---------------------------------------------------------------------------

def extract_body_region(desc: str) -> list[str]:
    g = extract_study_groups(desc)
    return sorted(g) if g else ["UNKNOWN"]


# ---------------------------------------------------------------------------
# Keyword extraction
# ---------------------------------------------------------------------------

_KEYWORD_GROUPS: dict[str, list[str]] = {
    "cancer":    [r"\bcancer\b", r"\bcarcinoma\b", r"\bmalignancy\b", r"\bmalignant\b",
                  r"\btumor\b", r"\bneoplasm\b", r"\blymphoma\b", r"\bleukemia\b",
                  r"\bmelanoma\b", r"\bsarcoma\b", r"\boncolog\b", r"\bmetastas\b"],
    "screening": [r"\bscreening\b", r"\bscreen\b", r"\bbaseline\b", r"\broutine\b",
                  r"\bsurveillance\b", r"\bfollow.?up\b", r"\bmonitoring\b"],
    "trauma":    [r"\btrauma\b", r"\binjur\b", r"\bfracture\b", r"\baccident\b",
                  r"\bfall\b", r"\bmva\b", r"\bcontusion\b"],
    "stroke":    [r"\bstroke\b", r"\bischemic\b", r"\bhemorrhagic\b", r"\binfarct\b"],
    "infection": [r"\bpneumonia\b", r"\bsepsis\b", r"\bempyema\b", r"\babscess\b"],
    "cardiac":   [r"\bcardiac\b", r"\bheart\b", r"\bcoronary\b", r"\bmyocardial\b"],
    "staging":   [r"\bstaging\b", r"\brestaging\b", r"\bresponse\b"],
    "biopsy":    [r"\bbiopsy\b", r"\bfna\b"],
    "post_op":   [r"\bpost.?op\b", r"\bpost.?surg\b", r"\bpost.?treat\b", r"\bs.?p\b"],
}


def extract_keywords(desc: str) -> list[str]:
    norm = normalize_description(desc)
    found = []
    for kw, patterns in _KEYWORD_GROUPS.items():
        for pat in patterns:
            if re.search(pat, norm):
                found.append(kw)
                break
    return found


# ---------------------------------------------------------------------------
# Time decay  (uses TIME_DECAY breakpoints from config)
# ---------------------------------------------------------------------------

def _time_score(days_ago: Optional[float]) -> float:
    if days_ago is None or days_ago < 0:
        return BASE_SCORE
    for cutoff, score in TIME_DECAY:
        if cutoff is None or days_ago <= cutoff:
            return score
    return TIME_DECAY[-1][1]


# ---------------------------------------------------------------------------
# Group relevance  (symmetric + asymmetric cross-group rules)
# ---------------------------------------------------------------------------

_WHOLE_BODY_RELEVANT_TO = {"chest", "abdomen", "pelvis", "neck"}


def _groups_relevant(
    g_curr:    set[str],
    g_prior:   set[str],
    curr_desc: str = "",
    prior_desc: str = "",
) -> bool:
    """
    Return True if the prior study belongs to the same comparison class as the
    current study.  Includes one asymmetric rule: a chest CT prior is relevant
    when the current study is cardiac (radiologist reading echo/CTA wants the
    prior chest CT for anatomical context), but NOT the reverse.
    """
    if not g_curr or not g_prior:
        return False

    # Direct group overlap
    if g_curr & g_prior:
        return True

    # whole_body ↔ chest / abdomen / pelvis / neck
    if "whole_body" in g_curr and (g_prior & _WHOLE_BODY_RELEVANT_TO):
        return True
    if "whole_body" in g_prior and (g_curr & _WHOLE_BODY_RELEVANT_TO):
        return True

    # Asymmetric: chest CT prior → cardiac current
    # A radiologist reading an echo or coronary CTA wants to see prior chest CTs
    # (pericardium, lung parenchyma, cardiac silhouette).
    # The reverse (cardiac prior → chest current) is NOT added — it is mostly False.
    if "cardiac" in g_curr and "chest" in g_prior:
        if prior_desc and extract_modality(prior_desc) == "CT":
            return True

    return False


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def relevance_score(
    current_desc: str,
    prior_desc:   str,
    current_date: Optional[date] = None,
    prior_date:   Optional[date] = None,
) -> float:
    """Return float in [0, 1]. Scores >= THRESHOLD predict relevant=True."""
    g_curr  = extract_study_groups(current_desc)
    g_prior = extract_study_groups(prior_desc)

    if not _groups_relevant(g_curr, g_prior, current_desc, prior_desc):
        return 0.0

    days_ago: Optional[float] = None
    if current_date and prior_date:
        days_ago = max((current_date - prior_date).days, 0)

    return _time_score(days_ago)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def predict_relevant(
    current_desc:  str,
    prior_studies: list[dict],
    threshold:     float = THRESHOLD,
) -> list[bool]:
    """
    Parameters
    ----------
    current_desc  : description of the current exam
    prior_studies : list of dicts with keys:
                      'description'  (str, required)
                      'study_date'   (ISO date str or date, optional)
                      'current_date' (ISO date str or date, optional)
    threshold     : relevance_score >= threshold → True

    Returns
    -------
    list[bool] — one prediction per prior study, same order
    """
    def _parse(val) -> Optional[date]:
        if val is None:           return None
        if isinstance(val, date): return val
        for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y%m%d", "%d-%m-%Y"):
            try:   return datetime.strptime(val, fmt).date()
            except ValueError: pass
        return None

    results: list[bool] = []
    for p in prior_studies:
        score = relevance_score(
            current_desc,
            p.get("description", ""),
            _parse(p.get("current_date")),
            _parse(p.get("study_date")),
        )
        results.append(score >= threshold)
    return results


# Backwards-compatible alias
predict_relevt = predict_relevant
