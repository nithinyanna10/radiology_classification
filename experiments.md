# Radiology Relevant Priors — Experiments & Write-Up

## Problem Statement

Given a current radiology study description and a list of prior study descriptions for the same patient, predict for each prior whether a radiologist would want to pull it up for comparison.

**Dataset (public split):** 996 cases, 27,614 labeled prior exams.  
**Label distribution:** 23.8% True (6,567 relevant), 76.2% False.  
**Baseline (all-False):** 76.2% accuracy.  
**Target:** Beat 94% on the private leaderboard.

---

## Approach: Comparison-Group Architecture

### Core Insight

Radiologists pull prior studies when the prior belongs to the **same clinical workflow** as the current study. The key question is not "are these body regions adjacent?" but "would a radiologist compare these?"

This led to a **comparison-group** architecture:
- Each study description is mapped to one or more **semantic group labels** (e.g., `breast`, `cardiac`, `chest`, `spine_c`).
- Two studies are **relevant iff their group sets intersect** (with a small number of explicit cross-group rules).
- Relevance is then multiplied by a gentle **time-decay factor**.

### Why Not a Learned Model?

The dataset description strings are free-text radiology order labels. They contain:
- Heavy abbreviation use (`w/o`, `ABD_PEL`, `CNTRST`, `srvy`, `CXR`)
- Institution-specific shorthand that varies unpredictably
- No consistent formatting

Training a classifier on these strings directly risks overfitting to specific hospital naming conventions seen in the public split. A deterministic rule-based approach is more generalizable to the private split.

---

## Experiment Log

### v1 — Modality + Region Scoring (initial)

**Approach:**  
Extracted (modality, body-region) pairs via regex, computed a score based on same-region match, cross-region adjacency, and time decay. Used 0.45 as threshold.

**Result:** ~88–90% accuracy (local estimate)

**Problems found:**
- "Chest↔abdomen" adjacency caused massive false positives — chest and abdomen studies are clinically distinct workflows.
- Mammography (`MAM`, `MAMMO`) not recognized → all breast studies classified as UNKNOWN → many false negatives.
- `w/` in `w/o` was consumed before the `w/o` pattern — broken normalization.
- `\bpost\b` expanded to "posterior" inside "post-op".

### v2 — Comparison-Group Architecture (major rewrite)

**Approach:**  
Replaced adjacency scoring with exclusive group assignment. Each study maps to exactly one group (or a set for multi-region studies like CT abdomen/pelvis). Relevance requires group intersection.

**Group priority order** (checked top-down so higher-priority groups win):
1. Breast imaging (mammography, tomosynthesis, US breast)
2. Cardiac (echo, SPECT myocardial, CTA coronary)
3. DXA / bone density
4. Brain / intracranial
5. Neck (thyroid, carotid, soft tissue neck)
6. Whole-body oncology / nuclear medicine (PET, bone scan)
7. GI / fluoroscopy
8. Spine (cervical / thoracic / lumbar — separate groups)
9. Chest / pulmonary
10. Abdomen / Pelvis (can hold both)
11. Extremity (joint + laterality, e.g., `extremity_knee_lt`)
12. Peripheral vascular

**Key cross-group rules:**
- `whole_body` (PET/bone scan) is relevant to `chest`, `abdomen`, `pelvis`, `neck` but NOT `breast`, `cardiac`, `brain`, or specific spine levels.
- Adjacent spine levels (`spine_c ↔ spine_t ↔ spine_l`) are in separate groups — different levels are not relevant to each other.
- Adjacent extremity joints (e.g., knee ↔ femur) are relevant on the same side only.

**Result on public split:** ~94.75%

### v2.1 — Bug Fixes (iterative)

Each bug was identified by analyzing the top false-positive and false-negative descriptions.

| Bug | Fix | Impact |
|-----|-----|--------|
| `\bw/\b` consumed `w/o` prefix | Added negative lookahead: `\bw/(?![a-z&])` | Fixed normalization |
| `CAD` → "coronary artery disease" broke mammography | Removed `\bcad\b` expansion (CAD = Computer-Aided Detection in mammo context) | +FP fix for breast |
| "thoracic spine" matched chest | Moved spine detection BEFORE chest in priority | Fixed misclassification |
| `\bmammograph\b` didn't match "mammography" | Removed trailing `\b` on prefix pattern | +FN fix for breast |
| `\brib\b` didn't match "ribs" | Changed to `\bribs?\b` | +FN fix for chest |
| `ABD_PEL` not recognized | Added `text.replace("_", " ")` before regex (Python's `\w` treats `_` as word char) | Fixed CT ABD_PEL |

### v2.2 — Systematic FP/FN Analysis

Ran full public-split evaluation to count errors per description, then fixed root causes:

**Abbreviation expansions added:**
- `rgt` → right, `uppr` → upper, `srvy` → survey
- `plv` → pelvis, `pul` → pulmonary, `extrem` → extremity
- `le` → lower extremity, `ue` → upper extremity
- `abdominl` → abdominal, `cntrs` → contrast

**Pattern fixes:**
- `endovag` / `transvag` / `ovari`: moved outside `\b...\b` group or added optional suffix — these are prefixes, the trailing `\b` prevented matching "endovaginal", "transvaginal", "ovarian"
- `pancrea(?:s|tic|titis)?` — fixed for "pancreas", "pancreatic"
- `cholang` / `enterograph` / `colonograph` — moved to prefix position (no trailing `\b`)
- `mediastin` — same prefix fix for "mediastinum", "mediastinal"
- `transthorac` / `transesoph` / `myocard` — prefix fix for cardiac patterns

**New patterns added:**
- Abdomen: `enterograph`, `colonograph`, `paracentesis`, `nephrostomy`, `gastric`
- Chest: `thoracentesis`
- Cardiac: `ffr` (CT FFR = fractional flow reserve)
- Breast: `seed\s+locali` (prefix for "seed localization"), `dx\s+bilateral`
- Whole-body: `headneck\s*body` (for PET CT HEADNECK BODY)

**Priority / logic fixes:**
- `NM lymphocnt breast inj only`: sentinel node injection contains "breast" but is NOT a breast imaging study — added `_LYMPH_INJECT_RE` pre-check that returns `set()`
- `VAS transcranial doppler`: moved from brain to `vascular_peripheral` — TCD measures blood velocity and is not comparable to morphological brain CT/MRI
- `US head and neck`: added "head and neck" check BEFORE brain priority (standalone "head" was matching brain)
- `CT CAP`: added `_CAP_RE` returning `{chest, abdomen, pelvis}` as multi-region study
- `CT upper/lower extremity`: added `arm`/`leg` patterns matching "upper/lower extremity" with optional side word between

**Final accuracy on public split: 95.30%**

---

## Results Summary

| Version | Accuracy | Notes |
|---------|----------|-------|
| Naive all-False baseline | 76.2% | |
| v1 (modality + region scoring) | ~89% | adjacency FPs, many breast FNs |
| v2 (comparison-group architecture) | 94.75% | major rewrite |
| v2.2 (systematic bug fixes) | **95.30%** | 92 additional correct predictions |

**Public split final:** TP=5,780 FP=510 TN=20,537 FN=787  
Precision=0.919 Recall=0.880

---

## Remaining Error Analysis

Top residual FP sources:
- Plain chest X-rays (`CHEST 2 VIEW`, `XR Chest 1V`) as priors for cardiac current studies — these are False ~85% of the time but we predict True when current is a CT (which IS relevant). Modality-specific cross-group rules could fix this.
- `NM bone scan whole body` — relevant to chest/abdomen/pelvis current but False for some (wrong group assignment on current study side).

Top residual FN sources:
- CT CHEST prior with cardiac current (ECHO TTE, CT FFR) — chest↔cardiac cross-group; the relationship is asymmetric and modality-dependent (CT chest IS relevant to cardiac current, but cardiac studies are rarely relevant to plain chest X-ray current).
- `VAS transcranial doppler` as prior for brain current — moved to vascular_peripheral to reduce FPs, accepting some FN loss (net +13 correct).
- `CT guided FNA` — biopsy descriptions rarely state the anatomy of the targeted lesion, making them ungroupable.

---

## Next-Step Improvements

### 1. Modality-Aware Cross-Group Rules
The biggest remaining error source is chest CT being relevant to cardiac studies but chest X-ray not being relevant. Adding modality detection into the relevance function (e.g., `chest_ct` ↔ `cardiac = True`, `chest_xr` ↔ `cardiac = False`) would address ~80 FNs without introducing many FPs.

### 2. Asymmetric Relevance
The data shows that relevance is sometimes asymmetric: CT CHEST is a relevant prior for a current ECHO TTE, but ECHO TTE is rarely a relevant prior for a current chest CT. A directed-graph relevance model (rather than symmetric group intersection) would capture this.

### 3. CTA Head ↔ CTA Carotid Cross-Group
CT angiography of the carotid (neck group) is relevant ~65% of the time when the current study is a brain CT angio. Routing CTA carotid to `{neck, brain}` would yield ~+14 net correct predictions. Not yet implemented due to risk of overfitting to naming patterns in the public split.

### 4. NLP-Based Group Detection
A lightweight NLP model (e.g., a small BERT fine-tuned on radiology terms) could replace the regex comparison-group detection. This would handle:
- Misspellings (`ABDOMINL`, `CERVICL`)
- Novel abbreviations not in the expansion table
- Multi-language institution names

### 5. Calibrated Threshold
The current threshold (0.45) is uniform. A per-group threshold (e.g., lower for breast/mammography given high baseline recall expectations, higher for extremity due to side-specificity) could improve both precision and recall.

### 6. Temporal Patterns
Some study types have known temporal patterns (e.g., annual mammography screening is always relevant; incidental adrenal nodule follow-up has 6/12/24-month protocols). Encoding these protocol-aware time windows could improve accuracy for longitudinal studies.
