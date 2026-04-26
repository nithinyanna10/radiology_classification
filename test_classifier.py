"""Smoke tests for the radiology relevance classifier."""

from datetime import date
from classifier import (
    normalize_description,
    extract_modality,
    extract_body_region,
    extract_keywords,
    relevance_score,
    predict_relevant,
)
predict_relevt = predict_relevant  # keep old name working in test bodies


def test_normalize():
    assert "with" in normalize_description("CT w/ contrast")
    assert "without" in normalize_description("MRI w/o contrast")
    assert "chest xray" in normalize_description("CXR")


def test_modality():
    assert extract_modality("CT Chest w/ contrast") == "CT"
    assert extract_modality("MRI Brain without contrast") == "MRI"
    assert extract_modality("Digital Mammogram Bilateral") == "MG"
    assert extract_modality("Bone Scan whole body") == "NM"
    assert extract_modality("PET CT Whole Body") == "PET"
    assert extract_modality("US Abdomen") == "US"
    assert extract_modality("Chest X-Ray PA and Lateral") == "XR"


def test_body_region():
    assert "chest" in extract_body_region("CT Chest w/ contrast")
    assert "brain" in extract_body_region("MRI Brain w/o contrast")
    assert "breast" in extract_body_region("Digital Mammogram Bilateral")
    assert "abdomen" in extract_body_region("CT Abdomen Pelvis") or \
           "abdomen_pelvis" in extract_body_region("CT Abdomen Pelvis")


def test_keywords():
    kw = extract_keywords("CT Chest for lung cancer staging post-op follow-up")
    assert "cancer" in kw
    assert "staging" in kw
    assert "post_op" in kw


def test_relevance_same_modality_region():
    score = relevance_score("CT Chest", "CT Chest w contrast")
    assert score >= 0.7, f"Expected >= 0.7 got {score}"


def test_relevance_different_region():
    score = relevance_score("CT Chest", "MRI Brain")
    assert score == 0.0, f"Expected 0.0 (hard veto) got {score}"


def test_relevance_cross_modality():
    score = relevance_score("CT Chest", "CXR PA and Lateral")
    assert 0.3 <= score <= 0.9, f"Expected moderate score got {score}"


def test_relevance_mammography():
    score = relevance_score(
        "Screening Mammogram Bilateral",
        "Diagnostic Mammogram Left Breast",
    )
    assert score >= 0.5, f"Expected >= 0.5 got {score}"


def test_relevance_time_decay():
    recent = relevance_score(
        "CT Abdomen Pelvis",
        "CT Abdomen",
        current_date=date(2025, 1, 1),
        prior_date=date(2024, 12, 1),  # 31 days ago
    )
    old = relevance_score(
        "CT Abdomen Pelvis",
        "CT Abdomen",
        current_date=date(2025, 1, 1),
        prior_date=date(2014, 1, 1),  # ~11 years ago
    )
    assert recent > old, f"Recent ({recent}) should > old ({old})"


def test_predict_relevt_basic():
    current = "CT Chest with contrast"
    priors = [
        {"description": "CT Chest without contrast", "study_date": "2024-10-01",
         "current_date": "2025-01-01"},
        {"description": "MRI Brain without contrast", "study_date": "2024-06-01",
         "current_date": "2025-01-01"},
        {"description": "X-Ray Chest PA and Lateral", "study_date": "2024-11-01",
         "current_date": "2025-01-01"},
    ]
    results = predict_relevt(current, priors)
    assert results[0] is True,  "Same modality/region CT chest should be relevant"
    assert results[1] is False, "MRI Brain vs CT Chest should not be relevant"
    assert results[2] is True,  "CXR should be relevant to CT Chest"


def test_predict_cancer_staging():
    current = "PET CT Whole Body for lymphoma staging"
    priors = [
        {"description": "CT Chest Abdomen Pelvis for lymphoma staging"},
        {"description": "CT Chest with contrast"},
        {"description": "MRI Brain"},
    ]
    results = predict_relevt(current, priors)
    assert results[0] is True,  "Staging CT should be relevant to staging PET"
    assert results[1] is True,  "CT Chest relevant to whole body PET"
    # MRI Brain may or may not be relevant depending on threshold — just ensure no crash


if __name__ == "__main__":
    tests = [
        test_normalize,
        test_modality,
        test_body_region,
        test_keywords,
        test_relevance_same_modality_region,
        test_relevance_different_region,
        test_relevance_cross_modality,
        test_relevance_mammography,
        test_relevance_time_decay,
        test_predict_relevt_basic,
        test_predict_cancer_staging,
    ]
    passed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {t.__name__}: {e}")
        except Exception as e:
            print(f"  ERROR {t.__name__}: {e}")
    print(f"\n{passed}/{len(tests)} passed")
