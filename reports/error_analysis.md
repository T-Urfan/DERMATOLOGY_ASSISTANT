# Model Error Analysis Report
**AI2002 – Artificial Intelligence | Fall 2026**

## 1. Most Frequently Confused Diagnostic Pairs
- **Actual `MEL` -> Predicted `NV`:** 69 cases
- **Actual `NV` -> Predicted `MEL`:** 51 cases
- **Actual `BKL` -> Predicted `NV`:** 35 cases
- **Actual `BKL` -> Predicted `MEL`:** 22 cases
- **Actual `NV` -> Predicted `BKL`:** 21 cases
- **Actual `MEL` -> Predicted `BKL`:** 19 cases
- **Actual `BKL` -> Predicted `AKIEC`:** 17 cases
- **Actual `BCC` -> Predicted `AKIEC`:** 15 cases

## 2. Key Observations & Limitations
- Visually overlapping pigmented lesions (`MEL` vs `NV` vs `BKL`) account for the primary off-diagonal confusion due to shared color distributions and dermoscopic pigment networks.
- Minority categories (`DF` and `VASC`) have very low test support, increasing variance in precision and recall despite smoothed class weights.
- Standard 224x224 downscaling compresses fine-grained vascular loops and atypical pigment dots.
