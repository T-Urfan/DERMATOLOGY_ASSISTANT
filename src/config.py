"""
Configuration and constants for the Dermatology Assistant Skin Lesion
Classification and Risk Assessment System.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
"""

from pathlib import Path

# ==============================================================================
# 1. FILE SYSTEM PATHS
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLES_DATA_DIR = DATA_DIR / "samples"

# Metadata paths
RAW_METADATA_CSV = RAW_DATA_DIR / "HAM10000_metadata.csv"
TRAIN_METADATA_CSV = PROCESSED_DATA_DIR / "train_metadata.csv"
VAL_METADATA_CSV = PROCESSED_DATA_DIR / "val_metadata.csv"
TEST_METADATA_CSV = PROCESSED_DATA_DIR / "test_metadata.csv"

# Models and checkpoints
MODELS_DIR = BASE_DIR / "models"
BEST_MODEL_CHECKPOINT = MODELS_DIR / "best_model.pth"
EVALUATION_METRICS_JSON = BASE_DIR / "reports" / "test_metrics.json"

# ==============================================================================
# 2. HAM10000 CLASS DEFINITIONS & MAPPINGS
# ==============================================================================
# Diagnostic code to index mapping
CLASS_MAP = {
    "akiec": 0,
    "bcc": 1,
    "bkl": 2,
    "df": 3,
    "mel": 4,
    "nv": 5,
    "vasc": 6,
}

# Reverse mapping: index to diagnostic code
INDEX_TO_CLASS = {v: k for k, v in CLASS_MAP.items()}

# Human-readable medical nomenclature
CLASS_NAMES = {
    "akiec": "Actinic Keratoses / Intraepithelial Carcinoma",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis-like Lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevi",
    "vasc": "Vascular Lesions",
}

# Clinical descriptions for patient education and doctor reference
CLASS_DESCRIPTIONS = {
    "akiec": (
        "Non-invasive pre-cancerous lesion or intraepithelial carcinoma caused "
        "by cumulative ultraviolet damage. Potential to progress to invasive "
        "squamous cell carcinoma if untreated."
    ),
    "bcc": (
        "The most prevalent malignant skin neoplasm. Slow-growing, rarely "
        "metastasizes, but can cause substantial local tissue destruction."
    ),
    "bkl": (
        "Common benign skin lesion encompassing seborrheic keratoses, solar "
        "lentigines, and lichen-planus like keratoses. Completely benign."
    ),
    "df": (
        "Benign cutaneous fibrohistiocytic lesion presenting as a firm dermal "
        "nodule, frequently displaying a characteristic central dimple on pinch."
    ),
    "mel": (
        "Highly malignant neoplasm originating from melanocytes. Responsible "
        "for the vast majority of skin cancer deaths. Early surgical excision "
        "is critical for survival."
    ),
    "nv": (
        "Common melanocytic nevus (mole). Benign proliferation of pigment-"
        "producing melanocytes."
    ),
    "vasc": (
        "Benign vascular anomaly or proliferation (cherry angioma, angiokeratoma, "
        "or pyogenic granuloma)."
    ),
}

# ==============================================================================
# 3. CLINICAL RISK & REFERRAL STRATIFICATION
# ==============================================================================
# Risk Tiers: HIGH, MEDIUM, LOW
RISK_MAPPING = {
    "mel": {
        "tier": "High Risk",
        "severity": "danger",
        "urgency": "Immediate Referral Required",
        "action": (
            "Suspected Melanoma. Urgent face-to-face consultation with a board-certified "
            "dermatologist for dermoscopic assessment and prompt excisional biopsy."
        ),
    },
    "bcc": {
        "tier": "High Risk",
        "severity": "danger",
        "urgency": "Specialist Referral Recommended",
        "action": (
            "Suspected Basal Cell Carcinoma. Consult a dermatologist or dermatologic "
            "surgeon for staging and definitive excision/curettage."
        ),
    },
    "akiec": {
        "tier": "Medium Risk",
        "severity": "warning",
        "urgency": "Clinical Evaluation & Monitoring",
        "action": (
            "Suspected Pre-Malignant Lesion (Actinic Keratosis). Clinical evaluation "
            "advised. Consider cryotherapy, topical 5-FU, or serial dermoscopy."
        ),
    },
    "bkl": {
        "tier": "Low Risk",
        "severity": "success",
        "urgency": "Routine Care / Observation",
        "action": (
            "Benign Keratosis-like appearance. Routine skin check. Seek medical "
            "review if rapid change, bleeding, or itching occurs."
        ),
    },
    "nv": {
        "tier": "Low Risk",
        "severity": "success",
        "urgency": "Routine Observation",
        "action": (
            "Benign Melanocytic Nevus. Follow routine ABCDE self-monitoring guidelines "
            "(Asymmetry, Border, Color, Diameter, Evolution)."
        ),
    },
    "df": {
        "tier": "Low Risk",
        "severity": "success",
        "urgency": "Routine Observation",
        "action": (
            "Benign Dermatofibroma appearance. No immediate surgical intervention "
            "warranted unless symptomatic or subject to chronic irritation."
        ),
    },
    "vasc": {
        "tier": "Low Risk",
        "severity": "success",
        "urgency": "Routine Observation",
        "action": (
            "Benign Vascular Lesion. Standard clinical monitoring. Review if recurrent "
            "hemorrhage or rapid growth occurs."
        ),
    },
}

# Thresholds for heuristic triage overrides
MELANOMA_RECALL_THRESHOLD = 0.30  # Flag high risk if P(mel) exceeds 30% even if not argmax
MALIGNANCY_COMBINED_THRESHOLD = 0.40  # Flag medium risk if sum(mel, bcc, akiec) exceeds 40%

# Mandatory Medical Disclaimer
MEDICAL_DISCLAIMER = (
    "IMPORTANT MEDICAL DISCLAIMER:\n"
    "This application is a student software project developed for academic research "
    "and demonstration purposes under AI2002 (Artificial Intelligence). It is NOT an "
    "FDA-approved or CE-marked medical device. Predictions generated by this system "
    "do NOT constitute a formal clinical diagnosis and should NEVER replace professional "
    "medical evaluation by a licensed dermatologist or medical practitioner."
)

# ==============================================================================
# 4. MODEL HYPERPARAMETERS & INPUT SPECS
# ==============================================================================
IMAGE_SIZE = (224, 224)
INPUT_CHANNELS = 3
NUM_CLASSES = 7

# Standard ImageNet normalization coefficients
NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]

# Default Training Hyperparameters (aligned with 25-epoch two-stage protocol)
BATCH_SIZE = 32
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
NUM_EPOCHS = 25
PATIENCE = 5  # Early stopping patience
RANDOM_SEED = 42

# Target Train / Val / Test split ratios (StratifiedGroupKFold on lesion_id -> ~67 / 13 / 20)
TRAIN_RATIO = 0.67
VAL_RATIO = 0.13
TEST_RATIO = 0.20
