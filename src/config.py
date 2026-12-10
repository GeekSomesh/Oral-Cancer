"""Project-wide paths, constants and the RED / AMBER / GREEN triage definitions."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
CACHE_DIR = DATA_PROCESSED / "cache"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".tif", ".tiff"}
SEED = 42
CLASS_NAMES = ["non_cancer", "cancer"]  # index 1 = positive class (malignant-like)

# Image sources -> short names used everywhere in the project.
#   kind="folders": one sub-folder per category;  kind="coco": categories from COCO json annotations;
#   kind="srilanka": categories from the dataset's metadata (see data_utils.list_srilanka)
SOURCES = {
    "zaidpy_v1": dict(
        root=DATA_RAW / "zaidpy_oral_cancer" / "Oral Cancer" / "Oral Cancer Dataset", kind="folders",
        kaggle="zaidpy/oral-cancer-dataset", origin="Kaggle, web-collected (project brief)"),
    "zaidpy_v2": dict(
        root=DATA_RAW / "zaidpy_oral_cancer" / "Oral cancer Dataset 2.0" / "OC Dataset kaggle new", kind="folders",
        kaggle="zaidpy/oral-cancer-dataset", origin="Kaggle, web-collected (project brief)"),
    "shivam": dict(
        root=DATA_RAW / "shivam_lips_tongue" / "OralCancer", kind="folders",
        kaggle="shivam17299/oral-cancer-lips-and-tongue-images", origin="Kaggle, web-collected (project brief)"),
    "chandrashekar": dict(
        root=DATA_RAW / "chandrashekar_oral_lesions" / "Oral Images Dataset" / "original_data", kind="folders",
        kaggle="mohamedgobara/oral-lesions-malignancy-detection-dataset",
        origin="Mendeley 10.17632/mhjyrn35p4.2 - mobile/intra-oral camera, Karnataka (India); originals only"),
    "photomoci": dict(
        root=DATA_RAW / "photomoci", kind="coco",
        kaggle="marcoparola7/poci-photographic-oral-cancer-imaging-dataset",
        origin="PhotoMOCI, Univ. Pisa & Palermo (Italy) - clinical photographs"),
    "srilanka": dict(
        root=DATA_RAW / "srilanka_oral_cavity", kind="srilanka",
        kaggle="nazzmullxdxd/oral-cavity-images-for-oral-cancer",
        origin="Piyarathne et al., Oral Oncology 2024 - mobile-phone photos, Sri Lanka"),
}

# original category (lower-case) -> 1 cancer / 0 non-cancer / None = kept out of the binary task
CATEGORY_LABEL = {
    "cancer": 1, "non cancer": 0, "non-cancer": 0,                 # zaidpy / shivam folders
    "malignant_lesions": 1, "benign_lesions": 0,                   # chandrashekar folders
    "neoplastic": 1, "aphthous": 0, "traumatic": 0,                # PhotoMOCI
    "oral cancer": 1, "healthy": 0, "benign": 0, "opmd": None,     # Sri Lanka
}

# Exactly the three indicator concepts the project specification asks for.
TRIAGE = {
    "RED": {
        "research_meaning": "Malignant-like pattern / referral flag",
        "required_response": "Clinical assessment; not a confirmed cancer diagnosis.",
    },
    "AMBER": {
        "research_meaning": "Poor image or uncertain output",
        "required_response": "Recapture or request expert review.",
    },
    "GREEN": {
        "research_meaning": "Lower model score on an accepted image",
        "required_response": "Does not mean healthy or cancer-free.",
    },
}

DISCLAIMER = (
    "Research prototype trained on a few thousand public oral photographs (web-collected Kaggle sets "
    "and clinical photo collections from India, Italy and Sri Lanka) without prospective clinical "
    "validation. It is not a medical device and cannot diagnose or rule out oral cancer. Any persistent "
    "ulcer, red/white patch, lump or non-healing sore (> 2 weeks) should be examined by a dentist or doctor."
)
