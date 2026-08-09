import os
from pathlib import Path

# ==============================================================================
# ReturnIQ AI Engine Configuration
# ==============================================================================
# IMPORTANT: The similarity thresholds defined below are INITIAL CALIBRATION
# VALUES for Phase 1. They are NOT hard-coded production thresholds and should
# be tuned/calibrated based on empirical evaluation on validation datasets.
# ==============================================================================

# Thresholds for decision engine
MATCH_THRESHOLD = 0.82       # Cosine similarity >= 0.82 classified as MATCH
UNCERTAIN_THRESHOLD = 0.65   # Cosine similarity between 0.65 and 0.82 classified as UNCERTAIN
                             # Cosine similarity < 0.65 classified as MISMATCH

# Model Configuration
# Pretrained OpenAI CLIP model loaded via Hugging Face Transformers
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

# Retrieval Settings
TOP_K_MATCHES = 5

# Data Paths
BASE_DIR = Path(__file__).parent.resolve()
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"
METADATA_CSV = DATA_DIR / "metadata.csv"
