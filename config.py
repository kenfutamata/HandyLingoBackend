# ============================================================
#  config.py  —  Shared settings for the entire project
# ============================================================

import os

# ── Dataset ──────────────────────────────────────────────────
# Words / phrases you want to recognise.
# Add or remove entries freely; re-run the full pipeline after changes.
LABELS = [
    "hello",
    "thank_you",
    "yes",
    "no",
    "please",
    "i_love_you",
    "okay",
    "(none)"
]

# Root folder that holds every sample recording
DATASET_DIR = "dataset"

# ── Recording settings ────────────────────────────────────────
SAMPLES_PER_LABEL = 1000        # how many recordings to collect per word
FRAMES_PER_SAMPLE = 30        # frames captured per recording (≈ 1 second @ 30 fps)

# ── MediaPipe keypoint settings ──────────────────────────────
# 21 landmarks × (x, y, z) = 63 values per hand
# We track BOTH hands → 126 values per frame
# Pose adds 33 landmarks × 4 values = 132 values
# Total features per frame = 126 + 132 = 258
HAND_FEATURES   = 21 * 3 * 2   # left + right hand
POSE_FEATURES   = 33 * 4        # pose landmarks (x, y, z, visibility)
FEATURES_PER_FRAME = HAND_FEATURES + POSE_FEATURES  # 258

# ── Paths ─────────────────────────────────────────────────────
KEYPOINTS_DIR  = "keypoints"   # .npy files go here
MODEL_PATH     = "model/sign_language_model.h5"
LABEL_MAP_PATH = "model/label_map.npy"
LOG_DIR        = "model/logs"

os.makedirs(DATASET_DIR,  exist_ok=True)
os.makedirs(KEYPOINTS_DIR, exist_ok=True)
os.makedirs("model",       exist_ok=True)
os.makedirs(LOG_DIR,       exist_ok=True)

# ── Training hyper-parameters ─────────────────────────────────
EPOCHS         = 100
BATCH_SIZE     = 32
LEARNING_RATE  = 1e-3
VALIDATION_SPLIT = 0.15
TEST_SPLIT       = 0.15

# ── Inference ─────────────────────────────────────────────────
PREDICTION_THRESHOLD = 0.90   # minimum confidence to show a prediction
SENTENCE_COOLDOWN    = 2.0    # seconds before the same word is repeated
TTS_LANG             = "en"   # language for gTTS  ("fil" for Filipino)
