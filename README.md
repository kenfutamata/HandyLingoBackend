# Sign Language to Text & Audio — Full Setup Guide
## Using PyCharm + Python 3.10

---

## 📁 Project Structure

```
sign_language_project/
│
├── config.py                   # All settings (labels, paths, hyperparams)
├── requirements.txt            # Python dependencies
│
├── 1_collect_images.py         # STEP 1 — Webcam data collection
├── 2_extract_keypoints.py      # STEP 2 — MediaPipe keypoint extraction
├── 3_train_model.py            # STEP 3 — LSTM model training
├── 4_realtime_inference.py     # STEP 4 — Live recognition + TTS
│
├── import_existing_images.py   # (Optional) Import pre-existing image sequences
│
├── dataset/                    # Created automatically
│   ├── hello/
│   │   ├── sample_000/
│   │   │   ├── 0000.jpg
│   │   │   └── ...
│   │   └── sample_001/
│   └── thank_you/
│
├── keypoints/                  # Created automatically
│   ├── hello/
│   │   ├── sample_000.npy
│   │   └── ...
│   └── thank_you/
│
└── model/                      # Created automatically
    ├── sign_language_model.h5
    ├── label_map.npy
    └── training_history.png
```

---

## ⚙️ STEP 0 — PyCharm Setup

### A. Python Interpreter
1. Open PyCharm → **File → Settings → Project → Python Interpreter**
2. Click **+** → **Add Interpreter → Add Local Interpreter**
3. Select **Virtualenv Environment** → choose **Python 3.10**
4. Click **OK**

> ⚠️ Use **Python 3.10** (not 3.11/3.12) — TensorFlow 2.13 requires it.

### B. Recommended Extensions (PyCharm Plugins)
Go to **File → Settings → Plugins** and install:
| Plugin | Purpose |
|---|---|
| **Python** (built-in) | Core Python support |
| **Jupyter** | View notebook outputs |
| **CSV Editor** | View dataset metadata CSV |
| **.env files support** | Environment variable management |
| **Rainbow CSV** | Color-coded CSV files |

### C. Install Dependencies
Open the **PyCharm Terminal** (bottom toolbar) and run:

```bash
pip install -r requirements.txt
```

> If you have a GPU, replace `tensorflow` with `tensorflow-gpu` in requirements.txt for faster training.

---

## 📝 STEP 1 — Edit config.py

Open `config.py` and set your words/phrases:

```python
LABELS = [
    "hello",
    "thank_you",
    "yes",
    "no",
    "please",
    # Add your own words here
]

SAMPLES_PER_LABEL = 50      # recordings per word (increase for better accuracy)
FRAMES_PER_SAMPLE = 30      # frames per recording (~1 second)
```

> **For Filipino Sign Language (FSL):** Change `TTS_LANG = "fil"` at the bottom.

---

## 🎥 STEP 2 — Collect Images (if you don't have images yet)

Run `1_collect_images.py` in PyCharm:
- Right-click the file → **Run '1_collect_images'**

Controls:
| Key | Action |
|---|---|
| `S` | Start recording a sample |
| `Q` | Quit |

The script will cycle through each word in your LABELS list automatically.

> If you already have images numbered `0.jpg ... 999.jpg`, use `import_existing_images.py` instead.

### Folder structure after this step:
```
dataset/
└── hello/
    ├── sample_000/
    │   ├── 0000.jpg
    │   ├── 0001.jpg
    │   └── ... (30 frames)
    └── sample_001/
        └── ...
```

---

## 🖐️ STEP 3 — Extract Keypoints

Run `2_extract_keypoints.py`:
- Right-click → **Run '2_extract_keypoints'**

This reads every `.jpg` frame, runs **MediaPipe Holistic**, and saves a `.npy` file for each sample.

Each `.npy` file has shape: **(30 frames × 258 features)**

Features breakdown:
- 63 values — Left hand (21 landmarks × x,y,z)
- 63 values — Right hand (21 landmarks × x,y,z)
- 132 values — Pose (33 landmarks × x,y,z,visibility)

---

## 🧠 STEP 4 — Train the Model

Run `3_train_model.py`:
- Right-click → **Run '3_train_model'**

Expected output:
```
Train   : 1750
Val     : 375
Test    : 375

Epoch 1/100 ...
Epoch 2/100 ...
...

Test Accuracy : 95.47%
Model saved → model/sign_language_model.h5
```

Training takes **5–30 minutes** depending on your dataset size and hardware.

### View training charts:
- `model/training_history.png` — accuracy & loss curves
- For TensorBoard: run `tensorboard --logdir model/logs` in terminal

---

## 🎯 STEP 5 — Real-Time Recognition

Run `4_realtime_inference.py`:
- Right-click → **Run '4_realtime_inference'**

The HUD shows:
| Element | Description |
|---|---|
| Top-left text | Predicted word |
| Top-right % | Confidence score |
| Blue bar | Frame buffer fill (fills up as you sign) |
| Bottom bar | Running sentence |

Controls:
| Key | Action |
|---|---|
| `C` | Clear the sentence |
| `Q` | Quit |

---

## 🔧 Troubleshooting

| Problem | Fix |
|---|---|
| `No module named mediapipe` | Run `pip install mediapipe` |
| `No module named tensorflow` | Run `pip install tensorflow==2.13.0` |
| Webcam not opening | Change `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)` |
| Low accuracy | Add more samples, more diverse signers |
| TTS not working | Check internet connection (gTTS needs internet) |
| PyCharm can't find packages | Make sure the virtualenv interpreter is selected |

---

## 📈 Improving Accuracy

1. **More samples** — aim for 100–200 per word
2. **Diverse signers** — record multiple people
3. **Vary lighting & background**
4. **Data augmentation** — flip, rotate, scale frames
5. **More epochs** — increase `EPOCHS = 200` in config.py
6. **Larger model** — add more LSTM layers in train_model.py

---

## 📦 Recommended Python Version
**Python 3.10.x** — download from https://www.python.org/downloads/release/python-31011/
