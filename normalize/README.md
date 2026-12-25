# Dataset Normalization Pipeline

A preprocessing pipeline that filters, aligns, parses, and normalizes facial images for age-estimation training.

## Pipeline Overview

`normalize_dataset.py` takes a raw metadata CSV (`../data/age.csv`) and processes each image through the following stages:

1. **Metadata & Color Filtering:** Keeps ages `0–100`, removes grayscale/missing images (via parallel RGB channel-difference checks), and retains only people with at least 2 distinct ages.
2. **Pose & Landmark Check (MediaPipe):** Detects faces using `FaceLandmarker`, keeping only single-face images with complete 478 landmarks inside the frame and head pose within `±15°` yaw/pitch.
3. **FFHQ-Style Alignment:** Aligns and crops each face to `256×256` using eye and mouth landmark centers, with reflect-padding and Gaussian/median edge blending.
4. **Semantic Parsing & Filtering (SegFormer):** Uses `jonathandinu/face-parsing` (CelebAMask-HQ classes) to reject images with forehead-covering hats (`>2%` upper-half ratio) or dark/occluding sunglasses (keeping clear eyeglasses), then replaces background, hats, and clothing with neutral gray `(128, 128, 128)`.
5. **Conditional Illumination Normalization (CLAHE):** Measures lightness (`L` channel in LAB space) on skin/nose pixels only and applies CLAHE when the face is too dark, too bright, unevenly lit left-to-right, or has extreme contrast.

## Prerequisites

* Python virtual environment (`.venv`) with:
  `opencv-python`, `torch`, `numpy`, `pandas`, `scipy`, `pillow`, `tqdm`, `mediapipe`, `transformers`

## Pretrained Models & Citations

This pipeline relies on two pretrained models:

1. **MediaPipe Face Landmarker (`face_landmarker.task`)**
   * **Role:** Single-face detection, 478-point 3D facial landmark extraction, and 4×4 pose matrix estimation (`yaw`, `pitch`, `roll`) for filtering and FFHQ-style alignment.
   * **License:** Apache 2.0 (per component model cards).
   * **References:**
     * Google AI Edge Documentation: https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker
     * Hugging Face Model Card (`litert-community/MediaPipe-FaceLandmarker`): https://huggingface.co/litert-community/MediaPipe-FaceLandmarker

2. **Face Parsing (`jonathandinu/face-parsing`)**
   * **Role:** SegFormer semantic segmentation model (fine-tuned from `nvidia/mit-b5` on CelebAMask-HQ) used to detect headwear/sunglasses, mask out background/clothing/hats, and isolate facial skin pixels for CLAHE lighting checks.
   * **License:** Non-commercial research and educational purposes only.
   * **Citation:**
     ```bibtex
     @article{dinu2022face,
       title={Face parsing model},
       author={Dinu, Jonathan},
       journal={https://hf-mirror.com/jonathandinu/face-parsing},
       year={2022}
     }
     ```

## Output: `normalized_data.csv`

When you run `normalize_dataset.py`, it automatically creates `normalized_data.csv` in the **`normalize/`** folder (the same directory you run the script from) and saves cleaned `256×256` PNG images to `normalized_data/{idx:06d}.png`.

Each row corresponds to an image processed from `../data/age.csv`, logged incrementally as the script runs (both kept and rejected images are recorded so the script can resume safely):

| Column | Description |
| :--- | :--- |
| `idx` | Row index from the filtered dataset (matches output PNG filename) |
| `name` | Person identifier |
| `age` | Age label (`0–100`) |
| `src_path` | Path to the original input image |
| `out_path` | Path to the normalized PNG (`None` if rejected) |
| `keep` | `True` if the image passed all checks, `False` otherwise |
| `reason` | `"ok"` or the rejection/error reason |
| `yaw`, `pitch`, `roll` | Estimated head pose angles in degrees (kept images only) |
| `illum_applied` | Whether CLAHE lighting normalization was applied (kept images only) |
| `illum_reason` | Lighting check result or trigger reason (kept images only) |