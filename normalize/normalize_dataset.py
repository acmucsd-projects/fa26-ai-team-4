from concurrent.futures import ThreadPoolExecutor
import os
import cv2
import torch
import numpy as np
import pandas as pd
import scipy.ndimage
import PIL.Image
from tqdm import tqdm
import mediapipe as mp
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation

df = pd.read_csv("../data/age.csv")

# 1. Remove rows with age < 0 or age > 100
df_age = df[(df["age"] >= 0) & (df["age"] <= 100)].copy()

# 2. Color mode classifier
def classify_color_mode(img_path):
    # IMREAD_UNCHANGED preserves 1-channel grayscale images
    image = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        return "MISSING"

    # Single-channel (2D) or explicit 1-channel image
    # RGB images have 3 dimensions: (height, width, 3) where 3 is Blue, Green, Red
    # Grayscale images have 2 dimensions: (height, width), or 3 dimensions with depth 1: (height, width, 1)
    if image.ndim == 2 or image.shape[2] == 1:
        return "GRAYSCALE"

    # Downsample to 64x64 pixels
    small = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)

    # Uses slicing to point directly at the existing color layers
    b = small[:, :, 0]
    g = small[:, :, 1]
    r = small[:, :, 2]

    # Grayscale images have roughly equal Blue, Green, and Red
    channel_difference = (
        cv2.absdiff(r, g).mean()
        + cv2.absdiff(g, b).mean()
        + cv2.absdiff(b, r).mean()
    ) / 3.0

    return "GRAYSCALE" if channel_difference < 3 else "RGB"

# Process images in parallel using threads
num_workers = min(16, (os.cpu_count() or 4) * 2)
with ThreadPoolExecutor(max_workers=num_workers) as executor:
    df_age["color_mode"] = list(
        executor.map(classify_color_mode, df_age["directory"])
    )

# Keep only RGB photos
df_rgb = df_age[df_age["color_mode"] == "RGB"].copy()

# Group by person and count distinct ages
per_person = df_rgb.groupby("name").agg(
    distinct_ages=("age", "nunique"),
)

# Keep only people with at least 2 distinct ages
valid_names = per_person[per_person["distinct_ages"] >= 2].index
df_no_double = df_rgb[df_rgb["name"].isin(valid_names)].copy()

# 3. Functions for facial landmarks detection using MediaPipe
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

## 1. Initialize FaceLandmarker once (reuse it across your whole dataset)
def create_landmarker():
    return FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="face_landmarker.task"),  # Points to the downloaded file
        running_mode=VisionRunningMode.IMAGE,  # Tells it we are processing standalone photos (not video)
        num_faces=10,                           # How many faces to look for
        output_facial_transformation_matrixes=True,    # Return 4×4 matrix to calculate yaw and pitch
        min_face_detection_confidence=0.7,     # Controls how sure the face detector has to be that there is a face inside the bounding box
        min_face_presence_confidence=0.7,      # Controls how sure it is that the 478 facial points actually represent a real, visible face inside that box
    )


## 2. Extract Yaw, Pitch, Roll (in degrees) from the 4x4 transformation matrix
def matrix_to_euler_angles(matrix_4x4: np.ndarray):
    # Take the top-left 3x3 rotation matrix (information about how the head is rotated)
    rotation_matrix = matrix_4x4[:3, :3]
    # Converts matrix math into normal degree angles and keep only the first value
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_matrix)
    # Decompose into Euler angles (pitch, yaw, roll in degrees)
    pitch, yaw, roll = angles
    # pitch = nodding up/down
    # yaw = turning left/right
    # roll = tilting ear toward shoulder
    return float(yaw), float(pitch), float(roll)

## 3. Full check for a single image
def detect_and_check_pose(
    image_path: str,
    landmarker,
    max_yaw: float = 15.0,
    max_pitch: float = 15.0,
):
    # Load image
    try:
        mp_image = mp.Image.create_from_file(image_path)
    except Exception:
        return {"keep": False, "reason": "unreadable_image"}
    result = landmarker.detect(mp_image)

    # Reject if no face found
    if not result.face_landmarks:
        return {"keep": False, "reason": "no_face_detected"}

    # Reject if multiple faces are detected (ambiguous target identity)
    if len(result.face_landmarks) > 1:
        return {"keep": False, "reason": "multiple_faces"}

    landmarks = result.face_landmarks[0]

    # Reject if landmark set is incomplete (MediaPipe outputs 478 points)
    if len(landmarks) < 478:
        return {"keep": False, "reason": "incomplete_landmarks"}

    # Check if key facial landmarks (eyes, nose tip, mouth corners) are inside the frame [0, 1]
    # left eye outer corner (33), right eye outer corner (263), nose tip (1), left mouth corner (61), and right mouth corner (291)
    key_indices = [33, 263, 1, 61, 291]
    for idx in key_indices:
        # has an .x and .y coordinate scaled from 0.0 at the left/top edge to 1.0 at the right/bottom edge
        lm = landmarks[idx]
        if not (0.0 <= lm.x <= 1.0 and 0.0 <= lm.y <= 1.0):
            return {"keep": False, "reason": "face_cropped_off_edge"}

    # Ensure transformation matrix was returned
    if not result.facial_transformation_matrixes:
        return {"keep": False, "reason": "missing_pose_matrix"}

    yaw, pitch, roll = matrix_to_euler_angles(result.facial_transformation_matrixes[0])

    # Filter outside ±15° yaw or pitch (roll is fine—Step 2 fixes it by rotating)
    if abs(yaw) > max_yaw or abs(pitch) > max_pitch:
        return {
            "keep": False,
            "reason": f"pose_out_of_range (yaw={yaw:.1f}, pitch={pitch:.1f})",
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
            "mp_image": mp_image,
            "result": result,
        }

    # Passed all checks! Convert normalized [0, 1] landmarks to pixel coordinates
    h, w = mp_image.height, mp_image.width
    pixel_landmarks = np.array([[lm.x * w, lm.y * h] for lm in landmarks])

    return {
        "keep": True,
        "reason": "ok",
        "yaw": yaw,
        "pitch": pitch,
        "roll": roll,
        "landmarks": pixel_landmarks,
        "mp_image": mp_image,
        "result": result,
    }

# 4. Align and crop using FFHQ style
def align_and_crop_ffhq(
    rgb: np.ndarray,
    pixel_landmarks: np.ndarray,
    output_size: int = 256,
    transform_size: int = 1024,
    enable_padding: bool = True,
) -> np.ndarray:
    """
    FFHQ-style alignment adapted cleanly for MediaPipe landmarks and
    small/medium IMDb-Crop images (no pre-shrink bug).
    """
    # MediaPipe eye & mouth centers
    eye_left = np.mean(pixel_landmarks[[33, 133]], axis=0)
    eye_right = np.mean(pixel_landmarks[[362, 263]], axis=0)

    eye_avg = (eye_left + eye_right) * 0.5
    eye_to_eye = eye_right - eye_left

    mouth_left = pixel_landmarks[61]
    mouth_right = pixel_landmarks[291]
    mouth_avg = (mouth_left + mouth_right) * 0.5
    eye_to_mouth = mouth_avg - eye_avg
 
    # Choose oriented crop rectangle (exact FFHQ math)
    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x /= np.hypot(*x)
    x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
    y = np.flipud(x) * [-1, 1]
    c0 = eye_avg + eye_to_mouth * 0.1

    img = PIL.Image.fromarray(rgb)

    # 4 corners: top-left, bottom-left, bottom-right, top-right
    quad = np.stack([c0 - x - y, c0 - x + y, c0 + x + y, c0 + x - y])
    qsize = np.hypot(*x) * 2

    # Pad (official FFHQ reflect-pad + Gaussian blur + median blend)
    border = max(int(np.rint(qsize * 0.1)), 3)
    pad = (
        int(np.floor(min(quad[:, 0]))),
        int(np.floor(min(quad[:, 1]))),
        int(np.ceil(max(quad[:, 0]))),
        int(np.ceil(max(quad[:, 1]))),
    )
    pad = (
        max(-pad[0] + border, 0),
        max(-pad[1] + border, 0),
        max(pad[2] - img.size[0] + border, 0),
        max(pad[3] - img.size[1] + border, 0),
    )
    if enable_padding and max(pad) > border - 4:
        pad = np.maximum(pad, int(np.rint(qsize * 0.1)))
        img_np = np.pad(
            np.float32(img),
            ((pad[1], pad[3]), (pad[0], pad[2]), (0, 0)),
            "reflect",
        )
        h, w, _ = img_np.shape
        y_grid, x_grid, _ = np.ogrid[:h, :w, :1]
        mask = np.maximum(
            1.0 - np.minimum(np.float32(x_grid) / pad[0], np.float32(w - 1 - x_grid) / pad[2]),
            1.0 - np.minimum(np.float32(y_grid) / pad[1], np.float32(h - 1 - y_grid) / pad[3]),
        )
        blur = qsize * 0.005
        img_np += (
            scipy.ndimage.gaussian_filter(img_np, [blur, blur, 0]) - img_np
        ) * np.clip(mask * 3.0 + 1.0, 0.0, 1.0)
        img_np += (np.median(img_np, axis=(0, 1)) - img_np) * np.clip(mask, 0.0, 1.0)
        img = PIL.Image.fromarray(np.uint8(np.clip(np.rint(img_np), 0, 255)), "RGB")
        quad += pad[:2]

    # Transform directly via PIL.Image.QUAD and downsample to output_size
    img = img.transform(
        (transform_size, transform_size),
        PIL.Image.Transform.QUAD,
        (quad + 0.5).flatten(),
        PIL.Image.Resampling.BILINEAR,
    )
    if output_size < transform_size:
        img = img.resize((output_size, output_size), PIL.Image.Resampling.LANCZOS)

    return np.array(img)

# 5. Parsing to remove background using CelebAMask-HQ dataset trained by jonathandinu/face-parsing
DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
MODEL_DIR = "face_parsing"

image_processor = SegformerImageProcessor.from_pretrained(MODEL_DIR)
parser_model = SegformerForSemanticSegmentation.from_pretrained(MODEL_DIR).to(DEVICE)
parser_model.eval()

def get_parsing_mask(aligned_rgb: np.ndarray) -> np.ndarray:
    """
    Runs SegFormer face parsing on a (H, W, 3) uint8 RGB image and returns
    a (H, W) int64 mask with CelebAMask-HQ class IDs (0-18).
    """
    pil_img = PIL.Image.fromarray(aligned_rgb)
    inputs = image_processor(images=pil_img, return_tensors="pt").to(DEVICE)

    # outputs.logits: (1, 19, 128, 128) — 19 raw scores per pixel, at 1/4 size
    with torch.no_grad():
        outputs = parser_model(**inputs)

    # Upsample logits back to the exact input size (256x256)
    logits = torch.nn.functional.interpolate(
        outputs.logits,
        size=aligned_rgb.shape[:2],  # (H, W)
        mode="bilinear",
        align_corners=False,
    )

    # A single winning integer label (0–18) per pixel, like 4 for left eye
    parsing_mask = logits.argmax(dim=1)[0].cpu().numpy()
    return parsing_mask

label2id = parser_model.config.label2id

DROP_LABELS = {"background", "hat", "cloth"}
KEEP_CLASSES = {cid for label, cid in label2id.items() if label not in DROP_LABELS}
FACE_MEASURE_CLASSES = {label2id["skin"], label2id["nose"]}

HAT_CLASS = label2id["hat"]        # 14
GLASSES_CLASS = label2id["eye_g"]  # 3
L_EYE_CLASS = label2id["l_eye"]    # 4
R_EYE_CLASS = label2id["r_eye"]    # 5

def mask_background_and_headwear_and_sunglasses(
    aligned_rgb: np.ndarray,
    parsing_mask: np.ndarray,
    max_hat_ratio: float = 0.02,
    min_glasses_px: int = 80,
    min_eye_px: int = 15,
    dark_lens_threshold: float = 70.0,
    bg_color: tuple[int, int, int] = (128, 128, 128),
) -> dict:
    """
    Filters out hats and sunglasses (while keeping clear eyeglasses),
    then replaces background, hats, and clothing with neutral gray.

    Args:
        aligned_rgb: (H, W, 3) uint8 RGB image.
        parsing_mask: (H, W) integer array of CelebAMask-HQ class IDs (0-18).
        max_hat_ratio: Maximum allowed fraction of 'hat' pixels in the upper half
                       of the image before rejecting the photo (default 2%).
        bg_color: RGB tuple for the neutral background fill (default gray).

    Returns:
        dict with "keep" (bool), "reason" (str), and "masked_rgb" (if keep=True).
    """
    if aligned_rgb.shape[:2] != parsing_mask.shape[:2]:
        return {"keep": False, "reason": "mask_shape_mismatch"}

    # 1. Check for forehead-covering headwear in the upper half of the image
    h, _ = parsing_mask.shape
    upper_half = parsing_mask[: h // 2, :]
    hat_ratio = float(np.mean(upper_half == HAT_CLASS))

    if hat_ratio > max_hat_ratio:
        return {
            "keep": False,
            "reason": f"headwear_detected (hat_ratio={hat_ratio:.3f})",
        }

    # 2. Distinguish sunglasses from clear eyeglasses
    glasses_mask = parsing_mask == GLASSES_CLASS
    glasses_px = int(np.sum(glasses_mask))
    left_eye_px = int(np.sum(parsing_mask == L_EYE_CLASS))
    right_eye_px = int(np.sum(parsing_mask == R_EYE_CLASS))

    if glasses_px >= min_glasses_px:
        # Case A: Glasses are present, and one or both eyes are hidden/missing
        eyes_hidden = (left_eye_px < min_eye_px) or (right_eye_px < min_eye_px)

        # Case B: Even if a few eye pixels bleed through, check if lenses are very dark
        # Convert masked RGB pixels to approximate brightness (0=black, 255=white)
        mean_lens_brightness = float(aligned_rgb[glasses_mask].mean())
        lenses_too_dark = mean_lens_brightness < dark_lens_threshold

        if eyes_hidden or lenses_too_dark:
            return {
                "keep": False,
                "reason": (
                    f"sunglasses_detected (glasses_px={glasses_px}, "
                    f"l_eye={left_eye_px}, r_eye={right_eye_px}, "
                    f"brightness={mean_lens_brightness:.1f})"
                ),
            }

    # 3. Build a boolean foreground mask (True = keep pixel, False = paint gray)
    fg_mask = np.isin(parsing_mask, list(KEEP_CLASSES))
    face_mask = np.isin(parsing_mask, list(FACE_MEASURE_CLASSES))

    # 4. Copy the image and replace everything outside fg_mask with neutral gray
    masked_rgb = aligned_rgb.copy()
    masked_rgb[~fg_mask] = bg_color

    return {
        "keep": True,
        "reason": "ok",
        "masked_rgb": masked_rgb,
        "fg_mask": fg_mask,
        "face_mask": face_mask,
    }

# 6. Conditional illumination adjustments using CLAHE
def conditional_illumination_norm(
    masked_rgb: np.ndarray,
    face_mask: np.ndarray,
    fg_mask: np.ndarray,
    dark_thresh: float = 80.0,
    bright_thresh: float = 190.0,
    uneven_lr_thresh: float = 25.0,
    low_std_thresh: float = 25.0,
    high_std_thresh: float = 55.0,
    bg_color: tuple[int, int, int] = (128, 128, 128),
) -> dict:
    """
    Checks lighting on face pixels only (ignoring background/hair if possible)
    and conditionally applies CLAHE only to the L (lightness) channel in LAB space.
    """
    lab = cv2.cvtColor(masked_rgb, cv2.COLOR_RGB2LAB)
    L, A, B = cv2.split(lab)

    # Extract only the face pixels
    face_L = L[face_mask]
    if face_L.size == 0:
        return {"applied": False, "reason": "empty_face_mask", "image": masked_rgb}

    mean_L = float(np.mean(face_L))
    std_L = float(np.std(face_L))

    # Measure left-right illumination asymmetry (using the face's bounding box midline)
    _, xs = np.where(face_mask)
    mid_x = int(np.mean(xs))
    left_mask = face_mask.copy()
    left_mask[:, mid_x:] = False
    right_mask = face_mask.copy()
    right_mask[:, :mid_x] = False

    lr_diff = 0.0
    if np.any(left_mask) and np.any(right_mask):
        lr_diff = abs(float(np.mean(L[left_mask])) - float(np.mean(L[right_mask])))

    # Decide if normalization is needed
    reasons = []
    if mean_L < dark_thresh:
        reasons.append(f"too_dark(mean={mean_L:.1f})")
    elif mean_L > bright_thresh:
        reasons.append(f"too_bright(mean={mean_L:.1f})")

    if lr_diff > uneven_lr_thresh:
        reasons.append(f"uneven_lr(diff={lr_diff:.1f})")

    if std_L < low_std_thresh:
        reasons.append(f"low_contrast(std={std_L:.1f})")
    elif std_L > high_std_thresh:
        reasons.append(f"harsh_contrast(std={std_L:.1f})")

    # If lighting is already good, leave the image untouched!
    if not reasons:
        return {
            "applied": False,
            "reason": f"ok(mean={mean_L:.1f}, lr={lr_diff:.1f}, std={std_L:.1f})",
            "image": masked_rgb,
        }

    # Apply CLAHE only to the L channel (preserves natural skin hue in A and B)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    L_norm = clahe.apply(L)

    # Merge back and restore exact neutral gray background
    lab_norm = cv2.merge([L_norm, A, B])
    rgb_norm = cv2.cvtColor(lab_norm, cv2.COLOR_LAB2RGB)
    rgb_norm[~fg_mask] = bg_color

    return {
        "applied": True,
        "reason": ", ".join(reasons),
        "image": rgb_norm,
    }


# Final Implementation
OUT_DIR = "normalized_data"
LOG_CSV = "normalized_data.csv"
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Load already-processed indices so reruns cleanly skip BOTH kept and rejected photos
done_indices = set()
if os.path.exists(LOG_CSV):
    existing_df = pd.read_csv(LOG_CSV, usecols=["idx"])
    done_indices = set(existing_df["idx"].tolist())
    print(f"Resuming: skipping {len(done_indices)} already-processed images.")

# 2. Use your filtered dataframe (df_no_double) instead of re-reading raw age.csv!
work_df = df_no_double
write_header = not os.path.exists(LOG_CSV)

def append_record(rec: dict, csv_path: str):
    global write_header
    pd.DataFrame([rec]).to_csv(csv_path, mode="a", header=write_header, index=False)
    write_header = False

options = create_landmarker()
with FaceLandmarker.create_from_options(options) as landmarker:
    for idx, row in tqdm(work_df.iterrows(), total=len(work_df)):
        if idx in done_indices:
            continue

        src_path = row["directory"]
        out_path = os.path.join(OUT_DIR, f"{idx:06d}.png")

        try:
            # Step 1: Pose & landmark check
            info = detect_and_check_pose(src_path, landmarker)
            if not info["keep"]:
                append_record({
                    "idx": idx,
                    "name": row.get("name"),
                    "age": row.get("age"),
                    "src_path": src_path,
                    "out_path": None,
                    "keep": False,
                    "reason": info["reason"],
                }, LOG_CSV)
                continue

            # Step 2: FFHQ alignment
            raw_rgb = info["mp_image"].numpy_view().copy()
            aligned = align_and_crop_ffhq(raw_rgb, info["landmarks"].copy())

            # Step 3: Parsing / background, hat & sunglasses mask
            parsing_mask = get_parsing_mask(aligned)
            mask_result = mask_background_and_headwear_and_sunglasses(aligned, parsing_mask)
            if not mask_result["keep"]:
                append_record({
                    "idx": idx,
                    "name": row.get("name"),
                    "age": row.get("age"),
                    "src_path": src_path,
                    "out_path": None,
                    "keep": False,
                    "reason": mask_result["reason"],
                }, LOG_CSV)
                continue

            # Step 4: Conditional illumination norm
            illumination_result = conditional_illumination_norm(
                mask_result["masked_rgb"],
                mask_result["face_mask"],
                mask_result["fg_mask"],
            )
            final_rgb = illumination_result["image"]

            # Save image & immediately log row to CSV
            cv2.imwrite(out_path, cv2.cvtColor(final_rgb, cv2.COLOR_RGB2BGR))
            append_record({
                "idx": idx,
                "name": row.get("name"),
                "age": row.get("age"),
                "src_path": src_path,
                "out_path": out_path,
                "keep": True,
                "reason": "ok",
                "yaw": round(info["yaw"], 2),
                "pitch": round(info["pitch"], 2),
                "roll": round(info["roll"], 2),
                "illum_applied": illumination_result["applied"],
                "illum_reason": illumination_result["reason"],
            }, LOG_CSV)

        except Exception as e:
            append_record({
                "idx": idx,
                "name": row.get("name"),
                "age": row.get("age"),
                "src_path": src_path,
                "out_path": None,
                "keep": False,
                "reason": f"error: {type(e).__name__}: {e}",
            }, LOG_CSV)

print(f"Done! Results saved to {LOG_CSV}")