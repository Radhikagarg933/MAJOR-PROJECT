"""Predict WLASL100 signs from one MP4 using a trained encoder checkpoint.

Run from the repository root:
python predict_video.py --video path\to\clip.mp4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.paths import MEDIAPIPE_MODEL_DIR
from src.preprocessing.extract_landmarks import (
    _dependencies, _task_landmarkers, _points, _all_points, _hand_sides,
)
from src.preprocessing.landmark_schema import (
    COORDINATE_ORDER, HAND_LANDMARK_COUNT, LANDMARK_SCHEMA_VERSION,
    LEFT_EYE_INDICES, LEFT_EYEBROW_INDICES, MOUTH_INDICES,
    POSE_SOURCE_INDICES, RIGHT_EYE_INDICES, RIGHT_EYEBROW_INDICES,
)
from src.preprocessing.normalize_landmarks import shoulder_normalize
from src.preprocessing.hand_recovery import recover_hands
from src.training.encoder_data import _resize_sequence, feature_columns
from src.training.encoder_model import KeypointTransformerEncoderOnly


def extract_video_features(video_path: Path, model_dir: Path, input_is_mirrored: bool):
    cv2, mp = _dependencies()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not fps > 0:
        cap.release()
        raise RuntimeError("Video has invalid FPS metadata.")

    arrays = {key: [] for key in (
        "pose_xyz", "left_hand_xyz", "right_hand_xyz", "mouth_xyz",
        "left_eye_xyz", "right_eye_xyz", "left_eyebrow_xyz", "right_eyebrow_xyz"
    )}
    masks = {key: [] for key in (
        "pose_observed", "left_hand_observed", "right_hand_observed", "face_observed"
    )}
    landmarkers = None
    try:
        landmarkers = _task_landmarkers(mp, model_dir)
        pose_task, hand_task, face_task = landmarkers
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = round(frame_idx * 1000.0 / fps)
            pose_result = pose_task.detect_for_video(image, timestamp_ms)
            hand_result = hand_task.detect_for_video(image, timestamp_ms)
            face_result = face_task.detect_for_video(image, timestamp_ms)

            pose = pose_result.pose_landmarks[0] if pose_result.pose_landmarks else None
            sides = _hand_sides(hand_result, input_is_mirrored=input_is_mirrored)
            left, right = sides.get("left"), sides.get("right")
            face = face_result.face_landmarks[0] if face_result.face_landmarks else None

            arrays["pose_xyz"].append(_points(pose, POSE_SOURCE_INDICES))
            arrays["left_hand_xyz"].append(_all_points(left, HAND_LANDMARK_COUNT))
            arrays["right_hand_xyz"].append(_all_points(right, HAND_LANDMARK_COUNT))
            arrays["mouth_xyz"].append(_points(face, MOUTH_INDICES))
            arrays["left_eye_xyz"].append(_points(face, LEFT_EYE_INDICES))
            arrays["right_eye_xyz"].append(_points(face, RIGHT_EYE_INDICES))
            arrays["left_eyebrow_xyz"].append(_points(face, LEFT_EYEBROW_INDICES))
            arrays["right_eyebrow_xyz"].append(_points(face, RIGHT_EYEBROW_INDICES))

            masks["pose_observed"].append(pose is not None)
            masks["left_hand_observed"].append(left is not None)
            masks["right_hand_observed"].append(right is not None)
            masks["face_observed"].append(face is not None)
            frame_idx += 1
    finally:
        cap.release()
        if landmarkers:
            for landmarker in landmarkers:
                landmarker.close()

    frame_count = len(masks["pose_observed"])
    if frame_count == 0:
        raise RuntimeError("No frames could be read from the video.")

    payload = {k: np.asarray(v, dtype=np.float32) for k, v in arrays.items()}
    payload.update({k: np.asarray(v, dtype=bool) for k, v in masks.items()})
    payload.update({
        "video_id": np.asarray(video_path.stem),
        "fps": np.asarray(fps, dtype=np.float32),
        "num_frames": np.asarray(frame_count, dtype=np.int32),
        "width": np.asarray(width, dtype=np.int32),
        "height": np.asarray(height, dtype=np.int32),
        "schema_version": np.asarray(LANDMARK_SCHEMA_VERSION),
        "coordinate_order": np.asarray(COORDINATE_ORDER),
    })

    normalized, _, _ = shoulder_normalize(payload)
    processed = recover_hands(normalized, max_gap_frames=2)

    # Match encoder_data.build_feature_cache: fixed modality order, flatten,
    # concatenate, replace missing values with zero, then resize to seq_len.
    ordered_keys = (
        "pose_xyz", "left_hand_xyz", "right_hand_xyz", "mouth_xyz",
        "left_eye_xyz", "right_eye_xyz", "left_eyebrow_xyz", "right_eyebrow_xyz"
    )
    components = [
        np.asarray(processed[key], dtype=np.float32).reshape(frame_count, -1)
        for key in ordered_keys
    ]
    full_features = np.concatenate(components, axis=1)
    full_features = np.nan_to_num(full_features, nan=0.0, posinf=0.0, neginf=0.0)
    return full_features


def main():
    parser = argparse.ArgumentParser(description="Predict the top WLASL100 signs in an MP4 clip.")
    parser.add_argument("--video", required=True, type=Path, help="Path to an MP4 video.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("output/encoder_only/wlasl100/hands/runs/hands_20261214_093749/best.pt"),
    )
    parser.add_argument("--model-dir", type=Path, default=MEDIAPIPE_MODEL_DIR)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--input-is-mirrored", action="store_true")
    args = parser.parse_args()

    video = args.video if args.video.is_absolute() else (Path.cwd() / args.video)
    checkpoint = args.checkpoint if args.checkpoint.is_absolute() else (PROJECT_ROOT / args.checkpoint)
    if not video.is_file():
        raise FileNotFoundError(f"Video not found: {video}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    # Explicitly load the checkpoint's saved config and training statistics.
    try:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    except TypeError:  # Older PyTorch versions do not accept weights_only.
        saved = torch.load(checkpoint, map_location="cpu")

    config = saved["config"]
    run_dir = checkpoint.parent
    context_path = run_dir / "data_context.json"
    if not context_path.is_file():
        raise FileNotFoundError(f"Missing class mapping file: {context_path}")
    context = json.loads(context_path.read_text(encoding="utf-8"))
    label_to_gloss = {int(k): str(v) for k, v in context["label_to_gloss"].items()}

    modalities = config["modalities"]
    columns = feature_columns(modalities)
    seq_len = int(config["seq_len"])
    input_dim = int(config["input_dim"])
    if len(columns) != input_dim:
        raise RuntimeError(f"Feature mismatch: selected {len(columns)} columns, checkpoint expects {input_dim}.")

    full = extract_video_features(video, args.model_dir, args.input_is_mirrored)
    sequence, frame_mask = _resize_sequence(full, seq_len)
    x = sequence[:, columns].astype(np.float32, copy=True)

    mean, std = saved.get("feature_mean"), saved.get("feature_std")
    if mean is not None and std is not None:
        x = (x - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    x[~frame_mask] = 0.0

    model = KeypointTransformerEncoderOnly(
        input_dim=input_dim,
        num_classes=int(config["num_classes"]),
        seq_len=seq_len,
        d_model=int(config["d_model"]),
        num_heads=int(config["num_heads"]),
        num_layers=int(config["num_layers"]),
        dim_feedforward=int(config["dim_feedforward"]),
        dropout=float(config["dropout"]),
    )
    model.load_state_dict(saved["model_state_dict"])
    model.eval()

    with torch.no_grad():
        logits = model(torch.from_numpy(x).unsqueeze(0), torch.from_numpy(frame_mask).unsqueeze(0))
        probabilities = torch.softmax(logits, dim=1)[0]
        k = min(max(1, args.top_k), probabilities.numel())
        scores, indices = torch.topk(probabilities, k)

    print("\nTop sign predictions (model scores, not guaranteed confidence):")
    for rank, (score, idx) in enumerate(zip(scores.tolist(), indices.tolist()), start=1):
        gloss = label_to_gloss.get(int(idx), f"class_{idx}")
        print(f"{rank}. {gloss} — {score * 100:.2f}%")

    detected = int(frame_mask.sum())
    print(f"\nProcessed {detected} sampled frame(s) from: {video.name}")
    print("This model recognizes isolated signs from its WLASL100 label set; it does not translate continuous sentences.")


if __name__ == "__main__":
    main()
