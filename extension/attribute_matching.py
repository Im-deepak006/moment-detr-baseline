import cv2
import torch
import open_clip
from ultralytics import YOLO
from PIL import Image
import numpy as np

# ---------- SETUP (load models once, reuse across all queries) ----------
yolo_model = YOLO("yolo11n.pt")  # auto-downloads the small pretrained checkpoint on first run

# 2. CLIP model for zero-shot attribute matching
device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="openai", force_quick_gelu=True
)
clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")
clip_model = clip_model.to(device).eval()

# ---------- STEP A: extract frames from a candidate time window ----------

def extract_frames(video_path, start_sec, end_sec, num_frames=5):
    """Pull a handful of evenly-spaced frames from [start_sec, end_sec]."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    timestamps = np.linspace(start_sec, end_sec, num_frames)
    for t in timestamps:
        frame_idx = int(t * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if ok:
            frames.append(frame)  # BGR, OpenCV format
    cap.release()
    return frames


# ---------- STEP B: detect + crop every person in a frame ----------

def detect_person_crops(frame):
    """Run YOLO, return a list of cropped person images (as PIL Images)."""
    results = yolo_model(frame, classes=[0], verbose=False)  # class 0 = 'person' in COCO
    crops = []
    for box in results[0].boxes.xyxy.cpu().numpy():
        x1, y1, x2, y2 = map(int, box)
        crop_bgr = frame[y1:y2, x1:x2]
        if crop_bgr.size == 0:
            continue
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        crops.append(Image.fromarray(crop_rgb))
    return crops


# ---------- STEP C: zero-shot attribute scoring with CLIP ----------

def score_attributes(person_crop, attribute_phrases):
    """
    Given one cropped person image and a list of attribute text descriptions,
    return the CLIP similarity score for each phrase (higher = better match).
    e.g. attribute_phrases = ["a person wearing a blue shirt", "a person carrying a backpack"]
    """
    image_input = clip_preprocess(person_crop).unsqueeze(0).to(device)
    text_input = clip_tokenizer(attribute_phrases).to(device)

    with torch.no_grad():
        image_features = clip_model.encode_image(image_input)
        text_features = clip_model.encode_text(text_input)
        image_features /= image_features.norm(dim=-1, keepdim=True)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        similarity = (image_features @ text_features.T).squeeze(0)  # shape: [num_phrases]

    return similarity.cpu().numpy()  # one score per phrase


# ---------- STEP D: tie it all together — re-rank Moment-DETR's candidates ----------

def rerank_with_attributes(video_path, candidates, attribute_phrases):
    """
    candidates: list of dicts like {"start": 105.0, "end": 116.0, "temporal_score": 0.96}
                — this is literally Moment-DETR's own output format from your earlier run.
    attribute_phrases: the attribute(s) parsed from the user's query.
    Returns candidates sorted by a combined score.
    """
    reranked = []
    for cand in candidates:
        frames = extract_frames(video_path, cand["start"], cand["end"], num_frames=15)  # was 5

        best_attr_score = 0.0
        for frame in frames:
            person_crops = detect_person_crops(frame)
            for crop in person_crops:
                scores = score_attributes(crop, attribute_phrases)
                # print(f"  frame score: {scores.mean():.3f}")  # add this line temporarily
                best_attr_score = max(best_attr_score, scores.mean())

        # Combine: simple weighted average — tune these weights later
        combined_score = 0.5 * cand["temporal_score"] + 0.5 * best_attr_score
        reranked.append({**cand, "attribute_score": best_attr_score, "combined_score": combined_score})

    reranked.sort(key=lambda x: x["combined_score"], reverse=True)
    return reranked


# ---------- EXAMPLE USAGE ----------

if __name__ == "__main__":
    video_path = "D:\\FYP\\sample.mp4"
    # This is exactly the kind of output your Moment-DETR run already produces:
    moment_detr_candidates = [
        {"start": 105.0, "end": 116.0, "temporal_score": 0.96},
        {"start": 55.0, "end": 67.0, "temporal_score": 0.98},
        {"start": 140.0, "end": 147.0, "temporal_score": 0.76},
    ]

    query_attributes = ["a person wearing a blue shirt", "a person carrying a backpack"]

    final_results = rerank_with_attributes(video_path, moment_detr_candidates, query_attributes)

    for r in final_results:
        print(f"[{r['start']:.1f}s - {r['end']:.1f}s]  "
              f"temporal={r['temporal_score']:.2f}  "
              f"attribute={r['attribute_score']:.2f}  "
              f"combined={r['combined_score']:.2f}")