import sys
import os
import torch

# Ensure project root is importable, same effect as PYTHONPATH="."
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from run_on_video.run import MomentDETRPredictor
from extension.attribute_matching import rerank_with_attributes


def run_moment_detr(video_path, query_text, predictor):
    """
    Runs Moment-DETR inference and converts its output into the
    candidate format that rerank_with_attributes() expects.
    """
    predictions = predictor.localize_moment(
        video_path=video_path, query_list=[query_text]
    )
    # Confirmed format: list of [start, end, score]
    candidates = [
    {"start": max(0.0, start), "end": end, "temporal_score": score}
    for start, end, score in predictions[0]["pred_relevant_windows"]
    ]
    return candidates


def full_pipeline(video_path, query_text, ckpt_path):
    predictor = MomentDETRPredictor(
        ckpt_path=ckpt_path,
        clip_model_name_or_path="ViT-B/32",
        device="cpu" if not torch.cuda.is_available() else "cuda"
    )

    print(f"\nRunning Moment-DETR on query: \"{query_text}\"")
    candidates = run_moment_detr(video_path, query_text, predictor)
    for c in candidates:
        print(f"  Moment-DETR candidate: {c['start']:.1f}s - {c['end']:.1f}s, score={c['temporal_score']:.3f}")

    print("\nRe-ranking with attribute matching...")
    final_results = rerank_with_attributes(video_path, candidates, [query_text])

    print("\n=== FINAL RESULTS ===")
    for r in final_results:
        print(f"[{r['start']:.1f}s - {r['end']:.1f}s]  "
              f"temporal={r['temporal_score']:.2f}  "
              f"attribute={r['attribute_score']:.2f}  "
              f"combined={r['combined_score']:.2f}")

    return final_results


if __name__ == "__main__":
    video_path = "run_on_video/example/RoripwjYFp8_60.0_210.0.mp4"
    query_text = "a woman in a black dress cracking walnuts"
    ckpt_path = "run_on_video/moment_detr_ckpt/model_best.ckpt"
    full_pipeline(video_path, query_text, ckpt_path)