import os
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image
import matplotlib.pyplot as plt


def load_feature_extractor():
    """Loads pre-trained ResNet18 and removes the final classification layer."""
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)

    # Replace the final fully-connected layer with Identity so output is a 512-D embedding
    model.fc = nn.Identity()
    model.eval()  # Disable dropout/batchnorm updates for inference

    preprocess = weights.transforms()
    return model, preprocess


def get_embedding(image_path, model, preprocess):
    """Converts an image file into a normalized 512-D ResNet18 feature vector."""
    img = Image.open(image_path).convert("RGB")
    tensor = preprocess(img).unsqueeze(0)  # Add batch dimension: (1, 3, 224, 224)

    with torch.no_grad():  # No gradients needed during inference
        embedding = model(tensor)
    return embedding


def save_score_chart(names, anomaly_scores, out_path="outputs/dl_anomaly_scores.png"):
    """Saves a bar chart comparing anomaly scores across good and defective samples."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    colors = ["#2ecc71" if name.startswith("good") else "#e74c3c" for name in names]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(names, anomaly_scores, color=colors)
    ax.set_ylabel("Anomaly Score (1 - Cosine Similarity)")
    ax.set_title("ResNet18 Visual Anomaly Scores (Green = Good, Red = Defective)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    model, preprocess = load_feature_extractor()

    # Use good_1.png as our "normal" reference surface
    ref_path = "data/good/good_1.png"
    ref_embedding = get_embedding(ref_path, model, preprocess)

    test_paths = sorted(glob.glob("data/good/*.png") + glob.glob("data/defective/*.png"))

    print(f"Reference image: {ref_path}\n")
    print(f"{'Image':<20} | {'Cosine Sim':<12} | {'Anomaly Score'}")
    print("-" * 52)

    names, scores = [], []
    for path in test_paths:
        fname = os.path.basename(path)
        if path == ref_path:
            continue  # Skip comparing the reference image to itself

        emb = get_embedding(path, model, preprocess)
        similarity = F.cosine_similarity(ref_embedding, emb).item()
        anomaly_score = 1.0 - similarity

        names.append(fname)
        scores.append(anomaly_score)
        print(f"{fname:<20} | {similarity:<12.4f} | {anomaly_score:.4f}")

    save_score_chart(names, scores)
    print("\nSaved anomaly score chart to outputs/dl_anomaly_scores.png")