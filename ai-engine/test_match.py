import sys
import argparse
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from config import METADATA_CSV, IMAGES_DIR, TOP_K_MATCHES
from embedder import CLIPEmbedder
from product_catalog import ProductCatalog
from matcher import ProductMatcher
from decision import evaluate_decision


def run_test_match(query_image_path: str):
    """
    Main test script entry point.
    """
    # 1. Validate query image parameter existence
    if not query_image_path:
        print("[ERROR] No query image path provided.")
        print("Usage: python test_match.py <query_image>")
        sys.exit(1)

    query_path = Path(query_image_path).resolve()
    if not query_path.exists():
        print(f"[ERROR] Specified query image path does not exist: '{query_path}'")
        sys.exit(1)

    # 2. Check catalog metadata CSV existence
    if not METADATA_CSV.exists():
        print(f"[ERROR] Metadata CSV not found at '{METADATA_CSV}'. Extract the dataset before running.")
        sys.exit(1)

    if not IMAGES_DIR.exists():
        print(f"[ERROR] Reference images directory not found at '{IMAGES_DIR}'. Extract the dataset before running.")
        sys.exit(1)

    # 3. Load CLIP embedder (with error handling for model load issues)
    try:
        embedder = CLIPEmbedder()
    except Exception as e:
        print(f"[ERROR] Failed to load CLIP model: {e}")
        sys.exit(1)

    # 4. Load Product Catalog
    try:
        catalog = ProductCatalog(metadata_path=METADATA_CSV, images_dir=IMAGES_DIR)
        catalog.load_catalog(embedder)
    except Exception as e:
        print(f"[ERROR] Failed to load product catalog: {e}")
        sys.exit(1)

    # 5. Embed query image
    try:
        query_embedding = embedder.get_image_embedding(query_path)
    except Exception as e:
        print(f"[ERROR] Failed to process query image: {e}")
        sys.exit(1)

    # 6. Perform matching
    try:
        matcher = ProductMatcher(catalog)
        matches = matcher.find_matches(query_embedding, top_k=TOP_K_MATCHES)
    except Exception as e:
        print(f"[ERROR] Failed during product matching: {e}")
        sys.exit(1)

    # 7. Evaluate decision
    decision_result, confidence = evaluate_decision(matches)

    # 8. Print formatted CLI output as required
    print("\nTOP MATCHES\n")
    for rank, match in enumerate(matches, 1):
        cat_str = f" [{match['category']}]" if match.get('category') and match['category'] != "Uncategorized" else ""
        print(f"{rank}. {match['product_name']}{cat_str}")
        print(f"   Filename: {match['filename']}")
        print(f"   Similarity: {match['similarity_score']:.2f}\n")

    print(f"RESULT: {decision_result}")
    print(f"CONFIDENCE: {int(round(confidence))}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ReturnIQ AI Engine - CLIP Product Image Matcher")
    parser.add_argument("query_image", type=str, help="Path to query product image file")
    args = parser.parse_args()

    run_test_match(args.query_image)
