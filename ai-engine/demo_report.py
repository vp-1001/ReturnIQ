"""
ReturnIQ AI Engine — Visual Demo Report Generator
Runs the CLIP matcher against selected query images, generates an HTML report
with product thumbnails and similarity scores, then opens it in the browser.
"""
import sys
import os
import base64
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.resolve()))

from config import METADATA_CSV, IMAGES_DIR, TOP_K_MATCHES
from embedder import CLIPEmbedder
from product_catalog import ProductCatalog
from matcher import ProductMatcher
from decision import evaluate_decision


def image_to_base64(image_path: Path) -> str:
    """Convert image file to base64 data URI for embedding in HTML."""
    with open(image_path, "rb") as f:
        data = base64.b64encode(f.read()).decode("utf-8")
    return f"data:image/jpeg;base64,{data}"


def generate_report(query_images: list[str]) -> str:
    """Run matcher on each query image and return full HTML report string."""

    print("[Demo] Loading CLIP model...")
    embedder = CLIPEmbedder()

    print("[Demo] Building product catalog...")
    catalog = ProductCatalog(metadata_path=METADATA_CSV, images_dir=IMAGES_DIR)
    catalog.load_catalog(embedder)
    matcher = ProductMatcher(catalog)

    sections_html = ""

    for query_path_str in query_images:
        query_path = Path(query_path_str).resolve()
        if not query_path.exists():
            query_path = IMAGES_DIR / query_path_str
        if not query_path.exists():
            print(f"[Warning] Skipping missing image: {query_path_str}")
            continue

        print(f"[Demo] Matching: {query_path.name}...")
        query_emb = embedder.get_image_embedding(query_path)
        matches = matcher.find_matches(query_emb, top_k=TOP_K_MATCHES)
        decision, confidence = evaluate_decision(matches)

        # Decision badge color
        badge_color = {"MATCH": "#10b981", "UNCERTAIN": "#f59e0b", "MISMATCH": "#ef4444"}[decision]

        query_b64 = image_to_base64(query_path)

        # Build match cards
        match_cards = ""
        for rank, m in enumerate(matches, 1):
            img_path = IMAGES_DIR / m["filename"]
            img_b64 = image_to_base64(img_path) if img_path.exists() else ""
            score = m["similarity_score"]
            # Color-code the similarity bar
            if score >= 0.82:
                bar_color = "#10b981"
            elif score >= 0.65:
                bar_color = "#f59e0b"
            else:
                bar_color = "#ef4444"

            match_cards += f"""
            <div class="match-card">
                <div class="rank">#{rank}</div>
                <img src="{img_b64}" alt="{m['product_name']}" />
                <div class="match-info">
                    <div class="product-name">{m['product_name']}</div>
                    <div class="category">{m['category']}</div>
                    <div class="score-bar-container">
                        <div class="score-bar" style="width: {score*100:.0f}%; background: {bar_color};"></div>
                    </div>
                    <div class="score-value" style="color: {bar_color};">{score:.2f}</div>
                </div>
            </div>
            """

        sections_html += f"""
        <div class="test-section">
            <div class="query-panel">
                <h3>Query Image</h3>
                <img src="{query_b64}" alt="Query" class="query-img" />
                <div class="query-filename">{query_path.name}</div>
                <div class="decision-badge" style="background: {badge_color};">
                    {decision} &mdash; {int(round(confidence))}%
                </div>
            </div>
            <div class="results-panel">
                <h3>Top {TOP_K_MATCHES} Matches</h3>
                <div class="matches-grid">{match_cards}</div>
            </div>
        </div>
        """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ReturnIQ AI Engine — Visual Demo</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{
    font-family: 'Inter', sans-serif;
    background: #0f172a;
    color: #e2e8f0;
    min-height: 100vh;
  }}
  .header {{
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    border-bottom: 1px solid #1e293b;
    padding: 32px 48px;
    text-align: center;
  }}
  .header h1 {{
    font-size: 2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #38bdf8, #818cf8, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 8px;
  }}
  .header p {{
    color: #94a3b8;
    font-size: 0.95rem;
  }}
  .header .model-tag {{
    display: inline-block;
    margin-top: 12px;
    padding: 4px 14px;
    border-radius: 20px;
    background: rgba(56, 189, 248, 0.1);
    border: 1px solid rgba(56, 189, 248, 0.3);
    color: #38bdf8;
    font-size: 0.8rem;
    font-weight: 500;
  }}
  .container {{ max-width: 1200px; margin: 0 auto; padding: 40px 24px; }}

  .test-section {{
    display: flex;
    gap: 32px;
    background: #1e293b;
    border-radius: 16px;
    padding: 32px;
    margin-bottom: 32px;
    border: 1px solid #334155;
    transition: box-shadow 0.3s;
  }}
  .test-section:hover {{
    box-shadow: 0 0 40px rgba(56, 189, 248, 0.08);
  }}

  .query-panel {{
    flex: 0 0 240px;
    text-align: center;
  }}
  .query-panel h3 {{
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: #64748b;
    margin-bottom: 16px;
  }}
  .query-img {{
    width: 200px;
    height: 200px;
    object-fit: cover;
    border-radius: 12px;
    border: 2px solid #334155;
  }}
  .query-filename {{
    font-size: 0.75rem;
    color: #64748b;
    margin-top: 8px;
    word-break: break-all;
  }}
  .decision-badge {{
    display: inline-block;
    margin-top: 16px;
    padding: 8px 20px;
    border-radius: 24px;
    font-weight: 700;
    font-size: 0.9rem;
    color: #fff;
    letter-spacing: 0.5px;
  }}

  .results-panel {{
    flex: 1;
  }}
  .results-panel h3 {{
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: #64748b;
    margin-bottom: 16px;
  }}
  .matches-grid {{
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  .match-card {{
    display: flex;
    align-items: center;
    gap: 16px;
    background: #0f172a;
    border-radius: 12px;
    padding: 12px 16px;
    border: 1px solid #1e293b;
    transition: border-color 0.2s, transform 0.2s;
  }}
  .match-card:hover {{
    border-color: #38bdf8;
    transform: translateX(4px);
  }}
  .match-card .rank {{
    font-size: 0.8rem;
    font-weight: 700;
    color: #475569;
    min-width: 28px;
  }}
  .match-card img {{
    width: 56px;
    height: 56px;
    object-fit: cover;
    border-radius: 8px;
    border: 1px solid #334155;
  }}
  .match-info {{
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }}
  .product-name {{
    font-weight: 600;
    font-size: 0.9rem;
  }}
  .category {{
    font-size: 0.75rem;
    color: #64748b;
  }}
  .score-bar-container {{
    height: 6px;
    background: #1e293b;
    border-radius: 3px;
    overflow: hidden;
    max-width: 200px;
  }}
  .score-bar {{
    height: 100%;
    border-radius: 3px;
    transition: width 0.6s ease;
  }}
  .score-value {{
    font-size: 0.85rem;
    font-weight: 700;
  }}

  .steps {{
    background: #1e293b;
    border-radius: 16px;
    padding: 32px;
    margin-bottom: 32px;
    border: 1px solid #334155;
  }}
  .steps h2 {{
    font-size: 1.2rem;
    margin-bottom: 20px;
    color: #f1f5f9;
  }}
  .step {{
    display: flex;
    gap: 16px;
    margin-bottom: 20px;
    align-items: flex-start;
  }}
  .step-num {{
    flex: 0 0 36px;
    height: 36px;
    border-radius: 50%;
    background: linear-gradient(135deg, #38bdf8, #818cf8);
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 0.85rem;
    color: #0f172a;
  }}
  .step-content h4 {{ font-size: 0.95rem; margin-bottom: 4px; }}
  .step-content p {{ font-size: 0.85rem; color: #94a3b8; }}
  .step-content code {{
    background: #0f172a;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.82rem;
    color: #38bdf8;
  }}
</style>
</head>
<body>
<div class="header">
  <h1>ReturnIQ AI Engine</h1>
  <p>CLIP-Based Product Image Verification — Visual Demo</p>
  <div class="model-tag">openai/clip-vit-base-patch32 &bull; Cosine Similarity &bull; CPU</div>
</div>
<div class="container">

  <div class="steps">
    <h2>How It Works</h2>
    <div class="step">
      <div class="step-num">1</div>
      <div class="step-content">
        <h4>Load CLIP Model</h4>
        <p>The pretrained OpenAI CLIP vision transformer is loaded from Hugging Face on startup.</p>
      </div>
    </div>
    <div class="step">
      <div class="step-num">2</div>
      <div class="step-content">
        <h4>Build Reference Catalog</h4>
        <p>All 19 reference product images are converted to 512-dimensional normalized embedding vectors.</p>
      </div>
    </div>
    <div class="step">
      <div class="step-num">3</div>
      <div class="step-content">
        <h4>Embed Query Image</h4>
        <p>The uploaded/query image is processed through the same CLIP model to generate its embedding.</p>
      </div>
    </div>
    <div class="step">
      <div class="step-num">4</div>
      <div class="step-content">
        <h4>Cosine Similarity Search</h4>
        <p>The query vector is compared against all reference vectors. Top 5 closest matches are returned.</p>
      </div>
    </div>
    <div class="step">
      <div class="step-num">5</div>
      <div class="step-content">
        <h4>Decision</h4>
        <p>Similarity &ge; 0.82 → <code>MATCH</code> &nbsp;|&nbsp; &ge; 0.65 → <code>UNCERTAIN</code> &nbsp;|&nbsp; &lt; 0.65 → <code>MISMATCH</code></p>
      </div>
    </div>
  </div>

  {sections_html}
</div>
</body>
</html>"""
    return html


def main():
    # Test with 3 diverse product images across different categories
    test_images = [
        "skittles_wild_berry_tropical_mash_ups_candy_0004.jpeg",
        "red_checkerboard_print_shorts_0321.jpeg",
        "abdominal_core_exercise_machine_0006.jpeg",
    ]

    html = generate_report(test_images)

    report_path = Path(__file__).parent / "demo_report.html"
    report_path.write_text(html, encoding="utf-8")
    print(f"\n[Demo] Report saved to: {report_path}")
    print("[Demo] Opening in browser...")
    webbrowser.open(str(report_path))


if __name__ == "__main__":
    main()
