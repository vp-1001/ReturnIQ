# ReturnIQ AI Engine — CLIP Product Image Matching System

Standalone visual verification engine for ReturnIQ that uses CLIP image embeddings to compare return evidence against a reference product catalog.

## Overview

The `ai-engine` module converts images into vector embeddings, computes cosine similarity against catalog items, and classifies the result as:

- `MATCH`
- `UNCERTAIN`
- `MISMATCH`

This is useful for verifying whether a returned item visually matches expected merchandise.

## Directory Structure

```
ai-engine/
├── .venv/                   # Optional Python virtual environment
├── data/
│   ├── images/              # Reference product images
│   └── metadata.csv         # Product metadata and catalog labels
├── config.py                # Decision thresholds and settings
├── embedder.py              # CLIP embedding loader and encoder
├── product_catalog.py       # Catalog parsing and embedding index manager
├── matcher.py               # Nearest neighbor similarity retrieval
├── decision.py               # Threshold-based match decision logic
├── test_match.py            # CLI test runner
├── requirements.txt         # Python dependencies
└── README.md                # This documentation file
```

## Quick Start

```powershell
cd ai-engine
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
python test_match.py data/images/<query_image>.jpeg
```

## Installation

Install the engine dependencies:

```powershell
pip install -r requirements.txt
```

For CPU-only PyTorch:

```powershell
pip install torch torchvision --extra-index-url https://download.pytorch.org/whl/cpu
```

## Usage

Run a query image to see the top visual matches and the final recommendation:

```powershell
python test_match.py data/images/sample_image.jpeg
```

## Decision Thresholds

The default configuration in `config.py` controls match classifications:

```python
MATCH_THRESHOLD = 0.82
UNCERTAIN_THRESHOLD = 0.65
```

Adjust these thresholds based on merchant risk tolerance and validation results.

## Notes

- This engine is intended as a development proof-of-concept for visual evidence matching.
- Production deployment should use precomputed catalog embeddings and an ANN index for scalability.
- Future enhancements include domain-specific tuning, OCR validation, and condition assessment.
