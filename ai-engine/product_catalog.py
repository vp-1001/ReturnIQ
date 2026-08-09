import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np

from config import METADATA_CSV, IMAGES_DIR
from embedder import CLIPEmbedder


class ProductCatalog:
    """
    Loads product metadata and computes/manages embeddings for reference catalog products.
    """

    def __init__(self, metadata_path: Path = METADATA_CSV, images_dir: Path = IMAGES_DIR):
        self.metadata_path = Path(metadata_path)
        self.images_dir = Path(images_dir)
        self.products: List[Dict[str, Any]] = []
        self.embeddings_matrix: Optional[np.ndarray] = None

    def load_catalog(self, embedder: CLIPEmbedder) -> None:
        """
        Reads metadata.csv, locates image files, and computes CLIP embeddings for all reference products.
        """
        if not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Metadata CSV file not found at '{self.metadata_path}'. "
                "Ensure dataset is extracted properly."
            )

        if not self.images_dir.exists() or not self.images_dir.is_dir():
            raise FileNotFoundError(
                f"Reference images directory not found at '{self.images_dir}'."
            )

        try:
            df = pd.read_csv(self.metadata_path)
        except Exception as e:
            raise RuntimeError(f"Failed to read metadata CSV: {str(e)}") from e

        if df.empty:
            raise ValueError(f"Metadata CSV at '{self.metadata_path}' is empty.")

        # Find rows with valid image filenames
        valid_records = []
        embeddings_list = []

        print(f"[ProductCatalog] Processing metadata and loading reference images from '{self.images_dir}'...")

        for idx, row in df.iterrows():
            # Check filename columns
            filename = None
            if "new_filename" in row and pd.notna(row["new_filename"]):
                filename = str(row["new_filename"]).strip()
            elif "original_filename" in row and pd.notna(row["original_filename"]):
                filename = str(row["original_filename"]).strip()

            if not filename:
                continue

            image_path = self.images_dir / filename
            if not image_path.exists():
                # Skip files listed in CSV but missing from images directory
                continue

            # Product details with fallback defaults
            product_name = str(row.get("product_name", "")) if pd.notna(row.get("product_name")) else ""
            category = str(row.get("category", "")) if pd.notna(row.get("category")) else ""
            color = str(row.get("color", "")) if pd.notna(row.get("color")) else ""
            description = str(row.get("description", "")) if pd.notna(row.get("description")) else ""

            if not product_name:
                # Use cleaned filename as fallback display name
                product_name = filename.rsplit(".", 1)[0].replace("_", " ").title()

            try:
                emb = embedder.get_image_embedding(image_path)
                embeddings_list.append(emb)
                valid_records.append({
                    "filename": filename,
                    "product_name": product_name,
                    "category": category if category else "Uncategorized",
                    "color": color,
                    "description": description,
                    "image_path": image_path
                })
            except Exception as err:
                print(f"[Warning] Failed to generate embedding for '{filename}': {err}")

        if not valid_records:
            raise ValueError(
                f"No valid product images with corresponding metadata found in '{self.images_dir}' "
                f"using CSV '{self.metadata_path}'."
            )

        self.products = valid_records
        self.embeddings_matrix = np.vstack(embeddings_list)
        print(f"[ProductCatalog] Catalog loaded successfully with {len(self.products)} reference products.")
