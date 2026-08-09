from typing import List, Dict, Any
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from config import TOP_K_MATCHES
from product_catalog import ProductCatalog


class ProductMatcher:
    """
    Computes image-to-image cosine similarity between a query embedding and reference catalog embeddings.
    """

    def __init__(self, catalog: ProductCatalog):
        self.catalog = catalog
        if catalog.embeddings_matrix is None or len(catalog.products) == 0:
            raise ValueError("ProductCatalog is empty or not loaded.")

    def find_matches(self, query_embedding: np.ndarray, top_k: int = TOP_K_MATCHES) -> List[Dict[str, Any]]:
        """
        Calculates cosine similarity of query embedding against all reference embeddings in catalog.
        Returns top-K sorted results.

        :param query_embedding: Normalized 1D numpy array query embedding
        :param top_k: Number of top results to return
        :return: List of dicts with keys: filename, product_name, category, similarity_score
        """
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        # Cosine similarity matrix shape: (1, N_reference_products)
        similarities = cosine_similarity(query_embedding, self.catalog.embeddings_matrix)[0]

        # Get top_k indices sorted by highest similarity
        top_k = min(top_k, len(similarities))
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            prod = self.catalog.products[idx]
            sim_score = float(similarities[idx])
            results.append({
                "filename": prod["filename"],
                "product_name": prod["product_name"],
                "category": prod["category"],
                "similarity_score": round(sim_score, 4),
                "color": prod.get("color", ""),
                "description": prod.get("description", "")
            })

        return results
