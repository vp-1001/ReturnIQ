import os
import sys
from pathlib import Path
from typing import Union
import numpy as np
from PIL import Image, UnidentifiedImageError

import torch
from transformers import CLIPModel, CLIPProcessor

from config import CLIP_MODEL_NAME


class CLIPEmbedder:
    """
    Service for loading pretrained OpenAI CLIP model and generating normalized image embeddings.
    """

    def __init__(self, model_name: str = CLIP_MODEL_NAME, device: str = None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None
        self._load_model()

    def _load_model(self) -> None:
        """Loads the Hugging Face CLIP model and processor with error handling."""
        try:
            print(f"[CLIPEmbedder] Loading pretrained model '{self.model_name}' on device '{self.device}'...")
            self.processor = CLIPProcessor.from_pretrained(self.model_name)
            self.model = CLIPModel.from_pretrained(self.model_name).to(self.device)
            self.model.eval()
            print("[CLIPEmbedder] Model loaded successfully.")
        except Exception as e:
            raise RuntimeError(
                f"Failed to load CLIP model '{self.model_name}'. "
                f"Ensure internet connectivity or model files exist. Error: {str(e)}"
            ) from e

    def get_image_embedding(self, image_input: Union[str, Path, Image.Image]) -> np.ndarray:
        """
        Loads an image from filepath or PIL Image object and generates an L2-normalized embedding vector.

        :param image_input: Path to image file or PIL Image object
        :return: Normalized 1D numpy array of embedding floats
        """
        image = self._load_and_validate_image(image_input)

        try:
            # Preprocess image and pass through vision model
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)

            # L2 Normalization: normalize vector to unit length so dot product == cosine similarity
            image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)

            embedding = image_features.cpu().numpy().flatten()
            return embedding
        except Exception as e:
            raise RuntimeError(f"Error generating embedding during CLIP forward pass: {str(e)}") from e

    def _load_and_validate_image(self, image_input: Union[str, Path, Image.Image]) -> Image.Image:
        """Validates existence, format, and readability of the input image."""
        if isinstance(image_input, Image.Image):
            try:
                return image_input.convert("RGB")
            except Exception as e:
                raise ValueError(f"Invalid PIL Image provided: {str(e)}") from e

        image_path = Path(image_input)
        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found at path: '{image_path}'")

        if not image_path.is_file():
            raise ValueError(f"Path is not a valid file: '{image_path}'")

        try:
            with Image.open(image_path) as img:
                return img.convert("RGB")
        except UnidentifiedImageError:
            raise ValueError(f"File at '{image_path}' is not a valid or supported image format.")
        except Exception as e:
            raise ValueError(f"Corrupt or unreadable image file '{image_path}': {str(e)}")
