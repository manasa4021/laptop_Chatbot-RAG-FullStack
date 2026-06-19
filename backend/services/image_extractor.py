"""
services/image_extractor.py - Service for extracting images from PDF documents
"""
from typing import List, Dict, Any
import fitz  # PyMuPDF
from PIL import Image
import io
import logging
import imagehash  # for perceptual hash
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ExtractedImage:
    """Class representing an extracted image"""

    def __init__(
        self,
        image_data: bytes,
        page_number: int,
        image_index: int,
        image_format: str = "png"
    ):
        """
        Initialize extracted image.

        Args:
            image_data: Binary image data
            page_number: Page number where image was found
            image_index: Index of image on the page
            image_format: Format of the image (png, jpeg, etc.)
        """
        self.image_data = image_data
        self.page_number = page_number
        self.image_index = image_index
        self.image_format = image_format
        self.image_name = f"page_{page_number}_img_{image_index}.{image_format}"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "page_number": self.page_number,
            "image_index": self.image_index,
            "image_name": self.image_name,
            "image_format": self.image_format,
            "image_size": len(self.image_data)
        }


class ImageExtractor:
    """
    Service class for extracting images from PDF documents.
    Uses PyMuPDF (fitz) for efficient image extraction and
    hybrid duplicate removal (byte + perceptual hash).
    """

    def __init__(self):
        """Initialize the image extractor."""
        logger.info("ImageExtractor initialized")

    @staticmethod
    def _is_duplicate(existing_hashes: set, image: Image.Image, image_bytes: bytes) -> bool:
        """
        Check if an image is a duplicate using a hybrid method:
        1. Exact byte match
        2. Perceptual hash (imagehash)

        Args:
            existing_hashes: Set of existing perceptual hashes
            image: PIL Image object
            image_bytes: Original bytes of the image

        Returns:
            True if duplicate, False otherwise
        """
        byte_hash = hash(image_bytes)
        if byte_hash in existing_hashes:
            return True

        perceptual_hash = imagehash.phash(image)
        if perceptual_hash in existing_hashes:
            return True

        # Add both hashes to the set
        existing_hashes.add(byte_hash)
        existing_hashes.add(perceptual_hash)
        return False

    def extract_images(self, file_path: str) -> List[ExtractedImage]:
        """
        Extract all meaningful images from a PDF file, removing duplicates.

        Args:
            file_path: Path to the PDF file

        Returns:
            List of ExtractedImage objects
        """
        logger.info(f"Extracting images from: {file_path}")
        extracted_images: List[ExtractedImage] = []
        existing_hashes = set()  # track byte and perceptual hashes

        try:
            pdf_document = fitz.open(file_path)

            for page_num in range(len(pdf_document)):
                page = pdf_document[page_num]
                image_list = page.get_images(full=True)

                for img_index, img in enumerate(image_list):
                    xref = img[0]
                    try:
                        base_image = pdf_document.extract_image(xref)
                        image_bytes = base_image["image"]
                        image_ext = base_image["ext"]

                        # Open image
                        image = Image.open(io.BytesIO(image_bytes))

                        # Convert grayscale to RGB
                        if image.mode in ("L", "LA"):
                            image = image.convert("RGB")

                        # Skip blank or nearly blank images based on pixel variance
                        np_image = np.array(image)
                        if np.var(np_image) < 10:  # very low variance → mostly blank
                            logger.info(f"Skipped blank image: page {page_num + 1}, index {img_index}")
                            continue

                        # Convert unsupported formats to PNG
                        if image_ext not in ["png", "jpg", "jpeg"]:
                            img_byte_arr = io.BytesIO()
                            image.save(img_byte_arr, format='PNG')
                            image_bytes = img_byte_arr.getvalue()
                            image_ext = "png"

                        # Check for duplicates
                        if self._is_duplicate(existing_hashes, image, image_bytes):
                            logger.info(f"Duplicate image skipped: page {page_num + 1}, index {img_index}")
                            continue

                        # Passed all checks → keep this image
                        extracted_image = ExtractedImage(
                            image_data=image_bytes,
                            page_number=page_num + 1,
                            image_index=img_index,
                            image_format=image_ext
                        )

                        extracted_images.append(extracted_image)
                        logger.info(
                            f"Extracted image: {extracted_image.image_name} "
                            f"(size: {len(image_bytes)} bytes)"
                        )

                    except Exception as e:
                        logger.error(
                            f"Error extracting image {img_index} from page {page_num + 1}: {str(e)}"
                        )
                        continue

            pdf_document.close()
            logger.info(f"Total images extracted (after removing duplicates and blanks): {len(extracted_images)}")
            return extracted_images

        except Exception as e:
            logger.error(f"Error processing PDF for image extraction: {str(e)}")
            raise