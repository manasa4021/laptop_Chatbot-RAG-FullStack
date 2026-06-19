"""
services/vlm_simulator.py - Vision Language Model Service with Moondream
Generates CONTEXT-AWARE image captions using surrounding text chunks
"""

from typing import List, Optional
import logging
from PIL import Image
import requests
from io import BytesIO
import sys
import os

from models.schemas import ImageMetadata, ImageMetadataWithCaption

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VLMService:
    """
    Vision Language Model service using Moondream for generating
    CONTEXT-AWARE image captions (with surrounding chunk context).
    """

    def __init__(self):
        logger.info("Initializing VLM Service with pre-loaded Moondream model...")

        try:
            try:
                from moondreamVLM import model
                self.model = model
            except ImportError:
                parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                if parent_dir not in sys.path:
                    sys.path.insert(0, parent_dir)
                from moondreamVLM import model
                self.model = model

            logger.info("✓ Moondream model loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load Moondream model: {e}")
            raise

    # ------------------------------------------------------------------
    # UTILITIES
    # ------------------------------------------------------------------

    def _to_direct_download(self, url: str) -> str:
        if "drive.google.com/file/d/" in url:
            file_id = url.split("/file/d/")[1].split("/")[0]
            return f"https://drive.google.com/uc?export=download&id={file_id}"
        return url

    def _download_image(self, image_url: str) -> Optional[Image.Image]:
        try:
            image_url = self._to_direct_download(image_url)
            response = requests.get(image_url, timeout=10)
            response.raise_for_status()

            image = Image.open(BytesIO(response.content))
            return image.convert("RGB") if image.mode != "RGB" else image

        except Exception as e:
            logger.error(f"Image download failed: {e}")
            return None


    def build_image_context(self,text_chunks, image_metadata):
        """
        For each image, find 1 chunk before and 1 chunk after based on page_number.
        Returns two lists aligned with image_metadata order.
        """
        # Group chunks by page
        chunks_by_page = {}
        for chunk in text_chunks:
            if chunk.page_number is None:
                continue
            chunks_by_page.setdefault(chunk.page_number, []).append(chunk)

        context_before_list = []
        context_after_list = []

        for img in image_metadata:
            page = img.page_number

            before_chunk = None
            after_chunk = None

            # Prefer same-page context
            if page in chunks_by_page:
                chunks = chunks_by_page[page]
                if len(chunks) >= 2:
                    before_chunk = chunks[0]
                    after_chunk = chunks[-1]
                elif len(chunks) == 1:
                    before_chunk = chunks[0]

            # Fallback to neighboring pages
            if not before_chunk and page - 1 in chunks_by_page:
                before_chunk = chunks_by_page[page - 1][-1]

            if not after_chunk and page + 1 in chunks_by_page:
                after_chunk = chunks_by_page[page + 1][0]

            context_before_list.append(before_chunk.content if before_chunk else None)
            context_after_list.append(after_chunk.content if after_chunk else None)

        return context_before_list, context_after_list


    def _trim_context(self, text: Optional[str], max_chars: int = 400) -> Optional[str]:
        """
        Keep context short and focused.
        """
        if not text:
            return None
        text = text.strip().replace("\n", " ")
        return text[:max_chars]

    # ------------------------------------------------------------------
    # CAPTION GENERATION
    # ------------------------------------------------------------------

    def _build_prompt(
        self,
        context_before: Optional[str],
        context_after: Optional[str],
    ) -> str:
        """
        Construct a grounded, context-aware prompt for Moondream.
        """

        prompt = (
            "You are captioning an image from a technical user manual.\n\n"
        )

        if context_before or context_after:
            prompt += "Surrounding textual context:\n"

            if context_before:
                prompt += f"- Previous context: {context_before}\n"

            if context_after:
                prompt += f"- Next context: {context_after}\n"

            prompt += "\n"

        prompt += (
            "Task:\n"
            "Describe what this image represents and how it supports the surrounding instructions. "
            "Focus on the technical or procedural role of the image. "
            "Avoid generic descriptions. Be concise.\n"
        )

        return prompt

    def generate_caption(
        self,
        image_metadata: ImageMetadata,
        context_before: Optional[str] = None,
        context_after: Optional[str] = None,
    ) -> str:
        """
        Generate a CONTEXT-AWARE caption for a single image.
        """

        image = self._download_image(image_metadata.drive_file_url)
        if image is None:
            return "[Error: Image download failed]"

        # Trim context aggressively
        context_before = self._trim_context(context_before)
        context_after = self._trim_context(context_after)

        prompt = self._build_prompt(context_before, context_after)

        try:
            logger.info(f"Generating caption for {image_metadata.image_name}...")

            encoded_image = self.model.encode_image(image)
            caption = self.model.answer_question(
                encoded_image,
                prompt,
                self.model.tokenizer
            )

            final_caption = (
                f"{caption.strip()} "
                f"(Page {image_metadata.page_number}, {image_metadata.image_name})"
            )

            return final_caption

        except Exception as e:
            logger.error(f"Caption generation failed: {e}")
            return f"[Error generating caption: {e}]"

    # ------------------------------------------------------------------
    # BATCH PROCESSING (ORDER SAFE)
    # ------------------------------------------------------------------

    def generate_captions_batch(
        self,
        image_metadata_list: List[ImageMetadata],
        context_before_list: Optional[List[Optional[str]]] = None,
        context_after_list: Optional[List[Optional[str]]] = None,
    ) -> List[ImageMetadataWithCaption]:
        """
        Generate captions for multiple images with optional surrounding context.
        """

        logger.info(f"Generating captions for {len(image_metadata_list)} images (context-aware)...")

        context_before_list = context_before_list or [None] * len(image_metadata_list)
        context_after_list = context_after_list or [None] * len(image_metadata_list)

        captioned = []

        for idx, image_metadata in enumerate(image_metadata_list):
            caption = self.generate_caption(
                image_metadata=image_metadata,
                context_before=context_before_list[idx],
                context_after=context_after_list[idx],
            )

            captioned.append(
                ImageMetadataWithCaption(
                    image_id=image_metadata.image_id,
                    drive_file_id=image_metadata.drive_file_id,
                    drive_file_url=image_metadata.drive_file_url,
                    page_number=image_metadata.page_number,
                    image_name=image_metadata.image_name,
                    uploaded_at=image_metadata.uploaded_at,
                    image_caption=caption,
                    processing_order=idx,
                )
            )

        logger.info("✅ Context-aware image captioning completed")
        return captioned

    def generate_user_image_caption_from_file(
        self,
        image_path: str,
        user_prompt: str | None = None
    ) -> str:
        try:
            image = Image.open(image_path).convert("RGB")

            prompt = (
                "You are analyzing a technical image uploaded by a user.\n\n"
                "Task:\n"
                "Infer the most likely technical issue or user problem shown in this image."
                "Describe the issue in a way suitable for searching a troubleshooting manual."
                "Use terms like not working, disabled, error, or failure when applicable."
                "Do not describe visual details unless they help identify the problem.\n"
                "Be precise and technical.\n"
            )

            if user_prompt:
                prompt += f"\nUser question: {user_prompt}\n"

            encoded_image = self.model.encode_image(image)

            caption = self.model.answer_question(
                encoded_image,
                prompt,
                self.model.tokenizer
            )

            return caption.strip()

        except Exception as e:
            logger.error(f"User image captioning failed: {e}")
            return "Unable to analyze the uploaded image."

    




# Singleton
vlm_service = VLMService()
