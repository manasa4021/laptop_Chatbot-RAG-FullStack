"""
services/vlm_simulator.py - Vision Language Model Simulator
Simulates VLM responses for image captioning (to be replaced with actual VLM later)
"""
from typing import List
import random
import logging
from models.schemas import ImageMetadata, ImageMetadataWithCaption

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VLMSimulator:
    """
    Simulates a Vision Language Model for generating image captions.
    This is a placeholder that will be replaced with actual VLM API calls later.
    """
    
    def __init__(self):
        """Initialize VLM simulator."""
        self.sample_captions = self._load_sample_captions()
        logger.info("VLM Simulator initialized")
    
    def _load_sample_captions(self) -> List[str]:
        """
        Load sample captions for simulation.
        These represent typical captions you might get from a real VLM.
        """
        return [
            "A technical diagram showing the system architecture with multiple components connected by arrows",
            "A flowchart illustrating the decision-making process with diamond-shaped decision nodes",
            "A screenshot of a user interface displaying buttons, text fields, and navigation menu",
            "A graph showing data trends over time with multiple colored lines representing different metrics",
            "A photograph of hardware components including circuit boards and connectors",
            "An illustration demonstrating the assembly process with numbered steps and arrows",
            "A table displaying specifications and technical parameters in rows and columns",
            "A schematic diagram showing electrical connections between various components",
            "A bar chart comparing performance metrics across different categories",
            "A pie chart showing the distribution of resources or percentages",
            "An infographic combining icons, text, and visual elements to explain a concept",
            "A cross-sectional view of a mechanical part showing internal structure",
            "A network topology diagram illustrating connections between nodes",
            "A timeline visualization showing events in chronological order",
            "A map or location diagram with marked points of interest",
            "A wireframe mockup of a user interface layout",
            "A process flow diagram with sequential steps and decision points",
            "A comparison chart showing before and after states",
            "A organizational hierarchy chart with boxes and connecting lines",
            "A data visualization dashboard with multiple graphs and metrics"
        ]
    
    def generate_caption(self, image_metadata: ImageMetadata) -> str:
        """
        Generate a caption for a single image.
        In production, this would call the actual VLM API.
        
        Args:
            image_metadata: Metadata of the image to caption
            
        Returns:
            Generated caption string
        """
        # Simulate processing time (remove in production)
        # time.sleep(0.1)
        
        # Generate caption based on image position and name
        page_num = image_metadata.page_number
        img_name = image_metadata.image_name
        
        # Select a random caption from samples
        base_caption = random.choice(self.sample_captions)
        
        # Add context about the image location
        caption = f"{base_caption} (Located on page {page_num}, image: {img_name})"
        
        logger.info(f"Generated caption for {img_name}: {caption[:80]}...")
        
        return caption
    
    def generate_captions_batch(
        self, 
        image_metadata_list: List[ImageMetadata]
    ) -> List[ImageMetadataWithCaption]:
        """
        Generate captions for multiple images while preserving order.
        
        Args:
            image_metadata_list: List of ImageMetadata objects in original order
            
        Returns:
            List of ImageMetadataWithCaption objects in the SAME order
        """
        logger.info(f"Generating captions for {len(image_metadata_list)} images...")
        
        captioned_metadata_list = []
        
        # Process images in the exact order they were received
        for idx, image_metadata in enumerate(image_metadata_list):
            try:
                # Generate caption
                caption = self.generate_caption(image_metadata)
                
                # Create new metadata object with caption
                captioned_metadata = ImageMetadataWithCaption(
                    image_id=image_metadata.image_id,
                    drive_file_id=image_metadata.drive_file_id,
                    drive_file_url=image_metadata.drive_file_url,
                    page_number=image_metadata.page_number,
                    image_name=image_metadata.image_name,
                    uploaded_at=image_metadata.uploaded_at,
                    image_caption=caption,
                    processing_order=idx  # Track original order explicitly
                )
                
                captioned_metadata_list.append(captioned_metadata)
                
            except Exception as e:
                logger.error(f"Error generating caption for {image_metadata.image_name}: {str(e)}")
                # Add metadata with error caption to maintain order
                captioned_metadata = ImageMetadataWithCaption(
                    image_id=image_metadata.image_id,
                    drive_file_id=image_metadata.drive_file_id,
                    drive_file_url=image_metadata.drive_file_url,
                    page_number=image_metadata.page_number,
                    image_name=image_metadata.image_name,
                    uploaded_at=image_metadata.uploaded_at,
                    image_caption="[Error generating caption]",
                    processing_order=idx
                )
                captioned_metadata_list.append(captioned_metadata)
        
        logger.info(f"Successfully generated {len(captioned_metadata_list)} captions")
        
        # Verify order is preserved
        assert len(captioned_metadata_list) == len(image_metadata_list), \
            "Output list length doesn't match input list length"
        
        return captioned_metadata_list
    
    def verify_order_preserved(
        self,
        original_list: List[ImageMetadata],
        captioned_list: List[ImageMetadataWithCaption]
    ) -> bool:
        """
        Verify that the order of images is preserved after captioning.
        
        Args:
            original_list: Original list of ImageMetadata
            captioned_list: List after adding captions
            
        Returns:
            True if order is preserved, False otherwise
        """
        if len(original_list) != len(captioned_list):
            logger.error("List lengths don't match!")
            return False
        
        for idx, (original, captioned) in enumerate(zip(original_list, captioned_list)):
            if original.image_id != captioned.image_id:
                logger.error(
                    f"Order mismatch at index {idx}: "
                    f"Expected {original.image_id}, got {captioned.image_id}"
                )
                return False
            
            if original.page_number != captioned.page_number:
                logger.error(
                    f"Page number mismatch at index {idx}: "
                    f"Expected {original.page_number}, got {captioned.page_number}"
                )
                return False
        
        logger.info("✅ Order verification passed - all images in correct sequence")
        return True

vlm_service = VLMService()