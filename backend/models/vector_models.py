"""
models/vector_models.py - Pydantic models for vector database operations
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


class TextChunkWithEmbedding(BaseModel):
    """Model for text chunk with embedding vector"""
    chunk_id: str = Field(..., description="Unique identifier for the chunk")
    content: str = Field(..., description="Text content of the chunk")
    page_number: Optional[int] = Field(None, description="Page number where chunk appears")
    chunk_type: str = Field(..., description="Type of chunk (text, table)")
    embedding: List[float] = Field(..., description="Embedding vector for the text")
    brand_name: Optional[str] = Field(None, description="Brand of the manual, e.g., Acer, HP")
    model_name: Optional[str] = Field(None, description="Model of the device, e.g., Aspire 7")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")

    class Config:
        json_schema_extra = {
            "example": {
                "chunk_id": "chunk_0_page_1",
                "content": "This is a sample text chunk from the manual.",
                "page_number": 1,
                "chunk_type": "text",
                "embedding": [0.1, 0.2, -0.3],
                "brand_name": "Acer",
                "model_name": "Aspire 7",
                "metadata": {"element_type": "NarrativeText"}
            }
        }


class ImageCaptionWithEmbedding(BaseModel):
    """Model for image caption with embedding vector"""
    image_id: str = Field(..., description="Unique identifier for the image")
    image_caption: str = Field(..., description="VLM-generated caption for the image")
    page_number: Optional[int] = Field(None, description="Page number where image appears")
    image_name: str = Field(..., description="Name of the image file")
    drive_file_id: str = Field(..., description="Google Drive file ID")
    drive_file_url: str = Field(..., description="Google Drive file URL")
    embedding: List[float] = Field(..., description="Embedding vector for the caption")
    processing_order: int = Field(..., description="Original order of image in the document")
    uploaded_at: datetime = Field(default_factory=datetime.now, description="Upload timestamp")
    brand_name: Optional[str] = Field(None, description="Brand of the manual, e.g., Acer, HP")
    model_name: Optional[str] = Field(None, description="Model of the device, e.g., Aspire 7")
    category: Optional[str] = Field(None, description="Category of the device, e.g., Laptop, Monitor")
    
    class Config:
        json_schema_extra = {
            "example": {
                "image_id": "img_1_0",
                "image_caption": "A technical diagram showing system architecture",
                "page_number": 1,
                "image_name": "page_1_img_0.png",
                "drive_file_id": "1abc123xyz",
                "drive_file_url": "https://drive.google.com/file/d/1abc123xyz/view",
                "embedding": [0.1, 0.2, -0.3],
                "processing_order": 0,
                "uploaded_at": "2025-10-08T10:30:00",
                "brand_name": "Acer",
                "model_name": "Aspire 7"
            }
        }



class VectorStoreResponse(BaseModel):
    """Response model for vector store operations"""
    success: bool = Field(..., description="Whether operation was successful")
    message: str = Field(..., description="Response message")
    total_text_chunks: int = Field(..., description="Total text chunks stored")
    total_image_captions: int = Field(..., description="Total image captions stored")
    total_pages: int = Field(..., description="Total number of pages processed")
    collection_name: str = Field(..., description="Name of the vector collection")

    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "message": "Successfully stored embeddings in Weaviate",
                "total_text_chunks": 45,
                "total_image_captions": 12,
                "total_pages": 20,
                "collection_name": "ManualDocuments"
            }
        }
