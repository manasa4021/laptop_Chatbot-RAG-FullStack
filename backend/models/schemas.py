"""
models/schemas.py - Pydantic models for request/response validation
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from enum import Enum
from datetime import datetime


class ProcessingStatus(str, Enum):
    """Status of document processing"""
    SUCCESS = "success"
    FAILED = "failed"
    PROCESSING = "processing"


class TextChunk(BaseModel):
    """Model for a text chunk extracted from the manual"""
    chunk_id: str = Field(..., description="Unique identifier for the chunk")
    content: str = Field(..., description="Text content of the chunk")
    page_number: Optional[int] = Field(None, description="Page number where chunk appears")
    chunk_type: str = Field(..., description="Type of chunk (text, table)")
    brand_name: Optional[str] = Field(None, description="Device brand name, e.g., Acer, HP")
    model_name: Optional[str] = Field(None, description="Device model name, e.g., Aspire 7")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    embedding: Optional[List[float]] = None  # <-- Add this

    class Config:
        json_schema_extra = {
            "example": {
                "chunk_id": "chunk_0_page_1",
                "content": "This is a sample text chunk from the manual.",
                "page_number": 1,
                "chunk_type": "text",
                "brand_name": "Acer",
                "model_name": "Aspire 7",
                "metadata": {"element_type": "NarrativeText"}
            }
        }




class ImageMetadata(BaseModel):
    """Model for image metadata stored in Google Drive"""
    image_id: str = Field(..., description="Unique identifier for the image")
    drive_file_id: str = Field(..., description="Google Drive file ID")
    drive_file_url: str = Field(..., description="Google Drive file URL")
    page_number: Optional[int] = Field(None, description="Page number where image appears")
    image_name: str = Field(..., description="Name of the image file")
    uploaded_at: datetime = Field(default_factory=datetime.now, description="Upload timestamp")

    class Config:
        json_schema_extra = {
            "example": {
                "image_id": "img_0_page_1",
                "drive_file_id": "1abc123xyz",
                "drive_file_url": "https://drive.google.com/file/d/1abc123xyz/view",
                "page_number": 1,
                "image_name": "manual_page1_img0.png",
                "uploaded_at": "2025-10-06T10:30:00"
            }
        }


class ImageMetadataWithCaption(ImageMetadata):
    """Model for image metadata with VLM-generated caption"""
    image_caption: str = Field(..., description="VLM-generated caption for the image")
    processing_order: int = Field(..., description="Original order of image in the document")
    brand_name: Optional[str] = Field(None, description="Device brand name, e.g., Acer, HP")
    model_name: Optional[str] = Field(None, description="Device model name, e.g., Aspire 7")

    class Config:
        json_schema_extra = {
            "example": {
                "image_id": "img_0_page_1",
                "drive_file_id": "1abc123xyz",
                "drive_file_url": "https://drive.google.com/file/d/1abc123xyz/view",
                "page_number": 1,
                "image_name": "manual_page1_img0.png",
                "uploaded_at": "2025-10-06T10:30:00",
                "image_caption": "A technical diagram showing system architecture",
                "processing_order": 0,
                "brand_name": "Acer",
                "model_name": "Aspire 7"
            }
        }


class ManualUploadResponse(BaseModel):
    """Response model for manual upload endpoint"""
    status: ProcessingStatus = Field(..., description="Processing status")
    filename: str = Field(..., description="Name of uploaded file")
    total_chunks: int = Field(..., description="Total number of text chunks extracted")
    total_images: int = Field(..., description="Total number of images extracted")
    chunks: List[TextChunk] = Field(..., description="List of extracted text chunks")
    image_metadata: List[ImageMetadataWithCaption] = Field(..., description="List of image metadata")
    message: str = Field(..., description="Processing message")

    class Config:
        json_schema_extra = {
            "example": {
                "status": "success",
                "filename": "acer_manual.pdf",
                "total_chunks": 45,
                "total_images": 12,
                "chunks": [],
                "image_metadata": [],
                "message": "Manual processed successfully"
            }
        }


