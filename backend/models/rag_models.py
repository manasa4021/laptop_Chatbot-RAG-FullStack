"""
models/rag_models.py - Pydantic models for RAG query and response
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


class QueryRequest(BaseModel):
    """Request model for RAG query"""
    query: str = Field(..., description="User's question or query", min_length=1)
    manual_filter: Optional[str] = Field(None, description="Filter by specific manual name")
    brand_filter: Optional[str] = Field(None, description="Filter by laptop or device brand")
    model_filter: Optional[str] = Field(None, description="Filter by model name")
    category: Optional[str] = Field(None, description="Filter by product category (e.g., laptop, camera)")
    top_k: Optional[int] = Field(5, description="Number of results to retrieve", ge=1, le=20)
    include_images: bool = Field(True, description="Include image captions in search")
    
    class Config:
        json_schema_extra = {
            "example": {
                "query": "How do I install the device?",
                "manual_filter": None,
                "top_k": 5,
                "include_images": True,
                "brand_filter": "Brand name",
                "model_filter": "Model name"
            }
        }


class RetrievedChunk(BaseModel):
    """Model for a retrieved text chunk"""
    chunk_id: str = Field(..., description="Chunk identifier")
    content: str = Field(..., description="Text content")
    page_number: Optional[int] = Field(None, description="Page number")
    manual_name: str = Field(..., description="Source manual name")
    brand: Optional[str] = Field(None, description="Device brand (e.g., HP, Acer)")
    model: Optional[str] = Field(None, description="Device model name")
    category: Optional[str] = Field(None, description="Product category")
    similarity_score: float = Field(..., description="Similarity score (0-1)")
    chunk_type: str = Field(..., description="Type of chunk")
    
    class Config:
        json_schema_extra = {
            "example": {
                "chunk_id": "chunk_5_page_3",
                "content": "To install the device, follow these steps...",
                "page_number": 3,
                "manual_name": "user_manual.pdf",
                "similarity_score": 0.89,
                "chunk_type": "text"
            }
        }
    
class VideoRecommendation(BaseModel):
    title: str
    url: str
    channel: Optional[str] = None
    thumbnail: Optional[str] = None
    views: Optional[int] = None


class RetrievedImage(BaseModel):
    """Model for a retrieved image caption"""
    image_id: str = Field(..., description="Image identifier")
    image_caption: str = Field(..., description="Image caption")
    page_number: Optional[int] = Field(None, description="Page number")
    manual_name: str = Field(..., description="Source manual name")
    brand: Optional[str] = Field(None, description="Device brand")
    model: Optional[str] = Field(None, description="Device model name")
    category: Optional[str] = Field(None, description="Product category")
    drive_file_url: str = Field(..., description="Google Drive URL")
    similarity_score: Optional[float] = Field(None, description="Similarity score (0-1)")
    
    class Config:
        json_schema_extra = {
            "example": {
                "image_id": "img_3_0",
                "image_caption": "Diagram showing installation steps",
                "page_number": 3,
                "manual_name": "user_manual.pdf",
                "drive_file_url": "https://drive.google.com/file/d/abc123/view",
                "similarity_score": 0.85
            }
        }


class RetrievalContext(BaseModel):
    """Model for complete retrieval context"""
    text_chunks: List[RetrievedChunk] = Field(default_factory=list)
    image_captions: List[RetrievedImage] = Field(default_factory=list)
    total_sources: int = Field(..., description="Total unique source manuals")
    retrieval_method: str = Field(..., description="Method used for retrieval")


class QueryResponse(BaseModel):
    """Response model for RAG query"""
    query: str = Field(..., description="Original user query")
    answer: str = Field(..., description="Generated answer from LLM")
    context: RetrievalContext = Field(..., description="Retrieved context used")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    timestamp: datetime = Field(default_factory=datetime.now)
    video_recommendations: Optional[List[VideoRecommendation]] = Field(
    default=None,
    description="YouTube video recommendations related to the query"
)

    
    class Config:
        json_schema_extra = {
            "example": {
                "query": "How do I install the device?",
                "answer": "To install the device, follow these steps: 1. Connect power...",
                "context": {
                    "text_chunks": [],
                    "image_captions": [],
                    "total_sources": 2,
                    "retrieval_method": "hybrid_search"
                },
                "metadata": {
                    "model": "mistral-7b-instruct",
                    "processing_time": 2.5
                },
                "timestamp": "2025-10-08T10:30:00"
            }
        }


class ConversationMessage(BaseModel):
    """Model for conversation history"""
    role: str = Field(..., description="Message role (user/assistant)")
    content: str = Field(..., description="Message content")
    timestamp: datetime = Field(default_factory=datetime.now)


class ConversationRequest(BaseModel):
    """Request model for conversational RAG"""
    query: str = Field(..., description="Current user query")
    conversation_history: List[ConversationMessage] = Field(
        default_factory=list,
        description="Previous conversation messages"
    )
    manual_filter: Optional[str] = Field(None, description="Filter by manual")
    top_k: Optional[int] = Field(5, description="Number of results to retrieve")
    
    
class ImageQueryRequest(BaseModel):
    """
    Request model for image-based queries
    """
    image_url: Optional[str] = Field(
        None, description="URL of the uploaded image"
    )
    image_base64: Optional[str] = Field(
        None, description="Base64-encoded image"
    )
    user_prompt: Optional[str] = Field(
        None, description="Optional user question about the image"
    )

    brand_filter: Optional[str] = None
    model_filter: Optional[str] = None
    top_k: Optional[int] = Field(5, ge=1, le=20)

    class Config:
        json_schema_extra = {
            "example": {
                "image_url": "https://...",
                "user_prompt": "What does this diagram explain?",
                "brand_filter": "HP"
            }
        }
