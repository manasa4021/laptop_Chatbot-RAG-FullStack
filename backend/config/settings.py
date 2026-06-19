"""
config/settings.py - Application configuration settings
"""
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings"""
    
    # API Settings
    HOST: str = "127.0.0.1"
    PORT: int = 8000
    DEBUG: bool = True
    
    # Document Processing Settings
    CHUNK_SIZE: int = 1500
    CHUNK_OVERLAP: int = 200
    STRATEGY: str = "fast"  # Options: "fast", "hi_res","auto"
    

    HUGGINGFACEHUB_API_TOKEN: str =""

    
    # Google Drive Settings
    GOOGLE_CREDENTIALS_PATH: str = "credentials/credentials.json"
    GOOGLE_TOKEN_PATH: str = "credentials/token.json"
    GOOGLE_DRIVE_FOLDER_ID: str = "1AdEWPvs2UxBFUmL1Qw6KEjyRyB2S3MFS"
    GOOGLE_DRIVE_MANUAL_FOLDER_ID: str = "1RB0n3Rjn3sBZWJxgHugDgZ1UFTAtu-kF"  # Optional: ID of parent folder in Google Drive for manuals
    
    
    # WEAVIATE_URL: str = "yzs3f5aqgkkhu4txbelha.c0.asia-southeast1.gcp.weaviate.cloud"  # Your Weaviate cloud URL
    # WEAVIATE_API_KEY: str = "R08zUStWY0t1d2NGYkJsUV8rajlQUGJ6Y0FWQWZMQSt2S1Zsc0JUUTdmVWtnbHFyU2p3WHNsWU9QcTdRPV92MjAw"  # Your Weaviate API key
    # WEAVIATE_URL: str = "localhost:8080"
    # WEAVIATE_API_KEY: str = "" 


    OPENROUTER_API_KEY: str = ""  # Your OpenRouter API key
    # LLM_MODEL: str = "mistral:latest"
    LLM_MODEL: str = "mistral:latest"
    LLM_TEMPERATURE: float = 0.2
    LLM_MAX_TOKENS: int = 1200
    
    # RAG Settings
    RETRIEVAL_TOP_K: int = 15  # Number of chunks to retrieve
    RETRIEVAL_SCORE_THRESHOLD: float = 0.5  # Minimum similarity score
    RERANK_ENABLED: bool = True  # Enable re-ranking
    HYBRID_SEARCH_ALPHA: float = 0.7  # Balance between vector (1.0) and keyword (0.0)

    RERANK_TOP_K: int = 10
    
    
    # Embedding Model Settings
    EMBEDDING_MODEL: str = "intfloat/e5-small-v2"
    EMBEDDING_BATCH_SIZE: int = 32
    
    # Temporary Storage
    TEMP_IMAGE_DIR: str = "temp_images"
    
# Optional: ID of parent folder in Google Drive

    # Temporary Storage
    # TEMP_IMAGE_DIR=temp_images
        
    class Config:
        extra = "forbid"
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True



settings = Settings()
