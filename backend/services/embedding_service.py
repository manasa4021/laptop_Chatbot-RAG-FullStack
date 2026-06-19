"""
services/embedding_service.py - Service for generating embeddings using HuggingFace models
"""
from typing import List, Dict, Any
import torch
from transformers import AutoTokenizer, AutoModel
import logging
from config.settings import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Service class for generating embeddings using HuggingFace E5 model.
    Uses 'intfloat/e5-small-v2' for efficient text and image caption vectorization.
    """
    
    def __init__(self, model_name: str = settings.EMBEDDING_MODEL):
        """
        Initialize the embedding service.
        
        Args:
            model_name: HuggingFace model identifier
        """
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._load_model()
    
    def _load_model(self):
        """Load the HuggingFace model and tokenizer."""
        try:
            logger.info(f"Loading embedding model: {self.model_name}")
            logger.info(f"Using device: {self.device}")
            
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()  # Set to evaluation mode
            
            logger.info(f"Model loaded successfully: {self.model_name}")
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
    
    def _mean_pooling(self, model_output, attention_mask):
        """
        Perform mean pooling on model output.
        
        Args:
            model_output: Output from the transformer model
            attention_mask: Attention mask for the input
            
        Returns:
            Pooled embeddings
        """
        token_embeddings = model_output[0]
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(
            input_mask_expanded.sum(1), min=1e-9
        )
    
    def generate_embedding(self, text: str, prefix: str = "passage: ") -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Input text to embed
            prefix: Prefix for E5 model ("passage: " for documents, "query: " for queries)
            
        Returns:
            List of floats representing the embedding vector
        """
        try:
            # E5 models require prefixes
            prefixed_text = prefix + text
            
            # Tokenize
            encoded_input = self.tokenizer(
                prefixed_text,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors='pt'
            )
            
            # Move to device
            encoded_input = {k: v.to(self.device) for k, v in encoded_input.items()}
            
            # Generate embeddings
            with torch.no_grad():
                model_output = self.model(**encoded_input)
            
            # Perform pooling
            embeddings = self._mean_pooling(model_output, encoded_input['attention_mask'])
            
            # Normalize embeddings
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            
            # Convert to list
            embedding_list = embeddings[0].cpu().tolist()
            
            return embedding_list
            
        except Exception as e:
            logger.error(f"Error generating embedding: {str(e)}")
            raise
    
    def generate_embeddings_batch(
        self,
        texts: List[str],
        prefix: str = "passage: ",
        batch_size: int = settings.EMBEDDING_BATCH_SIZE
    ) -> List[List[float]]:
        """
        Generate embeddings for multiple texts in batches.
        
        Args:
            texts: List of texts to embed
            prefix: Prefix for E5 model
            batch_size: Number of texts to process at once
            
        Returns:
            List of embedding vectors
        """
        logger.info(f"Generating embeddings for {len(texts)} texts in batches of {batch_size}")
        
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            # Add prefix to all texts
            prefixed_texts = [prefix + text for text in batch_texts]
            
            try:
                # Tokenize batch
                encoded_input = self.tokenizer(
                    prefixed_texts,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors='pt'
                )
                
                # Move to device
                encoded_input = {k: v.to(self.device) for k, v in encoded_input.items()}
                
                # Generate embeddings
                with torch.no_grad():
                    model_output = self.model(**encoded_input)
                
                # Perform pooling
                embeddings = self._mean_pooling(model_output, encoded_input['attention_mask'])
                
                # Normalize embeddings
                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
                
                # Convert to list and add to results
                batch_embeddings = embeddings.cpu().tolist()
                all_embeddings.extend(batch_embeddings)
                
                logger.info(f"Processed batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}")
                
            except Exception as e:
                logger.error(f"Error processing batch {i//batch_size + 1}: {str(e)}")
                # Add zero vectors for failed batch to maintain order
                all_embeddings.extend([[0.0] * 384 for _ in batch_texts])  # E5-small-v2 dimension is 384
                continue
        
        logger.info(f"Generated {len(all_embeddings)} embeddings")
        return all_embeddings
    
    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of embeddings produced by this model.
        
        Returns:
            Embedding dimension size
        """
        # E5-small-v2 produces 384-dimensional embeddings
        return 384


# Singleton instance
embedding_service = EmbeddingService()