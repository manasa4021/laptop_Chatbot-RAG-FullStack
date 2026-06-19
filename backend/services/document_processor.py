"""
services/document_processor.py - Service for processing documents using Unstructured
"""
from typing import List, Dict, Any
from unstructured.partition.pdf import partition_pdf
from langchain.text_splitter import CharacterTextSplitter
from models.schemas import TextChunk
from config.settings import settings
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentProcessor:
    """
    Service class for processing PDF documents.
    Extracts text and tables using Unstructured library and chunks them using LangChain.
    """
    
    def __init__(self):
        """Initialize the document processor with text splitter."""
        self.text_splitter = CharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )
        logger.info(
            f"DocumentProcessor initialized with chunk_size={settings.CHUNK_SIZE}, "
            f"chunk_overlap={settings.CHUNK_OVERLAP}"
        )
   
    def process_document(
        self, file_path: str, brand_name: str = None, model_name: str = None, category: str = None
    ) -> List[TextChunk]:
        """
        Process a PDF document to extract and chunk text and tables.
        
        Args:
            file_path: Path to the PDF file
            brand_name: Optional brand name of the device
            model_name: Optional model name of the device
            category: Optional category of the device
            
        Returns:
            List of TextChunk objects with brand, model, and category attached
        """
        logger.info(f"Processing document: {file_path}")
        
        # Extract elements using Unstructured
        elements = self._extract_elements(file_path)
        logger.info(f"Extracted {len(elements)} elements from document")
        
        # Process elements and create chunks
        chunks = self._create_chunks(elements, brand_name, model_name, category)
        logger.info(f"Created {len(chunks)} chunks from document")
        
        return chunks
    
    def _extract_elements(self, file_path: str) -> List[Any]:
        """
        Extract elements from PDF using Unstructured library.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            List of extracted elements
        """
        try:
            elements = partition_pdf(
                filename=file_path,
                strategy=settings.STRATEGY,  # Use fast strategy for quicker extraction
                infer_table_structure=False,  # Extract tables with structure
                extract_images_in_pdf=False,  # We handle images separately
                include_page_breaks=True,
                languages=["eng"],
            )
            return elements
        except Exception as e:
            logger.error(f"Error extracting elements: {str(e)}")
            raise
    
    def _create_chunks(
        self,
        elements: List[Any],
        brand_name: str = None,
        model_name: str = None,
        category: str = None
    ) -> List[TextChunk]:
        """
        Create text chunks from extracted elements and attach brand/model/category.
        
        Args:
            elements: List of extracted elements from Unstructured
            brand_name: Optional brand name
            model_name: Optional model name
            category: Optional category
            
        Returns:
            List of TextChunk objects
        """
        chunks = []
        chunk_counter = 0
        
        for element in elements:
            # Get element metadata
            metadata = element.metadata.to_dict() if hasattr(element, 'metadata') else {}
            page_number = metadata.get('page_number', None)
            element_type = element.category if hasattr(element, 'category') else 'Unknown'
            
            # Get text content
            text_content = str(element)
            
            # Determine if this is a table or regular text
            chunk_type = "table" if element_type == "Table" else "text"
            
            # For tables, keep them as single chunks without splitting
            if chunk_type == "table":
                chunk = TextChunk(
                    chunk_id=f"chunk_{chunk_counter}_page_{page_number}",
                    content=text_content,
                    page_number=page_number,
                    chunk_type=chunk_type,
                    brand_name=brand_name,
                    model_name=model_name,
                    metadata={**metadata, "element_type": element_type, "category": category}
                )
                chunks.append(chunk)
                chunk_counter += 1
            else:
                # For regular text, split into smaller chunks
                text_chunks = self.text_splitter.split_text(text_content)
                
                text_chunks = self._merge_short_chunks(text_chunks, min_length=200)

                for idx, text_chunk in enumerate(text_chunks):
                    chunk = TextChunk(
                        chunk_id=f"chunk_{chunk_counter}_page_{page_number}",
                        content=text_chunk,
                        page_number=page_number,
                        chunk_type=chunk_type,
                        brand_name=brand_name,
                        model_name=model_name,
                        metadata={**metadata, "element_type": element_type, "chunk_index": idx, "category": category}
                    )
                    chunks.append(chunk)
                    chunk_counter += 1
        
        return chunks
    
    def _merge_short_chunks(self, chunks: List[str], min_length: int = 800) -> List[str]:
        """
        Merge very short chunks into the next chunk while ignoring extra newlines.
        """
        merged = []
        buffer = ""

        for c in chunks:
            clean_c = c.replace("\n\n", "\n").strip()
            if len(buffer) + len(clean_c) < min_length:
                buffer += " " + clean_c
            else:
                if buffer.strip():
                    merged.append(buffer.strip())
                buffer = clean_c
        if buffer.strip():
            merged.append(buffer.strip())

        return merged
