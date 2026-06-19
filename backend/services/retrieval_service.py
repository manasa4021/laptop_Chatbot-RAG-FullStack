"""
services/retrieval_service.py - Flat retrieval service for RAG (brand/model/category aware)
"""

from typing import List, Optional
import logging
from collections import defaultdict
import weaviate.classes as wvc

from models.rag_models import RetrievedChunk, RetrievedImage, RetrievalContext
from services.embedding_service import EmbeddingService
from config.settings import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

embedding_service = EmbeddingService()


class RetrievalService:
    """
    Flat retrieval service using hybrid search with metadata filters.
    Works with flat Weaviate schema (no PageContext).
    """

    def __init__(self, weaviate_service=None):
        if weaviate_service is None:
            raise ValueError("weaviate_service must be provided to RetrievalService")
        self.weaviate_service = weaviate_service
        logger.info("RetrievalService initialized successfully")

    # -------------------------------------------------------------------------
    # TEXT HYBRID SEARCH
    # -------------------------------------------------------------------------
    def hybrid_search_texts(
        self,
        query: str,
        top_k: int = 5,
        manual_filter: Optional[str] = None,
        brand_filter: Optional[str] = None,
        model_filter: Optional[str] = None,
        category_filter: Optional[str] = None,
        alpha: float = 0.7,
    ) -> List[RetrievedChunk]:
        """Hybrid text search with optional metadata filtering."""
        logger.info(f"🔍 Hybrid text search: '{query}' | alpha={alpha}")

        try:
            query_embedding = embedding_service.generate_embedding(query, prefix="query: ")
            text_collection = self.weaviate_service.client.collections.get("TextChunk")

            # --- Build composite filter dynamically ---
            filters = []
            if manual_filter:
                filters.append(wvc.query.Filter.by_property("manual_name").equal(manual_filter))
            if brand_filter:
                filters.append(wvc.query.Filter.by_property("brand_name").equal(brand_filter))
            if model_filter:
                filters.append(wvc.query.Filter.by_property("model_name").equal(model_filter))
            if category_filter:
                filters.append(wvc.query.Filter.by_property("category").equal(category_filter))

            where_filter = None
            if filters:
                where_filter = filters[0]
                for f in filters[1:]:
                    where_filter = where_filter & f

            # --- Run hybrid query ---
            response = text_collection.query.hybrid(
                query=query,
                vector=query_embedding,
                alpha=alpha,
                limit=top_k * 2,
                return_metadata=wvc.query.MetadataQuery(score=True, distance=True),
                filters=where_filter,
            )
            
            

            # --- Process results ---
            retrieved_chunks = []
            for obj in response.objects:
                raw_score = getattr(obj.metadata, "score", None)
                score = float(raw_score) if raw_score is not None else 0.0

                if score >= getattr(settings, "RETRIEVAL_SCORE_THRESHOLD", 0.5):
                    chunk = RetrievedChunk(
                        chunk_id=obj.properties.get("chunk_id", "unknown"),
                        content=obj.properties.get("content", ""),
                        page_number=obj.properties.get("page_number"),
                        manual_name=obj.properties.get("manual_name", "unknown"),
                        brand=obj.properties.get("brand_name"),
                        model=obj.properties.get("model_name"),
                        category=obj.properties.get("category"),
                        similarity_score=round(score, 4),
                        chunk_type=obj.properties.get("chunk_type", "text"),
                    )
                    retrieved_chunks.append(chunk)

            retrieved_chunks = retrieved_chunks[:top_k]
            logger.info(f"✅ Retrieved {len(retrieved_chunks)} text chunks after filtering")
            return retrieved_chunks

        except Exception as e:
            logger.error(f"❌ Error in hybrid_search_texts: {e}")
            return []

    
    def fetch_images_for_pages(
        self,
        pages: List[int],
        manual_filter: Optional[str] = None,
        brand_filter: Optional[str] = None,
        model_filter: Optional[str] = None,
        category_filter: Optional[str] = None,
    ) -> List[RetrievedImage]:
        """
        Fetch images ONLY from pages where relevant text chunks exist.
        No vector similarity involved.
        """

        if not pages:
            return []

        image_collection = self.weaviate_service.client.collections.get("ImageCaption")

        # Remove duplicates
        pages = list(set(pages))

        filters = []

        page_filter = wvc.query.Filter.by_property("page_number").contains_any(pages)
        filters.append(page_filter)

        if manual_filter:
            filters.append(wvc.query.Filter.by_property("manual_name").equal(manual_filter))
        if brand_filter:
            filters.append(wvc.query.Filter.by_property("brand_name").equal(brand_filter))
        if model_filter:
            filters.append(wvc.query.Filter.by_property("model_name").equal(model_filter))
        if category_filter:
            filters.append(wvc.query.Filter.by_property("category").equal(category_filter))

        where_filter = filters[0]
        for f in filters[1:]:
            where_filter = where_filter & f

        response = image_collection.query.fetch_objects(
            filters=where_filter,
            limit=10
        )

        images = []
        for obj in response.objects:
            images.append(
                RetrievedImage(
                    image_id=obj.properties.get("image_id"),
                    image_caption=obj.properties.get("image_caption"),
                    page_number=obj.properties.get("page_number"),
                    manual_name=obj.properties.get("manual_name"),
                    drive_file_url=obj.properties.get("drive_file_url"),
                    brand=obj.properties.get("brand_name"),
                    model=obj.properties.get("model_name"),
                    category=obj.properties.get("category"),
                    similarity_score=1.0,  # ✅ dummy constant (not used)
                )
            )

        logger.info(f"🖼️ Retrieved {len(images)} images from relevant pages {pages}")
        return images



    # -------------------------------------------------------------------------
    # CONTEXT BUILDER (TEXT + IMAGES)
    # -------------------------------------------------------------------------
    def retrieve_with_context(
        self,
        query: str,
        top_k: int = 5,
        manual_filter: Optional[str] = None,
        brand_filter: Optional[str] = None,
        model_filter: Optional[str] = None,
        category_filter: Optional[str] = None,
        include_images: bool = True,
    ) -> RetrievalContext:

        logger.info(f"⚙️ Retrieving context for query: '{query}'")

        # --- Step 1: Semantic text retrieval ---
        text_chunks = self.hybrid_search_texts(
            query=query,
            top_k=top_k,
            manual_filter=manual_filter,
            brand_filter=brand_filter,
            model_filter=model_filter,
            category_filter=category_filter,
            alpha=settings.HYBRID_SEARCH_ALPHA,
        )

        # --- Step 2: Extract pages from top text chunks ---
        relevant_pages = [
            c.page_number for c in text_chunks if c.page_number is not None
        ]

        # --- Step 3: Fetch images ONLY from those pages ---
        image_captions = []
        if include_images:
            image_captions = self.fetch_images_for_pages(
                pages=relevant_pages,
                manual_filter=manual_filter,
                brand_filter=brand_filter,
                model_filter=model_filter,
                category_filter=category_filter,
            )

        return RetrievalContext(
            text_chunks=text_chunks,
            image_captions=image_captions,
            total_sources=len({c.manual_name for c in text_chunks}),
            retrieval_method="text_first_page_grounded_images",
        )



    # -------------------------------------------------------------------------
    # RE-RANKING HELPERS
    # -------------------------------------------------------------------------
    def _rerank_results(
        self, query: str, chunks: List[RetrievedChunk], top_k: Optional[int] = None
    ) -> List[RetrievedChunk]:
        """Diversity-aware re-ranking for text chunks."""
        if not chunks:
            return chunks

        manual_groups = defaultdict(list)
        for chunk in chunks:
            manual_groups[chunk.manual_name].append(chunk)

        reranked = []
        while len(reranked) < len(chunks):
            added_any = False
            for manual_name, manual_chunks in manual_groups.items():
                if manual_chunks:
                    reranked.append(manual_chunks.pop(0))
                    added_any = True
            if not added_any:
                break

        if top_k:
            reranked = reranked[:top_k]
        logger.info(f"🔁 Re-ranked {len(reranked)} chunks for diversity")
        return reranked

    def _rerank_image_results(
        self, query: str, images: List[RetrievedImage], top_k: Optional[int] = None
    ) -> List[RetrievedImage]:
        """Diversity-aware re-ranking for image captions."""
        if not images:
            return images

        manual_groups = defaultdict(list)
        for image in images:
            manual_groups[image.manual_name].append(image)

        reranked = []
        while len(reranked) < len(images):
            added_any = False
            for manual_name, manual_images in manual_groups.items():
                if manual_images:
                    reranked.append(manual_images.pop(0))
                    added_any = True
            if not added_any:
                break

        if top_k:
            reranked = reranked[:top_k]
        return reranked

    # -------------------------------------------------------------------------
    # UTILITY
    # -------------------------------------------------------------------------
    def get_manual_list(self) -> List[str]:
        """Return all unique manual names available in the database."""
        try:
            text_collection = self.weaviate_service.client.collections.get("TextChunk")
            response = text_collection.aggregate.over_all(group_by="manual_name")
            manuals = [group.grouped_by.value for group in response.groups]
            logger.info(f"🧾 Found {len(manuals)} manuals in Weaviate")
            return manuals
        except Exception as e:
            logger.error(f"❌ Error fetching manual list: {e}")
            return []
