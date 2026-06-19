# 
"""
services/weaviate_service.py - Simplified Weaviate interaction service
Handles schema creation, flat embedding storage, and filtered retrieval.
"""

from typing import List, Optional
import weaviate
import weaviate.classes as wvc
from weaviate.classes.config import Configure, Property, DataType
from weaviate.classes.query import MetadataQuery, Filter
import logging
from models.vector_models import TextChunkWithEmbedding, ImageCaptionWithEmbedding, VectorStoreResponse
from config.settings import settings
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path



logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WeaviateService:
    TEXT_COLLECTION_NAME = "TextChunk"
    IMAGE_COLLECTION_NAME = "ImageCaption"

    def __init__(self):
        self.client = None
        self._connect()

    # -------------------------------------------------------------------------
    # CONNECTION
    # -------------------------------------------------------------------------
    def _connect(self):
        """Connect to local Weaviate instance."""
        try:
            logger.info("Connecting to LOCAL Weaviate...")

            self.client = weaviate.connect_to_local(
                host="localhost",
                port=8080,
                grpc_port=50051,
            )

            logger.info("✅ Connected to local Weaviate successfully")

        except Exception as e:
            logger.error(f"❌ Error connecting to local Weaviate: {str(e)}")
            raise


    # -------------------------------------------------------------------------
    # SCHEMA CREATION
    # -------------------------------------------------------------------------
    def create_schema(self):
        """Create or verify collections with brand/model/category-aware schema."""
        try:
            logger.info("Creating Weaviate schema (if not exists)...")

            # --- TEXT COLLECTION ---
            if not self.client.collections.exists(self.TEXT_COLLECTION_NAME):
                self.client.collections.create(
                    name=self.TEXT_COLLECTION_NAME,
                    properties=[
                        Property(name="chunk_id", data_type=DataType.TEXT),
                        Property(name="content", data_type=DataType.TEXT),
                        Property(name="page_number", data_type=DataType.INT),
                        Property(name="chunk_type", data_type=DataType.TEXT),
                        Property(name="manual_name", data_type=DataType.TEXT),
                        Property(name="brand_name", data_type=DataType.TEXT),
                        Property(name="model_name", data_type=DataType.TEXT),
                        Property(name="category", data_type=DataType.TEXT),
                        Property(name="metadata_json", data_type=DataType.TEXT),
                    ],
                    vectorizer_config=Configure.Vectorizer.none(),
                )
                logger.info(f"✅ Created collection: {self.TEXT_COLLECTION_NAME}")
            else:
                logger.info(f"ℹ️ Collection {self.TEXT_COLLECTION_NAME} already exists")

            # --- IMAGE COLLECTION ---
            if not self.client.collections.exists(self.IMAGE_COLLECTION_NAME):
                self.client.collections.create(
                    name=self.IMAGE_COLLECTION_NAME,
                    properties=[
                        Property(name="image_id", data_type=DataType.TEXT),
                        Property(name="image_caption", data_type=DataType.TEXT),
                        Property(name="page_number", data_type=DataType.INT),
                        Property(name="image_name", data_type=DataType.TEXT),
                        Property(name="drive_file_id", data_type=DataType.TEXT),
                        Property(name="drive_file_url", data_type=DataType.TEXT),
                        Property(name="processing_order", data_type=DataType.INT),
                        Property(name="manual_name", data_type=DataType.TEXT),
                        Property(name="brand_name", data_type=DataType.TEXT),
                        Property(name="model_name", data_type=DataType.TEXT),
                        Property(name="category", data_type=DataType.TEXT),
                    ],
                    vectorizer_config=Configure.Vectorizer.none(),
                )
                logger.info(f"✅ Created collection: {self.IMAGE_COLLECTION_NAME}")
            else:
                logger.info(f"ℹ️ Collection {self.IMAGE_COLLECTION_NAME} already exists")

            logger.info("🎯 Schema creation completed")

        except Exception as e:
            logger.error(f"❌ Error creating schema: {str(e)}")
            raise

    # -------------------------------------------------------------------------
    # FLAT DATA STORAGE (NO PAGE CONTEXTS)
    # -------------------------------------------------------------------------
    def store_embeddings(
        self,
        manual_name: str,
        text_chunks: List[TextChunkWithEmbedding],
        image_captions: Optional[List[ImageCaptionWithEmbedding]] = None,
    ) -> VectorStoreResponse:
        """
        Store text and image embeddings in Weaviate (flat structure, no page contexts).
        """
        total_text_chunks = 0
        total_image_captions = 0

        try:
            text_collection = self.client.collections.get(self.TEXT_COLLECTION_NAME)
            image_collection = self.client.collections.get(self.IMAGE_COLLECTION_NAME)

            # --- Store Text Chunks ---
            for chunk in text_chunks:
                text_collection.data.insert(
                    properties={
                        "chunk_id": chunk.chunk_id,
                        "content": chunk.content,
                        "page_number": chunk.page_number,
                        "chunk_type": chunk.chunk_type,
                        "manual_name": manual_name,
                        "brand_name": chunk.brand_name or chunk.metadata.get("brand_name", "Unknown"),
                        "model_name": chunk.model_name or chunk.metadata.get("model_name", "Unknown"),
                        "category": chunk.metadata.get("category", "General"),
                        "metadata_json": str(chunk.metadata),
                    },
                    vector=chunk.embedding,
                )
                total_text_chunks += 1

            # --- Store Image Captions ---
            if image_captions:
                for img in image_captions:
                    image_collection.data.insert(
                        properties={
                            "image_id": img.image_id,
                            "image_caption": img.image_caption,
                            "page_number": img.page_number,
                            "image_name": img.image_name,
                            "drive_file_id": img.drive_file_id,
                            "drive_file_url": img.drive_file_url,
                            "processing_order": img.processing_order,
                            "manual_name": manual_name,
                            "brand_name": img.brand_name or "Unknown",
                            "model_name": img.model_name or "Unknown",
                            "category": img.metadata.get("category", "General")
                            if hasattr(img, "metadata")
                            else "General",
                        },
                        vector=img.embedding,
                    )
                    total_image_captions += 1

            logger.info(
                f"✅ Stored {total_text_chunks} text chunks and {total_image_captions} image captions for '{manual_name}'."
            )

            return VectorStoreResponse(
                success=True,
                message="Embeddings stored successfully in Weaviate",
                total_text_chunks=total_text_chunks,
                total_image_captions=total_image_captions,
                total_pages=1,
                collection_name=f"{self.TEXT_COLLECTION_NAME}, {self.IMAGE_COLLECTION_NAME}",
            )

        except Exception as e:
            logger.error(f"❌ Error storing embeddings in Weaviate: {str(e)}")
            raise

    # -------------------------------------------------------------------------
    # RETRIEVAL / QUERYING
    # -------------------------------------------------------------------------
    def query_text_chunks(
        self,
        query_vector,
        brand_name: Optional[str] = None,
        model_name: Optional[str] = None,
        category: Optional[str] = None,
        manual_name: Optional[str] = None,
        top_k: int = 5,
    ):
        try:
            collection = self.client.collections.get(self.TEXT_COLLECTION_NAME)

            filters = []

            if brand_name:
                filters.append(Filter.by_property("brand_name").equal(brand_name))
            if model_name:
                filters.append(Filter.by_property("model_name").equal(model_name))
            if category:
                filters.append(Filter.by_property("category").equal(category))
            if manual_name:
                filters.append(Filter.by_property("manual_name").equal(manual_name))

            where_filter = Filter.all_of(filters) if filters else None

            results = collection.query.near_vector(
                near_vector=query_vector,
                limit=top_k,
                filters=where_filter,
                return_metadata=MetadataQuery(distance=True),
            )

            return results.objects

        except Exception as e:
            logger.error(f"❌ Error querying chunks: {e}")
            return []

    # -------------------------------------------------------------------------
    # CHECK EXISTENCE
    # -------------------------------------------------------------------------
    def manual_exists(self, manual_name: str) -> bool:
        try:
            manual_filter = Filter.by_property("manual_name").equal(manual_name)

            text_collection = self.client.collections.get(self.TEXT_COLLECTION_NAME)
            text_results = text_collection.query.fetch_objects(
                filters=manual_filter,
                limit=1
            )

            if text_results.objects:
                return True

            image_collection = self.client.collections.get(self.IMAGE_COLLECTION_NAME)
            image_results = image_collection.query.fetch_objects(
                filters=manual_filter,
                limit=1
            )

            return bool(image_results.objects)

        except Exception as e:
            logger.error(f"Error checking manual existence in Weaviate: {e}")
            return False


    # -------------------------------------------------------------------------
    # FILTERED DELETE
    # -------------------------------------------------------------------------
    def delete_manual(self, manual_name: str) -> dict:
        """
        Delete all objects from TextChunk and ImageCaption
        where manual_name == manual_name.
        """
        try:
            text_collection = self.client.collections.get(self.TEXT_COLLECTION_NAME)
            image_collection = self.client.collections.get(self.IMAGE_COLLECTION_NAME)

            manual_filter = Filter.by_property("manual_name").equal(manual_name)

            # 🔥 delete_many returns None on success (v4 behavior)
            text_collection.data.delete_many(where=manual_filter)
            image_collection.data.delete_many(where=manual_filter)

            logger.info(f"🗑️ Deleted vectors for manual '{manual_name}'")

            return {
                "success": True,
                "message": f"Deleted all vectors for manual '{manual_name}'"
            }

        except Exception as e:
            logger.error(f"❌ Error deleting manual in Weaviate: {e}")
            return {
                "success": False,
                "error": str(e)
            }






    def export_all_vectors_to_parquet(self, export_path: str):
        """
        Exports ALL vectors (text + image) to a Parquet file.
        """
        try:
            text_collection = self.client.collections.get(self.TEXT_COLLECTION_NAME)
            img_collection = self.client.collections.get(self.IMAGE_COLLECTION_NAME)

            # Fetch ALL text chunks
            text_rows = text_collection.query.fetch_objects(include_vector=True)
            img_rows = img_collection.query.fetch_objects(include_vector=True)

            combined = []

            for item in text_rows.objects:
                combined.append({
                    "type": "text",
                    "id": item.properties.get("chunk_id"),
                    "manual_name": item.properties.get("manual_name"),
                    "content": item.properties.get("content"),
                    "metadata_json": item.properties.get("metadata_json"),
                    "vector": item.vector,
                })

            for item in img_rows.objects:
                combined.append({
                    "type": "image",
                    "id": item.properties.get("image_id"),
                    "manual_name": item.properties.get("manual_name"),
                    "content": item.properties.get("image_caption"),
                    "metadata_json": item.properties.get("image_name"),
                    "vector": item.vector,
                })

            df = pd.DataFrame(combined)

            Path(export_path).parent.mkdir(parents=True, exist_ok=True)

            table = pa.Table.from_pandas(df)
            pq.write_table(table, export_path)

            return {"success": True, "rows": len(df), "path": export_path}

        except Exception as e:
            logger.error(f"❌ Error exporting vectors: {e}")
            raise


    def export_manual_vectors_to_parquet(self, manual_name: str, export_path: str):
        """
        Export vectors belonging to a single manual to Parquet.
        """
        try:
            text_collection = self.client.collections.get(self.TEXT_COLLECTION_NAME)
            img_collection = self.client.collections.get(self.IMAGE_COLLECTION_NAME)

            # ✅ v4-compatible filter
            manual_filter = Filter.by_property("manual_name").equal(manual_name)

            text_rows = text_collection.query.fetch_objects(
                include_vector=True,
                filters=manual_filter
            )
            img_rows = img_collection.query.fetch_objects(
                include_vector=True,
                filters=manual_filter
            )

            combined = []

            for item in text_rows.objects:
                combined.append({
                    "type": "text",
                    "id": item.properties.get("chunk_id"),
                    "manual_name": item.properties.get("manual_name"),
                    "content": item.properties.get("content"),
                    "metadata_json": item.properties.get("metadata_json"),
                    "vector": item.vector,
                })

            for item in img_rows.objects:
                combined.append({
                    "type": "image",
                    "id": item.properties.get("image_id"),
                    "manual_name": item.properties.get("manual_name"),
                    "content": item.properties.get("image_caption"),
                    "metadata_json": item.properties.get("image_name"),
                    "vector": item.vector,
                })

            df = pd.DataFrame(combined)

            Path(export_path).parent.mkdir(parents=True, exist_ok=True)

            table = pa.Table.from_pandas(df)
            pq.write_table(table, export_path)

            return {"success": True, "rows": len(df), "path": export_path}

        except Exception as e:
            logger.error(f"❌ Error exporting manual vectors: {e}")
            raise






    # -------------------------------------------------------------------------
    # CLOSE CONNECTION
    # -------------------------------------------------------------------------
    def close(self):
        """Safely close connection."""
        if self.client:
            self.client.close()
            logger.info("🔒 Weaviate connection closed")
