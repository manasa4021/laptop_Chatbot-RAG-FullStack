"""
services/rag_service.py - Main RAG orchestration service (Brand-aware version)
"""
from typing import List, Optional
import logging
import time
# from services.vlm_simulator import vlm_service

from models.rag_models import (
    QueryRequest,
    QueryResponse,
    ImageQueryRequest,
    ConversationRequest,
    ConversationMessage
)
from services.llm_service import llm_service

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGService:
    """
    Main RAG service that orchestrates retrieval and generation.
    Now supports metadata-based filtering (brand, model, manual).
    """
    
    def __init__(self, retrieval_service=None, weaviate_service=None, vlm_service=None,  llm_service=None):
        self.retrieval_service = retrieval_service
        self.weaviate_service = weaviate_service
        self.vlm_service = vlm_service
        self.llm_service = llm_service
    
    
    def process_query(self, request: QueryRequest) -> QueryResponse:
        """
        Process a user query through the RAG pipeline.
        Supports brand/model filtering for more precise retrieval.
        """
        start_time = time.time()
        logger.info(f"🟦 Processing query: '{request.query}'")
        logger.info(f"Parameters - top_k: {request.top_k}, brand_filter: {getattr(request, 'brand_filter', None)}, manual_filter: {request.manual_filter}, include_images: {request.include_images}")


        # Step 0: Let Mistral decide the intent
        intent = llm_service.classify_query_intent(request.query)
        logger.info(f"🧠 LLM intent detected: {intent}")

        if intent == "general_chat":
            logger.info("🟨 General chat detected by LLM — skipping retrieval")

            from models.rag_models import RetrievalContext
            empty_context = RetrievalContext(
                text_chunks=[],
                image_captions=[],
                retrieval_method="none",
                total_sources=0
            )

            answer = llm_service.generate_answer(
                query=request.query,
                context=empty_context,
                conversation_history=None
            )

            return QueryResponse(
                query=request.query,
                answer=answer,
                context=empty_context,
                metadata={
                    "model": llm_service.model,
                    "processing_time": round(time.time() - start_time, 2),
                    "retrieval_skipped": True,
                    "intent": "general_chat"
                }
            )



        # Step 1: Retrieve context from vector DB
        logger.info("Step 1/2: Retrieving context from Weaviate...")
        context = self.retrieval_service.retrieve_with_context(
            query=request.query,
            top_k=request.top_k,
            manual_filter=request.manual_filter,
            brand_filter=getattr(request, "brand_filter", None),  # New filter
            model_filter=getattr(request, "model_filter", None),  # New filter
            include_images=request.include_images
        )
        
        retrieval_time = time.time() - start_time
        logger.info(f"✅ Retrieval completed in {retrieval_time:.2f}s | {len(context.text_chunks)} text chunks, {len(context.image_captions)} images from {context.total_sources} sources")

        # Step 2: Handle no-context case
        if not context.text_chunks and not context.image_captions:
            logger.warning("⚠️ No relevant context found for query")
            return QueryResponse(
                query=request.query,
                answer=(
                    "I couldn't find any relevant information in the available manuals. "
                    "Try rephrasing your query, checking if the correct brand/manual was uploaded, "
                    "or verifying the manual name if using filters.\n\n"
                    "Tip: Use /api/v1/manuals to list available manuals."
                ),
                context=context,
                metadata={
                    "model": llm_service.model,
                    "processing_time": round(time.time() - start_time, 2),
                    "no_context_found": True,
                    "retrieval_time": round(retrieval_time, 2),
                    "generation_time": 0,
                    "brand_filter": getattr(request, "brand_filter", None)
                }
            )
        
        # Step 3: Generate answer using LLM
        logger.info("Step 2/2: Generating answer with LLM...")
        generation_start = time.time()
        answer = llm_service.generate_answer(
            query=request.query,
            context=context,
            conversation_history=None
        )
        generation_time = time.time() - generation_start
        total_time = time.time() - start_time
        
        # Step 4: Build response
        response = QueryResponse(
            query=request.query,
            answer=answer,
            context=context,
            metadata={
                "model": llm_service.model,
                "processing_time": round(total_time, 2),
                "retrieval_time": round(retrieval_time, 2),
                "generation_time": round(generation_time, 2),
                "retrieval_method": context.retrieval_method,
                "sources_count": context.total_sources,
                "text_chunks_retrieved": len(context.text_chunks),
                "images_retrieved": len(context.image_captions),
                "brand_filter": getattr(request, "brand_filter", None),
                "model_filter": getattr(request, "model_filter", None)
            }
        )
        logger.info(f"✅ Query processed successfully in {total_time:.2f}s")
        return response


    def process_conversational_query(self, request: ConversationRequest) -> QueryResponse:
        """
        Process a conversational query with prior chat history.
        Supports same metadata filters as normal queries.
        """
        intent = llm_service.classify_query_intent(request.query)
        logger.info(f"🧠 LLM intent detected: {intent}")

        if intent == "general_chat":
            from models.rag_models import RetrievalContext
            empty_context = RetrievalContext(
                text_chunks=[],
                image_captions=[],
                retrieval_method="none",
                total_sources=0
            )

            answer = llm_service.generate_answer(
                query=request.query,
                context=empty_context,
                conversation_history=request.conversation_history
            )

            return QueryResponse(
                query=request.query,
                answer=answer,
                context=empty_context,
                metadata={
                    "model": llm_service.model,
                    "retrieval_skipped": True,
                    "intent": "general_chat",
                    "conversation_length": len(request.conversation_history)
                }
            )





        start_time = time.time()
        logger.info(f"🗨️ Processing conversational query: '{request.query}' with {len(request.conversation_history)} previous messages")

        # Step 1: Retrieve context
        context = self.retrieval_service.retrieve_with_context(
            query=request.query,
            top_k=request.top_k or 5,
            manual_filter=request.manual_filter,
            brand_filter=getattr(request, "brand_filter", None),
            model_filter=getattr(request, "model_filter", None),
            include_images=True
        )
        retrieval_time = time.time() - start_time

        # Step 2: Handle empty retrieval
        if not context.text_chunks and not context.image_captions:
            logger.warning("⚠️ No context found for conversational query")
            return QueryResponse(
                query=request.query,
                answer="I couldn't find relevant info for your follow-up. Could you rephrase or clarify?",
                context=context,
                metadata={
                    "model": llm_service.model,
                    "processing_time": round(time.time() - start_time, 2),
                    "no_context_found": True,
                    "conversation_length": len(request.conversation_history)
                }
            )

        # Step 3: Generate contextual answer
        generation_start = time.time()
        answer = llm_service.generate_answer(
            query=request.query,
            context=context,
            conversation_history=request.conversation_history
        )
        generation_time = time.time() - generation_start
        total_time = time.time() - start_time

        # Step 4: Build response
        response = QueryResponse(
            query=request.query,
            answer=answer,
            context=context,
            metadata={
                "model": llm_service.model,
                "processing_time": round(total_time, 2),
                "retrieval_time": round(retrieval_time, 2),
                "generation_time": round(generation_time, 2),
                "conversation_length": len(request.conversation_history),
                "retrieval_method": context.retrieval_method,
                "brand_filter": getattr(request, "brand_filter", None),
                "model_filter": getattr(request, "model_filter", None)
            }
        )
        logger.info(f"✅ Conversational query processed in {total_time:.2f}s")
        return response


    def process_query_raw(self, query: str, top_k: int = 5, manual_filter: Optional[List[str]] = None) -> dict:
        """
        Lightweight internal version of process_query() for evaluation or batch runs.
        Accepts a plain query string and optional manual filters.
        Returns a simple Python dict for downstream processing (e.g., RAGAS evaluation).
        """
        start_time = time.time()
        logger.info(f"🧠 [RAGService:process_query_raw] Evaluating query: '{query}'")

        # Step 1: Retrieve relevant context
        context = self.retrieval_service.retrieve_with_context(
            query=query,
            top_k=top_k,
            manual_filter=manual_filter,
            brand_filter=None,
            model_filter=None,
            include_images=False
        )

        # Step 2: Handle empty retrieval
        if not context.text_chunks and not context.image_captions:
            return {
                "query": query,
                "answer": "No relevant context found for this query.",
                "contexts": [],
                "metadata": {"no_context_found": True}
            }

        # Step 3: Generate answer
        answer = llm_service.generate_answer(
            query=query,
            context=context,
            conversation_history=None
        )

        # Step 4: Return a clean dict format for evaluation
        return {
            "query": query,
            "answer": answer,
            "contexts": [{"content": c.content} for c in context.text_chunks],
            "metadata": {
                "retrieval_time": round(time.time() - start_time, 2),
                "retrieved_chunks": len(context.text_chunks)
            }
        }



    def get_available_manuals(self) -> List[str]:
        """List all manuals currently in the system."""
        logger.info("📘 Fetching available manuals...")
        try:
            manuals = self.retrieval_service.get_manual_list()
            logger.info(f"Found {len(manuals)} manuals")
            return manuals
        except Exception as e:
            logger.error(f"Error fetching manual list: {e}")
            return []


    def get_manual_statistics(self) -> dict:
        """Return overall stats about stored manuals."""
        logger.info("📊 Gathering manual statistics...")
        try:
            manuals = self.get_available_manuals()
            stats = {
                "total_manuals": len(manuals),
                "manual_names": manuals
            }
            return stats
        except Exception as e:
            logger.error(f"Error computing manual stats: {e}")
            return {"total_manuals": 0, "manual_names": [], "error": str(e)}


    # def process_image_query_from_file(
    #     self,
    #     image_path: str,
    #     user_prompt: str | None = None,
    #     brand_filter: str | None = None,
    #     model_filter: str | None = None,
    #     top_k: int = 5,
    # ) -> QueryResponse:

    #     # 1️⃣ Generate caption from VLM
    #     caption = self.vlm_service.generate_user_image_caption_from_file(image_path)

    #     # 2️⃣ Rewrite caption → retrieval-friendly query
    #     rewritten_query = self.llm_service.rewrite_image_caption_to_query(caption)

    #     logger.info(f"🧠 Image caption: {caption}")
    #     logger.info(f"🔁 Rewritten query: {rewritten_query}")

    #     # 3️⃣ Retrieve context using rewritten query
    #     context = self.retrieval_service.retrieve_with_context(
    #         query=rewritten_query,
    #         top_k=top_k,
    #         include_images=True,
    #         brand_filter=brand_filter,
    #         model_filter=model_filter,
    #     )

    #     # 4️⃣ Generate final answer
    #     answer = self.llm_service.generate_answer(
    #         query=rewritten_query,
    #         context=context
    #     )

    #     return QueryResponse(
    #         answer=answer,
    #         query=rewritten_query,
    #         context=context,
    #         metadata={
    #         "mode": "image_query",
    #         "caption_used": caption,
    #         "top_k": top_k
    #         }
    #     )


    def process_image_query_from_file(
        self,
        image_path: str,
        user_prompt: str | None = None,
        brand_filter: str | None = None,
        model_filter: str | None = None,
        top_k: int = 5,
    ) -> QueryResponse:

        # 1️⃣ VLM: infer technical issue from image
        image_caption = self.vlm_service.generate_user_image_caption_from_file(
            image_path=image_path,
            user_prompt=user_prompt
        )

        # 2️⃣ Decide final query
        if user_prompt and user_prompt.strip():
            # 🔹 IMAGE + TEXT
            final_query = (
                f"{user_prompt.strip()}. "
                f"Visual evidence suggests: {image_caption}"
            )
            mode = "image_text"
        else:
            # 🔹 IMAGE ONLY
            final_query = self.llm_service.rewrite_image_caption_to_query(image_caption)
            mode = "image_only"

        logger.info(f"🧠 Final query used for RAG: {final_query}")

        # 3️⃣ Normal RAG retrieval
        context = self.retrieval_service.retrieve_with_context(
            query=final_query,
            top_k=top_k,
            brand_filter=brand_filter,
            model_filter=model_filter,
            include_images=True,
        )

        # 4️⃣ Generate answer
        answer = self.llm_service.generate_answer(
            query=final_query,
            context=context,
            conversation_history=None,
        )

        return QueryResponse(
            query=final_query,
            answer=answer,
            context=context,
            metadata={
                "mode": mode,
                "image_used": True,
                "user_text_used": bool(user_prompt),
                "image_caption": image_caption,
            }
        )



