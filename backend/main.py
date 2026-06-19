"""
main.py - FastAPI Application Entry Point (Ollama-based version)
"""
from dotenv import load_dotenv
load_dotenv()

import asyncio
from fastapi import FastAPI, File, UploadFile, HTTPException, status, Form,Request,APIRouter
from fastapi import BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import List
import uvicorn
from pathlib import Path
import tempfile
import logging
import shutil

# -------------------- MODELS --------------------
from models.vector_models import TextChunkWithEmbedding, ImageCaptionWithEmbedding
from models.schemas import ManualUploadResponse, ProcessingStatus
from models.rag_models import QueryRequest, QueryResponse, ConversationRequest, ImageQueryRequest

# -------------------- SERVICES --------------------
from services.document_processor import DocumentProcessor
from video_recommender import HybridYouTubeRecommender
from services.image_extractor import ImageExtractor
from services.google_drive_handler import GoogleDriveHandler
from services.vlm_simulator import VLMService
from services.weaviate_service import WeaviateService
from services.retrieval_service import RetrievalService
from services.rag_service import RAGService
from services.embedding_service import embedding_service
from services.evaluation_service import EvaluationService 
from services.pdf_manager import PDFManager, PDFManagerError
from services.llm_service import LLMService

# -------------------- SETTINGS --------------------
from config.settings import settings


from fastapi.responses import StreamingResponse
import requests


# -------------------- APP SETUP --------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="User Manual Processing API (Ollama)",
    description="API for processing user manuals, evaluating RAG pipelines, and querying with local Ollama models.",
)

# Allow all origins (for testing; restrict in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pdf_router = APIRouter(prefix="/api/v1/manual/pdf", tags=["PDF Manager"])
# ✅ Initialize EvaluationService with Ollama model
# evaluation_service = EvaluationService(ollama_model="mistral")
video_recommender = HybridYouTubeRecommender()
llm_service = LLMService()


# -------------------------------------------------------------------------
# APP STARTUP
# -------------------------------------------------------------------------
@app.on_event("startup")
async def startup_event():
    """Initialize all services on app startup."""
    try:
        app.state.document_processor = DocumentProcessor()
        app.state.image_extractor = ImageExtractor()

        try:
            app.state.google_drive_handler = GoogleDriveHandler()
        except Exception as e:
            logger.warning(f"⚠️ Google Drive initialization failed: {str(e)}")
            app.state.google_drive_handler = None

        app.state.vlm_simulator = VLMService()

        # Initialize Weaviate with retry
        max_retries = 3
        for attempt in range(max_retries):
            try:
                app.state.weaviate_service = WeaviateService()
                app.state.weaviate_service.create_schema()
                break
            except Exception as e:
                if attempt == max_retries - 1:
                    logger.error(f"❌ Failed to connect to Weaviate after {max_retries} attempts")
                    raise
                logger.warning(f"Retrying Weaviate connection ({attempt + 1}/{max_retries})...")
                await asyncio.sleep(2)

        # Retrieval and RAG pipeline
        app.state.retrieval_service = RetrievalService(
            weaviate_service=app.state.weaviate_service
        )
        app.state.rag_service = RAGService(
            retrieval_service=app.state.retrieval_service,
            weaviate_service=app.state.weaviate_service,
            vlm_service=app.state.vlm_simulator,
            llm_service=llm_service, 
        )

        # ✅ Initialize EvaluationService (for RAGAS evaluation)
        app.state.evaluation_service = EvaluationService(ollama_model="mistral")

        logger.info("✅ All services initialized successfully using Ollama")

    except Exception as e:
        logger.error(f"❌ Error initializing services: {e}")
        raise




@app.post("/api/v1/recommend-videos")
async def recommend_videos_endpoint(
    product_name: str = Form(...),
):
    user_query = app.state.last_user_query
    results = await video_recommender.recommend_async(product_name, user_query)

    return {
        "status": "success",
        "product": product_name,
        "query": user_query,
        "results": results
    }

# -------------------------------------------------------------------------
# RAGAS EVALUATION ROUTE
# -------------------------------------------------------------------------
@app.post("/api/v1/evaluate-ragas-excel")
async def evaluate_ragas_excel(file: UploadFile = File(...)):
    """
    Upload an Excel file containing:
    manual_name | question | answer | ground_truth | contexts
    """
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx") as tmp:
            contents = await file.read()
            tmp.write(contents)
            tmp_path = tmp.name

        results = app.state.evaluation_service.evaluate_excel(tmp_path)
        return {"status": "success", "results": results}

    except Exception as e:
        logger.error(f"Error evaluating file: {e}")
        raise HTTPException(status_code=500, detail=f"Error evaluating file: {e}")


# -------------------------------------------------------------------------
# UPLOAD MANUAL ENDPOINT
# -------------------------------------------------------------------------
@app.post(
    "/api/v1/upload-manual",
    response_model=ManualUploadResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload, store PDF, and process user manual",
    description="Uploads the PDF to Google Drive, extracts text and images, generates captions and embeddings, and stores everything in Weaviate."
)
async def upload_manual(
    file: UploadFile = File(...),
    brand_name: str = Form(...),
    model_name: str = Form(...),
    category: str = Form(...)
) -> ManualUploadResponse:

    # ------------------------------------------------------
    # 1️⃣ VALIDATION
    # ------------------------------------------------------
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    pdf_bytes = await file.read()

    # Build unique key like "hp_pavilion_laptop"
    manual_key = f"{brand_name.strip()}_{model_name.strip()}_{category.strip()}".lower().replace(" ", "_")
    pdf_file_name = f"{manual_key}.pdf"

    # ------------------------------------------------------
    # 2️⃣ DUPLICATE CHECK (Drive + Weaviate)
    # ------------------------------------------------------
    pdf_manager = PDFManager(
        drive_handler=app.state.google_drive_handler,
        weaviate_service=app.state.weaviate_service
    )

    existing_drive = pdf_manager._find_file_in_drive(pdf_file_name)
    existing_vectors = app.state.weaviate_service.manual_exists(manual_key)

    if existing_drive or existing_vectors:
        raise HTTPException(
            status_code=409,
            detail="Manual already uploaded. Delete old manual before re-uploading."
        )

    # ------------------------------------------------------
    # 3️⃣ UPLOAD RAW PDF TO GOOGLE DRIVE
    # ------------------------------------------------------
    pdf_upload_meta = pdf_manager._upload_pdf_to_drive(
        file_bytes=pdf_bytes,
        file_name=pdf_file_name,
        make_public=True
    )

    pdf_file_id = pdf_upload_meta.get("file_id")
    pdf_file_url = pdf_upload_meta.get("webViewLink")

    # Save temp PDF for extraction
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_path = Path(temp_file.name)
        temp_file.write(pdf_bytes)

    try:
        # ------------------------------------------------------
        # 4️⃣ EXTRACT TEXT/TABLES
        # ------------------------------------------------------
        text_chunks = app.state.document_processor.process_document(
            str(temp_path), brand_name=brand_name, model_name=model_name, category=category
        )

        # ------------------------------------------------------
        # 5️⃣ EXTRACT IMAGES
        # ------------------------------------------------------
        images = app.state.image_extractor.extract_images(str(temp_path))

        image_metadata = []
        if images and app.state.google_drive_handler:
            # Upload extracted images to Drive
            image_metadata = app.state.google_drive_handler.upload_images(
                images=images, manual_name=pdf_file_name
            )

                # ------------------------------------------------------
        # 6️⃣ GENERATE CONTEXT-AWARE IMAGE CAPTIONS
        # ------------------------------------------------------
        captioned_image_metadata = []

        if image_metadata:
            context_before_list, context_after_list = app.state.vlm_simulator.build_image_context(
                text_chunks=text_chunks,
                image_metadata=image_metadata
            )

            captioned_image_metadata = app.state.vlm_simulator.generate_captions_batch(
                image_metadata_list=image_metadata,
                context_before_list=context_before_list,
                context_after_list=context_after_list
            )



        # ------------------------------------------------------
        # 7️⃣ GENERATE TEXT EMBEDDINGS
        # ------------------------------------------------------
        text_embeddings = embedding_service.generate_embeddings_batch(
            [chunk.content for chunk in text_chunks],
            prefix="passage: ",
            batch_size=32
        )

        text_chunks_with_embeddings = [
            TextChunkWithEmbedding(
                chunk_id=c.chunk_id,
                content=c.content,
                page_number=c.page_number,
                chunk_type=c.chunk_type,
                embedding=emb,
                brand_name=c.brand_name,
                model_name=c.model_name,
                metadata={**c.metadata, "pdf_file_id": pdf_file_id, "pdf_file_url": pdf_file_url}
            )
            for c, emb in zip(text_chunks, text_embeddings)
        ]

        # ------------------------------------------------------
        # 8️⃣ GENERATE IMAGE CAPTION EMBEDDINGS
        # ------------------------------------------------------
        images_with_embeddings = []
        if captioned_image_metadata:
            caption_embeddings = embedding_service.generate_embeddings_batch(
                [img.image_caption for img in captioned_image_metadata],
                prefix="passage: ",
                batch_size=32
            )

            images_with_embeddings = [
                ImageCaptionWithEmbedding(
                    image_id=img.image_id,
                    image_caption=img.image_caption,
                    page_number=img.page_number,
                    image_name=img.image_name,
                    drive_file_id=img.drive_file_id,
                    drive_file_url=img.drive_file_url,
                    embedding=emb,
                    processing_order=img.processing_order,
                    brand_name=brand_name.strip(),
                    model_name=model_name.strip(),
                    category=category.strip(),
                )
                for img, emb in zip(captioned_image_metadata, caption_embeddings)
            ]

        # ------------------------------------------------------
        # 9️⃣ STORE EMBEDDINGS IN WEAVIATE
        # ------------------------------------------------------
        vector_response = app.state.weaviate_service.store_embeddings(
            manual_name=manual_key,
            text_chunks=text_chunks_with_embeddings,
            image_captions=images_with_embeddings
        )

        # ------------------------------------------------------
        # 🔟 RETURN RESPONSE
        # ------------------------------------------------------
        return ManualUploadResponse(
            status=ProcessingStatus.SUCCESS,
            filename=pdf_file_name,
            total_chunks=len(text_chunks_with_embeddings),
            total_images=len(images_with_embeddings),
            chunks=text_chunks,
            image_metadata=captioned_image_metadata,
            message=f"Manual processed & PDF uploaded successfully. PDF URL: {pdf_file_url}"
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing manual: {str(e)}")

    finally:
        if temp_path.exists():
            temp_path.unlink()



@app.get("/api/v1/manual/export/all", status_code=200)
async def export_all_vectors(request: Request):
    path = "./exports/all_vectors.parquet"
    result = request.app.state.weaviate_service.export_all_vectors_to_parquet(path)

    return {
        "status": "success",
        "message": "Exported all vectors",
        "path": path,
        "rows": result["rows"]
    }


@app.post("/api/v1/manual/export", status_code=200)
async def export_single_manual(
    request: Request,
    brand_name: str = Form(...),
    model_name: str = Form(...),
    category: str = Form(...),
):
    manual_key = f"{brand_name.strip()}_{model_name.strip()}_{category.strip()}".lower().replace(" ", "_")
    path = f"./exports/{manual_key}.parquet"

    result = request.app.state.weaviate_service.export_manual_vectors_to_parquet(manual_key, path)

    return {
        "status": "success",
        "manual_key": manual_key,
        "message": "Exported manual vectors",
        "path": path,
        "rows": result["rows"]
    }


# -------------------------------------------------------------------------
# DELETE MANUAL (PDF + IMAGES + VECTORS)
# -------------------------------------------------------------------------


@app.post("/api/v1/manual/delete", status_code=200)
async def delete_manual(
    request: Request,
    brand_name: str = Form(...),
    model_name: str = Form(...),
    category: str = Form(...)
):
    """
    Deletes everything related to a manual:
    - Raw PDF from Google Drive
    - Extracted images from Google Drive
    - All embeddings from Weaviate
    """

    pdf_manager = PDFManager(
        drive_handler=request.app.state.google_drive_handler,
        weaviate_service=request.app.state.weaviate_service
    )

    # Construct manual key
    manual_key = f"{brand_name.strip()}_{model_name.strip()}_{category.strip()}".lower().replace(" ", "_")
    pdf_file_name = f"{manual_key}.pdf"

    # ------------------------------------------------------
    # 1️⃣ DELETE RAW PDF FROM DRIVE
    # ------------------------------------------------------
    pdf_file = pdf_manager._find_file_in_drive(pdf_file_name)
    pdf_deleted = False
    pdf_file_id = None
    pdf_delete_error = None

    if pdf_file:
        pdf_file_id = pdf_file.get("id")
        try:
            pdf_manager._delete_drive_file(pdf_file_id)
            pdf_deleted = True
        except Exception as e:
            pdf_delete_error = str(e)

    # ------------------------------------------------------
    # 2️⃣ DELETE ALL EXTRACTED IMAGES FROM DRIVE
    # (Uploaded earlier through google_drive_handler.upload_images)
    # We detect images belonging to this manual by name prefix
    # ------------------------------------------------------

    try:
        service = request.app.state.google_drive_handler.service
        q = f"name contains '{manual_key}' and trashed = false"
        if settings.GOOGLE_DRIVE_FOLDER_ID:
            q += f" and '{settings.GOOGLE_DRIVE_FOLDER_ID}' in parents"

        resp = service.files().list(
            q=q,
            fields="files(id,name)"
        ).execute()

        image_files = resp.get("files", [])
        image_delete_results = []

        for img in image_files:
            try:
                service.files().delete(fileId=img["id"]).execute()
                image_delete_results.append({"name": img["name"], "deleted": True})
            except Exception as e:
                image_delete_results.append({"name": img["name"], "deleted": False, "error": str(e)})

    except Exception as e:
        image_delete_results = [{"error": str(e)}]

    # ------------------------------------------------------
    # 3️⃣ DELETE EMBEDDINGS FROM WEAVIATE
    # ------------------------------------------------------
    try:
        weaviate_delete_summary = request.app.state.weaviate_service.delete_manual(manual_key)
    except Exception as e:
        weaviate_delete_summary = {"success": False, "error": str(e)}

    # ------------------------------------------------------
    # 4️⃣ FINAL RESPONSE
    # ------------------------------------------------------
    return {
        "manual_key": manual_key,
        "pdf": {
            "file_id": pdf_file_id,
            "deleted": pdf_deleted,
            "error": pdf_delete_error,
        },
        "images_deleted": image_delete_results,
        "weaviate_vectors_deleted": weaviate_delete_summary,
        "message": "Manual deleted successfully"
    }



@app.get("/api/v1/image-proxy")
def image_proxy(url: str):
    """
    Proxy external image URLs so frontend can render them safely.
    """
    try:
        r = requests.get(url, stream=True, timeout=10)
        r.raise_for_status()
        return StreamingResponse(
            r.raw,
            media_type=r.headers.get("Content-Type", "image/jpeg")
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# -------------------------------------------------------------------------
# QUERY ENDPOINTS
# -------------------------------------------------------------------------
@app.post("/api/v1/query", response_model=QueryResponse)
async def query_manuals(request: QueryRequest) -> QueryResponse:
    try:
        app.state.last_user_query = request.query
        return app.state.rag_service.process_query(request)
    except Exception as e:
        logger.error(f"Error processing query: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))



@app.post(
    "/query/image",
    response_model=QueryResponse,
    summary="Image-based RAG query (image upload)"
)
async def query_with_image(
    image: UploadFile = File(...),
    user_prompt: str | None = Form(None),
    brand_filter: str | None = Form(None),
    model_filter: str | None = Form(None),
    top_k: int = Form(5),
):
    """
    Accepts an uploaded image file and runs VLM → RAG → LLM.
    """
    try:
        logger.info(f"🖼️ Received image: {image.filename}")

        # Save image temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            shutil.copyfileobj(image.file, tmp)
            temp_image_path = tmp.name

        response = app.state.rag_service.process_image_query_from_file(
            image_path=temp_image_path,
            user_prompt=user_prompt,
            brand_filter=brand_filter,
            model_filter=model_filter,
            top_k=top_k,
        )

        return response

    except Exception as e:
        logger.exception("❌ Image upload query failed")
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )






@app.post("/api/v1/query/conversational", response_model=QueryResponse)
async def conversational_query(request: ConversationRequest) -> QueryResponse:
    try:
        return app.state.rag_service.process_conversational_query(request)
    except Exception as e:
        logger.error(f"Error processing conversational query: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/manuals", response_model=List[str])
async def get_manuals() -> List[str]:
    try:
        return app.state.rag_service.get_available_manuals()
    except Exception as e:
        logger.error(f"Error fetching manuals: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# -------------------------------------------------------------------------
# VIEW MANUAL (Return Google Drive Link)
# -------------------------------------------------------------------------

@app.get("/api/v1/manual/view", status_code=200)
async def view_manual(
    request: Request,
    brand_name: str,
    model_name: str,
    category: str
):
    """
    Return the Google Drive link for the raw uploaded manual PDF.
    This uses PDFManager.view_pdf(), and does NOT extract anything.
    """
    pdf_manager = PDFManager(
        drive_handler=request.app.state.google_drive_handler,
        weaviate_service=request.app.state.weaviate_service
    )

    resp = pdf_manager.view_pdf(
        brand_name=brand_name,
        model_name=model_name,
        category=category
    )

    if not resp.get("found"):
        raise HTTPException(status_code=404, detail="Manual PDF not found in Google Drive")

    return {
        "status": "success",
        "manual_key": f"{brand_name}_{model_name}_{category}".lower().replace(" ", "_"),
        "file_id": resp.get("file_id"),
        "file_name": resp.get("file_name"),
        "pdf_url": resp.get("webViewLink")
    }




# -------------------------------------------------------------------------
# HEALTH CHECK
# -------------------------------------------------------------------------
@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "manual-processor-api (Ollama)"}


# -------------------------------------------------------------------------
# SHUTDOWN
# -------------------------------------------------------------------------
@app.on_event("shutdown")
async def shutdown_event():
    weaviate_service = getattr(app.state, "weaviate_service", None)
    if weaviate_service:
        weaviate_service.close()
        logger.info("🔒 Weaviate connection closed successfully.")


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )
