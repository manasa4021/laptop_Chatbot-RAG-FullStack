# services/pdf_manager.py
"""
PDF Manager service:
- Upload PDF to Google Drive (into configured root folder)
- Provide view/share link
- Delete PDF from Drive and corresponding vectors from Weaviate (filtered delete)
- Prevent duplicate uploads (Drive + Weaviate)
"""

from typing import Optional, Dict, Any
from pathlib import Path
from datetime import datetime
import logging

from googleapiclient.http import MediaInMemoryUpload
from googleapiclient.errors import HttpError

from config.settings import settings
from models.schemas import ImageMetadata  # reuse for returned metadata shape if needed

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class PDFManagerError(Exception):
    pass


class PDFManager:
    def __init__(self, drive_handler, weaviate_service):
        """
        drive_handler: instance of GoogleDriveHandler (has .service attr)
        weaviate_service: instance of WeaviateService
        """
        self.drive_handler = drive_handler
        self.weaviate = weaviate_service
        self.root_folder_id = settings.GOOGLE_DRIVE_MANUAL_FOLDER_ID or None

    # ----------------------
    # Utilities
    # ----------------------
    @staticmethod
    def _build_manual_key(brand: str, model: str, category: str) -> str:
        parts = [brand.strip(), model.strip(), category.strip()]
        safe = "_".join([p.lower().replace(" ", "_") for p in parts if p])
        return safe

    @staticmethod
    def _pdf_filename_from_key(manual_key: str) -> str:
        return f"{manual_key}.pdf"

    # ----------------------
    # Drive helpers
    # ----------------------
    def _find_file_in_drive(self, file_name: str) -> Optional[Dict[str, Any]]:
        """
        Search drive for file with exact name under root_folder (if provided).
        Returns file dict (id, name, webViewLink) or None.
        """
        try:
            # escape single quotes in file_name for Drive query
            safe_name = file_name.replace("'", "\\'")
            q_parts = [f"name = '{safe_name}'", "trashed = false"]
            if self.root_folder_id:
                q_parts.append(f"'{self.root_folder_id}' in parents")
            q = " and ".join(q_parts)
            resp = (
                self.drive_handler.service.files()
                .list(q=q, fields="files(id,name,webViewLink,parents)", pageSize=10)
                .execute()
            )
            files = resp.get("files", [])
            if files:
                return files[0]  # assume first match is correct
            return None
        except HttpError as e:
            logger.error(f"Drive search error: {e}")
            raise PDFManagerError("Error searching Google Drive")

    def _upload_pdf_to_drive(self, file_bytes: bytes, file_name: str, make_public: bool = False) -> Dict[str, Any]:
        """
        Upload the PDF binary to Drive under the configured root folder.
        Returns dict with file_id and webViewLink.
        """
        try:
            file_metadata = {"name": file_name}
            if self.root_folder_id:
                file_metadata["parents"] = [self.root_folder_id]

            media = MediaInMemoryUpload(file_bytes, mimetype="application/pdf", resumable=True)
            created = (
                self.drive_handler.service.files()
                .create(body=file_metadata, media_body=media, fields="id, webViewLink")
                .execute()
            )
            file_id = created.get("id")
            webview = created.get("webViewLink", f"https://drive.google.com/file/d/{file_id}/view")
            logger.info(f"Uploaded PDF to Drive: {file_name} (ID: {file_id})")

            if make_public:
                try:
                    perm = {"type": "anyone", "role": "reader"}
                    self.drive_handler.service.permissions().create(fileId=file_id, body=perm).execute()
                    # Re-fetch webViewLink (sometimes permission changes cause new link)
                    created = self.drive_handler.service.files().get(fileId=file_id, fields="webViewLink").execute()
                    webview = created.get("webViewLink", webview)
                except HttpError as e:
                    logger.warning(f"Failed to make file public: {e}")

            return {"file_id": file_id, "webViewLink": webview}

        except HttpError as e:
            logger.error(f"Drive upload error: {e}")
            raise PDFManagerError("Error uploading PDF to Google Drive")

    def _delete_drive_file(self, file_id: str) -> bool:
        try:
            self.drive_handler.service.files().delete(fileId=file_id).execute()
            logger.info(f"Deleted Drive file id={file_id}")
            return True
        except HttpError as e:
            logger.error(f"Error deleting Drive file {file_id}: {e}")
            raise PDFManagerError("Error deleting file from Google Drive")

    # ----------------------
    # Public API
    # ----------------------
    def upload_pdf(self, file_bytes: bytes, brand: str, model: str, category: str, make_public: bool = False) -> Dict[str, Any]:
        """
        Upload PDF for manual. Prevent duplicate uploads by checking Drive and Weaviate.
        Returns metadata dict.
        """
        manual_key = self._build_manual_key(brand, model, category)
        file_name = self._pdf_filename_from_key(manual_key)

        # 1) Check Drive duplicates
        existing = self._find_file_in_drive(file_name)
        if existing:
            logger.info(f"Duplicate found on Drive for {file_name}")
            return {
                "success": False,
                "reason": "duplicate_drive",
                "message": "Manual already exists in Google Drive",
                "file": existing,
            }

        # 2) Check Weaviate duplicates
        try:
            exists_in_weaviate = self.weaviate.manual_exists(manual_key)
        except Exception as e:
            logger.warning(f"Could not check Weaviate for duplicates: {e}")
            exists_in_weaviate = False

        if exists_in_weaviate:
            logger.info(f"Duplicate found in Weaviate for {manual_key}")
            return {
                "success": False,
                "reason": "duplicate_weaviate",
                "message": "Manual already exists in vector store (Weaviate)",
            }

        # 3) Upload PDF to Drive
        upload_meta = self._upload_pdf_to_drive(file_bytes, file_name, make_public=make_public)

        # NOTE: we do NOT create vectors here; that happens in your existing processing pipeline.
        return {
            "success": True,
            "message": "PDF uploaded to Drive",
            "manual_key": manual_key,
            "file_name": file_name,
            "drive_file_id": upload_meta.get("file_id"),
            "drive_file_url": upload_meta.get("webViewLink"),
        }

    def view_pdf(self, brand_name: str, model_name: str, category: str) -> Dict[str, Any]:
        """
        Return drive file metadata / view link for a manual.
        """
        manual_key = self._build_manual_key(brand_name, model_name, category)
        file_name = self._pdf_filename_from_key(manual_key)

        existing = self._find_file_in_drive(file_name)
        if not existing:
            return {"found": False, "message": "File not found"}
        return {
            "found": True,
            "file_id": existing.get("id"),
            "file_name": existing.get("name"),
            "webViewLink": existing.get("webViewLink"),
        }

    def delete_pdf(self, brand_name: str, model_name: str, category: str) -> Dict[str, Any]:
        """
        Delete PDF from Drive and delete corresponding vectors from Weaviate (filtered delete).
        Returns summary dict.
        """
        manual_key = self._build_manual_key(brand_name, model_name, category)
        file_name = self._pdf_filename_from_key(manual_key)

        # 1) find file in Drive
        existing = self._find_file_in_drive(file_name)
        drive_deleted = False
        drive_file_id = None
        if existing:
            drive_file_id = existing.get("id")
            drive_deleted = self._delete_drive_file(drive_file_id)

        # 2) Delete vectors from Weaviate using filtered delete
        try:
            deleted = self.weaviate.delete_manual(manual_key)
            weaviate_deleted_counts = deleted
        except Exception as e:
            logger.error(f"Error deleting vectors from Weaviate: {e}")
            weaviate_deleted_counts = {"text_deleted": 0, "image_deleted": 0, "success": False, "error": str(e)}

        return {
            "manual_key": manual_key,
            "file_name": file_name,
            "drive_deleted": drive_deleted,
            "drive_file_id": drive_file_id,
            "weaviate_deletion": weaviate_deleted_counts,
        }
