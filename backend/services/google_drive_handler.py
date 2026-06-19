"""
services/google_drive_handler.py - Service for uploading images to Google Drive using OAuth
"""
from typing import List
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaInMemoryUpload
from googleapiclient.errors import HttpError
from datetime import datetime
from pathlib import Path
import logging
import os

from services.image_extractor import ExtractedImage
from models.schemas import ImageMetadata
from config.settings import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GoogleDriveHandler:
    """
    Service class for handling Google Drive operations using OAuth 2.0.
    Uploads images to user's Google Drive account.
    """
    
    SCOPES = ['https://www.googleapis.com/auth/drive.file']
    
    def __init__(self):
        """Initialize Google Drive service with OAuth."""
        self.service = None
        self._initialize_service()
    
    def _initialize_service(self):
        """Initialize Google Drive API service using OAuth 2.0."""
        try:
            creds = None
            token_path = Path(settings.GOOGLE_TOKEN_PATH)
            credentials_path = Path(settings.GOOGLE_CREDENTIALS_PATH)
            
            # Check if token.json exists (contains user's access and refresh tokens)
            if token_path.exists():
                creds = Credentials.from_authorized_user_file(str(token_path), self.SCOPES)
            
            # If credentials are invalid or don't exist, authenticate
            if not creds or not creds.valid:
                if creds and creds.expired and creds.refresh_token:
                    logger.info("Refreshing expired credentials...")
                    creds.refresh(Request())
                else:
                    logger.info("No valid credentials found. Starting OAuth flow...")
                    flow = InstalledAppFlow.from_client_secrets_file(
                        str(credentials_path),
                        self.SCOPES
                    )
                    # Run local server for OAuth (will open browser)
                    creds = flow.run_local_server()
                
                # Save credentials for future use
                token_path.parent.mkdir(parents=True, exist_ok=True)
                with open(token_path, 'w') as token:
                    token.write(creds.to_json())
                logger.info(f"Credentials saved to {token_path}")
            
            self.service = build('drive', 'v3', credentials=creds)
            logger.info("Google Drive service initialized successfully with OAuth")
            
        except Exception as e:
            logger.error(f"Error initializing Google Drive service: {str(e)}")
            raise
    
    def upload_images(
        self,
        images: List[ExtractedImage],
        manual_name: str
    ) -> List[ImageMetadata]:
        """
        Upload multiple images to Google Drive.
        
        Args:
            images: List of ExtractedImage objects to upload
            manual_name: Name of the manual (used for folder organization)
            
        Returns:
            List of ImageMetadata objects with Drive file information
        """
        logger.info(f"Uploading {len(images)} images to Google Drive")
        
        # Create a folder for this manual
        folder_id = self._create_manual_folder(manual_name)
        
        uploaded_metadata = []
        
        for image in images:
            try:
                metadata = self._upload_single_image(image, folder_id)
                uploaded_metadata.append(metadata)
            except Exception as e:
                logger.error(
                    f"Error uploading image {image.image_name}: {str(e)}"
                )
                continue
        
        logger.info(f"Successfully uploaded {len(uploaded_metadata)} images")
        return uploaded_metadata
    
    def _create_manual_folder(self, manual_name: str) -> str:
        """
        Create a folder in Google Drive for the manual.
        
        Args:
            manual_name: Name of the manual
            
        Returns:
            Folder ID
        """
        try:
            # Clean manual name for folder name
            folder_name = manual_name.replace('.pdf', '')
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            folder_name = f"{folder_name}_{timestamp}"
            
            file_metadata = {
                'name': folder_name,
                'mimeType': 'application/vnd.google-apps.folder'
            }
            
            # If parent folder ID is specified, add it
            if settings.GOOGLE_DRIVE_FOLDER_ID:
                file_metadata['parents'] = [settings.GOOGLE_DRIVE_FOLDER_ID]
            
            folder = self.service.files().create(
                body=file_metadata,
                fields='id'
            ).execute()
            
            folder_id = folder.get('id')
            logger.info(f"Created folder: {folder_name} (ID: {folder_id})")
            
            return folder_id
            
        except HttpError as error:
            logger.error(f"Error creating folder: {error}")
            raise
    
    def _upload_single_image(
        self,
        image: ExtractedImage,
        folder_id: str
    ) -> ImageMetadata:
        """
        Upload a single image to Google Drive.
        
        Args:
            image: ExtractedImage object
            folder_id: ID of the folder to upload to
            
        Returns:
            ImageMetadata object
        """
        try:
            # Prepare file metadata
            file_metadata = {
                'name': image.image_name,
                'parents': [folder_id]
            }
            
            # Determine MIME type
            mime_type = f"image/{image.image_format}"
            if image.image_format == 'jpg':
                mime_type = "image/jpeg"
            
            # Create media upload
            media = MediaInMemoryUpload(
                image.image_data,
                mimetype=mime_type,
                resumable=True
            )
            
            # Upload file
            file = self.service.files().create(
                body=file_metadata,
                media_body=media,
                fields='id, webViewLink'
            ).execute()
            
            file_id = file.get('id')
            file_url = file.get('webViewLink', f"https://drive.google.com/file/d/{file_id}/view")
            
            logger.info(f"Uploaded {image.image_name} (ID: {file_id})")
            
            # Create and return metadata
            metadata = ImageMetadata(
                image_id=f"img_{image.page_number}_{image.image_index}",
                drive_file_id=file_id,
                drive_file_url=file_url,
                page_number=image.page_number,
                image_name=image.image_name,
                uploaded_at=datetime.now()
            )
            
            return metadata
            
        except HttpError as error:
            logger.error(f"Error uploading image: {error}")
            raise
    
    def make_file_public(self, file_id: str):
        """
        Make a file publicly accessible (optional).
        
        Args:
            file_id: Google Drive file ID
        """
        try:
            permission = {
                'type': 'anyone',
                'role': 'reader'
            }
            self.service.permissions().create(
                fileId=file_id,
                body=permission
            ).execute()
            logger.info(f"Made file {file_id} public")
        except HttpError as error:
            logger.error(f"Error making file public: {error}")
            raise