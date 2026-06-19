# User Manual Processing API

A FastAPI-based application for processing PDF user manuals. This application extracts text, tables, and images from PDF documents, chunks the text content, and uploads images to Google Drive.

## Features

- **PDF Upload Endpoint**: POST endpoint to upload user manuals
- **Text & Table Extraction**: Uses Unstructured library to extract text and tables from PDFs
- **Intelligent Chunking**: Chunks text using LangChain's CharacterTextSplitter
- **Image Extraction**: Extracts images from PDFs using PyMuPDF
- **Google Drive Integration**: Automatically uploads extracted images to Google Drive
- **Metadata Tracking**: Maintains links between images and their page locations

## Project Structure

```
project/
├── main.py                          # FastAPI application entry point
├── models/
│   └── schemas.py                   # Pydantic models for validation
├── services/
│   ├── document_processor.py        # Text/table extraction and chunking
│   ├── image_extractor.py           # Image extraction from PDFs
│   └── google_drive_handler.py      # Google Drive upload operations
├── config/
│   └── settings.py                  # Application configuration
├── credentials/
│   └── credentials.json         # Google Oauth2 credentials
├── requirements.txt                 # Project dependencies
├── .env (ignore for now)                            # Environment variables
└── README.md                        # Project documentation
```

## Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd manual-processor
```

2. **Create virtual environment**:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Set up Google Drive API**:
   - Go to [Google Cloud Console](https://console.cloud.google.com/)
   - Create a new project or select existing one
   - Enable Google Drive API
   - Create a OAuth2 clientID
   - Download the client credentials JSON 
   - Save it as `credentials/credentials.json`

5. **Configure environment variables**:
```bash
cp .env.example .env
# Edit .env with your configuration
```

## Configuration

Edit the `.env` file with your settings:

- `HOST`: API host (default: 127.0.0.1)
- `PORT`: API port (default: 8000)
- `DEBUG`: Enable debug mode (default: True)
- `CHUNK_SIZE`: Text chunk size for splitting (default: 1000)
- `CHUNK_OVERLAP`: Overlap between chunks (default: 200)
- `GOOGLE_CREDENTIALS_PATH`: Path to Google service account JSON
- `GOOGLE_DRIVE_FOLDER_ID`: Optional parent folder ID in Google Drive

## Usage

### Start the Server

```bash
python main.py
```

Or using uvicorn directly:
```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

### API Documentation

Once the server is running, access:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### Upload a Manual

**Endpoint**: `POST /api/v1/upload-manual`

**Example using cURL**:
```bash
curl -X POST "http://localhost:8000/api/v1/upload-manual" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@user_manual.pdf"
```

**Example using Python requests**:
```python
import requests

url = "http://localhost:8000/api/v1/upload-manual"
files = {"file": open("user_manual.pdf", "rb")}
response = requests.post(url, files=files)
print(response.json())
```

**Response Example**:
```json
{
  "status": "success",
  "filename": "user_manual.pdf",
  "total_chunks": 45,
  "total_images": 12,
  "chunks": [
    {
      "chunk_id": "chunk_0_page_1",
      "content": "This is the extracted text content...",
      "page_number": 1,
      "chunk_type": "text",
      "metadata": {
        "element_type": "NarrativeText",
        "chunk_index": 0
      }
    }
  ],
  "image_metadata": [
    {
      "image_id": "img_1_0",
      "drive_file_id": "1abc123xyz",
      "drive_file_url": "https://drive.google.com/file/d/1abc123xyz/view",
      "page_number": 1,
      "image_name": "page_1_img_0.png",
      "uploaded_at": "2025-10-06T10:30:00"
    }
  ],
  "message": "Manual processed successfully"
}
```

## Architecture

### Document Processing Flow

1. **Upload**: User uploads PDF via POST endpoint
2. **Text Extraction**: Unstructured library extracts text and tables
3. **Chunking**: LangChain splits text into manageable chunks
4. **Image Extraction**: PyMuPDF extracts all images from PDF
5. **Upload to Drive**: Images uploaded to Google Drive with metadata
6. **Response**: Return processed chunks and image metadata

### Key Components

#### DocumentProcessor
- Extracts text and tables using Unstructured
- Handles different element types (text, tables)
- Chunks text using LangChain's CharacterTextSplitter
- Preserves page numbers and metadata

#### ImageExtractor
- Uses PyMuPDF (fitz) for efficient image extraction
- Converts images to PNG format if needed
- Tracks page numbers and image positions
- Returns ExtractedImage objects with binary data

#### GoogleDriveHandler
- Authenticates using service account credentials
- Creates folders for each manual
- Uploads images with proper MIME types
- Returns metadata with Drive file IDs and URLs

## Future Enhancements

The following features are planned for future implementation:

1. **Vector Database Integration**: Store embeddings with vector databases (Pinecone, Weaviate, ChromaDB)
2. **Image-Text Linking**: Link images with surrounding text context
3. **Embedding Generation**: Create embeddings for semantic search
4. **Query Endpoint**: Search through processed manuals
5. **Batch Processing**: Process multiple manuals simultaneously

## Error Handling

The API includes comprehensive error handling:

- **File validation**: Only PDF files accepted
- **Processing errors**: Detailed error messages returned
- **Google Drive failures**: Graceful handling of upload issues
- **Temporary file cleanup**: Automatic cleanup after processing

## Dependencies

Key libraries used:

- **FastAPI**: Modern web framework for building APIs
- **Pydantic**: Data validation using Python type annotations
- **Unstructured**: Advanced document parsing and extraction
- **LangChain**: Text splitting and chunking utilities
- **PyMuPDF**: Fast PDF processing and image extraction
- **Google API Client**: Google Drive integration



## License

[Your License Here]

## Contributing

[Contribution guidelines]

## Contact

[Your contact information]
