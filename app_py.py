import os
import sys
import subprocess
import uuid
import time
import traceback
from typing import Dict, List, Optional, Tuple
from flask import Flask, request, render_template, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

#comment to test changes

# Create the Flask app with explicit template folder
app = Flask(__name__, template_folder='templates')
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload size

# Get the Python executable path - this ensures we use the same Python that's running this script
PYTHON_EXECUTABLE = sys.executable

# Ensure upload and template directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'templates'), exist_ok=True)

# Couchbase Capella configuration - loaded from environment variables for security
CAPELLA_CONFIG = {
    "connection_string": os.getenv("COUCHBASE_CONNECTION_STRING"),
    "username": os.getenv("COUCHBASE_USERNAME"),
    "password": os.getenv("COUCHBASE_PASSWORD"),
    "bucket": os.getenv("COUCHBASE_BUCKET"),
    "scope": os.getenv("COUCHBASE_SCOPE"),
    "collection": os.getenv("COUCHBASE_COLLECTION")
}

# Server configuration
SERVER_PORT = os.getenv("SERVER_PORT", "5000")

# RAG Configuration
RAG_CONFIG = {
    "default_top_k": os.getenv("RAG_DEFAULT_TOP_K"),
    "embedding_model": os.getenv("RAG_EMBEDDING_MODEL"), 
    "generation_model": os.getenv("RAG_GENERATION_MODEL"), 
    "region": os.getenv("AWS_DEFAULT_REGION")
}

# Global document store
uploaded_documents: Dict[str, Dict] = {}

# Allowed file extensions
ALLOWED_EXTENSIONS = {'.pdf', '.docx', '.txt'}


def is_allowed_file(filename: str) -> bool:
    """Check if file has an allowed extension."""
    return any(filename.lower().endswith(ext) for ext in ALLOWED_EXTENSIONS)


def get_script_path() -> str:
    """Get the absolute path to the RAG script."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(script_dir, "capella-mpt-rag.py")


def validate_capella_config() -> bool:
    """Validate that all required Capella configuration is present."""
    required_fields = ["connection_string", "username", "password", "bucket", "scope", "collection"]
    return all(CAPELLA_CONFIG.get(field) for field in required_fields)


@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')


@app.route('/uploads/<filename>')
def uploaded_file(filename: str):
    """Serve uploaded files."""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/upload_pdf', methods=['POST'])
def upload_pdf():
    """Upload and process PDF/DOCX/TXT files."""
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    
    if not file or not is_allowed_file(file.filename):
        return jsonify({
            "error": f"Invalid file type. Please upload one of: {', '.join(ALLOWED_EXTENSIONS)}"
        }), 400
    
    try:
        # Generate a unique filename
        unique_filename = f"{uuid.uuid4()}_{secure_filename(file.filename)}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        
        # Save the file
        file.save(file_path)
        
        # Store document information
        doc_id = str(uuid.uuid4())
        doc_info = {
            "id": doc_id,
            "filename": unique_filename,
            "original_name": file.filename,
            "path": file_path,
            "upload_time": time.time(),
            "vectorized": False,
            "status": "uploaded"
        }
        
        uploaded_documents[doc_id] = doc_info
        
        return jsonify({
            "message": "File uploaded successfully",
            "document": doc_info
        })
    
    except Exception as e:
        app.logger.error(f"Upload error: {str(e)}")
        return jsonify({"error": f"Upload failed: {str(e)}"}), 500


@app.route('/vectorize', methods=['POST'])
def vectorize_pdf():
    """Vectorize a document using the RAG script."""
    try:
        data = request.json
        doc_id = data.get('document_id')
        
        if not doc_id or doc_id not in uploaded_documents:
            return jsonify({"error": "Invalid document ID"}), 400
        
        if not validate_capella_config():
            return jsonify({"error": "Capella configuration is incomplete"}), 500
        
        doc_info = uploaded_documents[doc_id]
        file_path = doc_info['path']
        
        app.logger.info(f"Vectorizing document: {doc_info['original_name']}")
        
        if not os.path.exists(file_path):
            return jsonify({"error": f"File not found: {file_path}"}), 400
        
        rag_script = get_script_path()
        if not os.path.exists(rag_script):
            return jsonify({"error": f"RAG script not found at {rag_script}"}), 500
        
        # Update document status
        uploaded_documents[doc_id]['status'] = 'vectorizing'
        
        # Build command for uploading/processing the document
        command = [
            PYTHON_EXECUTABLE,
            rag_script,
            "--mode", "upload",
            "--upload", file_path,
            "--capella-username", CAPELLA_CONFIG["username"],
            "--capella-password", CAPELLA_CONFIG["password"],
            "--connection-string", CAPELLA_CONFIG["connection_string"],
            "--bucket", CAPELLA_CONFIG["bucket"],
            "--scope", CAPELLA_CONFIG["scope"],
            "--collection", CAPELLA_CONFIG["collection"],
            "--embedding-model", RAG_CONFIG["embedding_model"],
            "--generation-model", RAG_CONFIG["generation_model"],
            "--region", RAG_CONFIG["region"],
            "--top-k", RAG_CONFIG["default_top_k"]
        ]
        
         # Redact sensitive values for logging
        sanitized_command = [
            '[REDACTED]' if (
                command[i - 1] in ["--capella-password"]
            ) else part
            for i, part in enumerate(command)
        ]

        app.logger.info(f"Executing command: {' '.join(sanitized_command)}")

        
        # Execute the command
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=300  # 5 minute timeout
        )
        
        if result.returncode != 0:
            uploaded_documents[doc_id]['status'] = 'error'
            app.logger.error(f"RAG script failed: {result.stderr}")
            return jsonify({
                "error": "RAG script failed",
                "return_code": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr
            }), 500
        
        # Update document status
        uploaded_documents[doc_id]['vectorized'] = True
        uploaded_documents[doc_id]['status'] = 'ready'
        uploaded_documents[doc_id]['vectorized_time'] = time.time()
        
        return jsonify({
            "message": "Document vectorized successfully",
            "document": uploaded_documents[doc_id]
        })
    
    except subprocess.TimeoutExpired:
        if doc_id in uploaded_documents:
            uploaded_documents[doc_id]['status'] = 'error'
        return jsonify({
            "error": "Vectorization timeout (5 minutes)",
            "details": "The vectorization process took too long."
        }), 500
    
    except subprocess.CalledProcessError as e:
        if doc_id in uploaded_documents:
            uploaded_documents[doc_id]['status'] = 'error'
        app.logger.error(f"Subprocess error: {e}")
        return jsonify({
            "error": "Failed to vectorize document",
            "return_code": e.returncode
        }), 500
    
    except Exception as e:
        if doc_id in uploaded_documents:
            uploaded_documents[doc_id]['status'] = 'error'
        app.logger.error(f"Unexpected error in vectorize: {traceback.format_exc()}")
        return jsonify({
            "error": f"Unexpected error: {str(e)}"
        }), 500


@app.route('/ask_question', methods=['POST'])
def ask_question():
    """Process a question using the RAG system."""
    try:
        data = request.json
        question = data.get('question')
        top_k = data.get('top_k', RAG_CONFIG["default_top_k"])
        selected_docs = data.get('selected_documents', [])
        
        app.logger.info(f"Received /ask_question request: question={question}, top_k={top_k}, selected_docs={selected_docs}")
        
        if not question:
            app.logger.error("No question provided in request.")
            return jsonify({"error": "No question provided"}), 400
        
        if not validate_capella_config():
            app.logger.error("Capella configuration is incomplete.")
            return jsonify({"error": "Capella configuration is incomplete"}), 500
        
        # If no documents selected, use all vectorized documents
        # if not selected_docs:
        #     selected_docs = [doc_id for doc_id, doc_info in uploaded_documents.items() 
        #                     if doc_info.get('vectorized', False)]
        
        # if not selected_docs:
        #     app.logger.error("No vectorized documents available for querying.")
        #     return jsonify({"error": "No vectorized documents available for querying"}), 400
      
        if not selected_docs:
            app.logger.info("No local docs selected, querying Capella collection directly.")
            # Don’t block — just query Capella

        rag_script = get_script_path()
        if not os.path.exists(rag_script):
            app.logger.error(f"RAG script not found at {rag_script}")
            return jsonify({"error": f"RAG script not found at {rag_script}"}), 500
        
        # Build command for querying
        command = [
            PYTHON_EXECUTABLE,
            rag_script,
            "--mode", "query",
            "--query", question,
            "--top-k", str(top_k),
            "--capella-username", CAPELLA_CONFIG["username"],
            "--capella-password", CAPELLA_CONFIG["password"],
            "--connection-string", CAPELLA_CONFIG["connection_string"],
            "--bucket", CAPELLA_CONFIG["bucket"],
            "--scope", CAPELLA_CONFIG["scope"],
            "--collection", CAPELLA_CONFIG["collection"],
            "--embedding-model", RAG_CONFIG["embedding_model"],
            "--show-sources"
        ]
        
        # Redact sensitive values for logging
        sanitized_command = [
            '[REDACTED]' if (
                command[i - 1] in ["--capella-password"]
            ) else part
            for i, part in enumerate(command)
        ]

        app.logger.info(f"Executing RAG query command: {' '.join(sanitized_command)}")
        
        # Execute the command and capture output
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=60  # 1 minute timeout for queries
            )
            app.logger.info(f"Subprocess finished with return code {result.returncode}")
            app.logger.info(f"Subprocess stdout: {result.stdout}")
            app.logger.info(f"Subprocess stderr: {result.stderr}")
        except Exception as e:
            app.logger.error(f"Exception during subprocess execution: {e}")
            return jsonify({"error": f"Exception during subprocess execution: {e}"}), 500
        
        if result.returncode != 0:
            app.logger.error(f"Query failed: {result.stderr}")
            app.logger.error(f"Full command: {' '.join(command)}")
            app.logger.error(f"Stdout: {result.stdout}")
            app.logger.error(f"Stderr: {result.stderr}")
            return jsonify({
                "error": "Failed to process question",
                "stderr": result.stderr,
                "stdout": result.stdout,
                "returncode": result.returncode,
                "command": command
            }), 500
        
        # Parse the response
        app.logger.info("Parsing RAG script response...")
        answer, sources = parse_rag_response(result.stdout)
        app.logger.info(f"Parsed answer: {answer}")
        app.logger.info(f"Parsed sources: {sources}")
        
        # Get document names for selected docs
        selected_doc_names = [uploaded_documents[doc_id]['original_name'] 
                             for doc_id in selected_docs if doc_id in uploaded_documents]
        
        return jsonify({
            "answer": answer if answer else "No answer found",
            "sources": sources,
            "full_output": result.stdout,
            "top_k_used": top_k,
            "queried_documents": selected_doc_names,
            "document_count": len(selected_docs)
        })
    
    except subprocess.TimeoutExpired:
        app.logger.error("Query timeout (1 minute)")
        return jsonify({
            "error": "Query timeout (1 minute)",
            "details": "The query took too long to process."
        }), 500
    
    except Exception as e:
        app.logger.error(f"Unexpected error in ask_question: {traceback.format_exc()}")
        return jsonify({
            "error": f"Unexpected error: {str(e)}"
        }), 500


def parse_rag_response(response_text: str) -> Tuple[str, List[str]]:
    """Parse the RAG script response to extract answer and sources."""
    answer = ""
    sources = []
    
    try:
        lines = response_text.split('\n')
        
        # Look for the answer section
        answer_start = False
        sources_start = False
        current_answer = []
        current_sources = []
        
        for line in lines:
            if "=" * 80 in line and "Answer:" in line:
                answer_start = True
                continue
            elif "=" * 80 in line and answer_start:
                answer_start = False
                continue
            elif "Sources:" in line:
                sources_start = True
                continue
            elif "-" * 40 in line and sources_start:
                if current_sources:
                    sources.append('\n'.join(current_sources))
                    current_sources = []
                continue
            
            if answer_start and line.strip():
                current_answer.append(line)
            elif sources_start and line.strip() and not line.startswith('-'):
                current_sources.append(line.strip())
        
        # Add the last source if exists
        if current_sources:
            sources.append('\n'.join(current_sources))
        
        # Join answer lines
        answer = '\n'.join(current_answer).strip()
        
        # Fallback parsing if the above fails
        if not answer and "Answer:" in response_text:
            try:
                answer_section = response_text.split("Answer:")[1]
                if "Sources:" in answer_section:
                    answer = answer_section.split("Sources:")[0].strip()
                else:
                    answer = answer_section.strip()
            except IndexError:
                answer = "Could not parse answer from response"
    
    except Exception as e:
        app.logger.error(f"Error parsing RAG response: {e}")
        answer = "Error parsing response"
    
    return answer, sources


@app.route('/documents', methods=['GET'])
def get_documents():
    """Get list of all uploaded documents."""
    return jsonify({
        "documents": list(uploaded_documents.values()),
        "total_count": len(uploaded_documents),
        "vectorized_count": len([d for d in uploaded_documents.values() if d.get('vectorized', False)])
    })


@app.route('/documents/<doc_id>', methods=['DELETE'])
def delete_document(doc_id: str):
    """Delete a document."""
    if doc_id not in uploaded_documents:
        return jsonify({"error": "Document not found"}), 404
    
    doc_info = uploaded_documents[doc_id]
    
    try:
        # Delete the file
        if os.path.exists(doc_info['path']):
            os.remove(doc_info['path'])
        
        # Remove from document store
        del uploaded_documents[doc_id]
        
        return jsonify({"message": "Document deleted successfully"})
    
    except Exception as e:
        app.logger.error(f"Error deleting document: {e}")
        return jsonify({"error": f"Failed to delete document: {str(e)}"}), 500


@app.route('/config', methods=['GET'])
def get_config():
    """Get current RAG configuration."""
    return jsonify({
        "rag_config": RAG_CONFIG,
        "capella_config": {
            "connection_string": CAPELLA_CONFIG["connection_string"],
            "username": CAPELLA_CONFIG["username"],
            "bucket": CAPELLA_CONFIG["bucket"],
            "scope": CAPELLA_CONFIG["scope"],
            "collection": CAPELLA_CONFIG["collection"]
            # Note: password is intentionally excluded for security
        }
    })


@app.route('/config', methods=['POST'])
def update_config():
    """Update RAG configuration."""
    try:
        data = request.json
        
        if 'use_fallback_by_default' in data:
            RAG_CONFIG['use_fallback_by_default'] = bool(data['use_fallback_by_default'])
        
        if 'default_top_k' in data:
            top_k = int(data['default_top_k'])
            if 1 <= top_k <= 20:  # Reasonable bounds
                RAG_CONFIG['default_top_k'] = top_k
            else:
                return jsonify({"error": "top_k must be between 1 and 20"}), 400
        
        if 'embedding_model' in data:
            RAG_CONFIG['embedding_model'] = str(data['embedding_model'])
        
        return jsonify({
            "message": "Configuration updated",
            "new_config": RAG_CONFIG
        })
    
    except Exception as e:
        app.logger.error(f"Error updating config: {e}")
        return jsonify({"error": f"Failed to update configuration: {str(e)}"}), 500


@app.route('/test_setup', methods=['GET'])
def test_setup():
    """Test the application setup and dependencies."""
    rag_script = get_script_path()
    
    # Test basic script execution
    script_test_result = "unknown"
    try:
        test_result = subprocess.run(
            [PYTHON_EXECUTABLE, rag_script, "--help"],
            capture_output=True,
            text=True,
            timeout=10
        )
        script_test_result = f"Help command returned code {test_result.returncode}"
    except FileNotFoundError:
        script_test_result = "RAG script not found"
    except subprocess.TimeoutExpired:
        script_test_result = "Help command timed out"
    except Exception as e:
        script_test_result = f"Error: {str(e)}"
    
    return jsonify({
        "script_path": rag_script,
        "script_exists": os.path.exists(rag_script),
        "python_executable": PYTHON_EXECUTABLE,
        "upload_folder": app.config['UPLOAD_FOLDER'],
        "upload_folder_exists": os.path.exists(app.config['UPLOAD_FOLDER']),
        "script_test": script_test_result,
        "rag_config": RAG_CONFIG,
        "capella_config_valid": validate_capella_config(),
        "capella_config": {
            "connection_string": CAPELLA_CONFIG["connection_string"],
            "username": CAPELLA_CONFIG["username"],
            "bucket": CAPELLA_CONFIG["bucket"],
            "collection": CAPELLA_CONFIG["collection"],
            "scope": CAPELLA_CONFIG["scope"]
        }
    })


def create_index_html():
    """Create the index.html template if it doesn't exist."""
    template_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'templates')
    template_file = os.path.join(template_dir, 'index.html')
    
    if not os.path.exists(template_file):
        print(f"Creating template file at: {template_file}")
        with open(template_file, 'w', encoding='utf-8') as f:
            f.write("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Document Chat AI</title>
<style>
    * {
        margin: 0;
        padding: 0;
        box-sizing: border-box;
    }

    body {
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        background: #f5f7fa;
        height: 100vh;
        overflow: hidden;
    }

    .header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 10px 20px;
        text-align: center;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
    }

    .header h1 {
        font-size: 1.6rem;
        font-weight: 600;
    }

    .main-container {
        display: grid;
        grid-template-columns: 280px 1fr 260px;
        gap: 10px;
        padding: 10px;
        height: calc(100vh - 60px);
    }

    .panel {
        background: white;
        border-radius: 8px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border: 1px solid #e1e8ed;
        display: flex;
        flex-direction: column;
    }

    .panel-header {
        padding: 10px 15px;
        border-bottom: 1px solid #e1e8ed;
        font-weight: 600;
        color: #1a202c;
        background: #f8fafc;
        border-radius: 8px 8px 0 0;
        font-size: 0.9rem;
    }

    .panel-content {
        flex: 1;
        overflow-y: auto;
        padding: 10px;
    }

    /* Upload Panel */
    .upload-area {
        border: 2px dashed #cbd5e0;
        border-radius: 6px;
        padding: 15px;
        text-align: center;
        margin-bottom: 10px;
        transition: all 0.3s ease;
        cursor: pointer;
        font-size: 0.9rem;
    }

    .upload-area:hover {
        border-color: #667eea;
        background: #f7fafc;
    }

    .upload-area.dragover {
        border-color: #667eea;
        background: #ebf4ff;
    }

    .btn {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 8px 16px;
        border-radius: 5px;
        cursor: pointer;
        font-weight: 500;
        transition: all 0.3s ease;
        font-size: 0.85rem;
    }

    .btn:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3);
    }

    .btn:disabled {
        opacity: 0.6;
        cursor: not-allowed;
        transform: none;
    }

    .btn-small {
        padding: 4px 10px;
        font-size: 0.8rem;
    }

    /* Documents Panel */
    .document-item {
        padding: 8px;
        border: 1px solid #e1e8ed;
        border-radius: 5px;
        margin-bottom: 6px;
        background: #f8fafc;
        font-size: 0.85rem;
    }

    .document-name {
        font-weight: 500;
        color: #2d3748;
        margin-bottom: 4px;
    }

    .document-status {
        font-size: 0.8rem;
        padding: 2px 6px;
        border-radius: 10px;
        display: inline-block;
    }

    .status-uploaded { background: #fed7d7; color: #c53030; }
    .status-vectorizing { background: #feebc8; color: #dd6b20; }
    .status-ready { background: #c6f6d5; color: #38a169; }
    .status-error { background: #feb2b2; color: #e53e3e; }

    /* Chat Panel */
    .chat-area {
        height: 180px;
        overflow-y: auto;
        border: 1px solid #e1e8ed;
        border-radius: 5px;
        padding: 8px;
        margin-bottom: 10px;
        background: #f8fafc;
        font-size: 0.9rem;
    }

    .message {
        margin-bottom: 10px;
        padding: 8px;
        border-radius: 6px;
        font-size: 0.9rem;
    }

    .message.user {
        background: #e2e8f0;
        margin-left: 15px;
    }

    .message.assistant {
        background: #ebf4ff;
        margin-right: 15px;
    }

    .input-group {
        display: flex;
        gap: 6px;
    }

    .chat-input {
        flex: 1;
        padding: 8px;
        border: 1px solid #e1e8ed;
        border-radius: 5px;
        font-size: 0.9rem;
    }

    .settings {
        margin-bottom: 10px;
    }

    .setting-group {
        margin-bottom: 8px;
    }

    .setting-label {
        display: block;
        margin-bottom: 4px;
        font-weight: 500;
        color: #4a5568;
        font-size: 0.85rem;
    }

    .setting-input {
        width: 100%;
        padding: 6px;
        border: 1px solid #e1e8ed;
        border-radius: 4px;
        font-size: 0.9rem;
    }

    .checkbox-group {
        display: flex;
        align-items: center;
        gap: 6px;
        font-size: 0.85rem;
    }

    /* Progress indicator */
    .progress {
        display: none;
        text-align: center;
        padding: 8px;
        color: #667eea;
        font-size: 0.9rem;
    }

    /* Responsive */
    @media (max-width: 1024px) {
        .main-container {
            grid-template-columns: 1fr;
            grid-template-rows: auto auto 1fr;
            height: calc(100vh - 60px);
        }
        
        .panel {
            min-height: 150px;
        }
        
        .chat-area {
            height: 120px;
        }
    }
</style>
</head>
<body>
<div class="header">
    <h1>Document Chat AI</h1>
</div>

<div class="main-container">
    <!-- Upload Panel -->
    <div class="panel">
        <div class="panel-header">📄 Upload Documents</div>
        <div class="panel-content">
            <div class="upload-area" id="uploadArea">
                <div>📁 Drop files here or click to upload</div>
                <small>Supports PDF, DOCX, TXT files</small>
                <input type="file" id="fileInput" accept=".pdf,.docx,.txt" multiple style="display: none;">
            </div>
            <div id="uploadedFiles"></div>
            <div class="progress" id="uploadProgress">
                <div>⏳ Processing...</div>
            </div>
        </div>
    </div>

    <!-- Chat Panel -->
    <div class="panel">
        <div class="panel-header">💬 Ask Questions</div>
        <div class="panel-content">
            <div class="chat-area" id="chatArea">
                <div class="message assistant">
                    <strong>Assistant:</strong> Hello! Upload some documents and I'll help you find information from them.
                </div>
            </div>
            
            <div class="settings">
                <div class="setting-group">
                    <label class="setting-label">Number of sources (Top-K):</label>
                    <input type="number" class="setting-input" id="topK" value="3" min="1" max="10">
                </div>
                <div class="checkbox-group">
                    <input type="checkbox" id="useFallback" checked>
                    <label for="useFallback">Use lightweight model</label>
                </div>
            </div>

            <div class="input-group">
                <input type="text" class="chat-input" id="questionInput" placeholder="Ask a question about your documents...">
                <button class="btn" id="askButton">Ask</button>
            </div>
        </div>
    </div>

    <!-- Documents Panel -->
    <div class="panel">
        <div class="panel-header">📚 My Documents</div>
        <div class="panel-content" id="documentsPanel">
            <div style="text-align: center; color: #a0aec0; padding: 15px; font-size: 0.9rem;">
                No documents uploaded yet
            </div>
        </div>
    </div>
</div>

<script>
    // Global variables
    let uploadedDocuments = [];

    // DOM elements
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    const uploadProgress = document.getElementById('uploadProgress');
    const uploadedFiles = document.getElementById('uploadedFiles');
    const chatArea = document.getElementById('chatArea');
    const questionInput = document.getElementById('questionInput');
    const askButton = document.getElementById('askButton');
    const documentsPanel = document.getElementById('documentsPanel');
    const topKInput = document.getElementById('topK');
    const useFallbackInput = document.getElementById('useFallback');

    // Upload area events
    uploadArea.addEventListener('click', () => fileInput.click());
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });
    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });
    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        handleFiles(e.dataTransfer.files);
    });

    fileInput.addEventListener('change', (e) => {
        handleFiles(e.target.files);
    });

    // Handle file uploads
    async function handleFiles(files) {
        for (let file of files) {
            await uploadFile(file);
        }
        updateDocumentsPanel();
    }

    async function uploadFile(file) {
        const formData = new FormData();
        formData.append('file', file);

        try {
            showProgress(true);
            const response = await fetch('/upload_pdf', {
                method: 'POST',
                body: formData
            });

            const result = await response.json();
            if (response.ok) {
                uploadedDocuments.push(result.document);
                addChatMessage('system', `✅ Uploaded: ${file.name}`);
            } else {
                addChatMessage('system', `❌ Upload failed: ${result.error}`);
            }
        } catch (error) {
            addChatMessage('system', `❌ Upload error: ${error.message}`);
        } finally {
            showProgress(false);
        }
    }

    // Vectorize document
    async function vectorizeDocument(docId) {
        try {
            const response = await fetch('/vectorize', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ document_id: docId })
            });

            const result = await response.json();
            if (response.ok) {
                // Update document status
                const doc = uploadedDocuments.find(d => d.id === docId);
                if (doc) {
                    doc.status = 'ready';
                    doc.vectorized = true;
                }
                updateDocumentsPanel();
                addChatMessage('system', `✅ Vectorized: ${result.document.original_name}`);
            } else {
                addChatMessage('system', `❌ Vectorization failed: ${result.error}`);
            }
        } catch (error) {
            addChatMessage('system', `❌ Vectorization error: ${error.message}`);
        }
    }

    // Ask question
    async function askQuestion() {
        const question = questionInput.value.trim();
        if (!question) return;

        const vectorizedDocs = uploadedDocuments.filter(d => d.vectorized);
        if (vectorizedDocs.length === 0) {
            addChatMessage('system', '⚠️ Previously uploaded docs are being used');
           // return;
        }

        addChatMessage('user', question);
        questionInput.value = '';
        askButton.disabled = true;

        try {
            const response = await fetch('/ask_question', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    question: question,
                    top_k: parseInt(topKInput.value),
                    use_fallback: useFallbackInput.checked,
                    selected_documents: vectorizedDocs.map(d => d.id)
                })
            });

            const result = await response.json();
            if (response.ok) {
                addChatMessage('assistant', result.answer);
                if (result.sources && result.sources.length > 0) {
                    addChatMessage('system', `📖 Sources: ${result.queried_documents.join(', ')}`);
                }
            } else {
                addChatMessage('system', `❌ Error: ${result.error}`);
            }
        } catch (error) {
            addChatMessage('system', `❌ Question error: ${error.message}`);
        } finally {
            askButton.disabled = false;
        }
    }

    // UI helper functions
    function addChatMessage(type, message) {
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${type}`;
        
        if (type === 'user') {
            messageDiv.innerHTML = `<strong>You:</strong> ${message}`;
        } else if (type === 'assistant') {
            messageDiv.innerHTML = `<strong>Assistant:</strong> ${message}`;
        } else {
            messageDiv.innerHTML = message;
        }
        
        chatArea.appendChild(messageDiv);
        chatArea.scrollTop = chatArea.scrollHeight;
    }

    function showProgress(show) {
        uploadProgress.style.display = show ? 'block' : 'none';
    }

    function updateDocumentsPanel() {
        if (uploadedDocuments.length === 0) {
            documentsPanel.innerHTML = '<div style="text-align: center; color: #a0aec0; padding: 15px; font-size: 0.9rem;">No documents uploaded yet</div>';
            return;
        }

        documentsPanel.innerHTML = uploadedDocuments.map(doc => `
            <div class="document-item">
                <div class="document-name">${doc.original_name}</div>
                <div class="document-status status-${doc.status}">${doc.status}</div>
                ${!doc.vectorized ? `<button class="btn btn-small" onclick="vectorizeDocument('${doc.id}')" style="margin-top: 4px;">Vectorize</button>` : ''}
            </div>
        `).join('');
    }

    // Event listeners
    askButton.addEventListener('click', askQuestion);
    questionInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') askQuestion();
    });

    // Load existing documents on page load
    fetch('/documents')
        .then(response => response.json())
        .then(data => {
            uploadedDocuments = data.documents || [];
            updateDocumentsPanel();
        })
        .catch(error => console.error('Error loading documents:', error));
</script>
</body>
</html>""")
    else:
        print(f"Template file already exists at: {template_file}")


if __name__ == '__main__':
    # Validate configuration on startup
    if not validate_capella_config():
        print("WARNING: Capella configuration is incomplete!")
        print("Please set the following environment variables:")
        print("  - CAPELLA_CONNECTION_STRING")
        print("  - CAPELLA_USERNAME") 
        print("  - CAPELLA_PASSWORD")
        print("  - CAPELLA_BUCKET (optional)")
        print("  - CAPELLA_COLLECTION (optional)")
        print("  - CAPELLA_SCOPE (optional)")
    
    print(f"Using Python executable: {PYTHON_EXECUTABLE}")
    print(f"Server running at http://localhost:{SERVER_PORT}/")
    
    # Create the HTML template
    create_index_html()
    
    # Check setup on startup
    rag_script = get_script_path()
    
    if not os.path.exists(rag_script):
        print(f"WARNING: RAG script not found at {rag_script}")
        print("Make sure capella-mpt-rag.py is in the same directory as this Flask app")
    else:
        print(f"RAG script found at {rag_script}")
    
    print(f"RAG Configuration:")
    # print(f"  - Use fallback by default: {RAG_CONFIG['use_fallback_by_default']}")
    print(f"  - Embedding model: {RAG_CONFIG['embedding_model']}")
    print(f"  - Generation model: {RAG_CONFIG['generation_model']}")
    print(f"  - Default top-k: {RAG_CONFIG['default_top_k']}")

    app.run(debug=True, host='0.0.0.0', port=SERVER_PORT)
    