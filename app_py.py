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
# to run /test_setup
import json
from datetime import timedelta
import boto3
from botocore.exceptions import BotoCoreError, ClientError
from couchbase.cluster import Cluster
from couchbase.auth import PasswordAuthenticator
from couchbase.options import ClusterOptions

# Load environment variables from .env file
load_dotenv()
# Determine if we should force regenerate the index.html template, which is true by default for development
FORCE_REGENERATE_INDEX = os.getenv("FORCE_REGENERATE_INDEX", "1") == "1"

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

def _sanitize_command(cmd: list[str]) -> list[str]:
    out, prev = [], None
    for part in cmd:
        if prev in ("--capella-password",):
            out.append("[REDACTED]")
        else:
            out.append(part)
        prev = part
    return out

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
            "--region", RAG_CONFIG["region"]
        ]
        
         # Redact sensitive values for logging
        sanitized_command = _sanitize_command(command)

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

        # read/normalize top_k 
        raw_top_k = data.get('top_k', None)
        try:
            top_k_value = int(raw_top_k if raw_top_k is not None else (RAG_CONFIG.get("default_top_k") or 5))
        except Exception:
            top_k_value = 5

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
            "--top-k", str(top_k_value),
            "--capella-username", CAPELLA_CONFIG["username"],
            "--capella-password", CAPELLA_CONFIG["password"],
            "--connection-string", CAPELLA_CONFIG["connection_string"],
            "--bucket", CAPELLA_CONFIG["bucket"],
            "--scope", CAPELLA_CONFIG["scope"],
            "--collection", CAPELLA_CONFIG["collection"],
            "--embedding-model", RAG_CONFIG["embedding_model"],
            "--region", RAG_CONFIG["region"],
            "--show-sources"
        ]
        
        # Redact sensitive values for logging
        sanitized_command = _sanitize_command(command)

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


@app.get("/test_setup")
def test_setup():
    out = {"bedrock": {}, "couchbase": {}}

    def _mask(v: str, keep=4):
        if not v or not isinstance(v, str) or len(v) <= keep + 3:
            return v
        return v[:3] + "…" + v[-keep:]


    # ---- Bedrock tests ----
    region = (RAG_CONFIG.get("region")
              or os.getenv("AWS_REGION")
              or os.getenv("AWS_DEFAULT_REGION")
              or "us-east-1")
    bedrock = None
    try:
        bedrock = boto3.client("bedrock-runtime", region_name=region)
    except Exception as e:
        out["bedrock"] = {"ok": False, "region": region, "error": f"bedrock client: {repr(e)}"}

    emb_id = RAG_CONFIG.get("embedding_model")
    gen_id = RAG_CONFIG.get("generation_model")

    emb_test = {}
    if bedrock and emb_id:
        try:
            t0 = time.perf_counter()
            resp = bedrock.invoke_model(
                modelId=emb_id,
                body=json.dumps({"inputText": "health check"})
            )
            body = json.loads(resp["body"].read())

            # Titan embeddings: {"embedding":[...]}
            if "embedding" in body:
                vec = body["embedding"]
            # Fallbacks for other providers:
            elif "embeddings" in body:
                # some providers return {"embeddings":[{"embedding":[...]}]}
                emb0 = body["embeddings"][0]
                vec = emb0["embedding"] if isinstance(emb0, dict) and "embedding" in emb0 else emb0
            else:
                vec = []

            emb_test = {
                "ok": True,
                "dim": len(vec),
                "latency_ms": round((time.perf_counter() - t0) * 1000),
            }
        except (ClientError, BotoCoreError, Exception) as e:
            emb_test = {"ok": False, "error": repr(e)}

    gen_test = {}
    if bedrock and gen_id:
        try:
            t0 = time.perf_counter()
            payload = None

            if gen_id.startswith("anthropic."):
                # Anthropic schema on Bedrock
                payload = {
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 64,
                    "messages": [
                        {"role": "user", "content": [{"type": "text", "text": "Say 'pong' and nothing else."}]}
                    ],
                }
                resp = bedrock.invoke_model(modelId=gen_id, body=json.dumps(payload))
                body = json.loads(resp["body"].read())
                # Bedrock Anthropic response
                if "output" in body:
                    text = body["output"][0]["content"][0]["text"]
                else:
                    text = body["content"][0]["text"]
            elif gen_id.startswith("amazon.titan-text"):
                # Titan text schema
                payload = {
                    "inputText": "Say 'pong' and nothing else.",
                    "textGenerationConfig": {"maxTokenCount": 64, "temperature": 0.1, "topP": 0.9},
                }
                resp = bedrock.invoke_model(modelId=gen_id, body=json.dumps(payload))
                body = json.loads(resp["body"].read())
                text = body["results"][0]["outputText"]
            else:
                # Unknown provider -> skip politely
                text = ""

            gen_test = {
                "ok": True if text is not None else False,
                "sample": (text or "")[:120],
                "latency_ms": round((time.perf_counter() - t0) * 1000),
            }
        except (ClientError, BotoCoreError, Exception) as e:
            gen_test = {"ok": False, "error": repr(e)}

    out["bedrock"] = {
        "ok": bool(emb_test.get("ok") or gen_test.get("ok")),
        "region": region,
        "embedding_model": emb_id or "—",
        "embedding_test": emb_test if emb_test else {"ok": False, "error": "no embedding model configured"},
        "generation_model": gen_id or "—",
        "generation_test": gen_test if gen_test else {"ok": False, "error": "no generation model configured"},
    }

    # ---- Couchbase/Capella test ----
    try:
        conn_str = CAPELLA_CONFIG["connection_string"]
        username = CAPELLA_CONFIG["username"]
        password = CAPELLA_CONFIG["password"]
        bucket_name = CAPELLA_CONFIG["bucket"]
        scope_name = CAPELLA_CONFIG["scope"]
        coll_name = CAPELLA_CONFIG["collection"]

        t0 = time.perf_counter()
        cluster = Cluster(conn_str, ClusterOptions(PasswordAuthenticator(username, password)))
        cluster.wait_until_ready(timeout=timedelta(seconds=10))
        bucket = cluster.bucket(bucket_name)
        coll = bucket.scope(scope_name).collection(coll_name)

        doc_id = f"health_{uuid.uuid4().hex}"
        coll.upsert(doc_id, {"ts": time.time(), "ok": True})
        got = coll.get(doc_id)
        coll.remove(doc_id)

        out["couchbase"] = {
            "ok": True,
            "bucket": bucket_name,
            "scope": scope_name,
            "collection": coll_name,
            "latency_ms": round((time.perf_counter() - t0) * 1000),
        }
    except Exception as e:
        out["couchbase"] = {
            "ok": False,
            "bucket": CAPELLA_CONFIG.get("bucket"),
            "scope": CAPELLA_CONFIG.get("scope"),
            "collection": CAPELLA_CONFIG.get("collection"),
            "error": repr(e),
        }

    upload_folder = app.config.get("UPLOAD_FOLDER", "")
    out["extra"] = {
        "python_executable": sys.executable,
        "script_path": os.path.abspath(os.path.join(os.path.dirname(__file__), "capella-mpt-rag.py")),
        "script_exists": os.path.exists(os.path.join(os.path.dirname(__file__), "capella-mpt-rag.py")),
        "upload_folder": upload_folder,
        "upload_folder_exists": os.path.isdir(upload_folder),
        "rag_config": {
            "embedding_model": RAG_CONFIG.get("embedding_model"),
            "generation_model": RAG_CONFIG.get("generation_model"),
            "region": RAG_CONFIG.get("region"),
            "default_top_k": RAG_CONFIG.get("default_top_k"),
        },
        "capella_config": {
            # don’t return password
            "connection_string": _mask(CAPELLA_CONFIG.get("connection_string", "")),
            "bucket": CAPELLA_CONFIG.get("bucket"),
            "scope": CAPELLA_CONFIG.get("scope"),
            "collection": CAPELLA_CONFIG.get("collection"),
            "username": CAPELLA_CONFIG.get("username"),
        },
    }

    return jsonify(out)


def create_index_html(force: bool | None = None) -> str:
    """
    Create templates/index.html if it doesn't exist, or overwrite when forced.
    Respects FORCE_REGENERATE_INDEX=1 unless an explicit force is passed.
    Returns the full path to the template file.
    """
    if force is None:
        force = os.getenv("FORCE_REGENERATE_INDEX", "0") == "1"

    base_dir = os.path.dirname(os.path.abspath(__file__))
    template_dir = os.path.join(base_dir, "templates")
    template_file = os.path.join(template_dir, "index.html")

    # Ensure templates/ exists
    os.makedirs(template_dir, exist_ok=True)

    if not force and os.path.exists(template_file):
        print(f"Template file already exists at: {template_file}")
        return template_file

    print(f"Writing template to: {template_file}")

    html = r"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>StratEast Advisors – Fund Evaluator</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    html, body { height: 100%; }
    .mono { font-family: ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,"Liberation Mono","Courier New",monospace; }
    .prewrap { white-space: pre-wrap; word-break: break-word; }
  </style>
</head>
<body class="bg-slate-50 text-slate-900 min-h-screen flex flex-col">
  <!-- Header -->
  <header class="bg-[#e4002b] text-white">
    <div class="max-w-6xl mx-auto px-4 py-4 flex items-center justify-between">
    <div class="flex items-center gap-2">
        <!-- White chip behind transparent SVG -->
        <span class="inline-flex items-center justify-center w-40 h-10 bg-white rounded">
            <img src="/static/CouchbaseLogo-2000.svg" alt="Couchbase" class="w-38 h-9">
        </span>
        <h1 class="text-lg font-semibold">StratEast Advisors – Fund Evaluator</h1>
    </div>
      <div class="flex items-center gap-3">
        <button id="refreshDocs" class="text-sm underline/40">Refresh docs</button>
      </div>
    </div>
  </header>

  <!-- Main -->
  <main class="flex-1 overflow-hidden">
    <div class="max-w-6xl mx-auto px-4 py-6 grid grid-cols-1 md:grid-cols-3 gap-6 h-full">
      <!-- Left column: Upload + Test Setup -->
      <div class="md:col-span-1 flex flex-col gap-6 min-h-0">
        <!-- Upload -->
        <section class="bg-white rounded-xl shadow border border-slate-200 p-4 flex flex-col min-h-0">
          <h2 class="text-sm font-semibold text-slate-700 mb-3">Upload documents</h2>
          <div id="dropZone"
               class="border-2 border-dashed border-slate-300 rounded-lg p-6 text-center cursor-pointer hover:border-indigo-400 transition">
            <p class="text-sm">Drop PDF/DOCX/TXT here or click to select</p>
            <input id="fileInput" type="file" class="hidden" multiple accept=".pdf,.docx,.txt" />
          </div>

          <!-- Progress list -->
          <div id="uploadProgressList" class="mt-3 space-y-3 overflow-auto max-h-56"></div>

          <!-- Upload log -->
          <div id="uploadLog" class="mt-3 space-y-2 text-sm overflow-auto max-h-40"></div>
        </section>

        <!-- Test Setup -->
        <section class="bg-white rounded-xl shadow border border-slate-200 p-4 flex flex-col min-h-0">
          <div class="flex items-center justify-between mb-3">
            <h2 class="text-sm font-semibold text-slate-700">Test setup</h2>
            <button id="runTestSetup" class="px-3 py-1.5 rounded-lg border border-slate-200 hover:bg-slate-50 text-sm">Run test</button>
          </div>
          <div id="testStatus" class="text-sm">
            <div class="text-slate-600">Checks Bedrock models and Couchbase connectivity.</div>
          </div>
        </section>
      </div>

      <!-- Chat / Ask Questions -->
      <section class="md:col-span-2 bg-white rounded-xl shadow border border-slate-200 p-4 flex flex-col overflow-hidden min-h-0">
        <div class="flex items-center justify-between mb-3">
          <h2 class="text-sm font-semibold text-slate-700">Ask questions</h2>
          <div class="flex items-center gap-3 text-sm">
            <label class="flex items-center gap-2">
              <span class="text-slate-600">Top-K</span>
              <input id="topK" type="number" min="1" max="10" value="5" class="w-20 border rounded px-2 py-1" />
            </label>
            <button id="clearBtn" class="px-3 py-1.5 rounded-lg border border-slate-200 hover:bg-slate-50">Clear</button>
          </div>
        </div>

        <!-- Scrollable chat area -->
        <div id="chat" class="flex-1 border border-slate-200 rounded-lg p-3 space-y-3 overflow-auto bg-slate-50">
          <div class="text-sm text-slate-600">👋 Upload prospectus documents and ask questions related to those investments or ask for comparisons with your own portfolio's performance.</div>
        </div>

        <div class="grid grid-cols-5 gap-2 mt-3 shrink-0">
          <input id="question" class="col-span-4 border rounded-lg px-3 py-2 text-sm"
                 placeholder="e.g., What are the mid-cap fund average returns over 5 years?" />
          <button id="askBtn"
                  class="col-span-1 bg-[#e4002b] hover:bg-[#c70026] text-white rounded-lg px-3 py-2 text-sm disabled:opacity-50">
            Ask
          </button>
        </div>
      </section>

      <!-- Docs -->
      <section class="md:col-span-3 bg-white rounded-xl shadow border border-slate-200 p-4 flex flex-col min-h-0">
        <div class="flex items-center justify-between">
          <h2 class="text-sm font-semibold text-slate-700">Documents</h2>
          <span id="docSummary" class="text-xs text-slate-500"></span>
        </div>
        <div id="docs" class="mt-3 grid md:grid-cols-3 gap-3 overflow-auto"></div>
      </section>
    </div>
  </main>

  <!-- Toast -->
  <div id="toast" class="fixed bottom-4 left-1/2 -translate-x-1/2 hidden px-4 py-2 rounded-lg text-sm"></div>

  <script>
    // ---- Global error trap (surface any JS crash) ----
    window.addEventListener('error', (e) => {
      console.error('GLOBAL JS ERROR:', e.error || e.message || e);
    });

    console.log('UI script loaded');

    // ---- Elements ----
    const fileInput = document.getElementById('fileInput');
    const dropZone = document.getElementById('dropZone');
    const uploadLog = document.getElementById('uploadLog');
    const uploadProgressList = document.getElementById('uploadProgressList');
    const docsEl = document.getElementById('docs');
    const docSummaryEl = document.getElementById('docSummary');
    const questionEl = document.getElementById('question');
    const askBtn = document.getElementById('askBtn');
    const clearBtn = document.getElementById('clearBtn');
    const chatEl = document.getElementById('chat');
    const topKEl = document.getElementById('topK');
    const runTestSetupBtn = document.getElementById('runTestSetup');
    const toast = document.getElementById('toast');

    console.log('refreshDocs present?', !!document.getElementById('refreshDocs'));

    // ---- State ----
    let docs = [];

    // ---- UI helpers ----
    function showToast(msg, ok=true) {
      toast.textContent = msg;
      toast.className = `fixed bottom-4 left-1/2 -translate-x-1/2 px-4 py-2 rounded-lg text-sm ${ok ? 'bg-emerald-600 text-white' : 'bg-rose-600 text-white'}`;
      toast.classList.remove('hidden');
      setTimeout(() => toast.classList.add('hidden'), 2200);
    }

    function logUpload(msg, ok=true) {
      const div = document.createElement('div');
      div.className = ok ? 'text-emerald-700' : 'text-rose-700';
      div.textContent = msg;
      uploadLog.prepend(div);
    }

    function renderDocs() {
      docSummaryEl.textContent = `${docs.length} uploaded • ${docs.filter(d=>d.vectorized).length} ready`;
      docsEl.innerHTML = docs.map(d => `
        <div class="border rounded-lg p-3 text-sm">
          <div class="font-medium mb-1 truncate" title="${d.original_name}">${d.original_name}</div>
          <div class="text-xs mb-2">
            <span class="px-2 py-0.5 rounded ${d.status==='ready'?'bg-emerald-100 text-emerald-700':
              d.status==='vectorizing'?'bg-amber-100 text-amber-700':
              d.status==='error'?'bg-rose-100 text-rose-700':'bg-slate-100 text-slate-700'}">${d.status}</span>
          </div>
          ${d.vectorized ? '' : `<button data-id="${d.id}" class="vectorize text-indigo-600 underline">Vectorize</button>`}
        </div>
      `).join('');
      [...document.querySelectorAll('.vectorize')].forEach(btn => {
        btn.addEventListener('click', async () => {
          const id = btn.getAttribute('data-id');
          btn.textContent = 'Vectorizing…';
          btn.disabled = true;
          try {
            const res = await fetch('/vectorize', {
              method: 'POST',
              headers: {'Content-Type':'application/json'},
              body: JSON.stringify({ document_id: id })
            });
            const out = await res.json();
            if (res.ok) {
              showToast(`Vectorized: ${out.document?.original_name || id}`);
              await loadDocs();
            } else {
              showToast(out.error || 'Vectorize failed', false);
            }
          } catch (e) {
            showToast(e.message, false);
          }
        });
      });
    }

    async function loadDocs(showToastFlag = false) {
      try {
        const res = await fetch('/documents', { cache: 'no-store' });
        const out = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(out.error || `HTTP ${res.status}`);

        docs = out.documents || [];
        renderDocs();
        if (showToastFlag) showToast(`Loaded ${docs.length} document(s)`);
      } catch (e) {
        console.error('Refresh docs error:', e);
        showToast(`Refresh failed: ${e.message || e}`, false);
      }
    }

    function addChat(role, text) {
      const b = document.createElement('div');
      b.className = `rounded-lg px-3 py-2 text-sm max-w-[90%] ${role==='user'?'bg-indigo-50 self-end':'bg-slate-100'}`;
      b.innerHTML = (role==='user' ? '<b>You:</b> ' : '<b>Assistant:</b> ') + text;
      chatEl.appendChild(b);
      chatEl.scrollTop = chatEl.scrollHeight;
    }

    async function ask() {
      const q = questionEl.value.trim();
      if (!q) return;
      addChat('user', q);
      questionEl.value = '';
      askBtn.disabled = true;

      try {
        const res = await fetch('/ask_question', {
          method: 'POST',
          headers: {'Content-Type':'application/json'},
          body: JSON.stringify({
            question: q,
            top_k: parseInt(topKEl.value, 10) || 5,
            selected_documents: docs.filter(d=>d.vectorized).map(d=>d.id)
          })
        });
        const out = await res.json();
        if (res.ok) {
          addChat('assistant', out.answer || 'No answer');
          if (out.sources && out.sources.length) {
            const s = document.createElement('div');
            s.className = 'text-xs text-slate-600';
            s.textContent = `Sources: ${out.queried_documents?.join(', ') || '—'}`;
            chatEl.appendChild(s);
            chatEl.scrollTop = chatEl.scrollHeight;
          }
        } else {
          addChat('assistant', `Error: ${out.error || 'query failed'}`);
        }
      } catch (e) {
        addChat('assistant', `Error: ${e.message}`);
      } finally {
        askBtn.disabled = false;
      }
    }

    // Clear chat
    clearBtn.addEventListener('click', () => {
      chatEl.innerHTML = '<div class="text-sm text-slate-600">🧹 Cleared. Ask away…</div>';
      chatEl.scrollTop = 0;
    });

    // Upload helpers
    function createProgressRow(name) {
      const row = document.createElement('div');
      row.className = 'border border-slate-200 rounded-lg p-3';
      row.innerHTML = `
        <div class="text-sm font-medium mb-2 truncate" title="${name}">${name}</div>
        <div class="w-full bg-[#fde7ea] rounded-full h-2.5 overflow-hidden">
          <div class="progress-bar bg-[#e4002b] h-2.5 rounded-full" style="width:0%"></div>
        </div>
        <div class="mt-1 text-xs text-slate-600"><span class="progress-text">0%</span></div>
      `;
      uploadProgressList.prepend(row);
      return row;
    }

    function setProgress(row, pct) {
      const bar = row.querySelector('.progress-bar');
      const txt = row.querySelector('.progress-text');
      bar.style.width = `${pct}%`;
      txt.textContent = `${Math.max(0, Math.min(100, Math.round(pct)))}%`;
    }

    function uploadSingleFile(file, row) {
      return new Promise((resolve) => {
        const form = new FormData();
        form.append('file', file);

        const xhr = new XMLHttpRequest();
        xhr.open('POST', '/upload_pdf', true);

        xhr.upload.onprogress = (e) => {
          if (e.lengthComputable) {
            const pct = (e.loaded / e.total) * 100;
            setProgress(row, pct);
          }
        };

        xhr.onreadystatechange = () => {
          if (xhr.readyState === 4) {
            try {
              const ok = xhr.status >= 200 && xhr.status < 300;
              const out = JSON.parse(xhr.responseText || '{}');
              if (ok) {
                setProgress(row, 100);
                logUpload(`Uploaded: ${file.name}`);
              } else {
                logUpload(`Upload failed: ${out.error || xhr.statusText || 'unknown'}`, false);
              }
            } catch (e) {
              logUpload(`Upload error: ${(e && e.message) || 'parse error'}`, false);
            }
            resolve();
          }
        };

        xhr.onerror = () => {
          logUpload(`Upload error: network error for ${file.name}`, false);
          resolve();
        };

        xhr.send(form);
      });
    }

    async function handleFiles(fileList) {
      for (const file of fileList) {
        const row = createProgressRow(file.name);
        await uploadSingleFile(file, row);
      }
      await loadDocs();
    }

    // Upload events
    dropZone.addEventListener('click', () => fileInput.click());
    dropZone.addEventListener('dragover', (e) => {
      e.preventDefault();
      dropZone.classList.add('border-indigo-400');
    });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('border-indigo-400'));
    dropZone.addEventListener('drop', async (e) => {
      e.preventDefault();
      dropZone.classList.remove('border-indigo-400');
      await handleFiles(e.dataTransfer.files);
    });
    fileInput.addEventListener('change', async (e) => {
      await handleFiles(e.target.files);
      e.target.value = '';
    });

    // Test setup panel
    function escapeHtml(s){ return s.replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m])); }

    async function runTestSetup() {
        const el = document.getElementById('testStatus');
        el.innerHTML = '<div class="text-slate-600">Running checks…</div>';

        try {
            const res = await fetch('/test_setup', { cache: 'no-store' });
            const raw = await res.text();
            let data;
            try { data = JSON.parse(raw); } catch { data = { raw }; }

            // ---- Prefer the normalized keys your backend now returns ----
            const bed = data.bedrock || {};
            const cb  = data.couchbase || {};      // <— prefer this first
            const cap = data.capella_config || {}; // <— fallback / legacy echo

            // Bedrock models/region
            const region      = bed.region || data.region || '—';
            const embModel    = bed.embedding_model || (data.rag_config && data.rag_config.embedding_model) || '—';
            const genModel    = bed.generation_model || (data.rag_config && data.rag_config.generation_model) || '—';

            // Bedrock test metrics (with fallbacks to older shapes)
            const embTest     = bed.embedding_test || {};
            const genTest     = bed.generation_test || {};
            const embDim      = (typeof embTest.dim === 'number') ? embTest.dim : (embTest.dimension || embTest.size || '—');
            const embLatency  = (typeof embTest.latency_ms === 'number') ? embTest.latency_ms : null;
            const genLatency  = (typeof genTest.latency_ms === 'number') ? genTest.latency_ms : null;

            // Couchbase identifiers + latency
            const bucket      = cb.bucket || cap.bucket || '—';
            const scope       = cb.scope || cap.scope || '—';
            const collection  = cb.collection || cap.collection || '—';
            const cbLatency   = (typeof cb.latency_ms === 'number') ? cb.latency_ms
                                : (typeof cap.latency_ms === 'number') ? cap.latency_ms
                                : null;

            const bedOk = (bed.ok === true) || !!(embTest.ok || genTest.ok);
            const cbOk  = (cb.ok === true) || (cap.ok === true);

            // Details JSON (kept compact and scrollable)
            const capJson   = escapeHtml(JSON.stringify(cb.ok ? cb : (Object.keys(cap).length ? cap : {}), null, 2));
            const extras =
                data.extra || {
                    python_executable: data.python_executable,
                    script_path: data.script_path,
                    script_exists: data.script_exists,
                    upload_folder: data.upload_folder,
                    upload_folder_exists: data.upload_folder_exists,
                    script_test: data.script_test
                };
            const extraJson = escapeHtml(JSON.stringify(extras, null, 2));

            // Build UI
            el.innerHTML = `
                <div class="grid grid-cols-1 gap-3">
                <div>
                    <div class="text-xs uppercase tracking-wide text-slate-500">Bedrock</div>
                    <div class="mt-1 text-sm">${bedOk ? '✅ OK' : '❌ Error / not configured'}</div>
                    <div class="mt-1 text-xs">Region: <span class="font-mono">${escapeHtml(region)}</span></div>
                    <div class="mt-1 text-xs">Embedding: <span class="font-mono">${escapeHtml(embModel)}</span>
                    ${embDim !== '—' ? `<span class="text-xs text-slate-500"> • dim: ${embDim}</span>` : ''}
                    ${embLatency != null ? `<span class="text-xs text-slate-500"> • ${embLatency} ms</span>` : ''}
                    </div>
                    <div class="mt-1 text-xs">Generation: <span class="font-mono">${escapeHtml(genModel)}</span>
                    ${genLatency != null ? `<span class="text-xs text-slate-500"> • ${genLatency} ms</span>` : ''}
                    </div>
                </div>

                <div>
                    <div class="text-xs uppercase tracking-wide text-slate-500">Couchbase</div>
                    <div class="mt-1 text-sm">${cbOk ? '✅ OK' : '❌ Error / not connected'}</div>
                    <div class="mt-1 text-xs">
                    Bucket/Scope/Collection:
                    <span class="font-mono">${escapeHtml(bucket)} / ${escapeHtml(scope)} / ${escapeHtml(collection)}</span>
                    ${cbLatency != null ? `<span class="text-xs text-slate-500"> • ${cbLatency} ms</span>` : ''}
                    </div>
                </div>

                <details class="mt-2">
                    <summary class="text-xs text-slate-600 cursor-pointer">Details</summary>
                    <div class="mt-2 grid grid-cols-1 md:grid-cols-2 gap-3 max-h-60 overflow-auto">
                    <div>
                        <div class="text-xs font-semibold text-slate-600 mb-1">Capella / Couchbase</div>
                        <pre class="mono prewrap bg-slate-50 border rounded p-2 text-xs">${capJson || '{}'}</pre>
                    </div>
                    <div>
                        <div class="text-xs font-semibold text-slate-600 mb-1">Extra</div>
                        <pre class="mono prewrap bg-slate-50 border rounded p-2 text-xs">${extraJson}</pre>
                    </div>
                    </div>
                </details>
                </div>
            `;

            showToast('Test setup OK');
        } catch (e) {
            document.getElementById('testStatus').innerHTML =
                `<div class="text-rose-700 text-sm">${e.message || 'Test failed'}</div>`;
            showToast('Test setup failed', false);
        }
    }

    // ---- Event bindings ----
    document.addEventListener('click', (ev) => {
      const el = ev.target.closest('#refreshDocs');
      if (!el) return;

      ev.preventDefault();
      console.log('Refresh clicked (delegated)');
      el.disabled = true;
      const oldText = el.textContent;
      el.textContent = 'Refreshing…';

      loadDocs(true)
        .catch(err => console.error('loadDocs failed:', err))
        .finally(() => {
          el.disabled = false;
          el.textContent = oldText;
        });
    });

    askBtn.addEventListener('click', ask);
    questionEl.addEventListener('keydown', (e)=>{ if(e.key==='Enter') ask(); });
    runTestSetupBtn.addEventListener('click', runTestSetup);

    // ---- Init ----
    loadDocs();
  </script>
</body>
</html>
                    """
    with open(template_file, "w", encoding="utf-8") as f:
        f.write(html)

    return template_file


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
    _ = create_index_html()  # respects FORCE_REGENERATE_INDEX; pass force=True to override   
     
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
    