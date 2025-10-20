# StratEast Advisors – Fund Evaluator

## Application Summary

This is a **Flask-based Retrieval-Augmented Generation (RAG) application** that integrates:

## 1. Frontend Web UI
- A lightweight HTML/JS interface served by Flask.  
- Supports:
  - Uploading PDF documents.  
  - Monitoring per-file upload progress.  
  - Refreshing and listing stored documents.  
  - Asking natural language questions about uploaded documents.  
  - A “Test Setup” panel to check AWS Bedrock and Couchbase Capella health.  
  - Inline chat-like Q&A display with scrollable history.  

## 2. Backend (Flask app: `app_py.py`)
- Routes for:
  - Document upload (`/upload_pdf`)  
  - Vectorization (`/vectorize`)  
  - Querying (`/ask`)  
  - Health check (`/test_setup`)  
- Calls into the RAG pipeline (`capella-mpt-rag.py`) via subprocess execution, passing CLI arguments.  
- Manages status feedback for the web UI (progress bars, logging).  

## 3. RAG Pipeline (script: `capella-mpt-rag.py`)
- Handles ingestion pipeline:
  - Extracts text from PDFs.  
  - Chunks text into semantically manageable pieces.  
  - Generates embeddings using **Amazon Bedrock** (e.g., `amazon.titan-embed-text-v2:0`).  
  - Stores chunk documents with vectors + metadata into **Couchbase Capella**.  
- Handles query answering:
  - Embeds the user query with Bedrock.  
  - Performs a vector similarity search in Couchbase Capella.  
  - Uses Bedrock text generation models (e.g., `anthropic.claude-3-haiku-20240307-v1:0`) to synthesize an answer from retrieved context.  

## 4. Infrastructure
- **Couchbase Capella**: vector storage, indexing, and retrieval.  
- **AWS Bedrock**: foundation models for embeddings and reasoning.  
- **Configuration**: managed via environment variables (`.env`) or CLI arguments (e.g., model IDs, credentials, connection strings).  

## Project Structure
```
ai-east-strat/
├── assets/
│   ├── architecture.png
│   └── architecture.drawio
│   └── pdf_vectors._default.pdf_vectors_vector_index.json  # vector search index definition file to assets
├── app_py.py             # Flask web server
├── capella-mpt-rag.py    # Document parsing and embedding logic
├── requirements.txt      # Python dependencies
├── .gitignore            # Git exclusions
├── .env                  # environment variables
├── LICENSE               # license
└── README.md             # Project documentation
```

## Architecture Diagram


![Architecture Diagram](assets/architecture.png)

## Prerequisites

- **Python**: 3.8 or higher
- **Couchbase Server**: 7.6+ with Vector Search enabled
- **AWS Keys for Bedrock**: Valid AWS keys required with access to chosen Bedrock models
- **Operating System**: Windows, macOS, or Linux

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/couchbaselabs/ai-east-strat
cd ai-east-strat
```

### 2. Create Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Environment Configuration
Create a `.env` file in the project root:

```bash
# Bedrock Configuration
# AWS credentials
AWS_ACCESS_KEY_ID=your_aws_access_key_here
AWS_SECRET_ACCESS_KEY=your_aws_secret_key_here

# AWS region (Bedrock is only available in certain regions)
AWS_DEFAULT_REGION=us-east-1

# Bedrock models
RAG_EMBEDDING_MODEL=amazon.titan-embed-text-v2:0
RAG_GENERATION_MODEL=anthropic.claude-3-haiku-20240307-v1:0

# RAG Configuration
# Default number of top results to return
RAG_DEFAULT_TOP_K=5  

# Couchbase Capella Configuration
COUCHBASE_CONNECTION_STRING=couchbases://your-cluster-url
COUCHBASE_USERNAME=your_username
COUCHBASE_PASSWORD=your_password
COUCHBASE_BUCKET=your_bucket_name
COUCHBASE_SCOPE=your_scope_name
COUCHBASE_COLLECTION=your_collection_name

# Python app configuration
SERVER_PORT=your_local_free_port 

# Force regernation of template/index.html, set to 1 for development, 0 otherwise
FORCE_REGENERATE_INDEX=0
```

## Usage

### Start the Web Application
```bash
python app_py.py
```
The Flask server will start on `http://localhost:5000` by default or the port you've defined.

### Run Document Processing Manually
```bash
python capella-mpt-rag.py --help
```

### Basic Workflow
1. **Upload Documents**: Use the web interface to upload PDF or DOCX files
2. **Processing**: Documents are automatically parsed and embedded
3. **Search**: Query your documents using natural language
4. **Results**: View semantically relevant results with context

## Configuration

### Couchbase Setup
Ensure your Couchbase cluster has:
- Search service enabled
- Vector search index configured (use index definition file in assets folder)
- Appropriate user permissions for read/write operations

### Bedrock Models
The application uses Berock embedding and generation models. Models are defined in `.env` file but the tested models are: 
- Embedding model is `amazon.titan-embed-text-v2:0` 
- Generation model is `anthropic.claude-3-haiku-20240307-v1:0`

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Main application interface |
| `/upload` | POST | Upload documents for processing |
| `/search` | POST | Perform semantic search queries |

## Troubleshooting

### Testing via CLI

Note: specify port number in use if not 5000

Upload path:
```bash
curl -F "file=@/path/to/any.pdf" http://localhost:5000/upload_pdf
```

List docs:
```bash
curl http://localhost:5000/documents
```

Ask a question:
```bash
curl -H "Content-Type: application/json" -d '{"question":"hello world","top_k":3}' http://localhost:5000/ask_question
```

Test setup / health:
```bash
curl -s http://localhost:5000/test_setup | python -m json.tool
```

### Common Issues

**Couchbase Error**: Verify your Couchbase connection string and credentials
```bash
# Test Couchbase connection
python - <<'EOF'
import os
from datetime import timedelta
from couchbase.cluster import Cluster
from couchbase.auth import PasswordAuthenticator
from couchbase.options import ClusterOptions
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv(dotenv_path=".env")

conn_str = os.getenv("COUCHBASE_CONNECTION_STRING")
username = os.getenv("COUCHBASE_USERNAME")
password = os.getenv("COUCHBASE_PASSWORD")
bucket = os.getenv("COUCHBASE_BUCKET")
scope = os.getenv("COUCHBASE_SCOPE")
collection = os.getenv("COUCHBASE_COLLECTION")

try:
    cluster = Cluster(conn_str, ClusterOptions(PasswordAuthenticator(username, password)))
    cluster.wait_until_ready(timedelta(seconds=10))
    bucket = cluster.bucket(bucket)
    collection = bucket.scope(scope).collection(collection)

    # Run a simple key-value upsert + get
    collection.upsert("connection_test_doc", {"msg": "Hello Couchbase!"})
    result = collection.get("connection_test_doc")
    print("✅ Couchbase connection successful. Sample doc:", result.content_as[dict])

    # Cleanup
    collection.remove("connection_test_doc")
    print("🧹 Test document removed.")
except Exception as e:
    print("❌ Couchbase connection failed:", e)
EOF
```
If this fails:
- Verify that your Capella IP Allowlist includes your machine’s IP.
- Ensure your Couchbase username has data_reader / data_writer roles on the bucket.

**AWS Error**: Check that your environment variables are set and that Bedrock is accessible: 
```bash
# show AWS identity
aws sts get-caller-identity
```
This should return your AWS account/role. If not, recheck AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, and AWS_DEFAULT_REGION.

Check that you have access to Bedrock and at least the embedding model: 

```bash
python - <<'EOF'
import boto3, json

client = boto3.client("bedrock-runtime", region_name="us-east-1")

text = "Hello, testing Bedrock embeddings"
response = client.invoke_model(
    modelId="amazon.titan-embed-text-v2:0",
    body=json.dumps({"inputText": text})
)

# Parse JSON body from the StreamingBody
result = json.loads(response["body"].read())

embedding = result.get("embedding")
print("✅ Bedrock call succeeded")
print(f"- Type: {type(embedding)}")
print(f"- Length: {len(embedding)}")
print(f"- First 5 values: {embedding[:5]}")
EOF
```

If you see an error:
- Make sure the IAM role/user has the bedrock:InvokeModel permission.
- Check that your region supports the chosen model.

**Memory Issues**: For large documents, consider processing in batches or increasing system memory

### Dependencies
If you encounter installation issues:
```bash
pip install --upgrade pip
pip install -r requirements.txt --force-reinstall
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Support

For questions or issues:
- Create an issue in the GitHub repository
- Check the troubleshooting section above
- Review Couchbase and OpenAI documentation

---

**Note**: This project requires valid AWS keys and proper Couchbase configuration. Ensure all prerequisites are met before installation.