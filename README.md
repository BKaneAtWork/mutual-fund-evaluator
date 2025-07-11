# AI East Strat

An AI-powered strategy platform that integrates Couchbase for data storage and OpenAI models for document processing and semantic search. Upload documents (PDF, DOCX), extract content, generate embeddings, and perform intelligent queries through vector search.

## Features

- **Document Processing**: Upload and process PDF and DOCX documents
- **Content Embedding**: Extract and embed content using Sentence Transformers
- **Vector Storage**: Store document embeddings in Couchbase with Vector Search
- **Semantic Search**: Perform intelligent queries using Couchbase Vector Search
- **Web Interface**: Flask-based web application for easy interaction

## Project Structure
```
ai-east-strat/
├── assets/
│   ├── architecture.png
│   └── architecture.drawio
├── app_py.py             # Flask web server
├── capella-mpt-rag.py    # Document parsing and embedding logic
├── requirements.txt      # Python dependencies
├── setup.py              # Packaging script
├── .gitignore            # Git exclusions
├── .env                  # environment variables
├── LICENSE               # license
└── README.md             # Project documentation
```

## Architecture Overview

![Architecture Diagram](assets/architecture.png)

## Prerequisites

- **Python**: 3.8 or higher
- **Couchbase Server**: 7.6+ with Vector Search enabled
- **OpenAI API**: Valid API key required
- **Operating System**: Windows, macOS, or Linux

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/couchbaselabs/ai-east-strat
cd ai-east-strat
```

### 2. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Environment Configuration
Create a `.env` file in the project root:

```bash
# OpenAI Configuration
OPENAI_API_KEY=your_openai_api_key_here

# RAG Configuration
RAG_USE_FALLBACK_BY_DEFAULT=True  # Use smaller model by default to avoid memory issues
RAG_DEFAULT_TOP_K=your_number_of_results  # Default number of top results to return
RAG_EMBEDDING_MODEL=your_model  # Defaults to all-MiniLM-L6-v2, a lightweight embedding model

# Couchbase Capella Configuration
COUCHBASE_CONNECTION_STRING=couchbases://your-cluster-url
COUCHBASE_USERNAME=your_username
COUCHBASE_PASSWORD=your_password
COUCHBASE_BUCKET=your_bucket_name
COUCHBASE_SCOPE=your_scope_name
COUCHBASE_COLLECTION=your_collection_name

# Python app configuration
SERVER_PORT=your_local_free_port # Defaults to 5000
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
- Vector Search service enabled
- Search indexes configured for your bucket
- Appropriate user permissions for read/write operations

### OpenAI Models
The application uses OpenAI's embedding models. 
- Defaul model is `all-MiniLM-L6-v2` 
- Custom model selection available via configuration

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Main application interface |
| `/upload` | POST | Upload documents for processing |
| `/search` | POST | Perform semantic search queries |

## Troubleshooting

### Common Issues

**Connection Error**: Verify your Couchbase connection string and credentials
<!-- ```bash
# Test connection
python -c "from couchbase.cluster import Cluster; print('Testing connection...')"
``` -->

**OpenAI API Error**: Check your API key and usage limits
<!-- ```bash
# Verify API key
python -c "import openai; print('API key configured')"
``` -->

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

**Note**: This project requires valid API keys and proper Couchbase configuration. Ensure all prerequisites are met before installation.