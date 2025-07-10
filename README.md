# AI East Strat

This project is an AI-based strategy platform that integrates Couchbase for data storage and OpenAI models for document processing and semantic search. It includes capabilities for uploading documents (PDF, DOCX), parsing content, embedding with Sentence Transformers, and querying via vector search.

## Features

- Upload and process PDF and DOCX documents.
- Extract and embed content using `sentence-transformers`.
- Store document embeddings in Couchbase.
- Perform semantic search using Couchbase Vector Search.
- Flask-based web interface for interaction.

## Project Structure

ai-east-strat/
├── app_py.py # Flask web server
├── capella-mpt-rag.py # Document parsing and embedding logic
├── requirements.txt # Python dependencies
├── setup.py # Packaging script
├── .gitignore # Git exclusions
├── README.md # Project documentation


## Prerequisites

- Python 3.8 or higher
- Couchbase Server 7.6+ with Vector Search enabled
- Access to OpenAI API (set `OPENAI_API_KEY` in `.env`)

## Setup Instructions

1. **Clone the repository**:
   ```bash
   git clone <your-repo-url>
   cd ai-east-strat

2. **Create and activate a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate   # On Windows: venv\Scripts\activate

3. **Install dependencies**:

   ```bash
   pip install -r requirements.txt

4. **Set up environment variables**:
   
   OPENAI_API_KEY=your_openai_key
   COUCHBASE_CONN_STRING=your_cluster_url
   COUCHBASE_USERNAME=your_username
   COUCHBASE_PASSWORD=your_password
   COUCHBASE_BUCKET=your_bucket_name

## Running the App

    To start the Flask webserver: 

    ```bash
    python app_py.py


    Or run the backend ingestion script:

    ```bash
    python capella-mpt-rag.py --help

## License

    This project is licensed under the MIT License.


