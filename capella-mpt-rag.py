import os
import sys
import argparse
import logging
import numpy as np
import pandas as pd
import torch
from typing import List, Dict, Any, Optional
import time
from datetime import timedelta
import traceback
import uuid
import hashlib
from pathlib import Path
from dotenv import load_dotenv

# Document processing
import PyPDF2
import docx
from io import StringIO

# Couchbase
from couchbase.cluster import Cluster
from couchbase.options import ClusterOptions, ClusterTimeoutOptions
from couchbase.auth import PasswordAuthenticator
import couchbase.search as search
import couchbase.subdocument as subdoc
from couchbase.exceptions import DocumentNotFoundException

# Amazon Bedrock
import json
import boto3    # AWS SDK for Python

load_dotenv()

# Setup logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    force=True
)
logger = logging.getLogger(__name__)

def get_bedrock_embedding(texts: List[str]) -> List[List[float]]:
    results = []
    for text in texts:
        body = json.dumps({"inputText": text})
        response = bedrock_runtime.invoke_model(
            modelId="amazon.titan-embed-text-v1",
            body=body,
            contentType="application/json"
        )
        embedding = json.loads(response["body"].read())["embedding"]
        results.append(embedding)
    return results


# Initialize Bedrock runtime client
#bedrock_runtime = boto3.client("bedrock-runtime", region_name="us-east-1")


class DocumentProcessor:
    """Handles document loading, chunking, and text extraction."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text from PDF file."""
        try:
            with open(file_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
                return text
        except Exception as e:
            logger.error(f"Error extracting text from PDF {file_path}: {str(e)}")
            raise
    
    def extract_text_from_docx(self, file_path: str) -> str:
        """Extract text from DOCX file."""
        try:
            doc = docx.Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            logger.error(f"Error extracting text from DOCX {file_path}: {str(e)}")
            raise
    
    def extract_text_from_txt(self, file_path: str) -> str:
        """Extract text from TXT file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except Exception as e:
            logger.error(f"Error extracting text from TXT {file_path}: {str(e)}")
            raise
    
    def extract_text(self, file_path: str) -> str:
        """Extract text from various file formats."""
        file_extension = Path(file_path).suffix.lower()
        
        if file_extension == '.pdf':
            return self.extract_text_from_pdf(file_path)
        elif file_extension == '.docx':
            return self.extract_text_from_docx(file_path)
        elif file_extension == '.txt':
            return self.extract_text_from_txt(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_extension}")
    
    def chunk_text(self, text: str, source: str) -> List[Dict[str, Any]]:
        """Split text into chunks with overlap."""
        if not text.strip():
            return []
        
        # Simple sentence-aware chunking
        sentences = text.replace('\n', ' ').split('. ')
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
                
            # Add sentence to current chunk
            test_chunk = current_chunk + ". " + sentence if current_chunk else sentence
            
            if len(test_chunk) <= self.chunk_size:
                current_chunk = test_chunk
            else:
                # Save current chunk if it's not empty
                if current_chunk:
                    chunks.append({
                        'text': current_chunk.strip(),
                        'metadata': {
                            'source': source,
                            'chunk_id': len(chunks),
                            'length': len(current_chunk)
                        }
                    })
                
                # Start new chunk with overlap
                if len(sentence) > self.chunk_size:
                    # If single sentence is too long, split it
                    words = sentence.split()
                    for i in range(0, len(words), self.chunk_size // 10):
                        chunk_words = words[i:i + self.chunk_size // 10]
                        chunk_text = ' '.join(chunk_words)
                        chunks.append({
                            'text': chunk_text,
                            'metadata': {
                                'source': source,
                                'chunk_id': len(chunks),
                                'length': len(chunk_text)
                            }
                        })
                    current_chunk = ""
                else:
                    current_chunk = sentence
        
        # Add the last chunk
        if current_chunk:
            chunks.append({
                'text': current_chunk.strip(),
                'metadata': {
                    'source': source,
                    'chunk_id': len(chunks),
                    'length': len(current_chunk)
                }
            })
        
        logger.info(f"Created {len(chunks)} chunks from {source}")
        return chunks


class CompleteCapellaRAG:
    """Complete RAG system with document processing, vectorization, and retrieval."""
    
    def __init__(
        self,
        capella_connection_string: str,
        capella_username: str,
        capella_password: str,
        bucket_name: str,
        scope_name: str,
        collection_name: str,
        embedding_model: str,
        generation_model: str, 
        region: str, 
        device: str = None,
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ):
        """Initialize the complete RAG system."""
        
        # Setup device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        logger.info(f"Using device: {self.device}")

        # Store Capella connection info (use arguments, not hardcoded values)
        self.capella_connection_string = capella_connection_string
        self.capella_username = capella_username
        self.capella_password = capella_password
        self.bucket_name = bucket_name
        self.scope_name = scope_name
        self.collection_name = collection_name
        self.index_name = f"{self.bucket_name}_vector_index"
        
        # Initialize document processor
        self.doc_processor = DocumentProcessor(chunk_size, chunk_overlap)
        
        # Capture embedding model from CLI or environment
        self.embedding_model = embedding_model or os.getenv("RAG_EMBEDDING_MODEL")
        if not self.embedding_model:
            logger.error("No embedding model specified. Set --embedding-model or RAG_EMBEDDING_MODEL.")
        else:
            logger.info(f"Using embedding model: {self.embedding_model}")

        # Capture generation model from CLI or environment
        self.generation_model = generation_model or os.getenv("RAG_GENERATION_MODEL")
        if not self.generation_model:
            logger.error("No generation model specified. Set --generation-model or RAG_GENERATION_MODEL.")
        else:
            logger.info(f"Using generation model: {self.generation_model}")

        # Capture AWS region from CLI or environment
        self.region = region or os.getenv("AWS_DEFAULT_REGION")
        if not self.region:
            logger.error("No region specified. Set --aws-region or AWS_DEFAULT_REGION.")
        else:
            logger.info(f"Using region: {self.region}")

        # Initialize Bedrock client
        self.bedrock = boto3.client("bedrock-runtime", region_name=self.region)
        
        # Initialize Couchbase connection
        self._init_couchbase()
        
        # Track processed documents
        self.processed_docs = set()
        
    def _init_couchbase(self):
        """Initialize the Couchbase cluster connection."""
        logger.info(f"Initializing Couchbase connection to {self.capella_connection_string}")
        
        # Check if credentials are provided
        if not self.capella_username or not self.capella_password:
            raise ValueError("Couchbase Capella username and password must be provided")
        
        try:
            # Connect to the cluster with appropriate timeout options
            auth = PasswordAuthenticator(self.capella_username, self.capella_password)
            
            # Add specific timeout options
            timeout_opts = ClusterTimeoutOptions(
                kv_timeout=timedelta(seconds=10.0),
                query_timeout=timedelta(seconds=30.0),
                connect_timeout=timedelta(seconds=60.0)  # Increased timeout
            )
            
            options = ClusterOptions(auth, timeout_options=timeout_opts)
            
            # Establish connection
            self.cluster = Cluster(self.capella_connection_string, options)
            
            # Wait for cluster to be ready
            logger.info("Waiting for cluster to be ready...")
            try:
                self.cluster.wait_until_ready(timeout=timedelta(seconds=10))
                logger.info("Cluster is ready!")
            except Exception as e:
                logger.error(f"Error waiting for cluster to be ready: {str(e)}")
                logger.error(traceback.format_exc())
                raise
            
            # Access the bucket, scope, and collection
            self.bucket = self.cluster.bucket(self.bucket_name)
            self.scope = self.bucket.scope(self.scope_name)
            self.collection = self.scope.collection(self.collection_name)
            logger.info(f"Successfully connected to collection {self.collection_name}")
            
        except Exception as e:
            logger.error(f"Failed to initialize Couchbase connection: {str(e)}")
            logger.error(traceback.format_exc())
            raise
    
    def _embed_text(self, text: str):
        """
        Generate an embedding for the given text using Bedrock.
        Returns a Python list, safe for JSON storage in Couchbase.
        """
        try:
            body = json.dumps({"inputText": text})
            response = self.bedrock.invoke_model(
                modelId=self.embedding_model,
                body=body,
                contentType="application/json",
                accept="application/json"
            )
            result = json.loads(response["body"].read())

            # Titan models return { "embedding": [floats...] }
            if "embedding" in result:
                return result["embedding"]

            # Cohere-style models return { "embeddings": { "values": [floats...] } }
            if "embeddings" in result and "values" in result["embeddings"]:
                return result["embeddings"]["values"]

            raise ValueError(f"Unexpected embedding response format: {result}")

        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            raise


    
    def upload_document(self, file_path: str) -> bool:
        """
        Upload and process a document: extract text, chunk it, vectorize, and store in Couchbase.

        Args:
            file_path: Path to the document file

        Returns:
            bool: True if successful, False otherwise
        """
        try:
            file_path = Path(file_path)
            if not file_path.exists():
                logger.error(f"File does not exist: {file_path}")
                return False

            # Check if document was already processed
            doc_hash = self._get_file_hash(str(file_path))
            if doc_hash in self.processed_docs:
                logger.info(f"Document {file_path.name} already processed, skipping...")
                return True

            logger.info(f"Processing document: {file_path.name}")

            # Extract text from document
            text = self.doc_processor.extract_text(str(file_path))
            if not text.strip():
                logger.warning(f"No text extracted from {file_path.name}")
                return False

            logger.info(f"Extracted {len(text)} characters from {file_path.name}")

            # Chunk the text
            chunks = self.doc_processor.chunk_text(text, file_path.name)
            if not chunks:
                logger.warning(f"No chunks created from {file_path.name}")
                return False

            # Vectorize and store chunks
            successful_chunks = 0
            for i, chunk in enumerate(chunks):
                try:
                    # Generate embedding (now always returns a list)
                    embedding = self._embed_text(chunk['text'])

                    # Create document for Couchbase
                    doc_id = f"{doc_hash}_{i}"
                    document = {
                        'text': chunk['text'],
                        'vector': embedding,  # store list directly
                        'metadata': {
                            **chunk['metadata'],
                            'file_path': str(file_path),
                            'file_hash': doc_hash,
                            'timestamp': time.time()
                        }
                    }

                    # Store in Couchbase
                    self.collection.upsert(doc_id, document)
                    successful_chunks += 1

                    if (i + 1) % 10 == 0:
                        logger.info(f"Processed {i + 1}/{len(chunks)} chunks from {file_path.name}")

                except Exception as e:
                    logger.error(f"Error processing chunk {i} from {file_path.name}: {str(e)}")
                    continue

            if successful_chunks > 0:
                self.processed_docs.add(doc_hash)
                logger.info(f"Successfully processed {successful_chunks}/{len(chunks)} chunks from {file_path.name}")
                return True
            else:
                logger.error(f"Failed to process any chunks from {file_path.name}")
                return False

        except Exception as e:
            logger.error(f"Error uploading document {file_path}: {str(e)}")
            logger.error(traceback.format_exc())
            return False
    
    def _get_file_hash(self, file_path: str) -> str:
        """Generate a hash for the file to track processed documents."""
        try:
            with open(file_path, 'rb') as f:
                file_hash = hashlib.md5(f.read()).hexdigest()
            return file_hash
        except Exception as e:
            logger.error(f"Error generating hash for {file_path}: {str(e)}")
            return str(uuid.uuid4())
    
    def retrieve(self, query: str, top_k: int = 5) -> pd.DataFrame:
        """
        Retrieve the most similar documents from Couchbase Capella.
        
        Args:
            query: Query string
            top_k: Number of results to return
            
        Returns:
            DataFrame with retrieved documents
        """
        logger.info(f"Retrieving top {top_k} documents for query: '{query}'")
        
        # Embed the query
        query_embedding = self._embed_text(query)
        logger.info(f"Embedding for query: '{query_embedding}'")

        try:
            # Create vector search query
            try:
                # Try with newer SDK versions (7.1+) first
                from couchbase.vector_search import VectorQuery, VectorSearch
                
                # Create vector search query
                vector_query = VectorQuery(
                    field_name="vector",
                    vector=query_embedding,
                    num_candidates=top_k * 3  # Request more candidates for filtering
                )
                
                # Set up vector search
                vector_search = VectorSearch([vector_query])
                
                # Create search request
                from couchbase.search import SearchRequest
                search_request = SearchRequest(vector_search)
                
            except ImportError:
                # Try with older versions
                vector_query = search.vector_query(
                    field_name="vector",
                    vector=query_embedding,
                    num_candidates=top_k * 3
                )
                
                # Set up vector search
                vector_search = search.vector_search([vector_query])

                print('query:     ', query)
                
                # Create search request
                search_request = search.search_request(vector_search)
            
            # Execute search
            result = self.scope.search(self.index_name, search_request)
            
            # Extract results
            hits = []
            for row in result.rows():
                try:
                    # Get document content
                    doc_result = self.collection.get(row.id)
                    doc_content = doc_result.content_as[dict]
                    
                    # Add to results
                    hits.append({
                        "id": row.id,
                        "text": doc_content.get("text", ""),
                        "metadata": doc_content.get("metadata", {}),
                        "similarity": row.score
                    })
                except Exception as e:
                    logger.error(f"Error retrieving document with ID {row.id}: {str(e)}")
                    continue
            
            # Convert to DataFrame and sort by similarity
            if hits:
                df_results = pd.DataFrame(hits)
                df_results = df_results.sort_values(by="similarity", ascending=False).reset_index(drop=True)
                
                logger.info(f"Retrieved {len(df_results)} documents")
                return df_results[:top_k]
            else:
                # Return empty DataFrame with expected columns
                logger.warning("No documents retrieved")
                return pd.DataFrame(columns=["id", "text", "metadata", "similarity"])
            
        except Exception as e:
            logger.error(f"Error during vector search: {str(e)}")
            logger.error(traceback.format_exc())
            
            # Return empty DataFrame with expected columns
            return pd.DataFrame(columns=["id", "text", "metadata", "similarity"])
    
    def answer_question(self, query: str, top_k: int = 3, use_fallback: bool = True) -> str:
        """
        Answer a question using retrieved context and DeepSeek R1.
        
        Args:
            query: The question to answer
            top_k: Number of documents to retrieve for context
            use_fallback: Whether to use a smaller fallback model
            
        Returns:
            Generated answer
        """
        # Retrieve relevant documents
        retrieved_docs = self.retrieve(query, top_k)
        
        if retrieved_docs.empty:
            logger.warning("No relevant documents found")
            return "I couldn't find any relevant information in the document store to answer your question."
        
        # Generate response using chosen LLM
        return self._generate_response(retrieved_docs, query, use_fallback)
    
    def _generate_response(self, context_docs: pd.DataFrame, query: str, use_fallback: bool = True) -> str:
        """Generate response using Amazon Bedrock Claude model."""
        logger.info("Generating response with Bedrock Claude")

        # Build context from retrieved documents
        context_chunks = []
        for i, row in context_docs.iterrows():
            doc_text = row["text"]
            source = row["metadata"].get("source", "Unknown source")
            context_chunks.append(f"Document {i+1} from {source}:\n{doc_text}")

        context = "\n\n---\n\n".join(context_chunks)

        # Create prompt for Claude
        prompt = (
            f"You are an expert assistant that provides accurate answers based on provided documentation.\n\n"
            f"Question: {query}\n\n"
            f"Provided Information:\n{context}\n\n"
            f"Based on the provided information, provide a comprehensive and well-reasoned answer. "
            f"Only use the provided information, do not add external knowledge."
        )

        try:
            # Get generation model from env
            model_id = os.getenv("RAG_GENERATION_MODEL", "anthropic.claude-3-sonnet-20240229-v1:0")

            payload = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 1000,
                "temperature": 0.1,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            }

            response = self.bedrock.invoke_model(
                modelId=model_id,
                body=json.dumps(payload),
                contentType="application/json",
                accept="application/json",
            )

            response_body = json.loads(response["body"].read())
            answer = response_body["content"][0]["text"].strip()

            return answer

        except Exception as e:
            logger.error(f"Error generating response: {str(e)}")
            logger.error(traceback.format_exc())
            sources_text = "\n".join([f"- {row['metadata'].get('source', 'Unknown')}" for _, row in context_docs.iterrows()])
            return (
                f"I found relevant information but couldn't generate a complete response. "
                f"Here are the sources:\n{sources_text}"
            )
        
    def test_embedding(self, text="hello world"):
        emb = self._embed_text(text)
        print("Embedding length:", len(emb))
        return emb[:10]  # preview


def main():
    """Main function with document upload and question answering capabilities."""
    parser = argparse.ArgumentParser(description="Complete RAG System with Document Processing")
    
    # Operation mode
    parser.add_argument("--mode", "-m", choices=["upload", "query", "both"], default="both",
                       help="Operation mode: upload documents, query only, or both")
    
    # Document upload arguments
    parser.add_argument("--upload", "-f", type=str, action="append",
                       help="Path to document(s) to upload (can be used multiple times)")
    parser.add_argument("--upload-dir", "-d", type=str,
                       help="Directory containing documents to upload")
    
    # Query arguments
    parser.add_argument("--query", "-q", type=str,
                       help="Question to ask")
    parser.add_argument("--top-k", "-k", type=int, default=3,
                       help="Number of documents to retrieve")
    
    # Model arguments
    parser.add_argument(
        "--embedding-model", "-e",
        type=str,
        help="Embedding model ID to use (overrides env var RAG_EMBEDDING_MODEL)",
    )
    parser.add_argument(
        "--generation-model", "-g",
        type=str,
        help="Generation model ID to use (overrides env var RAG_GENERATION_MODEL)",
    )
    parser.add_argument(
        "--region", "-r",
        type=str,
        default=os.getenv("AWS_REGION"),
        help="AWS region for Bedrock (overrides env var AWS_REGION)",
    )
    
    # Couchbase arguments
    parser.add_argument("--capella-username", "-u", required=True,
                       help="Couchbase Capella username")
    parser.add_argument("--capella-password", "-p", required=True,
                       help="Couchbase Capella password")
    parser.add_argument("--connection-string", "-s", required=True,
                       help="Couchbase Capella connection string")
    parser.add_argument("--bucket", "-b", default="pdf_vectors",
                       help="Couchbase bucket name")
    parser.add_argument("--scope", "-S", default="_default",
                       help="Couchbase scope name")
    parser.add_argument("--collection", "-c", default="chunks",
                       help="Couchbase collection name")
    
    # Processing arguments
    parser.add_argument("--chunk-size", type=int, default=1000,
                       help="Size of text chunks")
    parser.add_argument("--chunk-overlap", type=int, default=200,
                       help="Overlap between chunks")
    parser.add_argument("--show-sources", action="store_true",
                       help="Show source documents in output")
    
    args = parser.parse_args()
    
    try:
        # Initialize the complete RAG system
        rag_system = CompleteCapellaRAG(
            capella_connection_string=args.connection_string,
            capella_username=args.capella_username,
            capella_password=args.capella_password,
            bucket_name=args.bucket,
            scope_name=args.scope,
            collection_name=args.collection,
            embedding_model=args.embedding_model,
            generation_model=args.generation_model,
            region=args.region,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap
        )
        
        # Handle document upload
        if args.mode in ["upload", "both"]:
            uploaded_files = []
            
            # Upload individual files
            if args.upload:
                for file_path in args.upload:
                    if rag_system.upload_document(file_path):
                        uploaded_files.append(file_path)
                        print(f"✓ Successfully uploaded: {file_path}")
                    else:
                        print(f"✗ Failed to upload: {file_path}")
            
            # Upload files from directory
            if args.upload_dir:
                upload_dir = Path(args.upload_dir)
                if upload_dir.exists() and upload_dir.is_dir():
                    supported_extensions = {'.pdf', '.docx', '.txt'}
                    for file_path in upload_dir.iterdir():
                        if file_path.suffix.lower() in supported_extensions:
                            if rag_system.upload_document(str(file_path)):
                                uploaded_files.append(str(file_path))
                                print(f"✓ Successfully uploaded: {file_path.name}")
                            else:
                                print(f"✗ Failed to upload: {file_path.name}")
                else:
                    print(f"Directory not found: {args.upload_dir}")
            
            if uploaded_files:
                print(f"\nSuccessfully uploaded {len(uploaded_files)} documents.")
            elif args.mode == "upload":
                print("No documents were uploaded.")
                return
        
        # Handle queries
        if args.mode in ["query", "both"]:
            if not args.query:
                if args.mode == "query":
                    print("Please provide a query using --query/-q")
                    return
                else:
                    # Interactive mode
                    print("\nRAG System ready! Enter your questions (type 'quit' to exit):")
                    while True:
                        try:
                            query = input("\nQuestion: ").strip()
                            if query.lower() in ['quit', 'exit', 'q']:
                                break
                            if not query:
                                continue
                                
                            print("Searching...")
                            answer = rag_system.answer_question(
                                query, 
                                top_k=args.top_k, 
                                use_fallback=args.use_fallback
                            )
                            
                            print("\n" + "=" * 80)
                            print(f"Answer: {answer}")
                            print("=" * 80)
                            
                            if args.show_sources:
                                retrieved_docs = rag_system.retrieve(query, args.top_k)
                                if not retrieved_docs.empty:
                                    print("\nSources:")
                                    print("-" * 40)
                                    for i, row in retrieved_docs.iterrows():
                                        print(f"[{i+1}] {row['metadata'].get('source', 'Unknown')}")
                                        print(f"Similarity: {row['similarity']:.4f}")
                                        print("-" * 40)
                        except KeyboardInterrupt:
                            break
                        except Exception as e:
                            print(f"Error: {str(e)}")
            else:
                # Single query mode
                print("Searching...")
                answer = rag_system.answer_question(
                    args.query, 
                    top_k=args.top_k 
                )
                
                print("\n" + "=" * 80)
                print(f"Query: {args.query}")
                print("=" * 80)
                print(f"Answer: {answer}")
                print("=" * 80)
                
                if args.show_sources:
                    retrieved_docs = rag_system.retrieve(args.query, args.top_k)
                    if not retrieved_docs.empty:
                        print("\nSources:")
                        print("-" * 40)
                        for i, row in retrieved_docs.iterrows():
                            print(f"[{i+1}] {row['metadata'].get('source', 'Unknown')}")
                            print(f"Similarity: {row['similarity']:.4f}")
                            print(f"Text preview: {row['text'][:200]}...")
                            print("-" * 40)
                            
    except Exception as e:
        logger.error(f"Error: {str(e)}")
        logger.error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()


# def generate_answer_with_claude(context: str, question: str) -> str:
#     messages = [
#         {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{question}"}
#     ]
#     payload = {
#         "anthropic_version": "bedrock-2023-05-31",
#         "messages": messages,
#         "max_tokens": 500
#     }
#     response = bedrock_runtime.invoke_model(
#         modelId="anthropic.claude-3-sonnet-20240229-v1:0",
#         body=json.dumps(payload),
#         contentType="application/json"
#     )
#     output = json.loads(response["body"].read())
#     return output["content"][0]["text"]
