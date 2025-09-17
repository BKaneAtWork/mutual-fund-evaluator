from dotenv import load_dotenv
import boto3
import json
import os

# Load env vars from .env
load_dotenv()

# Create Bedrock client
bedrock = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_DEFAULT_REGION", "us-east-1"))

# Confirm boto3 sees credentials
session = boto3.session.Session()
print("Region:", session.region_name)
print("Credentials:", session.get_credentials().get_frozen_credentials())

# Use env vars if set, otherwise defaults
#embedding_model_id = os.getenv("RAG_EMBEDDING_MODEL", "amazon.titan-embed-text-v2:0")
#generation_model_id = os.getenv("RAG_GENERATION_MODEL", "amazon.nova-pro-v1:0")
embedding_model_id = "amazon.titan-embed-text-v2:0"
#generation_model_id = "amazon.nova-pro-v1:0"
generation_model_id = "anthropic.claude-3-haiku-20240307-v1:0"


def test_embedding():
    print(f"\n🔹 Testing embeddings with {embedding_model_id}")
    payload = {"inputText": "Hello from Bedrock Nova test"}
    try:
        response = bedrock.invoke_model(
            modelId=embedding_model_id,
            body=json.dumps(payload),
            contentType="application/json",
            accept="application/json"
        )
        body = json.loads(response["body"].read())
        embedding = body["embedding"]
        print(f"✅ Embedding returned, length = {len(embedding)}")
    except Exception as e:
        print(f"❌ Embedding test failed: {e}")


def test_generation():
    print(f"\n🔹 Testing generation with {generation_model_id}")
    prompt = "Explain the difference between embeddings and large language model reasoning in simple terms."
    payload = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 300,
        "temperature": 0.3,
        "messages": [
            {"role": "user", "content": prompt}
        ]
    }
    try:
        response = bedrock.invoke_model(
            modelId=generation_model_id,
            body=json.dumps(payload),
            contentType="application/json",
            accept="application/json"
        )
        body = json.loads(response["body"].read())
        answer = body["content"][0]["text"]
        print("✅ Generation returned:\n")
        print(answer)
    except Exception as e:
        print(f"❌ Generation test failed: {e}")


if __name__ == "__main__":
    test_embedding()
    test_generation()
