from dotenv import load_dotenv
import boto3
import json

# Load env vars from .env
load_dotenv()

# Confirm boto3 sees credentials
session = boto3.session.Session()
print("Region:", session.region_name)
print("Credentials:", session.get_credentials().get_frozen_credentials())

# Create Bedrock client
bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")

# Pick a simple embedding test
model_id = "amazon.titan-embed-text-v2:0"
payload = {"inputText": "Hello Bedrock!"}

try:
    response = bedrock.invoke_model(
        modelId=model_id,
        body=json.dumps(payload),
        contentType="application/json",
        accept="application/json"
    )
    response_body = json.loads(response["body"].read())
    embedding = response_body["embedding"]
    print(f"✅ Bedrock is working. Embedding length: {len(embedding)}")
except Exception as e:
    print("❌ Bedrock call failed:", e)
