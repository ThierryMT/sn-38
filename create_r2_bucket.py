#!/usr/bin/env python3
"""Create R2 bucket for miner with UID 184"""
import boto3
import os
import sys
from botocore.config import Config
from pathlib import Path

# Load environment variables from .env file if it exists
try:
    from dotenv import load_dotenv
    env_file = Path(__file__).parent / ".env"
    if env_file.exists():
        load_dotenv(env_file)
    else:
        load_dotenv()  # Try to load from current directory
except ImportError:
    # Fallback: manual .env parsing
    env_file = Path(__file__).parent / ".env"
    if env_file.exists():
        with open(env_file) as f:
            for line in f:
                line = line.strip()
                if line and "=" in line and not line.startswith("#"):
                    key, value = line.split("=", 1)
                    os.environ[key.strip()] = value.strip().strip('"').strip("'")

bucket_name = "llama-4b-ws-4-184"
r2_account_id = os.getenv("R2_ACCOUNT_ID")
r2_write_key = os.getenv("R2_WRITE_ACCESS_KEY_ID")
r2_write_secret = os.getenv("R2_WRITE_SECRET_ACCESS_KEY")

print("="*80)
print("R2 BUCKET CREATION")
print("="*80)
print()
print(f"BUCKET NAME: {bucket_name}")
print(f"FORMAT: {{global_model_name}}-{{uid:03d}}")
print(f"        llama-4b-ws-4-184")
print()

if not all([r2_account_id, r2_write_key, r2_write_secret]):
    print("❌ Missing R2 credentials. Cannot create bucket.")
    print()
    print("Required environment variables:")
    print("  - R2_ACCOUNT_ID")
    print("  - R2_WRITE_ACCESS_KEY_ID")
    print("  - R2_WRITE_SECRET_ACCESS_KEY")
    print()
    print("Please set these in your .env file or environment.")
    sys.exit(1)

print("Connecting to R2...")
print(f"  Account ID: {r2_account_id[:10]}...")
print()

try:
    r2_client = boto3.client(
        "s3",
        endpoint_url=f"https://{r2_account_id}.r2.cloudflarestorage.com",
        aws_access_key_id=r2_write_key,
        aws_secret_access_key=r2_write_secret,
        region_name="auto",
        config=Config(
            retries={"max_attempts": 10, "mode": "adaptive"},
            connect_timeout=30,
            read_timeout=120,
            max_pool_connections=50,
        ),
    )
    
    # Check if bucket already exists
    try:
        r2_client.head_bucket(Bucket=bucket_name)
        print(f"✅ Bucket '{bucket_name}' already exists")
        print()
        print("Bucket is ready to use!")
    except Exception as e:
        # Bucket doesn't exist, create it
        try:
            print(f"Creating bucket '{bucket_name}'...")
            r2_client.create_bucket(Bucket=bucket_name)
            print(f"✅ Successfully created bucket: {bucket_name}")
            print()
            print("Bucket is ready to use!")
        except Exception as create_error:
            print(f"❌ Failed to create bucket: {create_error}")
            raise

except Exception as e:
    print(f"❌ Error: {e}")
    sys.exit(1)

print()
print("="*80)

