#!/usr/bin/env python3
"""
Abort stuck multipart uploads in R2 bucket.
This script safely aborts incomplete multipart uploads that are stuck.
"""
import os
import time
import sys
from pathlib import Path

import boto3
from dotenv import load_dotenv

# Load environment variables from .env file
try:
    env_file = Path(__file__).parent / ".env"
    if env_file.exists():
        load_dotenv(env_file)
    else:
        load_dotenv()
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

# Bucket name for UID 184
BUCKET_NAME = "llama-4b-ws-4-184"

# Get R2 credentials
r2_account_id = os.getenv("R2_ACCOUNT_ID")
r2_write_key = os.getenv("R2_WRITE_ACCESS_KEY_ID")
r2_write_secret = os.getenv("R2_WRITE_SECRET_ACCESS_KEY")

print("=" * 80)
print("ABORT STUCK MULTIPART UPLOADS")
print("=" * 80)
print()
print(f"BUCKET: {BUCKET_NAME}")
print()

# Validate credentials
if not all([r2_account_id, r2_write_key, r2_write_secret]):
    print("❌ Missing R2 credentials!")
    print()
    print("Required environment variables:")
    print("  - R2_ACCOUNT_ID")
    print("  - R2_WRITE_ACCESS_KEY_ID")
    print("  - R2_WRITE_SECRET_ACCESS_KEY")
    print()
    print("Please set these in your .env file or environment.")
    sys.exit(1)

print(f"Connecting to R2...")
print(f"  Account ID: {r2_account_id[:10]}...")
print()

# Create R2 client
try:
    r2 = boto3.client(
        "s3",
        endpoint_url=f"https://{r2_account_id}.r2.cloudflarestorage.com",
        aws_access_key_id=r2_write_key,
        aws_secret_access_key=r2_write_secret,
        region_name="auto",
    )
    print("✅ Connected to R2")
    print()
except Exception as e:
    print(f"❌ Failed to connect to R2: {e}")
    sys.exit(1)


def abort_all_multipart(bucket):
    """Abort all ongoing multipart uploads in the bucket."""
    print("=" * 80)
    print("SCANNING FOR STUCK MULTIPART UPLOADS")
    print("=" * 80)
    print()
    
    total_aborted = 0
    
    try:
        while True:
            resp = r2.list_multipart_uploads(Bucket=bucket)
            uploads = resp.get("Uploads", [])
            
            if not uploads:
                break
            
            print(f"Found {len(uploads)} stuck multipart upload(s):")
            print()
            
            for u in uploads:
                key = u["Key"]
                upload_id = u["UploadId"]
                initiated = u.get("Initiated", "Unknown")
                
                print(f"  📁 Key: {key}")
                print(f"     Upload ID: {upload_id[:20]}...")
                print(f"     Initiated: {initiated}")
                print()
                
                try:
                    r2.abort_multipart_upload(
                        Bucket=bucket, Key=key, UploadId=upload_id
                    )
                    print(f"  ✅ Aborted: {key}")
                    total_aborted += 1
                except Exception as e:
                    print(f"  ❌ Failed to abort {key}: {e}")
                print()
            
            # Small delay to let R2 finalize the aborts
            time.sleep(0.5)
        
        if total_aborted == 0:
            print("✅ No stuck multipart uploads found!")
        else:
            print("=" * 80)
            print(f"✅ SUCCESS: Aborted {total_aborted} stuck multipart upload(s)")
            print("=" * 80)
        
    except Exception as e:
        print(f"❌ Error listing/aborting multipart uploads: {e}")
        sys.exit(1)


# Execute
if __name__ == "__main__":
    try:
        abort_all_multipart(BUCKET_NAME)
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {e}")
        sys.exit(1)

