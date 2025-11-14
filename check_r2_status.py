#!/usr/bin/env python3
"""Check R2 bucket upload status"""
import os
import boto3
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv()

bucket = "llama-4b-ws-4-184"

r2 = boto3.client(
    "s3",
    endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
    aws_access_key_id=os.environ["R2_WRITE_ACCESS_KEY_ID"],
    aws_secret_access_key=os.environ["R2_WRITE_SECRET_ACCESS_KEY"],
    region_name="auto",
)

print("=" * 80)
print("R2 BUCKET UPLOAD STATUS")
print("=" * 80)
print(f"Bucket: {bucket}")
print(f"Current Time: {datetime.now(timezone.utc)}")
print()

# List all objects
print("📁 Files in R2 bucket:")
print()

paginator = r2.get_paginator("list_objects_v2")
all_objects = []
for page in paginator.paginate(Bucket=bucket):
    if "Contents" in page:
        all_objects.extend(page["Contents"])

# Group by epoch
epochs = {}
root_files = []

for obj in all_objects:
    key = obj["Key"]
    if key.startswith("epoch-"):
        epoch_num = key.split("/")[0].replace("epoch-", "")
        if epoch_num not in epochs:
            epochs[epoch_num] = []
        epochs[epoch_num].append(obj)
    else:
        root_files.append(obj)

# Sort epochs
sorted_epochs = sorted(epochs.keys(), key=int, reverse=True)

# Show latest epoch first
if sorted_epochs:
    latest_epoch = sorted_epochs[0]
    print(f"🔄 Latest Epoch: {latest_epoch}")
    print()
    
    latest_files = epochs[latest_epoch]
    latest_files.sort(key=lambda x: x["LastModified"], reverse=True)
    
    for obj in latest_files:
        key = obj["Key"]
        size_mb = obj["Size"] / (1024 * 1024)
        modified = obj["LastModified"]
        age_seconds = (datetime.now(timezone.utc) - modified.replace(tzinfo=timezone.utc)).total_seconds()
        age_minutes = age_seconds / 60
        
        status = "✅" if age_minutes < 40 else "⚠️"
        print(f"  {status} {key}")
        print(f"     Size: {size_mb:.2f} MB | Modified: {modified} | Age: {age_minutes:.1f} minutes")
        
        # Check if gradients.pt exists
        if "gradients.pt" in key:
            print(f"     ⭐ CRITICAL FILE: gradients.pt")
    print()

# Check for gradients.pt in root
print("📊 Root Level Files:")
if root_files:
    for obj in root_files:
        key = obj["Key"]
        if key in ["gradients.pt", "config.json", "model.safetensors"]:
            size_mb = obj["Size"] / (1024 * 1024)
            modified = obj["LastModified"]
            age_seconds = (datetime.now(timezone.utc) - modified.replace(tzinfo=timezone.utc)).total_seconds()
            age_minutes = age_seconds / 60
            status = "✅" if age_minutes < 40 else "⚠️"
            print(f"  {status} {key} ({size_mb:.2f} MB, {age_minutes:.1f} min ago)")
else:
    print("  (No root level files)")

print()

# Check for stuck multipart uploads
print("🔍 Checking for stuck multipart uploads...")
try:
    resp = r2.list_multipart_uploads(Bucket=bucket)
    uploads = resp.get("Uploads", [])
    if uploads:
        print(f"  ⚠️  Found {len(uploads)} stuck multipart upload(s):")
        for u in uploads:
            print(f"     - {u['Key']} (Initiated: {u.get('Initiated', 'Unknown')})")
    else:
        print("  ✅ No stuck multipart uploads")
except Exception as e:
    print(f"  ❌ Error checking multipart uploads: {e}")

print()
print("=" * 80)

