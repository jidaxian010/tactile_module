#!/usr/bin/env python3
"""
Script to upload the data folder to Hugging Face.
"""

from huggingface_hub import HfApi
import os

repo_id = "jaelynliu/tactile_module_data"

print(f"Uploading to {repo_id}...")
print("This may take a while for large files...")

api = HfApi()

try:
    # Try to create the repository if it doesn't exist
    try:
        api.repo_info(repo_id=repo_id, repo_type="dataset")
        print(f"Repository {repo_id} already exists.")
    except Exception:
        print(f"Creating repository {repo_id}...")
        api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
        print(f"Repository {repo_id} created.")
    
    # Upload the folder
    api.upload_folder(
        folder_path=".",
        repo_id=repo_id,
        repo_type="dataset",
        ignore_patterns=[
            ".git",
            "__pycache__",
            "*.pyc",
            ".gitignore",
            "upload_to_hf.py"
        ]
    )
    print(f"\n✅ Successfully uploaded to https://huggingface.co/datasets/{repo_id}")
except Exception as e:
    print(f"\n❌ Error: {e}")
    print("\nMake sure:")
    print(f"1. The repository {repo_id} exists at https://huggingface.co/datasets/{repo_id}")
    print("2. Your token has write permissions")
    print("3. You're logged in: run 'huggingface-cli login' or 'hf login'")
