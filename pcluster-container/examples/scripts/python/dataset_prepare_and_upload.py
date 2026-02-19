"""
Dataset Preparation Script for WikiText-2

This script downloads the WikiText-2 dataset from Hugging Face and prepares it
for distributed training on AWS ParallelCluster. The dataset is saved locally
and instructions are provided for uploading to S3.

Usage:
    export S3_BUCKET_NAME=your-bucket-name
    export AWS_REGION=us-east-1
    python dataset_prepare_and_upload.py
"""

import os
import sys
from datasets import load_dataset


def prepare_wikitext(output_dir="./wikitext-2-prepared"):
    """
    Download and prepare WikiText-2 dataset.

    Args:
        output_dir: Directory path where the dataset will be saved.

    Returns:
        str: Path to the saved dataset directory.

    Raises:
        RuntimeError: If dataset download or save operation fails.
    """
    print("📥 Downloading WikiText-2...")

    try:
        dataset = load_dataset("wikitext", "wikitext-2-raw-v1")
    except Exception as e:
        raise RuntimeError(f"Failed to download WikiText-2 dataset: {e}") from e

    try:
        os.makedirs(output_dir, exist_ok=True)
        dataset.save_to_disk(output_dir)
    except Exception as e:
        raise RuntimeError(f"Failed to save dataset to {output_dir}: {e}") from e

    print(f"✅ Dataset saved to {output_dir}")
    print(f"📊 Train samples: {len(dataset['train'])}")
    print(f"📊 Validation samples: {len(dataset['validation'])}")
    print(f"📊 Test samples: {len(dataset['test'])}")

    return output_dir


if __name__ == "__main__":
    try:
        # 데이터셋 준비
        wikitext_dir = prepare_wikitext()
    except RuntimeError as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

    # 환경 변수에서 S3 정보 가져오기
    s3_bucket = os.environ.get('S3_BUCKET_NAME')
    aws_region = os.environ.get('AWS_REGION', 'us-east-1')

    if s3_bucket:
        s3_path = f"s3://{s3_bucket}/data/wikitext-2/"

        print(f"\n📤 To upload to S3, run the following command:")
        print(f"\naws s3 sync {wikitext_dir} {s3_path} --region {aws_region}")
    else:
        print("\n⚠️  S3_BUCKET_NAME environment variable not set.")
        print("Set it with: export S3_BUCKET_NAME=your-bucket-name")
        print(f"\nThen run:")
        print(f"aws s3 sync {wikitext_dir} s3://YOUR-BUCKET/data/wikitext-2/ --region us-east-1")