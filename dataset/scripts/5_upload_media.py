"""T09: đẩy media lên MinIO (bucket posts-media), khóa object = tên file. KHÔNG xóa media gốc.

Adapter ghép --media-uri-prefix s3://posts-media/ với TÊN file (adapter/post_event.py), nên khóa phải
đúng tên file; data/media phẳng, không trùng tên. Chạy lại an toàn: object đã có cùng kích thước thì bỏ qua,
lỗi giữa chừng thì chạy lại để tiếp tục.

Đọc cùng biến môi trường với Spark S3A: VIETREGGUARD_MINIO_ENDPOINT, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY.
Chạy từ thư mục data_claw/:
    python scripts/5_upload_media.py data/media
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

BUCKET = "posts-media"

src = Path(sys.argv[1])
files = sorted(p for p in src.iterdir() if p.is_file())
if any(p.is_dir() for p in src.iterdir()):
    print(f"cảnh báo: bỏ qua thư mục con trong {src}, adapter chỉ dùng tên file")

client = boto3.client(
    "s3", endpoint_url=os.environ["VIETREGGUARD_MINIO_ENDPOINT"], region_name=os.environ.get("AWS_REGION") or "us-east-1",
    config=Config(s3={"addressing_style": "path"}, retries={"mode": "standard", "total_max_attempts": 5}),
)
try:
    client.head_bucket(Bucket=BUCKET)
except ClientError as exc:
    if exc.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
        raise
    client.create_bucket(Bucket=BUCKET)

existing = {
    obj["Key"]: obj["Size"]
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=BUCKET)
    for obj in page.get("Contents", [])
}
todo = [p for p in files if existing.get(p.name) != p.stat().st_size]


def upload(path):
    client.upload_file(str(path), BUCKET, path.name)
    return path.stat().st_size


with ThreadPoolExecutor(8) as pool:
    sent = sum(pool.map(upload, todo))
print(f"{src}: {len(files)} file, đã có {len(files) - len(todo)}, vừa đẩy {len(todo)} ({sent / 2**30:.2f} GiB) -> s3://{BUCKET}/")
