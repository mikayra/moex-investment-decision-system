from __future__ import annotations

import io
import json
from typing import Any

from minio import Minio

from app.config import get_settings


def get_minio_client() -> Minio:
    settings = get_settings()
    client = Minio(
        settings.minio_endpoint,
        access_key=settings.minio_access_key,
        secret_key=settings.minio_secret_key,
        secure=settings.minio_secure,
    )
    for bucket in (settings.minio_bucket_raw, settings.minio_bucket_models):
        if not client.bucket_exists(bucket):
            client.make_bucket(bucket)
    return client


def put_json(bucket: str, object_name: str, payload: Any) -> None:
    client = get_minio_client()
    raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    client.put_object(
        bucket_name=bucket,
        object_name=object_name,
        data=io.BytesIO(raw),
        length=len(raw),
        content_type="application/json",
    )


def get_json(bucket: str, object_name: str) -> Any:
    client = get_minio_client()
    response = client.get_object(bucket, object_name)
    try:
        return json.loads(response.read().decode("utf-8"))
    finally:
        response.close()
        response.release_conn()

