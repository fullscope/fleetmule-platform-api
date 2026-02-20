from datetime import datetime
from typing import Optional

import boto3
import structlog
from botocore.exceptions import NoCredentialsError

from src.settings import get_settings

settings = get_settings()
logger = structlog.get_logger()


class S3Service:
    def __init__(self):
        self.s3_client = boto3.client(
            "s3",
            aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
            aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY,
            region_name=settings.AWS_REGION,
        )
        self.bucket_name = settings.AWS_S3_BUCKET_NAME
        self._ensure_bucket()
        logger.info(
            "service_s3_ready",
            bucket_name=self.bucket_name,
            region_name=settings.AWS_REGION,
        )

    def _ensure_bucket(self):
        try:
            self.s3_client.head_bucket(Bucket=self.bucket_name)
        except self.s3_client.exceptions.ClientError as e:
            error_code = e.response["Error"]["Code"]
            if error_code == "404":
                logger.info("service_s3_creating_bucket")
                self.s3_client.create_bucket(
                    Bucket=self.bucket_name,
                    CreateBucketConfiguration={
                        "LocationConstraint": settings.AWS_REGION
                    },
                )

    def generate_presigned_url(
        self,
        object_name: str,
        content_type: str,
        expiration: int = 3600,
        file_type: str = "document",
    ) -> Optional[dict]:
        """Generate a presigned URL to share an S3 object."""
        try:
            response = self.s3_client.generate_presigned_post(
                self.bucket_name,
                object_name,
                Fields={"Content-Type": content_type},
                Conditions=[
                    {"Content-Type": content_type},
                    ["content-length-range", 0, 10485760],  # 10MB limit
                ],
                ExpiresIn=expiration,
            )
            return response
        except Exception as e:
            print(f"Error generating presigned URL: {e}")
            return None

    def get_presigned_download_url(
        self, object_name: str, expiration: int = 3600
    ) -> Optional[str]:
        """Generate a presigned URL to download an S3 object."""
        try:
            response = self.s3_client.generate_presigned_url(
                "get_object",
                Params={"Bucket": self.bucket_name, "Key": object_name},
                ExpiresIn=expiration,
            )
            return response
        except Exception as e:
            print(f"Error generating presigned download URL: {e}")
            return None

    def upload_file(self, file_content: bytes, object_name: str, content_type: str):
        """Upload a file to an S3 bucket."""
        try:
            self.s3_client.put_object(
                Body=file_content,
                Bucket=self.bucket_name,
                Key=object_name,
                ContentType=content_type,
            )
            return True
        except NoCredentialsError:
            print("Credentials not available")
            return False
        except Exception as e:
            print(f"Error uploading file: {e}")
            return False


_s3_service_instance: Optional[S3Service] = None


def get_s3_service() -> S3Service:
    global _s3_service_instance
    if _s3_service_instance is None:
        _s3_service_instance = S3Service()
    return _s3_service_instance
