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
            # aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
            # aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY,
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
        self._configure_cors()

    def _configure_cors(self):
        """Ensure the bucket allows cross-origin GET/HEAD from the browser."""
        try:
            self.s3_client.put_bucket_cors(
                Bucket=self.bucket_name,
                CORSConfiguration={
                    "CORSRules": [
                        {
                            "AllowedOrigins": ["*"],
                            "AllowedMethods": ["GET", "HEAD"],
                            "AllowedHeaders": ["*"],
                            "ExposeHeaders": ["ETag", "Content-Disposition"],
                            "MaxAgeSeconds": 3600,
                        }
                    ]
                },
            )
        except Exception as e:
            logger.warning("s3_cors_config_failed", error=str(e))

    def generate_presigned_url(
        self,
        object_name: str,
        content_type: str,
        expiration: int = 3600,
        file_type: str = "document",
    ) -> dict | None:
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
        self,
        object_name: str,
        expiration: int = 3600,
        filename: str | None = None,
        content_type: str | None = None,
        disposition: str = "attachment",
    ) -> str | None:
        """Generate a presigned URL to download an S3 object."""
        try:
            params: dict = {"Bucket": self.bucket_name, "Key": object_name}
            if disposition == "inline":
                if filename:
                    params["ResponseContentDisposition"] = (
                        f'inline; filename="{filename}"'
                    )
                else:
                    params["ResponseContentDisposition"] = "inline"
                if content_type:
                    params["ResponseContentType"] = content_type
            else:
                if filename:
                    params["ResponseContentDisposition"] = (
                        f'attachment; filename="{filename}"'
                    )
            response = self.s3_client.generate_presigned_url(
                "get_object",
                Params=params,
                ExpiresIn=expiration,
            )
            return response
        except Exception as e:
            logger.error("s3_presigned_download_url_failed", error=str(e))
            return None

    def object_exists(self, object_name: str) -> bool:
        """Check if an object exists in the S3 bucket."""
        try:
            self.s3_client.head_object(Bucket=self.bucket_name, Key=object_name)
            return True
        except self.s3_client.exceptions.ClientError as e:
            if e.response["Error"]["Code"] in ("404", "403"):
                return False
            raise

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

    def download_file(self, object_name: str) -> bytes:
        """Download a file from S3 and return its contents as bytes."""
        response = self.s3_client.get_object(Bucket=self.bucket_name, Key=object_name)
        return response["Body"].read()

    async def download_object(self, object_name: str) -> bytes | None:
        """Download an object from S3 and return its body bytes."""
        try:
            response = self.s3_client.get_object(
                Bucket=self.bucket_name,
                Key=object_name,
            )
            return response["Body"].read()
        except Exception as e:
            logger.error("s3_download_failed", object_name=object_name, error=str(e))
            return None


_s3_service_instance: S3Service | None = None


def get_s3_service() -> S3Service:
    global _s3_service_instance
    if _s3_service_instance is None:
        _s3_service_instance = S3Service()
    return _s3_service_instance
