"""
Pipeline input validation and configuration loading.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import BaseModel, field_validator, model_validator


SUPPORTED_EXTENSIONS = {".mp4", ".m4a"}


class PipelineConfig(BaseModel):
    media_file_path: str
    meeting_date: str
    google_drive_folder_id: str
    oauth2_credentials_path: str

    @field_validator("media_file_path")
    @classmethod
    def validate_media_file(cls, v: str) -> str:
        path = Path(v)
        if not path.exists():
            raise ValueError(f"Media file not found: {v}")
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported media type '{path.suffix}'. "
                f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
            )
        return str(path.resolve())

    @field_validator("meeting_date")
    @classmethod
    def validate_date(cls, v: str) -> str:
        import re
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", v):
            raise ValueError(
                f"meeting_date must be YYYY-MM-DD format, got: {v}"
            )
        return v

    @field_validator("oauth2_credentials_path")
    @classmethod
    def validate_credentials(cls, v: str) -> str:
        path = Path(v)
        if not path.exists():
            raise ValueError(f"OAuth2 credentials file not found: {v}")
        if path.suffix.lower() != ".json":
            raise ValueError("credentials file must be a .json file")
        return str(path.resolve())

    @field_validator("google_drive_folder_id")
    @classmethod
    def validate_folder_id(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("google_drive_folder_id cannot be empty")
        return v.strip()


def load_config(input_json_path: str) -> PipelineConfig:
    """Load and validate the pipeline input JSON file."""
    path = Path(input_json_path)
    if not path.exists():
        raise FileNotFoundError(f"Input JSON file not found: {input_json_path}")

    with open(path) as f:
        data = json.load(f)

    required_keys = {
        "media_file_path",
        "meeting_date",
        "google_drive_folder_id",
        "oauth2_credentials_path",
    }
    missing = required_keys - set(data.keys())
    if missing:
        raise ValueError(f"Missing required keys in input JSON: {missing}")

    return PipelineConfig(**data)
