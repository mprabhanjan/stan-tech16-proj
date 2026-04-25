"""
Google Drive uploader tool.

Moves an existing Google Doc into a specified Drive folder.
Reuses the same OAuth2 helper from gdocs_tool so a single token covers both APIs.
"""
from __future__ import annotations

from typing import Type

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from .gdocs_tool import get_google_credentials


class DriveUploaderInput(BaseModel):
    doc_id: str = Field(description="Google Doc ID to move")
    folder_id: str = Field(description="Google Drive folder ID (destination)")
    credentials_path: str = Field(description="Absolute path to OAuth2 credentials JSON")


class GoogleDriveUploaderTool(BaseTool):
    name: str = "google_drive_uploader"
    description: str = (
        "Moves a Google Doc into a specific Google Drive folder. "
        "Provide the doc_id, the destination folder_id, and the credentials path. "
        "Returns a confirmation string with the shareable link."
    )
    args_schema: Type[BaseModel] = DriveUploaderInput

    def _run(self, doc_id: str, folder_id: str, credentials_path: str) -> str:
        from googleapiclient.discovery import build

        creds = get_google_credentials(credentials_path)
        drive = build("drive", "v3", credentials=creds)

        # Retrieve current parents so we can remove them after adding the new one
        file_meta = drive.files().get(fileId=doc_id, fields="parents").execute()
        previous_parents = ",".join(file_meta.get("parents", []))

        drive.files().update(
            fileId=doc_id,
            addParents=folder_id,
            removeParents=previous_parents,
            fields="id, parents",
        ).execute()

        shareable_url = (
            f"https://docs.google.com/document/d/{doc_id}/edit?usp=sharing"
        )
        return (
            f"Document successfully moved to Drive folder '{folder_id}'.\n"
            f"Shareable URL: {shareable_url}"
        )
