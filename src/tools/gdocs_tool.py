"""
Google Docs creator tool.

Parses the secretary agent's markdown output and produces a formatted Google Doc.
Handles OAuth2 for both local Jupyter and Google Colab environments.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Type

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

SCOPES = [
    "https://www.googleapis.com/auth/documents",
    "https://www.googleapis.com/auth/drive",
]


# ── Auth ───────────────────────────────────────────────────────────────────────

def _is_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def get_google_credentials(credentials_path: str):
    """Return valid OAuth2 credentials for both Colab and local environments."""
    if _is_colab():
        from google.colab import auth
        auth.authenticate_user()
        from google.auth import default
        creds, _ = default(scopes=SCOPES)
        return creds

    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    from google_auth_oauthlib.flow import InstalledAppFlow

    token_path = Path(credentials_path).parent / "token.json"
    creds = None

    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(credentials_path, SCOPES)
            creds = flow.run_local_server(port=0)
        with open(token_path, "w") as fh:
            fh.write(creds.to_json())

    return creds


# ── Tool ───────────────────────────────────────────────────────────────────────

class DocsCreatorInput(BaseModel):
    minutes_content: str = Field(
        description="Structured meeting minutes text (markdown with ## section headings)"
    )
    meeting_date: str = Field(description="Meeting date string, e.g. 2024-04-15")
    credentials_path: str = Field(description="Absolute path to OAuth2 credentials JSON")
    transcript: str = Field(
        default="",
        description=(
            "Full verbatim transcript to append as an appendix. "
            "Pass an empty string to omit the appendix."
        ),
    )


class GoogleDocsCreatorTool(BaseTool):
    name: str = "google_docs_creator"
    description: str = (
        "Creates a formatted Google Document from structured meeting minutes. "
        "Parses markdown section headings (## Heading) and applies Google Docs "
        "HEADING_1 / HEADING_2 styles. Appends the full transcript as an appendix "
        "when the transcript argument is provided. "
        "Returns a JSON string with doc_id, doc_url, and title."
    )
    args_schema: Type[BaseModel] = DocsCreatorInput

    def _run(
        self,
        minutes_content: str,
        meeting_date: str,
        credentials_path: str,
        transcript: str = "",
    ) -> str:
        from googleapiclient.discovery import build

        title = f"Meeting Minutes \u2014 {meeting_date}"
        creds = get_google_credentials(credentials_path)
        docs_service = build("docs", "v1", credentials=creds)

        # Create blank document
        doc = docs_service.documents().create(body={"title": title}).execute()
        doc_id = doc["documentId"]

        # Build content and format
        sections = self._parse_sections(minutes_content)
        requests = self._build_requests(sections, meeting_date, transcript)
        if requests:
            docs_service.documents().batchUpdate(
                documentId=doc_id, body={"requests": requests}
            ).execute()

        result = {
            "doc_id": doc_id,
            "doc_url": f"https://docs.google.com/document/d/{doc_id}/edit",
            "title": title,
        }
        return json.dumps(result)

    # ── helpers ────────────────────────────────────────────────────────────────

    def _parse_sections(self, content: str) -> dict[str, str]:
        """Parse markdown ## headings into an ordered dict of {heading: body}."""
        sections: dict[str, str] = {}
        current: str | None = None
        lines: list[str] = []

        for line in content.splitlines():
            stripped = line.strip()
            if stripped.startswith("## "):
                if current is not None:
                    sections[current] = "\n".join(lines).strip()
                current = stripped[3:].strip()
                lines = []
            elif stripped.startswith("# ") and not stripped.startswith("## "):
                if current is not None:
                    sections[current] = "\n".join(lines).strip()
                current = stripped[2:].strip()
                lines = []
            else:
                lines.append(line)

        if current is not None:
            sections[current] = "\n".join(lines).strip()

        return sections

    def _build_requests(
        self,
        sections: dict[str, str],
        meeting_date: str,
        transcript: str = "",
    ) -> list:
        """Build Google Docs batchUpdate requests for formatted content."""
        # ── Assemble (text, style) pairs ──────────────────────────────────────
        h1_line = f"Meeting Minutes \u2014 {meeting_date}\n"
        parts: list[tuple[str, str]] = [(h1_line, "HEADING_1"), ("\n", "NORMAL_TEXT")]

        for heading, body in sections.items():
            parts.append((heading + "\n", "HEADING_2"))
            parts.append(((body + "\n\n") if body else "\n", "NORMAL_TEXT"))

        # ── Appendix: full transcript ─────────────────────────────────────────
        if transcript and transcript.strip():
            # Page break then appendix heading
            parts.append(("\n", "NORMAL_TEXT"))           # blank line before page break
            parts.append(("\f", "NORMAL_TEXT"))           # \f = form-feed → page break in Docs
            parts.append(("Full Transcript for Reference\n", "HEADING_1"))
            parts.append(("\n", "NORMAL_TEXT"))
            parts.append((transcript.strip() + "\n", "NORMAL_TEXT"))

        # ── Single insertText for the whole body ──────────────────────────────
        full_text = "".join(t for t, _ in parts)

        requests: list = [
            {
                "insertText": {
                    "location": {"index": 1},
                    "text": full_text,
                }
            }
        ]

        # ── Apply paragraph styles ────────────────────────────────────────────
        pos = 1
        for text, style in parts:
            char_count = len(text)
            if style != "NORMAL_TEXT" and text.strip():
                requests.append(
                    {
                        "updateParagraphStyle": {
                            "range": {
                                "startIndex": pos,
                                "endIndex": pos + char_count,
                            },
                            "paragraphStyle": {"namedStyleType": style},
                            "fields": "namedStyleType",
                        }
                    }
                )
            pos += char_count

        return requests
