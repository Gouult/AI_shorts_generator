from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent
SECRETS_DIR = PROJECT_ROOT / "secrets"
SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
DEFAULT_TOKEN_PATH = SECRETS_DIR / "youtube_token.json"


def _resolve_path(path: Path) -> Path:
    path = path.expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def find_client_secret(explicit: Path | None = None) -> Path:
    if explicit is not None:
        path = _resolve_path(explicit)
        if not path.is_file():
            raise RuntimeError(f"YouTube OAuth client file not found: {path}")
        return path

    configured = os.environ.get("YOUTUBE_CLIENT_SECRET", "").strip()
    if configured:
        path = _resolve_path(Path(configured))
        if not path.is_file():
            raise RuntimeError(
                f"YOUTUBE_CLIENT_SECRET points to a missing file: {path}"
            )
        return path

    candidates = sorted(SECRETS_DIR.glob("client_secret*.json"))
    if not candidates:
        raise RuntimeError(
            "No YouTube OAuth client JSON found. Download a Desktop OAuth client "
            f"from Google Cloud and save it in {SECRETS_DIR}."
        )
    return max(candidates, key=lambda item: item.stat().st_mtime)


def token_path(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return _resolve_path(explicit)
    configured = os.environ.get("YOUTUBE_TOKEN_FILE", "").strip()
    if configured:
        return _resolve_path(Path(configured))
    return DEFAULT_TOKEN_PATH


def _save_credentials(credentials: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(credentials.to_json(), encoding="utf-8")


def load_credentials(
    interactive: bool = False,
    force: bool = False,
    client_secret: Path | None = None,
    token_file: Path | None = None,
) -> Any:
    """Load, refresh, or create YouTube OAuth credentials.

    Interactive mode opens a browser. Non-interactive mode is used by the
    scheduled automation and never prompts.
    """
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError as exc:
        raise RuntimeError(
            "YouTube upload packages are missing. Run: "
            "python -m pip install -r requirements.txt"
        ) from exc

    path = token_path(token_file)
    credentials = None
    if not force and path.is_file():
        try:
            credentials = Credentials.from_authorized_user_file(str(path), SCOPES)
        except Exception as exc:
            raise RuntimeError(
                f"Could not read the YouTube token at {path}. Delete it and run "
                "'python youtube_auth.py' again."
            ) from exc

    if credentials is not None and credentials.valid:
        return credentials

    if credentials is not None and credentials.expired and credentials.refresh_token:
        try:
            credentials.refresh(Request())
            _save_credentials(credentials, path)
            return credentials
        except Exception as exc:
            if not interactive:
                raise RuntimeError(
                    "YouTube authorization expired or was revoked. Run "
                    "'python youtube_auth.py' to authorize again."
                ) from exc
            credentials = None

    if not interactive:
        raise RuntimeError(
            "No valid YouTube authorization found. Run 'python youtube_auth.py' "
            "once to sign in and create secrets/youtube_token.json."
        )

    client = find_client_secret(client_secret)
    flow = InstalledAppFlow.from_client_secrets_file(str(client), SCOPES)
    credentials = flow.run_local_server(port=0, prompt="consent")
    _save_credentials(credentials, path)
    return credentials


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Authorize the YouTube uploader and save a local refresh token."
    )
    parser.add_argument(
        "--client-secret",
        type=Path,
        help="Path to the Google OAuth desktop client JSON (auto-detected by default).",
    )
    parser.add_argument(
        "--token-file",
        type=Path,
        help="Where to save the OAuth token (default: secrets/youtube_token.json).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore the saved token and run the browser authorization flow again.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only verify the saved token; do not open a browser.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        credentials = load_credentials(
            interactive=not args.check,
            force=args.force,
            client_secret=args.client_secret,
            token_file=args.token_file,
        )
        path = token_path(args.token_file)
        if args.check:
            print(f"YouTube authorization is valid: {path}")
        else:
            print(f"YouTube authorization ready: {path}")
        if not credentials.refresh_token:
            print(
                "Warning: no refresh token was returned. If uploads stop working, "
                "rerun with --force.",
                file=sys.stderr,
            )
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
