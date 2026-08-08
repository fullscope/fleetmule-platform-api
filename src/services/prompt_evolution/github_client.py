"""Minimal async GitHub App client for the prompt-evolution pass.

Covers exactly what the pass needs — read a file, force-update a bot
branch, commit files atomically via the git data API, open a draft PR,
manage labels, and file issues — with App-installation auth so no
personal token ever lives in the worker environment.

One deliberate choice: ``commit_files`` goes through blobs → tree →
commit → ref rather than the contents API, so the prompt and its ledger
land in a *single* commit. Two contents-API PUTs would leave a window
where the branch holds a fence edit whose ledger doesn't mention it.
"""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import httpx
import jwt
import structlog

logger = structlog.get_logger(__name__)

GITHUB_API = "https://api.github.com"

# App JWTs may live 10 minutes; stay comfortably under and mint eagerly.
_JWT_TTL_SECONDS = 540
_TOKEN_REFRESH_MARGIN_SECONDS = 120

# Fallback when GitHub omits expires_at; their documented lifetime is 1h.
_DEFAULT_TOKEN_TTL_SECONDS = 3600

_PAGE_SIZE = 100
# Bound on the dedup scan: 20 pages is 2000 open issues, far past the point
# where the backlog itself is the problem to fix.
MAX_ISSUE_PAGES = 20


class GitHubError(RuntimeError):
    """A GitHub API call failed after auth succeeded."""


def _parse_expiry(raw: str | None) -> float:
    """Installation-token expiry as a monotonic-ish epoch, with a safe default."""
    if raw:
        try:
            return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
        except ValueError:
            logger.warning("github_token_expiry_unparsed", value=raw)
    return time.time() + _DEFAULT_TOKEN_TTL_SECONDS


@dataclass
class PullRequestRef:
    number: int
    title: str
    body: str
    merged: bool


class GitHubAppClient:
    """Async client bound to one App installation and one repository."""

    def __init__(
        self,
        *,
        client_id: str,
        private_key_pem: str,
        repo: str,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        self._client_id = client_id
        self._private_key = private_key_pem
        self.repo = repo
        self._http = http or httpx.AsyncClient(timeout=30.0)
        self._owns_http = http is None
        self._token: str | None = None
        self._token_expires_at: float = 0.0

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    # ── Auth ──────────────────────────────────────────────────────────────

    def _app_jwt(self) -> str:
        now = int(time.time())
        payload = {
            "iat": now - 60,
            "exp": now + _JWT_TTL_SECONDS,
            "iss": self._client_id,
        }
        try:
            return jwt.encode(payload, self._private_key, algorithm="RS256")
        except Exception as exc:
            # PyJWT reports a bad PEM as "could not parse the provided public
            # key", which sends people looking in entirely the wrong place.
            # This runs inside a stage whose errors are caught and logged, so
            # without a rewrite the operator sees only "proposal failed".
            raise GitHubError(
                "GitHub App private key could not be used to sign a JWT — check "
                "APP_PROMPT_EVOLUTION__GITHUB_PRIVATE_KEY holds a complete PEM "
                f"(including the BEGIN/END lines). Underlying error: {exc}"
            ) from exc

    async def _installation_token(self) -> str:
        if self._token and time.time() < (
            self._token_expires_at - _TOKEN_REFRESH_MARGIN_SECONDS
        ):
            return self._token

        headers = {
            "Authorization": f"Bearer {self._app_jwt()}",
            "Accept": "application/vnd.github+json",
        }
        owner = self.repo.split("/", 1)[0]
        response = await self._http.get(
            f"{GITHUB_API}/app/installations", headers=headers
        )
        response.raise_for_status()
        installation_id = next(
            (
                item["id"]
                for item in response.json()
                if item.get("account", {}).get("login", "").lower() == owner.lower()
            ),
            None,
        )
        if installation_id is None:
            raise GitHubError(f"GitHub App has no installation for owner {owner!r}")

        response = await self._http.post(
            f"{GITHUB_API}/app/installations/{installation_id}/access_tokens",
            headers=headers,
        )
        response.raise_for_status()
        payload = response.json()
        self._token = payload["token"]
        # Trust the server's expiry when it sends one — GitHub has shortened
        # installation-token lifetimes before, and a locally-assumed hour
        # would then keep a dead token past its grave.
        self._token_expires_at = _parse_expiry(payload.get("expires_at"))
        return self._token

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict | None = None,
        params: dict | None = None,
        ok_statuses: tuple[int, ...] = (),
    ) -> httpx.Response:
        token = await self._installation_token()
        response = await self._http.request(
            method,
            f"{GITHUB_API}{path}",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
            },
            json=json_body,
            params=params,
        )
        if response.status_code >= 400 and response.status_code not in ok_statuses:
            raise GitHubError(
                f"{method} {path} -> {response.status_code}: {response.text[:400]}"
            )
        return response

    # ── Repo reads ────────────────────────────────────────────────────────

    async def get_default_branch(self) -> str:
        response = await self._request("GET", f"/repos/{self.repo}")
        return response.json()["default_branch"]

    async def get_ref_sha(self, branch: str) -> str:
        response = await self._request(
            "GET", f"/repos/{self.repo}/git/ref/heads/{branch}"
        )
        return response.json()["object"]["sha"]

    async def get_file_text(self, path: str, *, ref: str) -> str:
        response = await self._request(
            "GET",
            f"/repos/{self.repo}/contents/{path}",
            params={"ref": ref},
        )
        payload = response.json()
        if payload.get("encoding") != "base64":
            raise GitHubError(
                f"unexpected encoding for {path}: {payload.get('encoding')}"
            )
        return base64.b64decode(payload["content"]).decode("utf-8")

    # ── Branch + commit ───────────────────────────────────────────────────

    async def force_branch(self, branch: str, sha: str) -> None:
        """Point ``branch`` at ``sha``, creating it if needed."""
        response = await self._request(
            "POST",
            f"/repos/{self.repo}/git/refs",
            json_body={"ref": f"refs/heads/{branch}", "sha": sha},
            ok_statuses=(409, 422),
        )
        if response.status_code in (409, 422):
            await self._request(
                "PATCH",
                f"/repos/{self.repo}/git/refs/heads/{branch}",
                json_body={"sha": sha, "force": True},
            )

    async def commit_files(
        self,
        *,
        branch: str,
        parent_sha: str,
        message: str,
        files: dict[str, str],
    ) -> str:
        """Create one commit containing ``files`` and advance ``branch`` to it."""
        # ``base_tree`` takes a *tree* sha, and ``parent_sha`` is a commit
        # sha — the two name different objects. Passing the commit through
        # relies on GitHub peeling it, which nothing in the API contract
        # promises. The cost of being wrong is not an error either: a tree
        # built with no usable base holds only the paths in this request, so
        # the commit would show every other file in the repository as
        # deleted. One GET buys the sha the contract actually asks for.
        response = await self._request(
            "GET", f"/repos/{self.repo}/git/commits/{parent_sha}"
        )
        base_tree_sha = response.json()["tree"]["sha"]

        tree_entries: list[dict[str, Any]] = []
        for path, content in files.items():
            response = await self._request(
                "POST",
                f"/repos/{self.repo}/git/blobs",
                json_body={"content": content, "encoding": "utf-8"},
            )
            tree_entries.append(
                {
                    "path": path,
                    "mode": "100644",
                    "type": "blob",
                    "sha": response.json()["sha"],
                }
            )

        response = await self._request(
            "POST",
            f"/repos/{self.repo}/git/trees",
            json_body={"base_tree": base_tree_sha, "tree": tree_entries},
        )
        tree_sha = response.json()["sha"]

        response = await self._request(
            "POST",
            f"/repos/{self.repo}/git/commits",
            json_body={
                "message": message,
                "tree": tree_sha,
                "parents": [parent_sha],
            },
        )
        commit_sha = response.json()["sha"]

        await self._request(
            "PATCH",
            f"/repos/{self.repo}/git/refs/heads/{branch}",
            json_body={"sha": commit_sha, "force": True},
        )
        return commit_sha

    # ── PRs / issues / labels ─────────────────────────────────────────────

    async def ensure_label(self, name: str, *, color: str, description: str) -> None:
        await self._request(
            "POST",
            f"/repos/{self.repo}/labels",
            json_body={"name": name, "color": color, "description": description},
            ok_statuses=(422,),  # already exists
        )

    async def list_prs_for_branch(
        self, *, head: str, state: str, limit: int = 50
    ) -> list[PullRequestRef]:
        """List PRs opened from ``head``, newest first.

        Keyed on the branch rather than a label: labelling is a separate
        call after the PR exists, so a label can be missing on a PR that was
        genuinely opened. The bot branch is fixed and set at creation, which
        makes it the only identifier that cannot go missing.
        """
        owner = self.repo.split("/", 1)[0]
        response = await self._request(
            "GET",
            f"/repos/{self.repo}/pulls",
            params={
                "head": f"{owner}:{head}",
                "state": state,
                "sort": "created",
                "direction": "desc",
                "per_page": min(limit, 100),
            },
        )
        return [
            PullRequestRef(
                number=item["number"],
                title=item.get("title", ""),
                body=item.get("body") or "",
                merged=bool(item.get("merged_at")),
            )
            for item in response.json()
        ]

    async def list_closed_unmerged_prs(
        self, *, head: str, limit: int = 20
    ) -> list[PullRequestRef]:
        prs = await self.list_prs_for_branch(head=head, state="closed", limit=limit)
        return [pr for pr in prs if not pr.merged]

    async def create_draft_pr(
        self, *, head: str, base: str, title: str, body: str
    ) -> int:
        response = await self._request(
            "POST",
            f"/repos/{self.repo}/pulls",
            json_body={
                "title": title,
                "head": head,
                "base": base,
                "body": body,
                "draft": True,
            },
        )
        return response.json()["number"]

    async def add_labels(self, issue_number: int, labels: list[str]) -> None:
        await self._request(
            "POST",
            f"/repos/{self.repo}/issues/{issue_number}/labels",
            json_body={"labels": labels},
        )

    async def list_open_issue_titles(self, *, label: str) -> list[str]:
        """Every open issue title carrying ``label``, following pagination.

        Paginated deliberately: this list is what stops the pass refiling an
        issue it already opened, and open auto-filed issues accumulate faster
        than they get closed. Reading only the first page would make the
        dedup silently lapse once the backlog passed 100 — the point at which
        duplicate filing is most annoying.
        """
        titles: list[str] = []
        for page in range(1, MAX_ISSUE_PAGES + 1):
            response = await self._request(
                "GET",
                f"/repos/{self.repo}/issues",
                params={
                    "labels": label,
                    "state": "open",
                    "per_page": _PAGE_SIZE,
                    "page": page,
                },
            )
            items = response.json()
            # Entries with a pull_request key are PRs; /issues returns both.
            titles.extend(
                item.get("title", "") for item in items if "pull_request" not in item
            )
            if len(items) < _PAGE_SIZE:
                return titles
        logger.warning(
            "prompt_evolution_issue_pages_capped",
            pages=MAX_ISSUE_PAGES,
            hint="open auto-bug-candidate backlog exceeds the dedup scan",
        )
        return titles

    async def create_issue(self, *, title: str, body: str, labels: list[str]) -> int:
        response = await self._request(
            "POST",
            f"/repos/{self.repo}/issues",
            json_body={"title": title, "body": body, "labels": labels},
        )
        return response.json()["number"]
