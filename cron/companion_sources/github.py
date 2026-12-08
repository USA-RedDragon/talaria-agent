"""Activity on the user's GitHub repos that he would want and has not seen.

- issues and PRs opened or updated by other people (never his own, never bots such as Renovate,
  Dependabot PRs or his auto-commit app): one GitHub search request for all his repos;
- star and fork spikes: today's counts against the last snapshot (one repo list request);
- failing CI on the default branch of his recently pushed repos (latest run only);
- Dependabot and code-scanning alerts (only with a token that may read them);
- new releases of the direct dependencies his recent Go and Rust repos share.

REST API with a read-only token read from a FILE, ``settings.github_token_file`` (default
``/var/run/secrets/companion/github-token``, a mounted Kubernetes secret). Not an environment variable:
Hermes strips GITHUB_TOKEN/GH_TOKEN from every child process, cron pre-run scripts included. Without a
token it reads public data only (60 requests an hour), so it runs every 3 hours and caps its requests.
The account is ``settings.github_user``; it has no default, and the source does nothing until it is set.
Issue and PR text is data only.
"""

from __future__ import annotations

import json
import re
import urllib.parse
from datetime import datetime, timedelta, timezone, UTC

from cron.companion_feed import Adapter, FeedItem, FetchContext

API = "https://api.github.com"
TOKEN_FILE = "/var/run/secrets/companion/github-token"
MAX_CI_REPOS = 8
MAX_DEP_CHECKS = 8
STAR_SPIKE = 10  # new stars on one repo since the last snapshot
FORK_SPIKE = 5


def _is_bot(login: str) -> bool:
    login = (login or "").lower()
    return login.endswith("[bot]") or login in {"renovate", "renovate-bot", "dependabot"}


class GitHubAdapter(Adapter):
    name = "github"
    every_hours = 3.0

    def fetch(self, ctx: FetchContext) -> list[FeedItem]:
        user = str(ctx.settings.get("github_user") or "").strip()
        if not user:
            return []  # off until settings.github_user is set
        token = _token(str(ctx.settings.get("github_token_file") or TOKEN_FILE))
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        def get(path: str):
            url = path if path.startswith("http") else API + path
            return json.loads(_get(ctx, url, headers))

        out: list[FeedItem] = []
        errors: list[str] = []
        since = ctx.cursor.get("since") or (ctx.now - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
        for step in (self._issues, self._repos, self._alerts, self._deps):
            try:
                out += step(ctx, get, user, since, bool(token))
            except Exception as exc:  # one step failing (rate limit, no scope) keeps the others
                errors.append(f"{step.__name__[1:]}: {exc}")
        ctx.cursor["since"] = ctx.now.astimezone().strftime("%Y-%m-%dT%H:%M:%SZ")
        if errors:
            ctx.error = "; ".join(errors)[:300]
        return out

    def _issues(self, ctx, get, user, since, authed):
        # An authenticated search must name is:issue or is:pull-request (HTTP 422 otherwise). Only open
        # ones: a merged or closed PR or issue needs nothing from him.
        rows = []  # (row, why)
        for kind in ("is:issue", "is:pr"):
            q = f"user:{user} -author:{user} {kind} is:open updated:>={since[:19]}"
            data = get("/search/issues?" + urllib.parse.urlencode({"q": q, "sort": "updated", "per_page": 30}))
            rows += [(r, "other") for r in data.get("items") or []]
        # Review requests to him (on any repo), and his own PRs that someone sent back.
        for q, why in ((f"is:pr is:open review-requested:{user}", "review"),
                       (f"user:{user} author:{user} is:pr is:open review:changes_requested", "mine")):
            try:
                data = get("/search/issues?" + urllib.parse.urlencode({"q": q, "sort": "updated", "per_page": 20}))
            except Exception:
                continue  # an optional extra must not lose the main search
            rows += [(r, why) for r in data.get("items") or []]
        out, seen = [], set()
        for row, why in rows:
            login = (row.get("user") or {}).get("login") or ""
            if _is_bot(login) or (login.lower() == user.lower()) != (why == "mine"):
                continue
            owner, repo = _owner_repo(row.get("repository_url") or "")
            kind = "pr" if row.get("pull_request") else "issue"
            if (owner, repo, row.get("number")) in seen:
                continue
            seen.add((owner, repo, row.get("number")))
            new = (row.get("created_at") or "") >= since[:19]
            if why == "review":
                title, bonus, note = (f"{repo}: review requested from you, pr by {login}: {row.get('title')}", 4.0,
                                      f"{login} asked you to review a PR on {repo}")
            elif why == "mine":
                title, bonus, note = (f"{repo}: your pr was sent back for changes: {row.get('title')}", 3.5,
                                      f"changes requested on your PR in {repo}")
            else:
                title, bonus, note = (f"{repo}: {'new ' if new else ''}{kind} by {login}: {row.get('title')}",
                                      3.0 if new else 2.0, f"someone else's {kind} on your repo {repo}")
            out.append(FeedItem(
                source="github", id=f"{kind}:{repo}#{row.get('number')}@{(row.get('updated_at') or '')[:13]}",
                kind=kind, title=title,
                url=row.get("html_url") or "", time=row.get("updated_at") or "",
                text=(row.get("body") or "")[:600], entities=[repo, login],
                provenance=f"GitHub search: issues and PRs on {user}'s repos by others",
                signals={"bonus": bonus, "bonus_why": note, "comments": row.get("comments"),
                         "thread": f"{kind}:{repo}#{row.get('number')}", "owner": owner, "repo": repo,
                         "number": row.get("number"), "why": why}))
        return out

    def _repos(self, ctx, get, user, since, authed):
        # /users/{u}/repos lists public repos only, even with a token; /user/repos adds his private ones.
        repos = get("/user/repos?affiliation=owner&sort=pushed&per_page=100" if authed
                    else f"/users/{user}/repos?type=owner&sort=pushed&per_page=100")
        prev = ctx.cursor.get("counts") or {}
        counts, out = {}, []
        recent = []
        for r in repos:
            if r.get("fork") or r.get("archived"):
                continue
            name = r["name"]
            counts[name] = [int(r.get("stargazers_count") or 0), int(r.get("forks_count") or 0)]
            if name in prev:
                stars = counts[name][0] - prev[name][0]
                forks = counts[name][1] - prev[name][1]
                if stars >= STAR_SPIKE or forks >= FORK_SPIKE:
                    out.append(FeedItem(
                        source="github", id=f"spike:{name}@{ctx.now.date().isoformat()}", kind="spike",
                        title=f"{name}: +{stars} stars, +{forks} forks since the last check",
                        url=r.get("html_url") or "", time=ctx.now.isoformat(), entities=[name],
                        provenance="GitHub repo counts", signals={"bonus": 3.0, "bonus_why": "attention spike on your repo"}))
            if (r.get("pushed_at") or "") >= (ctx.now - timedelta(days=14)).strftime("%Y-%m-%d"):
                recent.append(r)
        ctx.cursor["counts"] = counts
        ctx.cursor["recent"] = [r["name"] for r in recent][:20]
        for r in recent[:MAX_CI_REPOS]:
            branch = r.get("default_branch") or "main"
            runs = get(f"/repos/{user}/{r['name']}/actions/runs?branch={branch}&status=completed&per_page=1").get("workflow_runs") or []
            if not runs:
                continue
            run = runs[0]
            if run.get("conclusion") == "failure" and not _is_bot((run.get("actor") or {}).get("login", "")):
                out.append(FeedItem(
                    source="github", id=f"ci:{r['name']}:{run.get('id')}", kind="ci",
                    title=f"{r['name']}: CI failing on {branch} ({run.get('name')})",
                    url=run.get("html_url") or "", time=run.get("updated_at") or "", entities=[r["name"]],
                    provenance="GitHub Actions, latest run on the default branch",
                    signals={"bonus": 3.0, "bonus_why": f"CI red on {branch} of your repo",
                             "thread": f"ci:{r['name']}:{branch}", "owner": user, "repo": r["name"],
                             "branch": branch, "run_id": run.get("id")}))
        return out

    def _alerts(self, ctx, get, user, since, authed):
        if not authed:
            return []
        out = []
        for name in ctx.cursor.get("recent") or []:
            try:
                alerts = get(f"/repos/{user}/{name}/dependabot/alerts?state=open&per_page=10")
            except Exception:
                continue  # no scope or alerts off for this repo
            for a in alerts:
                adv = a.get("security_advisory") or {}
                sev = (adv.get("severity") or "").lower()
                if sev not in ("high", "critical"):
                    continue
                pkg = ((a.get("dependency") or {}).get("package") or {}).get("name") or "?"
                out.append(FeedItem(
                    source="github", id=f"alert:{name}:{a.get('number')}", kind="alert",
                    title=f"{name}: {sev} Dependabot alert in {pkg}: {adv.get('summary')}",
                    url=a.get("html_url") or "", time=a.get("created_at") or "", entities=[name, pkg],
                    provenance="GitHub Dependabot alerts", urgent=sev == "critical",
                    signals={"bonus": 4.0, "bonus_why": f"{sev} security alert on your repo"}))
        return out

    def _deps(self, ctx, get, user, since, authed):
        """Direct GitHub-hosted Go modules shared by two or more of his recent repos (raw go.mod,
        which costs no API quota), then the latest release of a few each run, rotating."""
        seen = ctx.cursor.get("dep_tags") or {}
        if not ctx.cursor.get("deps") or ctx.cursor.get("deps_at", "") < (ctx.now - timedelta(days=7)).isoformat():
            uses: dict[str, int] = {}
            for name in (ctx.cursor.get("recent") or [])[:12]:
                try:
                    text = ctx.http_get(f"https://raw.githubusercontent.com/{user}/{name}/HEAD/go.mod").decode()
                except Exception:
                    continue
                for mod in set(re.findall(r"^\s*(?:require\s+)?(github\.com/[\w.-]+/[\w.-]+)\s+v[\w.+-]+\s*$",
                                          text, re.MULTILINE)):
                    if "// indirect" in text.split(mod, 1)[1].split("\n", 1)[0]:
                        continue
                    if mod.split("/")[1].lower() != user.lower():
                        uses[mod] = uses.get(mod, 0) + 1
            ctx.cursor["deps"] = sorted(m for m, n in uses.items() if n >= 2)
            ctx.cursor["deps_at"] = ctx.now.isoformat()
        deps = ctx.cursor["deps"]
        if not deps:
            return []
        start = int(ctx.cursor.get("dep_pos") or 0) % len(deps)
        batch = (deps[start:] + deps[:start])[:MAX_DEP_CHECKS]
        ctx.cursor["dep_pos"] = start + len(batch)
        out = []
        for mod in batch:
            owner_repo = "/".join(mod.split("/")[1:3])
            try:
                rel = get(f"/repos/{owner_repo}/releases/latest")
            except Exception:
                continue
            tag = rel.get("tag_name") or ""
            if tag and mod in seen and seen[mod] != tag:
                out.append(FeedItem(
                    source="github", id=f"dep:{owner_repo}@{tag}", kind="release",
                    title=f"{owner_repo} {tag} released (a direct dependency of several of your repos)",
                    url=rel.get("html_url") or "", time=rel.get("published_at") or "",
                    text=(rel.get("body") or "")[:600], entities=[owner_repo],
                    provenance="GitHub releases of your shared Go dependencies",
                    signals={"bonus": 1.5, "bonus_why": "release of a dependency you use"}))
            if tag:
                seen[mod] = tag
        ctx.cursor["dep_tags"] = seen
        return out


    # --- is it still current? -------------------------------------------------------------------

    def recheck(self, item, ctx):
        sig = item.signals
        if sig.get("thread") is None or not sig.get("repo"):
            return "keep"  # spikes, alerts and releases are not threads
        user = str(ctx.settings.get("github_user") or "").strip()
        if not user:
            return "keep"
        # A thread already seen resolved at or after this item's time stays resolved.
        done = ctx.closed.get(f"github:{sig['thread']}")
        if done and _ts(item.time) <= _ts(done):
            return "closed"
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        token = _token(str(ctx.settings.get("github_token_file") or TOKEN_FILE))
        if token:
            headers["Authorization"] = f"Bearer {token}"

        def get(path: str):
            return json.loads(_get(ctx, API + path, headers))

        base = f"/repos/{sig.get('owner') or user}/{sig['repo']}"
        try:
            if item.kind == "ci":
                return self._recheck_ci(get, base, sig)
            return self._recheck_thread(get, base, sig, user)
        except Exception:
            return "keep"  # cannot tell (rate limit, network): what the fetch said stands

    @staticmethod
    def _recheck_ci(get, base, sig):
        runs = get(f"{base}/actions/runs?branch={sig['branch']}&status=completed&per_page=1").get("workflow_runs") or []
        if runs and runs[0].get("conclusion") != "failure":
            return "closed"  # a newer run on that branch passed (or was cancelled/skipped)
        return "keep"

    @staticmethod
    def _recheck_thread(get, base, sig, user):
        number = sig["number"]
        row = get(f"{base}/issues/{number}")
        merged = bool((row.get("pull_request") or {}).get("merged_at"))
        if row.get("state") == "closed" or merged:
            return "closed"
        if sig.get("why") == "mine":
            reviews = get(f"{base}/pulls/{number}/reviews?per_page=100")
            last = next((r for r in reversed(reviews) if (r.get("user") or {}).get("login", "").lower() != user.lower()
                         and r.get("state") in ("CHANGES_REQUESTED", "APPROVED", "DISMISSED")), None)
            return "keep" if last and last.get("state") == "CHANGES_REQUESTED" else "drop"
        newest = _newest_actor(get, base, number)
        if newest and newest.lower() == user.lower():
            return "drop"  # the last thing that happened was his own doing
        return "keep"


def _ts(stamp: str) -> datetime:
    try:
        at = datetime.fromisoformat(str(stamp))
    except ValueError:
        return datetime.min.replace(tzinfo=UTC)
    return at if at.tzinfo else at.replace(tzinfo=UTC)


def _owner_repo(repository_url: str) -> tuple[str, str]:
    parts = repository_url.rstrip("/").split("/")
    return (parts[-2], parts[-1]) if len(parts) >= 2 else ("", "")


def _newest_actor(get, base: str, number: int) -> str:
    """Login behind the newest timeline event of an issue or PR (comment, review, push, close...)."""
    events, page = [], 1
    while page <= 5:
        got = get(f"{base}/issues/{number}/timeline?per_page=100&page={page}")
        events += got
        if len(got) < 100:
            break
        page += 1
    best, who = "", ""
    for e in events:
        at = e.get("created_at") or e.get("submitted_at") or (e.get("author") or {}).get("date") or ""
        login = ((e.get("actor") or e.get("user") or e.get("author") or {}).get("login")) or ""
        if at >= best and login:
            best, who = at, login
    return who


def _token(path: str) -> str:
    try:
        return open(path, encoding="utf-8").read().strip()
    except OSError:
        return ""


def _get(ctx: FetchContext, url: str, headers: dict) -> bytes:
    """GET with headers through the context's getter when it takes them (tests), else urllib."""
    try:
        return ctx.http_get(url, headers=headers)  # type: ignore[call-arg]
    except TypeError:
        return ctx.http_get(url)

