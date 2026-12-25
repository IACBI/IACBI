"""Keeps the README current: the five repositories the owner last committed to, and the PromptBase rating.

--plan reads the live data and reports what changed; --apply draws what is missing and rewrites the README.
"""
import argparse
import html
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README, REPOS = ROOT / "README.md", ROOT / "assets/repos"
FOOT = ROOT / "assets/promptbase.webp"
OWNER, PROMPTBASE_USER, COUNT = "IACBI", "acb", 5
PROMPTBASE_LINK = "https://promptbase.com/profile/acb?via=acb"
TITLES = {"duydas": "Duydaş", "hushcore": "HushCore", "rageclickradar": "RageClickRadar",
          "teleprompter": "TelePrompter", "tinvo": "TINVO"}
WORDS = {"promptbase": "PromptBase", "pdf": "PDF", "mp3": "MP3", "ds2": "DS2", "ai": "AI", "cpp": "C++",
         "to": "to", "of": "of", "and": "and", "for": "for"}


def call(url, body=None, token=None):
    headers = {"User-Agent": "profile-readme", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if body:
        headers["Content-Type"] = "application/json"
        body = json.dumps(body).encode()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, body, headers), timeout=30) as reply:
                return json.load(reply)
        except urllib.error.HTTPError as error:
            if error.code == 409:  # GitHub's answer for a repository without commits
                return []
            if error.code < 500 or attempt == 2:
                raise
        except OSError:
            if attempt == 2:
                raise
        time.sleep(5 * 3 ** attempt)


def title(repo):
    if repo.lower() in TITLES:
        return TITLES[repo.lower()]
    if "." in repo:
        return repo
    words = [w for w in re.split("[-_]+", repo) if w]
    named = [WORDS.get(w.lower(), w if w != w.lower() else w.capitalize()) for w in words]
    return " ".join([named[0][:1].upper() + named[0][1:], *named[1:]]) if named else repo


def latest_repos():
    """Newest first, by the owner's own latest commit; other people's and bots' pushes do not count."""
    api, token = "https://api.github.com", os.environ.get("GITHUB_TOKEN")
    repos = call(f"{api}/users/{OWNER}/repos?type=owner&sort=pushed&per_page=100", token=token)
    found = []
    for repo in repos:
        if repo["fork"] or repo["private"] or repo["archived"] or repo["name"] == OWNER:
            continue
        if len(found) >= COUNT and repo["pushed_at"] < sorted(found, reverse=True)[COUNT - 1][0]:
            break
        query = urllib.parse.urlencode({"author": OWNER, "per_page": 1})
        commits = call(f"{api}/repos/{OWNER}/{repo['name']}/commits?{query}", token=token)
        if commits:
            found.append((commits[0]["commit"]["committer"]["date"], repo["name"]))
    if not found:
        raise ValueError("GitHub returned no repositories")
    return [name for _, name in sorted(found, reverse=True)[:COUNT]]


def rating():
    """The public profile document behind promptbase.com."""
    match = [{"fieldFilter": {"field": {"fieldPath": field}, "op": "EQUAL", "value": {"stringValue": value}}}
             for field, value in (("username", PROMPTBASE_USER), ("itemType", "profile"))]
    query = {"structuredQuery": {"from": [{"collectionId": "Items"}], "limit": 1,
                                 "where": {"compositeFilter": {"op": "AND", "filters": match}}}}
    reply = call("https://firestore.googleapis.com/v1/projects/promptbase/databases/(default)/documents:runQuery", query)
    fields = reply[0]["document"]["fields"]
    score, reviews = (float(fields[k].get("doubleValue", fields[k].get("integerValue"))) for k in ("rating", "numReviews"))
    if not (0 < score <= 5 and reviews >= 1):
        raise ValueError("PromptBase returned an implausible rating")
    return [math.floor(score * 10 + .5) / 10, int(reviews)]


def shown(text):
    """What the README shows now."""
    repos = re.findall(rf'<a href="https://github\.com/{OWNER}/([\w.-]+)">', text)
    score = re.search(r'alt="PromptBase: ([\d.]+) out of 5 stars, (\d+) reviews?"', text)
    return {"repos": repos, "rating": [float(score[1]), int(score[2])] if score else None}


def picture(path, alt):
    return (f'<picture><source media="(prefers-reduced-motion: reduce)" srcset="./{path}-still.webp">'
            f'<img src="./{path}.webp" width="100%" align="top" alt="{html.escape(alt)}"></picture>')


def readme(data):
    score, reviews = data["rating"]
    lines = [picture("assets/head", "𝓐.𝓒.𝓑. Mathematician, AI Tamer")]
    lines += [f'<a href="https://github.com/{OWNER}/{r}">{picture(f"assets/repos/{r}", title(r))}</a>' for r in data["repos"]]
    stars = f"PromptBase: {score:.1f} out of 5 stars, {reviews} review{'s' * (reviews != 1)}"
    lines.append(f'<a href="{PROMPTBASE_LINK}">{picture("assets/promptbase", stars)}</a>')
    return '<div align="center">\n' + "\n".join(lines) + "\n</div>\n"


def output(**values):
    for key, value in values.items():
        print(f"{key}={value}")
    if path := os.environ.get("GITHUB_OUTPUT"):
        with open(path, "a", encoding="utf8") as file:
            file.writelines(f"{key}={value}\n" for key, value in values.items())


def plan(path):
    now = shown(README.read_text("utf8"))
    data, failed = dict(now), []
    for key, read in (("repos", latest_repos), ("rating", rating)):
        try:
            data[key] = read()
        except Exception as error:  # one source being down must not hold back the other
            failed.append(key)
            print(f"::warning::{key} could not be read, keeping the last value: {error!r}")
    if not data["repos"] or not data["rating"]:
        sys.exit("No data to show")
    path.write_text(json.dumps(data), "utf8")
    output(changed=str(data != now).lower(), failed=" ".join(failed))


def apply(path, force):
    from smoke import render

    data, now = json.loads(path.read_text("utf8")), shown(README.read_text("utf8"))
    for repo in data["repos"]:
        if force or not (REPOS / f"{repo}.webp").exists():
            render(REPOS / f"{repo}.webp", title(repo))
    if force or data["rating"] != now["rating"] or not FOOT.exists():
        render(FOOT, "PromptBase", data["rating"])
    keep = {f"{repo}{kind}.webp" for repo in data["repos"] for kind in ("", "-still")}
    for file in REPOS.glob("*.webp"):
        if file.name not in keep:
            file.unlink()
    README.write_text(readme(data), "utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--force", action="store_true", help="draw every line again")
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    if args.plan:
        plan(args.data)
    if args.apply:
        apply(args.data, args.force)
