#!/usr/bin/env python
"""Push a local branch to GitHub through the REST API (Git Data API).

Why: on this machine plain `git push` to github.com is blocked by the network
(`schannel: server closed abruptly` / `CONNECT tunnel failed 502`), while
api.github.com is reachable. This script replays the local commits on the
remote using the Git Data API (blob -> tree -> commit -> ref) and then
re-creates the *same* commit objects locally (GitHub normalises commit
timestamps to UTC and strips the trailing newline of the message), so local
and remote SHAs stay identical.

Usage:
    python tools/gh_push.py                       # push HEAD -> origin/main
    python tools/gh_push.py --branch dev          # push local `dev` -> origin/dev
    python tools/gh_push.py --branch dev --remote-branch dev --base main

Requires: a stored GitHub credential usable by `git credential fill`
(protocol=https host=github.com). No third-party packages.
"""
import argparse
import base64
import datetime
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

OWNER = "blackinkvc"
REPO = "llada3-rocm"


def run(args, cwd=None, input_bytes=None):
    p = subprocess.run(args, cwd=cwd, input=input_bytes, capture_output=True)
    if p.returncode != 0:
        raise SystemExit(f"command failed: {' '.join(args)}\n{p.stderr.decode('utf-8', 'ignore')}")
    return p.stdout


def git(*args, cwd=None, text=True):
    out = run(["git", *args], cwd=cwd)
    return out.decode("utf-8", "ignore") if text else out


def get_token():
    p = subprocess.run(["git", "credential", "fill"], input="protocol=https\nhost=github.com\n\n",
                       capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if line.startswith("password="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("no stored GitHub credential (git credential fill returned nothing)")


class API:
    def __init__(self, token):
        self.token = token

    def __call__(self, method, path, body=None, ok404=False):
        url = f"https://api.github.com/repos/{OWNER}/{REPO}{path}"
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method, headers={
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
            "User-Agent": "llada3-rocm-gh-push",
        })
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if ok404 and e.code == 404:
                return None
            print(f"HTTP {e.code} {method} {path}: {e.read().decode()[:400]}", file=sys.stderr)
            raise


def commit_meta(sha, cwd):
    fmt = "%an%x00%ae%x00%at%x00%cn%x00%ce%x00%ct%x00%B"
    parts = git("show", "-s", f"--format={fmt}", sha, cwd=cwd).split("\x00")
    return {
        "an": parts[0], "ae": parts[1], "at": int(parts[2]),
        "cn": parts[3], "ce": parts[4], "ct": int(parts[5]),
        "message": parts[6],
    }


def iso(epoch):
    return datetime.datetime.fromtimestamp(epoch, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--branch", default=None, help="local branch/ref to push (default: current HEAD)")
    ap.add_argument("--remote-branch", default=None, help="remote branch name (default: same as --branch or main)")
    ap.add_argument("--base", default="main", help="branch used as base when the remote branch does not exist yet")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = git("rev-parse", "--show-toplevel").strip()
    head = git("rev-parse", args.branch or "HEAD", cwd=root).strip()
    remote_branch = args.remote_branch or args.branch or "main"
    api = API(get_token())

    ref_info = api("GET", f"/git/refs/heads/{remote_branch}", ok404=True)
    if ref_info is None:
        base_ref = api("GET", f"/git/refs/heads/{args.base}")
        base_sha = base_ref["object"]["sha"]
        base_tree = api("GET", f"/git/commits/{base_sha}")["tree"]["sha"]
        creating = True
    else:
        base_sha = ref_info["object"]["sha"]
        base_tree = api("GET", f"/git/commits/{base_sha}")["tree"]["sha"]
        creating = False

    print(f"local {args.branch or 'HEAD'} = {head}")
    print(f"remote {remote_branch} = {base_sha} ({'new branch' if creating else 'exists'})")
    if base_sha == head:
        print("already up to date")
        git("update-ref", f"refs/remotes/origin/{remote_branch}", head, cwd=root)
        return

    commits = git("rev-list", "--reverse", f"{base_sha}..{head}", cwd=root).split()
    if not commits:
        raise SystemExit("local head is behind or diverged from the remote branch; rebase first")

    parent = base_sha
    parent_tree = base_tree
    for c in commits:
        tree_sha = git("rev-parse", f"{c}^{{tree}}", cwd=root).strip()
        status = git("diff-tree", "--no-commit-id", "--name-status", "-r", c, cwd=root).splitlines()
        entries = []
        for line in status:
            if not line.strip():
                continue
            st, path = line.split("\t", 1)
            if st.startswith("D"):
                entries.append({"path": path, "mode": "100644", "type": "blob", "sha": None})
                continue
            raw = git("show", f"{c}:{path}", cwd=root, text=False)
            blob = api("POST", "/git/blobs", {"content": base64.b64encode(raw).decode(), "encoding": "base64"})
            mode = "100755" if git("ls-tree", c, "--", path, cwd=root).split()[0] == "100755" else "100644"
            entries.append({"path": path, "mode": mode, "type": "blob", "sha": blob["sha"]})
        tree = api("POST", "/git/trees", {"base_tree": parent_tree, "tree": entries})
        if tree["sha"] != tree_sha:
            raise SystemExit(f"tree mismatch for {c[:10]}: remote {tree['sha']} != local {tree_sha}")
        m = commit_meta(c, root)
        msg = m["message"].rstrip("\n")
        author = {"name": m["an"], "email": m["ae"], "date": iso(m["at"])}
        committer = {"name": m["cn"], "email": m["ce"], "date": iso(m["ct"])}
        new = api("POST", "/git/commits", {"message": msg, "tree": tree["sha"], "parents": [parent],
                                           "author": author, "committer": committer})
        # Re-create the identical object locally (GitHub stores UTC +0000 timestamps and no trailing newline).
        raw = (f"tree {tree['sha']}\nparent {parent}\n"
               f"author {m['an']} <{m['ae']}> {m['at']} +0000\n"
               f"committer {m['cn']} <{m['ce']}> {m['ct']} +0000\n\n{msg}").encode("utf-8")
        local_new = run(["git", "hash-object", "-t", "commit", "-w", "--stdin"], cwd=root,
                        input_bytes=raw).decode().strip()
        if local_new != new["sha"]:
            raise SystemExit(f"commit mismatch: remote {new['sha']} vs local {local_new} (abort before updating ref)")
        print(f"  replayed {c[:10]} -> {new['sha'][:10]}  ({msg.splitlines()[0][:70]})")
        parent, parent_tree = new["sha"], tree["sha"]

    if args.dry_run:
        print("dry-run: ref not updated")
        return
    if creating:
        api("POST", "/git/refs", {"ref": f"refs/heads/{remote_branch}", "sha": parent})
    else:
        api("PATCH", f"/git/refs/heads/{remote_branch}", {"sha": parent, "force": args.force})
    git("update-ref", f"refs/remotes/origin/{remote_branch}", parent, cwd=root)
    # move the local branch (and this worktree) to the re-created, identical-tree commits
    if args.branch and args.branch != "HEAD":
        git("update-ref", f"refs/heads/{args.branch}", parent, cwd=root)
    else:
        cur = git("rev-parse", "--abbrev-ref", "HEAD", cwd=root).strip()
        if cur == "HEAD":
            git("update-ref", "HEAD", parent, cwd=root)
        else:
            git("update-ref", f"refs/heads/{cur}", parent, cwd=root)
    git("reset", "--hard", parent, cwd=root)
    print(f"pushed: origin/{remote_branch} = {parent}")


if __name__ == "__main__":
    main()
