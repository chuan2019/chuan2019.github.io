---
title: "A Private Overlay Repo on Top of a Shared Clone, Browsed with git instaweb"
date: 2026-12-18 12:00:00 -0500
categories: [Programming, Git]
tags: [git, git-instaweb, gitweb, overlay-repo, work-tree, gitignore, version-control]
description: "Keep your private scripts and notes in a team clone under their own version control: a second git repository that shares the clone's work tree, a local bare remote to push to, and git instaweb to browse its history in a browser."
mermaid: true
---

You work in a team repository and you keep things in it that are yours alone:
helper scripts, a compose override, notes, dashboards. They must never reach
the team's remote, but you still want history, branches, a backup and a way to
read diffs in a browser.

This tutorial builds that in three parts:

1. an **overlay repo**: a second git repository that tracks only your private
   files, using the team clone as its work tree
2. a **local bare remote** to push it to
3. **`git instaweb`**, which serves that remote as a web page on
   `http://localhost:1234`

Nothing here needs GitHub, Docker or a server. Everything was run on git 2.43
on Ubuntu (WSL2).

## The idea

A git repository is two things: a database (`.git`) and a work tree (the
files). They normally sit together, but git lets you name each one separately
with `--git-dir` and `--work-tree`. So one folder of files can be the work
tree of two databases at once, each tracking a different set of files.

```mermaid
flowchart LR
    subgraph WT["~/work/team-repo (one work tree)"]
        S["app/, tests/, Makefile<br/>team files"]
        P["LOCAL_NOTES.md, scripts/local/<br/>private files"]
    end
    S -- tracked by --> G1["team-repo/.git"]
    P -- tracked by --> G2["~/.team-overlay.git<br/>(bare)"]
    G1 -- push --> R1["team remote"]
    G2 -- push --> R2["~/git-remotes/team-overlay.git<br/>(bare)"]
    R2 -- served by --> W["git instaweb<br/>localhost:1234"]
```

Each repo is told to ignore the other one's files:

| Repo | Sees | Ignores, through |
|---|---|---|
| Team repo | the team's files | `.git/info/exclude`, which lists the private files |
| Overlay repo | the private files | its own `info/exclude`, a whitelist that ignores everything else |

The one design rule that makes this painless: **a private file is always a new
file.** Never edit a file the team repo tracks. Then `git status` in the team
repo stays clean and `git pull` never conflicts with your private work.

The examples use these names; change them to yours.

| Thing | Path |
|---|---|
| Team clone (the work tree) | `~/work/team-repo` |
| Overlay database | `~/.team-overlay.git` |
| Overlay remote | `~/git-remotes/team-overlay.git` |
| Wrapper command | `overlay` |

## Part 1: create the overlay repo

### 1. Make the bare database and a wrapper

```bash
git init --bare ~/.team-overlay.git
```

Typing both flags each time is tedious, so add a shell function to
`~/.bashrc`:

```bash
overlay() {
  git --git-dir="$HOME/.team-overlay.git" \
      --work-tree="$HOME/work/team-repo" "$@"
}
```

Open a new shell (or `source ~/.bashrc`). From now on `overlay <anything>` is
`git <anything>` against the overlay.

The overlay's work tree is the whole clone, so by default `overlay status`
would list every team file as untracked. Turn that off:

```bash
overlay config status.showUntrackedFiles no
```

### 2. Hide the private files from the team repo

`.git/info/exclude` works like `.gitignore` but lives inside `.git`, so it is
per-clone and never shared. List every private path there:

```bash
cd ~/work/team-repo
cat >> .git/info/exclude <<'EOF'
# private overlay files, versioned in ~/.team-overlay.git
LOCAL_NOTES.md
scripts/local/
.overlay-exclude
EOF
```

`git status` in the team repo no longer shows them, and `git add -A` cannot
pick them up.

### 3. Give the overlay a whitelist

The overlay needs the opposite rule: ignore everything, then allow the private
paths back. Keep the rules in a file inside the work tree, so the overlay can
version them:

```bash
cat > .overlay-exclude <<'EOF'
/*
!/.overlay-exclude
!/LOCAL_NOTES.md

!/scripts
/scripts/*
!/scripts/local
EOF
```

Then point the overlay's `info/exclude` at it:

```bash
ln -sf ~/work/team-repo/.overlay-exclude ~/.team-overlay.git/info/exclude
```

Read the `scripts` lines carefully, because they carry the one gitignore rule
that trips everyone: **a file cannot be re-included if its parent directory is
excluded.** To allow `scripts/local` you have to:

1. un-exclude the parent (`!/scripts`)
2. re-exclude everything inside it (`/scripts/*`)
3. un-exclude the one child you want (`!/scripts/local`)

Skip step 2 and the whole of the team's `scripts/` becomes addable by the
overlay. Nothing warns you, so check after every edit of the whitelist:

```bash
overlay status -uall
```

It must list only private paths:

```
?? .overlay-exclude
?? LOCAL_NOTES.md
?? scripts/local/probe.sh
```

### 4. Commit

```bash
overlay add -A
overlay commit -m "first overlay commit"
overlay branch -M main
overlay ls-files          # what the overlay tracks
```

`overlay add -A` is safe only because of the whitelist. That is why step 3's
check matters.

## Part 2: a local remote

A commit in `~/.team-overlay.git` is history, but it is not a backup and
there is nothing to browse yet. Create a second bare repo to act as the
remote. Put it in a folder of its own: instaweb will list every repo in that
folder.

```bash
mkdir -p ~/git-remotes
git init --bare -b main ~/git-remotes/team-overlay.git

overlay remote add local ~/git-remotes/team-overlay.git
overlay push -u local main
```

The `-b main` matters. A bare repo's `HEAD` names its default branch, and
gitweb shows `fatal: bad revision 'HEAD'` when that branch does not exist. If
your overlay uses another branch name, set it afterwards:

```bash
git --git-dir ~/git-remotes/team-overlay.git symbolic-ref HEAD refs/heads/<branch>
```

A remote on the same disk protects you from a bad `reset`, not from a dead
disk. For a real backup, copy `~/git-remotes` somewhere else, or add a second
remote. Before pushing an overlay to any hosted service, check that you are
allowed to: an overlay on an employer's repo usually has to stay on the
machine.

### The everyday loop

```bash
cd ~/work/team-repo
$EDITOR LOCAL_NOTES.md
overlay add -u                       # every tracked change
overlay commit -m "notes: ..."
overlay push
```

A new private file needs two entries, one per repo:

```bash
echo 'scripts/my-thing/' >> .git/info/exclude      # hide from the team repo
$EDITOR .overlay-exclude                           # add: !/scripts/my-thing
overlay status -uall                               # only private paths?
overlay add scripts/my-thing .overlay-exclude
overlay commit -m "add my-thing" && overlay push
```

## Part 3: browse it with `git instaweb`

`git instaweb` starts a small web server running gitweb, git's own repository
browser: commit log, diffs, trees, blame, branches. Nothing leaves the
machine.

### Install

```bash
sudo apt install gitweb libcgi-pm-perl
```

`gitweb` brings `/usr/share/gitweb/gitweb.cgi`. For the web server we use
Python, which is already there. (The default is lighttpd, which you would have
to install.)

### Start

Run it from inside the bare remote:

```bash
cd ~/git-remotes/team-overlay.git
git instaweb --httpd=python --port=1234 --start
```

Open <http://localhost:1234>. It listens on `127.0.0.1` only.

To avoid repeating the flags, store them once in that repo's config:

```bash
git config instaweb.httpd python
git config instaweb.port 1234
```

After that the three commands are:

```bash
git instaweb --start
git instaweb --stop
git instaweb --restart
```

Plain `git instaweb`, with no flag, also tries to open a browser, which fails
on a machine without one. `--start` only starts the server.

### What it serves

Instaweb's project root is the **parent folder** of the repo you start it
from. So starting it in `~/git-remotes/team-overlay.git` lists every bare repo
under `~/git-remotes`. Add a second overlay remote there and it appears on the
same page.

Two consequences:

- **You see pushed commits only.** The page reads the remote, not your work
  tree. Run `overlay push` first.
- **Do not start it from `~/.team-overlay.git`.** Its parent is your home
  folder, and gitweb would scan all of it for repositories.

It writes its files into a `gitweb/` folder inside the repo you started it
from: the generated server script, its config, and `access.log` and
`error.log`. Look at `error.log` first when a page is blank.

### Finding your way around the page

| Link | Shows |
|---|---|
| summary | latest commits, branches and tags |
| shortlog / log | history of the current branch |
| commitdiff | the full diff of one commit |
| tree | the files at that commit |
| heads (at the bottom of summary) | switch branch |

### After a reboot

The server is an ordinary process, so it is gone after a restart. Start it
again:

```bash
cd ~/git-remotes/team-overlay.git && git instaweb --httpd=python --port=1234 --start
```

You may see this, which is harmless. It is the pid file left from before the
reboot:

```
Instance already running. Restarting...
kill: No such process
```

## Troubleshooting: symptoms, causes and fixes

| Symptom | Cause | Fix |
|---|---|---|
| `overlay status` lists the whole team codebase | `status.showUntrackedFiles` not set, or the whitelist is not linked | redo steps 1 and 3 |
| `overlay add` says the path is ignored | the whitelist does not allow it, or a parent folder is still excluded | un-exclude each parent level, re-exclude its contents |
| `overlay status -uall` shows team files | a re-exclusion line is missing | add the `/<dir>/*` line after `!/<dir>` |
| A private file shows up in the team repo's `git status` | missing from `.git/info/exclude` | add it |
| gitweb page says `bad revision 'HEAD'` | the remote's `HEAD` names a branch that does not exist | `git symbolic-ref HEAD refs/heads/<branch>` in the remote |
| `localhost:1234` refuses the connection | the server is not running | `git instaweb --start` in the remote |
| New commits are missing from the page | not pushed | `overlay push` |

Two warnings:

- **Never run `overlay clean`.** Its work tree is the whole clone, so it would
  delete files the overlay does not know about.
- **Never copy files into `~/.team-overlay.git`.** It holds only git's
  database. A file pasted there is invisible to git, and pasting over `config`,
  `HEAD` or `index` breaks the repo.

## Restoring on a new machine

```bash
git clone <team remote> ~/work/team-repo
git clone --bare <overlay remote> ~/.team-overlay.git
# add the overlay() function to ~/.bashrc, then:
overlay config status.showUntrackedFiles no
overlay checkout main
ln -sf ~/work/team-repo/.overlay-exclude ~/.team-overlay.git/info/exclude
```

The checkout puts the private files back into the clone, the whitelist
included, which is why it is worth keeping the whitelist in a tracked file.
Add the private paths to the new clone's `.git/info/exclude` again (step 2):
that file is never versioned.

## Cheat sheet

```bash
overlay status                 # uncommitted private changes
overlay status -uall           # what the whitelist lets in
overlay ls-files               # tracked private files
overlay add -u && overlay commit -m "..." && overlay push

cd ~/git-remotes/team-overlay.git
git instaweb --httpd=python --port=1234 --start     # http://localhost:1234
git instaweb --stop
```
