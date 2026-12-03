"""Push the committed code to a machine over SSH and install it there.

    python scripts/deploy.py haruhi
    python scripts/deploy.py haruhi friday

The target needs only SSH key access and git. Nothing is pulled from GitHub:
HEAD is packed into a git bundle, copied over, and checked out on the target.
Tracked files on the target are overwritten; untracked and ignored ones (.env,
data, logs, notebooks, .venv) are left alone.

Run this from PowerShell, not Git Bash: it relies on the Windows OpenSSH agent
for keys, which Git Bash's ssh does not use.

A plain `git push` is not used because friday's SSH shell is Windows cmd, which
cannot parse the quoted path git sends.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

BUNDLE = "crispyguide.bundle"  # copied to the SSH user's home directory
SERVICES = ("web", "lake", "jupyter", "scheduler")

# haruhi (macOS): code in ~/crispyguide, run by the LaunchDaemons that
# deploy/macos/install-services.sh installs. Remote shell is zsh.
HARUHI = " && ".join(
    [
        "git init -q crispyguide",
        f"git -C crispyguide fetch -q ../{BUNDLE} HEAD",
        "git -C crispyguide reset -q --hard FETCH_HEAD",
        f"rm -f {BUNDLE}",
        "cd crispyguide",
        "{ [ -x .venv/bin/python ] || /opt/homebrew/bin/python3.13 -m venv .venv; }",
        ".venv/bin/python -m pip install -q --upgrade pip",
        ".venv/bin/python -m pip install -q -e '.[research,webull,ask,ml,filings]'",
        "if [ -f /Library/LaunchDaemons/com.crispyguide.web.plist ]; then "
        + " && ".join(
            f"sudo -n /bin/launchctl kickstart -k system/com.crispyguide.{s}" for s in SERVICES
        )
        + " && echo services restarted; "
        "else echo 'services not installed yet: run deploy/macos/install-services.sh once as an admin'; fi",
    ]
)

# friday (Windows): the code runs inside WSL2 (Ubuntu), because Smart App
# Control on the Windows side blocks Python's unsigned compiled modules. The
# SSH shell is cmd, which hands the quoted script to bash inside WSL.
FRIDAY_DISTRO = "Ubuntu-24.04"
FRIDAY_WINDOWS_HOME = "/mnt/c/Users/stebe"  # where scp puts the bundle, seen from WSL
FRIDAY = (
    f'wsl -d {FRIDAY_DISTRO} -e bash -lc "set -e; '
    "git init -q ~/crispyguide; cd ~/crispyguide; "
    f"git fetch -q {FRIDAY_WINDOWS_HOME}/{BUNDLE} HEAD; git reset -q --hard FETCH_HEAD; "
    f"rm -f {FRIDAY_WINDOWS_HOME}/{BUNDLE}; "
    "[ -x .venv/bin/python ] || python3 -m venv .venv; "
    ".venv/bin/python -m pip install -q --upgrade pip; "
    ".venv/bin/python -m pip install -q -e '.[ml,filings]'; "
    'echo installed in WSL"'
)

TARGETS = {"haruhi": HARUHI, "friday": FRIDAY}

REPO = Path(__file__).resolve().parent.parent


def run(*cmd: str) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, check=True)


def deploy(host: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        bundle = str(Path(tmp) / BUNDLE)
        run("git", "bundle", "create", "-q", bundle, "HEAD")
        run("scp", "-q", "-o", "BatchMode=yes", bundle, f"{host}:{BUNDLE}")
    run("ssh", "-o", "BatchMode=yes", host, TARGETS[host])
    print(f"deployed to {host}")


def main(argv: list[str]) -> int:
    unknown = [n for n in argv if n not in TARGETS]
    if not argv or unknown:
        print(f"usage: deploy.py <{'|'.join(TARGETS)}> ...", file=sys.stderr)
        return 2
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()
    if dirty:
        print("note: uncommitted changes are not deployed; only HEAD is.", file=sys.stderr)
    for host in argv:
        try:
            deploy(host)
        except subprocess.CalledProcessError as exc:
            print(f"deploy to {host} failed at: {' '.join(exc.cmd[:3])} ...", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
