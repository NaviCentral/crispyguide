"""Push the committed code to a machine over SSH and restart it there.

    python scripts/deploy.py friday
    python scripts/deploy.py haruhi friday

The target needs only SSH key access and git. Nothing is pulled from GitHub:
HEAD is packed into a git bundle, copied over, and checked out on the target.
Tracked files on the target are overwritten; untracked ones (.env, data, .venv)
are left alone.

A plain `git push` is not used because Windows OpenSSH with the default cmd
shell cannot parse the quoted path git sends.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

REMOTE_DIR = "crispyguide"  # relative to the SSH user's home directory

# `ssh` is a Host alias from ~/.ssh/config. `after` runs on the target in its
# login shell, so friday's is cmd syntax and haruhi's is sh syntax.
TARGETS = {
    "haruhi": {
        "ssh": "haruhi",
        "after": f"cd {REMOTE_DIR} && docker compose up -d --build",
    },
    # pip is run from the base Python with --no-warn-script-location because
    # SSH sessions on friday are elevated, and pip's PATH check crashes there on
    # a junction in the user's PATH (WinError 448, untrusted mount point).
    # `python -m venv` with pip would hit the same crash during ensurepip.
    "friday": {
        "ssh": "friday",
        "after": (
            f"cd {REMOTE_DIR} && (if not exist .venv python -m venv --without-pip .venv) "
            r"&& python -m pip --python .venv\Scripts\python.exe install -q "
            "--no-warn-script-location pip -e ."
        ),
    },
}

REPO = Path(__file__).resolve().parent.parent


def run(*cmd: str) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, check=True)


def deploy(name: str) -> None:
    target = TARGETS[name]
    host = target["ssh"]
    bundle_name = f"{REMOTE_DIR}.bundle"
    with tempfile.TemporaryDirectory() as tmp:
        bundle = str(Path(tmp) / bundle_name)
        run("git", "bundle", "create", "-q", bundle, "HEAD")
        run("scp", "-q", "-o", "BatchMode=yes", bundle, f"{host}:{bundle_name}")
    run(
        "ssh", "-o", "BatchMode=yes", host,
        f"git init -q {REMOTE_DIR} "
        f"&& git -C {REMOTE_DIR} fetch -q ../{bundle_name} HEAD "
        f"&& git -C {REMOTE_DIR} reset -q --hard FETCH_HEAD",
    )
    run("ssh", "-o", "BatchMode=yes", host, target["after"])
    print(f"deployed to {name}")


def main(argv: list[str]) -> int:
    names = argv or []
    unknown = [n for n in names if n not in TARGETS]
    if not names or unknown:
        print(f"usage: deploy.py <{'|'.join(TARGETS)}> ...", file=sys.stderr)
        return 2
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()
    if dirty:
        print("note: uncommitted changes are not deployed; only HEAD is.", file=sys.stderr)
    for name in names:
        try:
            deploy(name)
        except subprocess.CalledProcessError as exc:
            print(f"deploy to {name} failed at: {' '.join(exc.cmd[:3])} ...", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
