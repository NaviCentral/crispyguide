"""Train the models on friday's GPU and install them on haruhi.

    python scripts/ml.py train

1. friday refreshes its copy of the lake from haruhi (cg mirror).
2. friday trains walk-forward on the GPU (cg ml train --device cuda).
3. The models come back through this machine and replace haruhi's data/ml, so
   friday needs no access to haruhi beyond reading the lake.

Deploy the same commit to both machines first (scripts/deploy.py haruhi friday).
Run from PowerShell, for the Windows OpenSSH agent's keys, as deploy.py does.
Retrain about once a month, once a new month's returns are in.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deploy import FRIDAY_DISTRO, FRIDAY_WINDOWS_HOME, run  # noqa: E402

LAKE_URL = "http://haruhi.home.arpa:8502"
ARCHIVE = "crispyguide-ml.tgz"  # in the SSH user's home directory on each machine

FRIDAY_TRAIN = (
    f'wsl -d {FRIDAY_DISTRO} -e bash -lc "set -e; cd ~/crispyguide; '
    f".venv/bin/cg mirror {LAKE_URL}; "
    ".venv/bin/cg ml train --device cuda; "
    f"tar czf {FRIDAY_WINDOWS_HOME}/{ARCHIVE} -C data --exclude='*.new' --exclude='*.old' ml\""
)
HARUHI_INSTALL = " && ".join([
    "cd ~/crispyguide/data",
    "rm -rf ml.incoming && mkdir ml.incoming",
    f"tar xzf ~/{ARCHIVE} -C ml.incoming",
    "rm -rf ml.old && { [ ! -d ml ] || mv ml ml.old; }",
    "mv ml.incoming/ml ml",
    f"rm -rf ml.incoming ml.old ~/{ARCHIVE}",
    "cd ~/crispyguide && .venv/bin/cg ml status",
])


def train() -> None:
    run("ssh", "-o", "BatchMode=yes", "friday", FRIDAY_TRAIN)
    with tempfile.TemporaryDirectory() as tmp:
        local = str(Path(tmp) / ARCHIVE)
        run("scp", "-q", "-o", "BatchMode=yes", f"friday:{ARCHIVE}", local)
        run("ssh", "-o", "BatchMode=yes", "friday", f"del {ARCHIVE}")
        run("scp", "-q", "-o", "BatchMode=yes", local, f"haruhi:{ARCHIVE}")
    run("ssh", "-o", "BatchMode=yes", "haruhi", HARUHI_INSTALL)
    print("models installed on haruhi")


def main(argv: list[str]) -> int:
    if argv != ["train"]:
        print("usage: ml.py train", file=sys.stderr)
        return 2
    try:
        train()
    except subprocess.CalledProcessError as exc:
        print(f"failed at: {' '.join(exc.cmd[:3])} ...", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
