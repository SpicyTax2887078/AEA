"""Record run provenance and stage diagnostics."""

import hashlib
import logging
from pathlib import Path
import platform
import subprocess


def provenance():
    root = Path(__file__).resolve().parents[3]
    digest = hashlib.sha256()
    for path in sorted((root/"src").rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    result = {"python":platform.python_version(), "source_sha256":digest.hexdigest()}
    commit = subprocess.run(["git","-C",str(root),"rev-parse","HEAD"],capture_output=True,text=True)
    result["git_commit"] = commit.stdout.strip() if commit.returncode == 0 else None
    return result


def configure():
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(name)s %(message)s")
