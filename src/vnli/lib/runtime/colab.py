"""Automates the notebook workflow through the official Colab CLI."""
from __future__ import annotations

import json
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from vnli.lib.runtime.base import BaseRuntime
from vnli.lib.runtime.environment import EnvironmentFile
from vnli.lib.runtime.packager import ProjectPackager


class ColabRuntime(BaseRuntime):
    """Pack, upload, run, download reports, stop.

    A failed session is left running so its outputs can still be rescued.
    """

    PROJECT = "/content/vietnamese-nli"
    REPORTS = "/content/vnli-reports.zip"
    SECRETS = "/content/.vnli-secrets.json"

    REMOTE_SCRIPT = '''
import json, os, pathlib, subprocess, sys, zipfile
project = pathlib.Path({project!r})
zipfile.ZipFile("/content/vietnamese-nli.zip").extractall("/content")
secrets = pathlib.Path({secrets!r})
if secrets.exists():
    os.environ.update(json.loads(secrets.read_text()))
    secrets.unlink()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e",
                str(project) + "[gpu,tracking,report]"], check=True)
for job in json.loads({jobs!r}):
    process = subprocess.Popen([sys.executable, "-m", "vnli.cli.app", *job], cwd=project,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               env={{**os.environ, "PYTHONPATH": str(project / "src")}})
    for line in process.stdout:
        print(line, end="", flush=True)
    if process.wait():
        raise SystemExit("vnli " + " ".join(job) + " failed")
outputs = project / "outputs"
with zipfile.ZipFile({reports!r}, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in outputs.rglob("*"):
        if path.is_file() and path.suffix != ".pt":
            archive.write(path, path.relative_to(project))
print("VNLI_JOBS_COMPLETE")
'''

    def script(self, jobs: Sequence[Sequence[str]]) -> str:
        return self.REMOTE_SCRIPT.format(
            project=self.PROJECT, secrets=self.SECRETS, reports=self.REPORTS,
            jobs=json.dumps([list(job) for job in jobs]))

    def submit(self, jobs: Sequence[Sequence[str]]) -> None:
        session = self.options["session"]
        archive = ProjectPackager(self.paths.root).pack()
        target = self.paths.outputs / f"colab-{session}-reports.zip"
        self.executor.run(["colab", "new", "-s", session, "--gpu", self.options["gpu"]])
        try:
            with tempfile.TemporaryDirectory() as folder:
                script = Path(folder) / "run.py"
                script.write_text(self.script(jobs), encoding="utf-8")
                self._upload(session, archive, "/content/vietnamese-nli.zip")
                secrets = EnvironmentFile.secrets()
                if secrets:
                    secret_file = Path(folder) / "secrets.json"
                    secret_file.touch(mode=0o600)
                    secret_file.write_text(json.dumps(secrets), encoding="utf-8")
                    self._upload(session, secret_file, self.SECRETS)
                self.executor.run(["colab", "exec", "-s", session, "-f", str(script),
                                   "--timeout", "0"])
            target.parent.mkdir(parents=True, exist_ok=True)
            # The archive exists only when every job succeeded.
            self.executor.run(["colab", "download", "-s", session, self.REPORTS, str(target)])
        except BaseException:
            print(f"Colab session {session!r} is still running and may consume compute units. "
                  f"Rescue its outputs, then run: colab stop -s {session}", file=sys.stderr)
            raise
        self.executor.run(["colab", "stop", "-s", session])
        print(f"Reports saved to {target}")

    def _upload(self, session: str, local: Path, remote: str) -> None:
        self.executor.run(["colab", "upload", "-s", session, str(local), remote])
