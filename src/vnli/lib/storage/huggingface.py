from __future__ import annotations

import os
from pathlib import Path

from vnli.lib.storage.base import BaseArtifactStore


class HuggingFaceStore(BaseArtifactStore):
    """One model repository per run, verified after upload.

    Public repositories never receive files that quote sentences from the datasets.
    """

    DATASET_TEXT = ("*_samples.csv",)

    def __init__(self, private: bool = True, api=None):
        from huggingface_hub import HfApi

        self.private = private
        self.api = api or HfApi(token=os.environ.get("HF_TOKEN") or None)

    def check(self, run_id: str) -> None:
        """Creating the repository first proves that the token can write."""
        repository = self._repository(run_id)
        self.api.create_repo(repository, private=self.private, exist_ok=True)
        if bool(self.api.repo_info(repository).private) != self.private:
            raise RuntimeError(f"{repository} already exists with another visibility. Change it "
                               "on Hugging Face, or set storage.private accordingly.")

    @property
    def ignored(self) -> list[str]:
        return [*self.EXCLUDED, *(() if self.private else self.DATASET_TEXT)]

    def _namespace(self) -> str:
        return os.environ.get("HF_NAMESPACE") or self.api.whoami()["name"]

    def _repository(self, run_id: str) -> str:
        return f"{self._namespace()}/vnli-{run_id}"

    def upload(self, run_dir: Path) -> str:
        run_dir = Path(run_dir)
        repository = self._repository(run_dir.name)
        self.api.create_repo(repository, private=self.private, exist_ok=True)
        commit = self.api.upload_folder(repo_id=repository, folder_path=str(run_dir),
                                        ignore_patterns=self.ignored)
        stored = set(self.api.list_repo_files(repository, revision=commit.oid))
        missing = {"best.pt", "manifest.json", "result.json"} - stored
        if missing:
            raise RuntimeError(f"Upload to {repository} is incomplete: {sorted(missing)}")
        return f"https://huggingface.co/{repository}/tree/{commit.oid}"

    def restore(self, run_id: str, run_dir: Path) -> bool:
        repository = self._repository(run_id)
        if not (self.api.repo_exists(repository)
                and self.api.file_exists(repository, "result.json")):
            return False
        self.api.snapshot_download(repository, local_dir=str(run_dir))
        return True
