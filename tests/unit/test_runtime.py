import json
import zipfile
from types import SimpleNamespace

import pytest

from vnli.cli.app import Application
from vnli.lib.experiment import SeedAggregator
from vnli.lib.paths import ProjectPaths
from vnli.lib.reporting import LatexTableExporter
from vnli.lib.runtime import ProjectPackager, RuntimeFactory
from vnli.lib.runtime.base import CommandExecutor
from vnli.lib.runtime.environment import EnvironmentFile
from vnli.lib.runtime.modal import ModalVolumeReader
from vnli.lib.storage import HuggingFaceStore


class Recorder(CommandExecutor):
    def __init__(self, fail_on=None):
        self.commands, self.environments, self.fail_on = [], [], fail_on

    def run(self, command, env=None):
        self.commands.append(list(command))
        self.environments.append(env)
        if self.fail_on and self.fail_on in command:
            raise RuntimeError("remote failure")


JOB = ["train", "--config", "configs/grip/main.yaml", "--dataset", "vinli", "--seed", "42"]


class TestPackager:
    def test_secrets_data_and_outputs_are_never_packed(self, tmp_path):
        for name in ("src/a.py", "src/.env", "configs/x.yaml", ".env", "data/d.csv",
                     "outputs/r.json", "src/w.pt", "src/__pycache__/a.pyc", "README.md"):
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_text("x")
        names = zipfile.ZipFile(ProjectPackager(tmp_path).pack()).namelist()
        assert names == ["vietnamese-nli/README.md", "vietnamese-nli/configs/x.yaml",
                         "vietnamese-nli/src/a.py"]


@pytest.fixture
def project(tmp_path, paths, monkeypatch):
    for key in EnvironmentFile.FORWARDED:
        monkeypatch.delenv(key, raising=False)
    root = tmp_path / "project"
    (root / "configs").mkdir(parents=True)
    (root / "configs/runtime").symlink_to(paths.configs / "runtime")
    return ProjectPaths(root)


class TestEnvironmentFile:
    def test_alias_is_loaded_and_existing_variables_win(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "")
        monkeypatch.delenv("HF_TOKEN")
        monkeypatch.setenv("WANDB_API_KEY", "shell")
        (tmp_path / ".env").write_text("HUGGING_FACE = 'abc'\nWANDB_API_KEY=file\nHF_TOKEN=\n")
        EnvironmentFile.load(tmp_path / ".env")
        assert EnvironmentFile.secrets()["HF_TOKEN"] == "abc"
        assert EnvironmentFile.secrets()["WANDB_API_KEY"] == "shell"


class TestColabRuntime:
    def test_command_sequence(self, project):
        recorder = Recorder()
        RuntimeFactory.create("colab", project, {"gpu": "L4"}, recorder).submit([JOB])
        assert [command[1] for command in recorder.commands] == [
            "new", "upload", "exec", "download", "stop"]
        assert recorder.commands[0] == ["colab", "new", "-s", "vnli", "--gpu", "L4"]
        assert recorder.commands[2][-2:] == ["--timeout", "0"]

    def test_secrets_do_not_appear_in_any_command(self, project, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "top-secret")
        recorder = Recorder()
        RuntimeFactory.create("colab", project, None, recorder).submit([JOB])
        assert "top-secret" not in json.dumps(recorder.commands)
        assert sum(command[1] == "upload" for command in recorder.commands) == 2

    def test_a_failed_session_is_kept_for_rescue(self, project, capsys):
        recorder = Recorder(fail_on="exec")
        with pytest.raises(RuntimeError):
            RuntimeFactory.create("colab", project, None, recorder).submit([JOB])
        assert recorder.commands[-1][1] == "exec"
        assert "colab stop -s vnli" in capsys.readouterr().err

    def test_remote_script_compiles_and_keeps_unicode_arguments(self, project):
        script = RuntimeFactory.create("colab", project, None, Recorder()).script(
            [[*JOB, "--set", "model.x=\"tiếng Việt's\""]])
        compile(script, "run.py", "exec")


class TestModalRuntime:
    def test_jobs_and_gpu_are_forwarded(self, project):
        recorder = Recorder()
        RuntimeFactory.create("modal_h200", project, None, recorder).submit([JOB, JOB])
        command = recorder.commands[0]
        assert command[:3] == ["modal", "run", "--detach"]
        assert json.loads(command[-1]) == [JOB, JOB]
        assert recorder.environments[0]["VNLI_MODAL_GPU"] == "H200"


class TestModalVolumeReader:
    def test_results_are_copied_without_checkpoints(self, tmp_path):
        names = ["outputs/runs/a/result.json", "outputs/runs/a/best.pt",
                 "outputs/runs/a/resume.pt", "outputs/runs/a/.result.json.1.tmp"]
        volume = SimpleNamespace(
            listdir=lambda path, recursive: [
                SimpleNamespace(path=name, type=SimpleNamespace(name="FILE"), size=len(name),
                                mtime=0) for name in names],
            read_file=lambda path: [path.encode()])
        reader = ModalVolumeReader(tmp_path, volume)
        assert [p.name for p in reader.fetch()] == ["result.json"]
        assert reader.fetch() == []  # unchanged files are skipped
        assert [p.name for p in reader.fetch(checkpoints=True)] == ["best.pt"]


class TestSubmitCommand:
    def test_jobs_are_relative_and_parse_as_train_commands(self, paths):
        app = Application(paths)
        args = app.parser.parse_args(["submit", "--runtime", "colab", "--config",
                                      "configs/grip/readouts", "--dataset", "vinli", "--seed",
                                      "42", "--smoke", "--set", "training.epochs=1"])
        jobs = app.commands["submit"].jobs(args)
        assert len(jobs) == 3
        parsed = app.parser.parse_args(jobs[0])
        assert parsed.config == "configs/grip/readouts/cls_mlp.yaml"
        assert parsed.smoke and parsed.overrides == ["training.epochs=1"]


    def test_preflight_jobs_keep_overrides(self, paths):
        app = Application(paths)
        args = app.parser.parse_args(["submit", "--preflight", "--runtime", "colab", "--config",
                                      "configs/grip/main.yaml", "--dataset", "vinli", "--seed",
                                      "42", "--set", "storage.backend=none"])
        job = app.commands["submit"].jobs(args)[0]
        assert job[0] == "preflight"
        assert app.parser.parse_args(job).overrides == ["storage.backend=none"]


class TestHuggingFaceStore:
    class Api:
        def __init__(self, files):
            self.files = files

        def whoami(self):
            return {"name": "someone"}

        def create_repo(self, repository, private, exist_ok):
            self.repository, self.private = repository, private

        def upload_folder(self, **options):
            self.options = options
            return SimpleNamespace(oid="abc")

        def list_repo_files(self, repository, revision):
            return self.files

    def test_private_upload_excludes_resume_state(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HF_NAMESPACE", raising=False)
        api = self.Api(["best.pt", "manifest.json", "result.json"])
        url = HuggingFaceStore(api=api).upload(tmp_path / "run-1")
        assert api.private and "resume.pt" in api.options["ignore_patterns"]
        assert url.endswith("someone/vnli-run-1/tree/abc")

    def test_public_upload_excludes_dataset_text(self, tmp_path):
        api = self.Api(["best.pt", "manifest.json", "result.json"])
        HuggingFaceStore(private=False, api=api).upload(tmp_path / "run-1")
        assert api.private is False
        assert "*_samples.csv" in api.options["ignore_patterns"]

    def test_visibility_mismatch_is_refused(self):
        api = self.Api([])
        api.repo_info = lambda repository: SimpleNamespace(private=True)
        with pytest.raises(RuntimeError, match="another visibility"):
            HuggingFaceStore(private=False, api=api).check("run-1")

    def test_incomplete_upload_is_an_error(self, tmp_path):
        with pytest.raises(RuntimeError, match="incomplete"):
            HuggingFaceStore(api=self.Api(["best.pt"])).upload(tmp_path / "run-1")


    def test_restore_ignores_repositories_without_a_result(self, tmp_path):
        api = self.Api([])
        api.repo_exists = lambda repository: True
        api.file_exists = lambda repository, name: False
        assert not HuggingFaceStore(api=api).restore("run-1", tmp_path)


class TestReporting:
    def test_sample_standard_deviation_and_latex(self):
        results = [{"method": "grip", "name": "main", "label": "A & B", "dataset": "vinli",
                    "seed": seed, "test": {"macro_f1": score}}
                   for seed, score in ((1, 0.80), (2, 0.82), (3, 0.84))]
        rows = SeedAggregator.aggregate(results)
        assert rows[0]["mean"] == pytest.approx(82) and rows[0]["std"] == pytest.approx(2)
        assert r"A \& B & 82.00 $\pm$ 2.00 (n=3) \\" in LatexTableExporter().export(rows)
