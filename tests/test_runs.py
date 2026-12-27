import json
from types import SimpleNamespace

import pytest

from forgeon.cli import main
from forgeon.config import SmokeConfig, config_hash, repo_root
from forgeon.runlog import Run, file_sha256
from forgeon.smoke import SmokeError, exchange_records, run_smoke

CONFIG = SmokeConfig(name="t", expected_devices=8, matrix_size=16, steps_per_call=2, timed_calls=1)


def read(run):
    return json.loads((run.folder / "run.json").read_text(encoding="utf-8"))


def metrics(run):
    return [json.loads(x) for x in (run.folder / "metrics.jsonl").read_text().splitlines()]


def test_record_has_every_required_field(tmp_path):
    data = tmp_path / "d.txt"
    data.write_text("x")
    with Run(CONFIG, {"device_count": 8}, [data], root=tmp_path) as run:
        assert read(run)["status"] == "running"
        run.log(step=1, loss=float("nan"))
    record = read(run)
    for field in ("started", "finished", "config", "seed", "code", "packages", "hardware"):
        assert record[field] is not None, field
    assert record["status"] == "finished"
    assert record["config_hash"] == config_hash(CONFIG)
    assert record["packages"]["jax"] == "0.7.2"
    assert record["data_sha256"] == {"d.txt": file_sha256(data)}
    assert metrics(run)[0]["loss"] == "nan"


def test_failed_run_is_recorded_without_its_message(tmp_path):
    with pytest.raises(ValueError), Run(CONFIG, {}, root=tmp_path) as run:
        raise ValueError("private detail")
    assert read(run)["status"] == "failed"
    assert "private detail" not in (run.folder / "run.json").read_text()


def test_smoke_passes_on_eight_devices_and_fails_on_a_wrong_count(tmp_path):
    run = run_smoke(CONFIG, root=tmp_path)
    assert [m["check"] for m in metrics(run)] == ["cross_device", "bf16_timing"]
    wrong = SmokeConfig(name="wrong", expected_devices=4)
    with pytest.raises(SmokeError, match="expected 4 devices, found 8"):
        run_smoke(wrong, root=tmp_path)


class FakeHub:
    def __init__(self, folder, private=True):
        self.folder, self.private = folder, private

    def create_repo(self, repo_id, private, exist_ok):
        assert private and exist_ok

    def repo_info(self, repo_id):
        return SimpleNamespace(private=self.private)

    def list_repo_files(self, repo_id):
        return [p.relative_to(self.folder).as_posix() for p in self.folder.rglob("*.json")]

    def hf_hub_download(self, repo_id, name):
        return str(self.folder / name)

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id):
        target = self.folder / path_in_repo
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path_or_fileobj)


def test_second_session_reads_the_first(tmp_path):
    hub = FakeHub(tmp_path / "hub")
    first, second = (run_smoke(CONFIG, root=tmp_path / "runs") for _ in range(2))
    assert exchange_records(first, hub, "u/r")["earlier_sessions_read"] == []
    result = exchange_records(second, hub, "u/r")
    assert result["earlier_sessions_read"] == [first.id]
    (hub.folder / result["saved"]).write_text("{}")
    with pytest.raises(SmokeError, match="checksum"):
        exchange_records(first, hub, "u/r")


def test_public_storage_is_refused(tmp_path):
    run = run_smoke(CONFIG, root=tmp_path / "runs")
    hub = FakeHub(tmp_path / "hub", private=False)
    with pytest.raises(SmokeError, match="public"):
        exchange_records(run, hub, "u/r")
    assert not hub.folder.exists()


def test_command_line(tmp_path, capsys):
    assert main(["config", str(repo_root() / "configs/smoke.yaml")]) == 0
    assert len(capsys.readouterr().out.strip()) == 64
    bad = tmp_path / "bad.yaml"
    bad.write_text("nam: x\n")
    assert main(["config", str(bad)]) == 2
    assert "unknown settings" in capsys.readouterr().err
