"""The Phase 1 smoke test: hardware, exact cross-device maths, speed, and saved files."""

import hashlib
import json
from pathlib import Path

from forgeon.config import SmokeConfig
from forgeon.devices import check_cross_device, data_mesh, describe_hardware, time_bf16_matmul
from forgeon.runlog import Run


class SmokeError(RuntimeError):
    pass


def run_smoke(config: SmokeConfig, root=None) -> Run:
    hardware = describe_hardware()
    with Run(config, hardware, root=root) as run:
        if hardware["device_count"] != config.expected_devices:
            raise SmokeError(
                f"expected {config.expected_devices} devices, "
                f"found {hardware['device_count']} ({hardware['device_kind']})"
            )
        mesh = data_mesh()
        maths = check_cross_device(mesh, config.seed)
        run.log(check="cross_device", **maths)
        if not (maths["sum_correct"] and maths["all_pairs_correct"]):
            raise SmokeError(f"cross-device result is wrong: {maths}")
        timing = time_bf16_matmul(
            mesh, config.matrix_size, config.steps_per_call, config.timed_calls, config.seed
        )
        run.log(check="bf16_timing", **timing)
        if not timing["finite"]:
            raise SmokeError("the BF16 timing test produced NaN or infinity")
    return run


def exchange_records(run: Run, api, repo_id: str) -> dict:
    """Read what earlier sessions saved, then save this session's record.

    `api` is a huggingface_hub.HfApi that already holds the token. The file name contains the
    checksum of its content, so a damaged or changed file is noticed.
    """
    api.create_repo(repo_id, private=True, exist_ok=True)
    if not api.repo_info(repo_id).private:
        raise SmokeError(f"{repo_id} is public. Make it private or choose another name")

    earlier = []
    for name in sorted(api.list_repo_files(repo_id)):
        if name.startswith("smoke/") and name.endswith(".json"):
            content = Path(api.hf_hub_download(repo_id, name)).read_bytes()
            if hashlib.sha256(content).hexdigest()[:16] not in name:
                raise SmokeError(f"{name} does not match its checksum")
            earlier.append(json.loads(content)["run_id"])

    content = (run.folder / "run.json").read_bytes()
    name = f"smoke/{run.id}-{hashlib.sha256(content).hexdigest()[:16]}.json"
    api.upload_file(path_or_fileobj=content, path_in_repo=name, repo_id=repo_id)
    result = {"saved": name, "earlier_sessions_read": earlier}
    run.log(check="storage", **result)
    return result
