import jax
import pytest

from forgeon.devices import check_cross_device, data_mesh, describe_hardware, time_bf16_matmul


def test_hardware_is_read_from_jax():
    info = describe_hardware()
    assert info["device_count"] == len(jax.devices()) == 8
    assert info["platform"] == "cpu"
    assert info["host_memory_bytes"] > 0 and info["free_disk_bytes"] > 0


@pytest.mark.parametrize("count", [1, 2, 8])
def test_result_does_not_depend_on_device_count(count):
    result = check_cross_device(data_mesh(jax.devices()[:count]))
    assert result == {"devices_used": count, "sum_correct": True, "all_pairs_correct": True}


def test_eight_devices_equal_one():
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec

    x = np.random.default_rng(0).standard_normal((64, 16)).astype("float32")
    one = jax.jit(lambda v: (v @ v.T).sum())(x)
    sharded = jax.device_put(x, NamedSharding(data_mesh(), PartitionSpec("data")))
    assert len(sharded.sharding.device_set) == 8
    np.testing.assert_allclose(jax.jit(lambda v: (v @ v.T).sum())(sharded), one, rtol=1e-5)


def test_timing_reports_finite_positive_numbers():
    result = time_bf16_matmul(data_mesh(), size=32, steps_per_call=50, timed_calls=2)
    assert result["finite"] and len(result["call_seconds"]) == 2
    assert result["median_teraflops_all_devices"] > 0
