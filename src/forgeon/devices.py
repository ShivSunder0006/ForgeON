"""Hardware setup. Type and device count are always read at start-up, never assumed."""

import os
import shutil
import time

import jax
import jax.numpy as jnp
import numpy as np
import psutil
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P


def simulate_cpu_devices(count: int) -> None:
    """Split the CPU into several JAX devices. Call before any other JAX operation."""
    jax.config.update("jax_platforms", "cpu")
    jax.config.update("jax_num_cpu_devices", count)


def data_mesh(devices=None) -> jax.sharding.Mesh:
    """One axis, "data", over all given devices (default: every device present)."""
    return jax.sharding.Mesh(np.array(devices if devices is not None else jax.devices()), ("data",))


def describe_hardware() -> dict:
    devices = jax.devices()
    stats = devices[0].memory_stats() or {}
    return {
        "platform": devices[0].platform,
        "device_kind": devices[0].device_kind,
        "device_count": len(devices),
        "process_count": jax.process_count(),
        "device_memory_bytes": stats.get("bytes_limit"),
        "host_memory_bytes": psutil.virtual_memory().total,
        "cpu_count": os.cpu_count(),
        "free_disk_bytes": shutil.disk_usage(os.getcwd()).free,
    }


def check_cross_device(mesh, seed: int = 0) -> dict:
    """Compare a sum and an all-pairs BF16 product with NumPy, exactly.

    Entries are 0 or 1 and rows have 128 numbers, so every product is a whole number up to
    128, which BF16 stores without rounding. The all-pairs product needs rows from every
    device, like the training loss will.
    """
    rows = 4 * mesh.size
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 2, (rows, 128))
    b = rng.integers(0, 2, (rows, 128))
    sharding = NamedSharding(mesh, P("data"))
    a_dev = jax.device_put(a.astype(jnp.bfloat16), sharding)
    b_dev = jax.device_put(b.astype(jnp.bfloat16), sharding)
    scores = np.asarray(jax.jit(lambda x, y: x @ y.T)(a_dev, b_dev).astype(jnp.float32))
    total = float(jax.jit(lambda x: x.astype(jnp.float32).sum())(a_dev))
    return {
        "devices_used": len(a_dev.sharding.device_set),
        "sum_correct": total == float(a.sum()),
        "all_pairs_correct": bool(np.array_equal(scores, a @ b.T)),
    }


def time_bf16_matmul(mesh, size: int, steps_per_call: int, timed_calls: int, seed: int = 0) -> dict:
    """Time repeated BF16 matrix products, one independent chain per device.

    This is a best case for the chip. It says nothing about training speed.
    """
    rng = np.random.default_rng(seed)
    # This scale keeps values finite over many products.
    base = (rng.standard_normal((size, size)) / np.sqrt(size)).astype(jnp.bfloat16)
    stacked = np.broadcast_to(base, (mesh.size, size, size))
    x = jax.device_put(stacked, NamedSharding(mesh, P("data")))

    @jax.jit
    def chain(x, w):
        return jax.lax.fori_loop(0, steps_per_call, lambda _, y: y @ w, x)

    start = time.perf_counter()
    chain(x, x).block_until_ready()
    first = time.perf_counter() - start
    seconds = []
    for _ in range(timed_calls):
        start = time.perf_counter()
        out = chain(x, x).block_until_ready()
        seconds.append(time.perf_counter() - start)
    operations = 2 * size**3 * steps_per_call * mesh.size
    return {
        "matrix_size": size,
        "first_call_seconds": first,
        "call_seconds": seconds,
        "median_teraflops_all_devices": operations / float(np.median(seconds)) / 1e12,
        "finite": bool(jnp.isfinite(out).all()),
    }
