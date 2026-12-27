from forgeon.devices import simulate_cpu_devices

# Must happen before any test uses JAX.
simulate_cpu_devices(8)
