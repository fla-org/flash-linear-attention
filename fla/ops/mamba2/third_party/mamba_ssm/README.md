# Vendored mamba-ssm kernels

Files under this directory are copied from [state-spaces/mamba](https://github.com/state-spaces/mamba) v2.3.2.post1 (commit `a14b1dff0454a3bc27d9eb31355dc01e4b2490ec`) by `scripts/sync_mamba_ssm.py`, so that `fla.layers.mamba2` does not need `mamba_ssm` installed.
They are licensed under the Apache License 2.0 in [LICENSE](LICENSE).

The only modification is that `from mamba_ssm...` imports are rewritten to `from fla.ops.mamba2.third_party.mamba_ssm...`, and the package `__init__.py` files are empty.
Only the entry points that `fla.ops.mamba2` exposes are supported: other functions here, such as `ssd_selective_scan`, may import upstream modules that are not vendored.
Do not edit these files by hand; run the script against a newer upstream release instead.
