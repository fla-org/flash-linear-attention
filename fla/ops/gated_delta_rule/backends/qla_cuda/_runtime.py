# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
# Copyright 2026 Co-developed by KDA (Kernel Design Agents)

"""Build checked CUDA sources and launch their exported ABI."""

import ctypes
import hashlib
import inspect
import json
from functools import cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import CUDA_HOME

ROOT = Path(__file__).resolve().parent


def binding_key(frame, ordinal):
    names = inspect.getargvalues(frame).args
    signature = json.dumps(
        [
            frame.f_globals["__name__"].split(".")[-1],
            frame.f_code.co_name,
            {name: frame.f_locals[name] for name in names},
        ],
        sort_keys=True,
    )
    return f"{signature}:{ordinal}"


@cache
def records():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    if not manifest["complete"]:
        raise ValueError("Incomplete CUDA export")
    return manifest["bindings"]


@cache
def compile_ptx(filename, digest, options):
    source = ROOT / filename
    payload = source.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"Artifact digest mismatch: {source.name}")
    if CUDA_HOME is None:
        raise RuntimeError("CUDA toolkit headers are required; set CUDA_HOME")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up the exported configuration before CUDA graph capture")
    for directory in ("lib64", "lib"):
        library = Path(CUDA_HOME) / directory / "libnvrtc.so.13"
        if library.is_file():
            ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
            break
    from cuda.bindings import nvrtc

    def check(status, operation):
        if int(status) != 0:
            raise RuntimeError(f"NVRTC {operation} failed: {status}")

    status, program = nvrtc.nvrtcCreateProgram(payload, source.name.encode(), 0, [], [])
    check(status, "program creation")
    try:
        flags = ["--gpu-architecture=sm_103a", "-std=c++17", "-default-device"]
        flags += ["-I" + str(Path(CUDA_HOME) / "include"), *options]
        encoded = [value.encode() for value in flags]
        (status,) = nvrtc.nvrtcCompileProgram(program, len(encoded), encoded)
        if int(status) != 0:
            _, size = nvrtc.nvrtcGetProgramLogSize(program)
            log = b"\0" * size
            nvrtc.nvrtcGetProgramLog(program, log)
            raise RuntimeError(log.rstrip(b"\0").decode())
        status, size = nvrtc.nvrtcGetPTXSize(program)
        check(status, "PTX size")
        result = b"\0" * size
        (status,) = nvrtc.nvrtcGetPTX(program, result)
        check(status, "PTX retrieval")
        return result.rstrip(b"\0")
    finally:
        nvrtc.nvrtcDestroyProgram(program)


class Module:
    def __init__(self, record):
        from tvm_ffi import cpp

        payload = ROOT / record["cuda"]
        launcher = ROOT / record["shim"]
        for path, expected in (
            (payload, record["cuda_sha256"]),
            (launcher, record["shim_sha256"]),
        ):
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Artifact digest mismatch: {path.name}")
        module = cpp.load_inline(
            f"qla_cuda_{payload.stem}",
            cpp_sources=launcher.read_text(),
            embed_cubin={
                record["module_ident"]: compile_ptx(
                    record["cuda"],
                    record["cuda_sha256"],
                    tuple(record["compiler_options"]),
                )
                + b"\0"
            },
            extra_include_paths=[str(Path(CUDA_HOME) / "include")],
            extra_ldflags=["-lcuda"],
        )
        self.run = module[record["entry"]]
        self.module = module
        self.keys = [name for kind, name in record["arg_plan"] if kind != "grid"]

    def launch(self, *, grid, **bindings):
        if set(bindings) != set(self.keys):
            raise ValueError("Bindings do not match the exported kernel ABI")
        self.run(*(bindings[name] for name in self.keys), *grid)


def load_module(*, _ordinal, **_options):
    key = binding_key(inspect.currentframe().f_back, _ordinal)
    try:
        record = records()[key]
    except KeyError as error:
        raise ValueError(f"Specialization was not exported: {key}") from error
    options = {name: value for name, value in _options.items() if name.isupper()}
    if options != record["specializations"] or _options.get("use_pdl", False) != record["use_pdl"]:
        raise ValueError("Exported specialization or launch policy mismatch")
    return Module(record)
