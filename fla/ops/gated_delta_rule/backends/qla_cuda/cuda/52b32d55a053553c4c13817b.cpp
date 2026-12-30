// Copyright 2026 Co-developed by KDA (Kernel Design Agents)
// tvm-ffi host launcher for schedule kernel 'kernel_cp_out'.
#include <cuda.h>
#include <cuda_runtime.h>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/cuda/cubin_launcher.h>
#include <tvm/ffi/function.h>

#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

TVM_FFI_EMBED_CUBIN(cp_out_1c2e801419);

namespace qla_host_shim {

using tvm::ffi::TensorView;

inline void CheckCudaTensor(const TensorView& t, const char* name) {
  TVM_FFI_CHECK(t.device().device_type == kDLCUDA, ValueError)
      << name << " must be a CUDA tensor, got device_type=" << (int)t.device().device_type;
}

inline void CheckSameCudaDevice(
    const TensorView& t,
    const TensorView& reference,
    const char* name,
    const char* reference_name) {
  TVM_FFI_CHECK(t.device().device_id == reference.device().device_id, ValueError)
      << name << " must be on the same CUDA device as " << reference_name
      << ": got cuda:" << t.device().device_id
      << " versus cuda:" << reference.device().device_id;
}

inline void CheckContiguous(const TensorView& t, const char* name) {
  TVM_FFI_CHECK(t.IsContiguous(), ValueError) << name << " must be contiguous";
}

inline void CheckDtype(const TensorView& t, const char* name, int code, int bits, int lanes) {
  DLDataType d = t.dtype();
  TVM_FFI_CHECK((int)d.code == code && (int)d.bits == bits && (int)d.lanes == lanes, TypeError)
      << name << " dtype mismatch: expected DLDataType(code=" << code << ", bits=" << bits
      << ", lanes=" << lanes << "), got (code=" << (int)d.code << ", bits=" << (int)d.bits
      << ", lanes=" << (int)d.lanes << ")";
}

// A logical axis.outer(trailing) folds every source dim above the trailing
// dimensions. Shape products are independent of physical strides, so verify
// the leading dimensions form one dense row-major chain instead of inventing
// a "folded stride". The descriptor reads its exact adjacent physical step
// separately through stride[-(trailing + 1)].
inline void CheckDenseLeadingFold(const TensorView& t, int trailing, const char* name) {
  TVM_FFI_CHECK(trailing > 0 && t.ndim() >= trailing, ValueError)
      << name << " cannot fold leading dimensions above " << trailing
      << " trailing dims from ndim=" << t.ndim();
  int outer_last = t.ndim() - trailing - 1;
  if (outer_last <= 0) {
    return;
  }
  int64_t step = t.stride(outer_last);
  TVM_FFI_CHECK(step > 0, ValueError)
      << name << " physical strides must be positive";
  int64_t expected = step;
  for (int axis = outer_last - 1; axis >= 0; --axis) {
    expected *= t.size(axis + 1);
    if (t.size(axis) > 1) {
      TVM_FFI_CHECK(t.stride(axis) == expected, ValueError)
          << name << " leading dims are not physically foldable above " << trailing
          << " trailing dims: stride(" << axis << ")=" << t.stride(axis)
          << ", expected " << expected;
    }
  }
}

// 4D TMA descriptor for buffer 'q_tma' — compiled from the
// descriptor's std.Expr global_dim/global_strides/checks record.
inline CUtensorMap EncodeTma_q_tma(const TensorView& t) {
  TVM_FFI_CHECK(t.ndim() >= 2, ValueError)
      << "TMA source 'q_tma' must have at least 2 dimensions, got ndim=" << t.ndim();
  TVM_FFI_CHECK(t.stride(-1) == 1, ValueError)
      << "TMA source 'q_tma' must have unit innermost stride, got " << t.stride(-1);
  int64_t d1 = t.size(t.ndim() - 1);
  int64_t d2 = t.size(t.ndim() - 2);
  TVM_FFI_CHECK(d1 > 0 && d2 > 0, ValueError)
      << "TMA source 'q_tma' trailing dims must be positive";
  int64_t outer2 = t.numel() / (d1 * d2);
  TVM_FFI_CHECK(d1 % 64 == 0, ValueError)
      << "TMA source 'q_tma' extent " << d1
      << " must divide exactly by " << 64;
  uint64_t global_dim[4] = {(uint64_t)(64), (uint64_t)(outer2), (uint64_t)(d2), (uint64_t)((d1 / 64))};
  TVM_FFI_CHECK(global_dim[0] > 0 && global_dim[1] > 0 && global_dim[2] > 0 && global_dim[3] > 0, ValueError)
      << "TMA descriptor for 'q_tma' resolved a non-positive global dim";
  TVM_FFI_CHECK(64u <= global_dim[0] && 1u <= global_dim[2] && 2u <= global_dim[3], ValueError)
      << "TMA box (64, 64, 1, 2) exceeds resolved global dims for 'q_tma'";
  uint64_t global_strides[3] = {
      (uint64_t)(((d2 * d1) * 16) / 8),
      (uint64_t)((d1 * 16) / 8),
      (uint64_t)((64 * 16) / 8),
  };
  uint32_t box_dim[4] = {64u, 64u, 1u, 2u};
  uint32_t elem_strides[4] = {1u, 1u, 1u, 1u};
  CUtensorMap tm;
  CUresult r = cuTensorMapEncodeTiled(
      &tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, t.data_ptr(), global_dim, global_strides, box_dim, elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_CHECK(r == CUDA_SUCCESS, RuntimeError)
      << "cuTensorMapEncodeTiled (4D, 'q_tma') failed: CUresult=" << (int)r;
  return tm;
}

// 4D TMA descriptor for buffer 'k_tma' — compiled from the
// descriptor's std.Expr global_dim/global_strides/checks record.
inline CUtensorMap EncodeTma_k_tma(const TensorView& t) {
  TVM_FFI_CHECK(t.ndim() >= 2, ValueError)
      << "TMA source 'k_tma' must have at least 2 dimensions, got ndim=" << t.ndim();
  TVM_FFI_CHECK(t.stride(-1) == 1, ValueError)
      << "TMA source 'k_tma' must have unit innermost stride, got " << t.stride(-1);
  int64_t d1 = t.size(t.ndim() - 1);
  int64_t d2 = t.size(t.ndim() - 2);
  TVM_FFI_CHECK(d1 > 0 && d2 > 0, ValueError)
      << "TMA source 'k_tma' trailing dims must be positive";
  int64_t outer2 = t.numel() / (d1 * d2);
  TVM_FFI_CHECK(d1 % 64 == 0, ValueError)
      << "TMA source 'k_tma' extent " << d1
      << " must divide exactly by " << 64;
  uint64_t global_dim[4] = {(uint64_t)(64), (uint64_t)(outer2), (uint64_t)(d2), (uint64_t)((d1 / 64))};
  TVM_FFI_CHECK(global_dim[0] > 0 && global_dim[1] > 0 && global_dim[2] > 0 && global_dim[3] > 0, ValueError)
      << "TMA descriptor for 'k_tma' resolved a non-positive global dim";
  TVM_FFI_CHECK(64u <= global_dim[0] && 1u <= global_dim[2] && 2u <= global_dim[3], ValueError)
      << "TMA box (64, 64, 1, 2) exceeds resolved global dims for 'k_tma'";
  uint64_t global_strides[3] = {
      (uint64_t)(((d2 * d1) * 16) / 8),
      (uint64_t)((d1 * 16) / 8),
      (uint64_t)((64 * 16) / 8),
  };
  uint32_t box_dim[4] = {64u, 64u, 1u, 2u};
  uint32_t elem_strides[4] = {1u, 1u, 1u, 1u};
  CUtensorMap tm;
  CUresult r = cuTensorMapEncodeTiled(
      &tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, t.data_ptr(), global_dim, global_strides, box_dim, elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_CHECK(r == CUDA_SUCCESS, RuntimeError)
      << "cuTensorMapEncodeTiled (4D, 'k_tma') failed: CUresult=" << (int)r;
  return tm;
}

// 4D TMA descriptor for buffer 'v_tma' — compiled from the
// descriptor's std.Expr global_dim/global_strides/checks record.
inline CUtensorMap EncodeTma_v_tma(const TensorView& t) {
  TVM_FFI_CHECK(t.ndim() >= 2, ValueError)
      << "TMA source 'v_tma' must have at least 2 dimensions, got ndim=" << t.ndim();
  TVM_FFI_CHECK(t.stride(-1) == 1, ValueError)
      << "TMA source 'v_tma' must have unit innermost stride, got " << t.stride(-1);
  int64_t d1 = t.size(t.ndim() - 1);
  int64_t d2 = t.size(t.ndim() - 2);
  TVM_FFI_CHECK(d1 > 0 && d2 > 0, ValueError)
      << "TMA source 'v_tma' trailing dims must be positive";
  int64_t outer2 = t.numel() / (d1 * d2);
  TVM_FFI_CHECK(d1 % 64 == 0, ValueError)
      << "TMA source 'v_tma' extent " << d1
      << " must divide exactly by " << 64;
  uint64_t global_dim[4] = {(uint64_t)(64), (uint64_t)(outer2), (uint64_t)(d2), (uint64_t)((d1 / 64))};
  TVM_FFI_CHECK(global_dim[0] > 0 && global_dim[1] > 0 && global_dim[2] > 0 && global_dim[3] > 0, ValueError)
      << "TMA descriptor for 'v_tma' resolved a non-positive global dim";
  TVM_FFI_CHECK(64u <= global_dim[0] && 1u <= global_dim[2] && 2u <= global_dim[3], ValueError)
      << "TMA box (64, 64, 1, 2) exceeds resolved global dims for 'v_tma'";
  uint64_t global_strides[3] = {
      (uint64_t)(((d2 * d1) * 16) / 8),
      (uint64_t)((d1 * 16) / 8),
      (uint64_t)((64 * 16) / 8),
  };
  uint32_t box_dim[4] = {64u, 64u, 1u, 2u};
  uint32_t elem_strides[4] = {1u, 1u, 1u, 1u};
  CUtensorMap tm;
  CUresult r = cuTensorMapEncodeTiled(
      &tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, t.data_ptr(), global_dim, global_strides, box_dim, elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_CHECK(r == CUDA_SUCCESS, RuntimeError)
      << "cuTensorMapEncodeTiled (4D, 'v_tma') failed: CUresult=" << (int)r;
  return tm;
}

// 3D TMA descriptor for buffer 'out_tma' — compiled from the
// descriptor's std.Expr global_dim/global_strides/checks record.
inline CUtensorMap EncodeTma_out_tma(const TensorView& t) {
  TVM_FFI_CHECK(t.ndim() >= 2, ValueError)
      << "TMA source 'out_tma' must have at least 2 dimensions, got ndim=" << t.ndim();
  TVM_FFI_CHECK(t.stride(-1) == 1, ValueError)
      << "TMA source 'out_tma' must have unit innermost stride, got " << t.stride(-1);
  int64_t d1 = t.size(t.ndim() - 1);
  int64_t d2 = t.size(t.ndim() - 2);
  TVM_FFI_CHECK(d1 > 0 && d2 > 0, ValueError)
      << "TMA source 'out_tma' trailing dims must be positive";
  int64_t outer2 = t.numel() / (d1 * d2);
  uint64_t global_dim[3] = {(uint64_t)(d1), (uint64_t)(d2), (uint64_t)(outer2)};
  TVM_FFI_CHECK(global_dim[0] > 0 && global_dim[1] > 0 && global_dim[2] > 0, ValueError)
      << "TMA descriptor for 'out_tma' resolved a non-positive global dim";
  TVM_FFI_CHECK(32u <= global_dim[0] && 1u <= global_dim[1], ValueError)
      << "TMA box (32, 1, 64) exceeds resolved global dims for 'out_tma'";
  uint64_t global_strides[2] = {
      (uint64_t)((d1 * 16) / 8),
      (uint64_t)(((d1 * d2) * 16) / 8),
  };
  uint32_t box_dim[3] = {32u, 1u, 64u};
  uint32_t elem_strides[3] = {1u, 1u, 1u};
  CUtensorMap tm;
  CUresult r = cuTensorMapEncodeTiled(
      &tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, t.data_ptr(), global_dim, global_strides, box_dim, elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_CHECK(r == CUDA_SUCCESS, RuntimeError)
      << "cuTensorMapEncodeTiled (3D, 'out_tma') failed: CUresult=" << (int)r;
  return tm;
}

void Run(TensorView arg_q_tma, TensorView arg_k_tma, TensorView arg_v_tma, TensorView arg_initial, TensorView arg_cu, TensorView arg_inv, TensorView arg_factors, TensorView arg_xbuf, TensorView arg_out, TensorView arg_out_tma, TensorView arg_final, TensorView arg_flags, int64_t arg_nseq, int64_t arg_slots, int64_t arg_lcmin, int64_t arg_jmax, double arg_scale, int64_t grid_x, int64_t grid_y, int64_t grid_z) {
  CheckCudaTensor(arg_q_tma, "q_tma");
  CheckDtype(arg_q_tma, "q_tma", 4, 16, 1);
  CheckContiguous(arg_q_tma, "q_tma");
  CheckCudaTensor(arg_k_tma, "k_tma");
  CheckDtype(arg_k_tma, "k_tma", 4, 16, 1);
  CheckContiguous(arg_k_tma, "k_tma");
  CheckCudaTensor(arg_v_tma, "v_tma");
  CheckDtype(arg_v_tma, "v_tma", 4, 16, 1);
  CheckContiguous(arg_v_tma, "v_tma");
  CheckCudaTensor(arg_initial, "initial");
  CheckDtype(arg_initial, "initial", 2, 32, 1);
  CheckContiguous(arg_initial, "initial");
  CheckCudaTensor(arg_cu, "cu");
  CheckDtype(arg_cu, "cu", 0, 32, 1);
  CheckContiguous(arg_cu, "cu");
  CheckCudaTensor(arg_inv, "inv");
  CheckDtype(arg_inv, "inv", 4, 16, 1);
  CheckContiguous(arg_inv, "inv");
  CheckCudaTensor(arg_factors, "factors");
  CheckDtype(arg_factors, "factors", 2, 32, 1);
  CheckContiguous(arg_factors, "factors");
  CheckCudaTensor(arg_xbuf, "xbuf");
  CheckDtype(arg_xbuf, "xbuf", 2, 32, 1);
  CheckContiguous(arg_xbuf, "xbuf");
  CheckCudaTensor(arg_out, "out");
  CheckDtype(arg_out, "out", 4, 16, 1);
  CheckContiguous(arg_out, "out");
  CheckCudaTensor(arg_out_tma, "out_tma");
  CheckDtype(arg_out_tma, "out_tma", 4, 16, 1);
  CheckContiguous(arg_out_tma, "out_tma");
  CheckCudaTensor(arg_final, "final");
  CheckDtype(arg_final, "final", 2, 32, 1);
  CheckContiguous(arg_final, "final");
  CheckCudaTensor(arg_flags, "flags");
  CheckDtype(arg_flags, "flags", 1, 32, 1);
  CheckContiguous(arg_flags, "flags");
  TVM_FFI_CHECK(arg_nseq >= -2147483648LL && arg_nseq <= 2147483647LL, ValueError)
      << "scalar 'nseq' value " << arg_nseq
      << " is outside i32 range [-2147483648, 2147483647]";
  TVM_FFI_CHECK(arg_slots >= -2147483648LL && arg_slots <= 2147483647LL, ValueError)
      << "scalar 'slots' value " << arg_slots
      << " is outside i32 range [-2147483648, 2147483647]";
  TVM_FFI_CHECK(arg_lcmin >= -2147483648LL && arg_lcmin <= 2147483647LL, ValueError)
      << "scalar 'lcmin' value " << arg_lcmin
      << " is outside i32 range [-2147483648, 2147483647]";
  TVM_FFI_CHECK(arg_jmax >= -2147483648LL && arg_jmax <= 2147483647LL, ValueError)
      << "scalar 'jmax' value " << arg_jmax
      << " is outside i32 range [-2147483648, 2147483647]";
  CheckSameCudaDevice(arg_k_tma, arg_q_tma, "k_tma", "q_tma");
  CheckSameCudaDevice(arg_v_tma, arg_q_tma, "v_tma", "q_tma");
  CheckSameCudaDevice(arg_initial, arg_q_tma, "initial", "q_tma");
  CheckSameCudaDevice(arg_cu, arg_q_tma, "cu", "q_tma");
  CheckSameCudaDevice(arg_inv, arg_q_tma, "inv", "q_tma");
  CheckSameCudaDevice(arg_factors, arg_q_tma, "factors", "q_tma");
  CheckSameCudaDevice(arg_xbuf, arg_q_tma, "xbuf", "q_tma");
  CheckSameCudaDevice(arg_out, arg_q_tma, "out", "q_tma");
  CheckSameCudaDevice(arg_out_tma, arg_q_tma, "out_tma", "q_tma");
  CheckSameCudaDevice(arg_final, arg_q_tma, "final", "q_tma");
  CheckSameCudaDevice(arg_flags, arg_q_tma, "flags", "q_tma");
  TVM_FFI_CHECK(grid_x > 0 && grid_y > 0 && grid_z > 0, ValueError)
      << "launch grid dimensions must be positive, got (" << grid_x << ", " << grid_y
      << ", " << grid_z << ")";

  DLDevice dev = arg_q_tma.device();
  cudaStream_t stream = (cudaStream_t)TVMFFIEnvGetStream(dev.device_type, dev.device_id);
  CUtensorMap p_q_tma = EncodeTma_q_tma(arg_q_tma);
  CUtensorMap p_k_tma = EncodeTma_k_tma(arg_k_tma);
  CUtensorMap p_v_tma = EncodeTma_v_tma(arg_v_tma);
  void* p_initial = arg_initial.data_ptr();
  void* p_cu = arg_cu.data_ptr();
  void* p_inv = arg_inv.data_ptr();
  void* p_factors = arg_factors.data_ptr();
  void* p_xbuf = arg_xbuf.data_ptr();
  void* p_out = arg_out.data_ptr();
  CUtensorMap p_out_tma = EncodeTma_out_tma(arg_out_tma);
  void* p_final = arg_final.data_ptr();
  void* p_flags = arg_flags.data_ptr();
  int32_t v_nseq = (int32_t)arg_nseq;
  int32_t v_slots = (int32_t)arg_slots;
  int32_t v_lcmin = (int32_t)arg_lcmin;
  int32_t v_jmax = (int32_t)arg_jmax;
  float v_scale = (float)arg_scale;
  struct alignas(128) qlaTensorMapPackArg { CUtensorMap maps[4]; };
  static_assert(sizeof(qlaTensorMapPackArg) == 512);
  qlaTensorMapPackArg p_tma_params{{p_q_tma, p_k_tma, p_v_tma, p_out_tma}};
  void* kargs[] = {&p_initial, &p_cu, &p_inv, &p_factors, &p_xbuf, &p_out, &p_final, &p_flags, &v_nseq, &v_slots, &v_lcmin, &v_jmax, &v_scale, &p_tma_params};

  static auto kernel = EmbedCubinModule_cp_out_1c2e801419::Global()->mod.GetKernelWithMaxDynamicSharedMemory("kernel_cp_out", 179200);
  tvm::ffi::dim3 grid((uint32_t)grid_x, (uint32_t)grid_y, (uint32_t)grid_z);
  tvm::ffi::dim3 block(320u, 1u, 1u);

  // Extended launch — mirrors CUDAKernel.prepare_launch_cluster attributes.
  tvm::ffi::cuda_api::LaunchConfig config;
  int n = 0;
#if TVM_FFI_CUBIN_LAUNCHER_USE_DRIVER_API
  CUlaunchAttribute attrs[1];
  attrs[n].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
  attrs[n].value.programmaticStreamSerializationAllowed = 1;
  ++n;
  config.gridDimX = grid.x;
  config.gridDimY = grid.y;
  config.gridDimZ = grid.z;
  config.blockDimX = block.x;
  config.blockDimY = block.y;
  config.blockDimZ = block.z;
  config.sharedMemBytes = 179200u;
  config.hStream = stream;
  config.attrs = attrs;
  config.numAttrs = n;
#else
  cudaLaunchAttribute attrs[1];
  attrs[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[n].val.programmaticStreamSerializationAllowed = 1;
  ++n;
  config.gridDim = {grid.x, grid.y, grid.z};
  config.blockDim = {block.x, block.y, block.z};
  config.dynamicSmemBytes = 179200u;
  config.stream = stream;
  config.attrs = attrs;
  config.numAttrs = n;
#endif
  TVM_FFI_CHECK_CUBIN_LAUNCHER_CUDA_ERROR(kernel.LaunchEx(kargs, config));
}

}  // namespace qla_host_shim

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, qla_host_shim::Run);
