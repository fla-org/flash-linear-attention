// Copyright 2026 Co-developed by KDA (Kernel Design Agents)
// tvm-ffi host launcher for schedule kernel 'kernel_gdn_prep_cp1'.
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

TVM_FFI_EMBED_CUBIN(gdn_prep_cp1_39704991b2);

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

void Run(TensorView arg_k, TensorView arg_g, TensorView arg_beta, TensorView arg_cu, TensorView arg_inv, TensorView arg_factors, TensorView arg_flags, TensorView arg_done, int64_t arg_nseq, int64_t arg_slots, int64_t arg_lcmin, int64_t arg_jmax, int64_t grid_x, int64_t grid_y, int64_t grid_z) {
  CheckCudaTensor(arg_k, "k");
  CheckDtype(arg_k, "k", 4, 16, 1);
  CheckContiguous(arg_k, "k");
  CheckCudaTensor(arg_g, "g");
  CheckDtype(arg_g, "g", 2, 32, 1);
  CheckContiguous(arg_g, "g");
  CheckCudaTensor(arg_beta, "beta");
  CheckDtype(arg_beta, "beta", 2, 32, 1);
  CheckContiguous(arg_beta, "beta");
  CheckCudaTensor(arg_cu, "cu");
  CheckDtype(arg_cu, "cu", 0, 32, 1);
  CheckContiguous(arg_cu, "cu");
  CheckCudaTensor(arg_inv, "inv");
  CheckDtype(arg_inv, "inv", 4, 16, 1);
  CheckContiguous(arg_inv, "inv");
  CheckCudaTensor(arg_factors, "factors");
  CheckDtype(arg_factors, "factors", 2, 32, 1);
  CheckContiguous(arg_factors, "factors");
  CheckCudaTensor(arg_flags, "flags");
  CheckDtype(arg_flags, "flags", 1, 32, 1);
  CheckContiguous(arg_flags, "flags");
  CheckCudaTensor(arg_done, "done");
  CheckDtype(arg_done, "done", 1, 32, 1);
  CheckContiguous(arg_done, "done");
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
  CheckSameCudaDevice(arg_g, arg_k, "g", "k");
  CheckSameCudaDevice(arg_beta, arg_k, "beta", "k");
  CheckSameCudaDevice(arg_cu, arg_k, "cu", "k");
  CheckSameCudaDevice(arg_inv, arg_k, "inv", "k");
  CheckSameCudaDevice(arg_factors, arg_k, "factors", "k");
  CheckSameCudaDevice(arg_flags, arg_k, "flags", "k");
  CheckSameCudaDevice(arg_done, arg_k, "done", "k");
  TVM_FFI_CHECK(grid_x > 0 && grid_y > 0 && grid_z > 0, ValueError)
      << "launch grid dimensions must be positive, got (" << grid_x << ", " << grid_y
      << ", " << grid_z << ")";

  DLDevice dev = arg_k.device();
  cudaStream_t stream = (cudaStream_t)TVMFFIEnvGetStream(dev.device_type, dev.device_id);
  void* p_k = arg_k.data_ptr();
  void* p_g = arg_g.data_ptr();
  void* p_beta = arg_beta.data_ptr();
  void* p_cu = arg_cu.data_ptr();
  void* p_inv = arg_inv.data_ptr();
  void* p_factors = arg_factors.data_ptr();
  void* p_flags = arg_flags.data_ptr();
  void* p_done = arg_done.data_ptr();
  int32_t v_nseq = (int32_t)arg_nseq;
  int32_t v_slots = (int32_t)arg_slots;
  int32_t v_lcmin = (int32_t)arg_lcmin;
  int32_t v_jmax = (int32_t)arg_jmax;
  void* kargs[] = {&p_k, &p_g, &p_beta, &p_cu, &p_inv, &p_factors, &p_flags, &p_done, &v_nseq, &v_slots, &v_lcmin, &v_jmax};

  static auto kernel = TVM_FFI_EMBED_CUBIN_GET_KERNEL(gdn_prep_cp1_39704991b2, "kernel_gdn_prep_cp1");
  tvm::ffi::dim3 grid((uint32_t)grid_x, (uint32_t)grid_y, (uint32_t)grid_z);
  tvm::ffi::dim3 block(128u, 1u, 1u);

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
  config.sharedMemBytes = 23040u;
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
  config.dynamicSmemBytes = 23040u;
  config.stream = stream;
  config.attrs = attrs;
  config.numAttrs = n;
#endif
  TVM_FFI_CHECK_CUBIN_LAUNCHER_CUDA_ERROR(kernel.LaunchEx(kargs, config));
}

}  // namespace qla_host_shim

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, qla_host_shim::Run);
