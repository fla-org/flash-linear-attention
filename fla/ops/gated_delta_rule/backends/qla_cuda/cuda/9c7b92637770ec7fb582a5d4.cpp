// Copyright 2026 Co-developed by KDA (Kernel Design Agents)
// tvm-ffi host launcher for schedule kernel 'kernel_cp_comb'.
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

TVM_FFI_EMBED_CUBIN(cp_comb_b8a8a9102d);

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

void Run(TensorView arg_cu, TensorView arg_xbuf, TensorView arg_xflag, int64_t arg_nseq, int64_t arg_lcmin, int64_t arg_jmax, int64_t arg_cslots, int64_t grid_x, int64_t grid_y, int64_t grid_z) {
  CheckCudaTensor(arg_cu, "cu");
  CheckDtype(arg_cu, "cu", 0, 32, 1);
  CheckContiguous(arg_cu, "cu");
  CheckCudaTensor(arg_xbuf, "xbuf");
  CheckDtype(arg_xbuf, "xbuf", 2, 32, 1);
  CheckContiguous(arg_xbuf, "xbuf");
  CheckCudaTensor(arg_xflag, "xflag");
  CheckDtype(arg_xflag, "xflag", 0, 32, 1);
  CheckContiguous(arg_xflag, "xflag");
  TVM_FFI_CHECK(arg_nseq >= -2147483648LL && arg_nseq <= 2147483647LL, ValueError)
      << "scalar 'nseq' value " << arg_nseq
      << " is outside i32 range [-2147483648, 2147483647]";
  TVM_FFI_CHECK(arg_lcmin >= -2147483648LL && arg_lcmin <= 2147483647LL, ValueError)
      << "scalar 'lcmin' value " << arg_lcmin
      << " is outside i32 range [-2147483648, 2147483647]";
  TVM_FFI_CHECK(arg_jmax >= -2147483648LL && arg_jmax <= 2147483647LL, ValueError)
      << "scalar 'jmax' value " << arg_jmax
      << " is outside i32 range [-2147483648, 2147483647]";
  TVM_FFI_CHECK(arg_cslots >= -2147483648LL && arg_cslots <= 2147483647LL, ValueError)
      << "scalar 'cslots' value " << arg_cslots
      << " is outside i32 range [-2147483648, 2147483647]";
  CheckSameCudaDevice(arg_xbuf, arg_cu, "xbuf", "cu");
  CheckSameCudaDevice(arg_xflag, arg_cu, "xflag", "cu");
  TVM_FFI_CHECK(grid_x > 0 && grid_y > 0 && grid_z > 0, ValueError)
      << "launch grid dimensions must be positive, got (" << grid_x << ", " << grid_y
      << ", " << grid_z << ")";

  DLDevice dev = arg_cu.device();
  cudaStream_t stream = (cudaStream_t)TVMFFIEnvGetStream(dev.device_type, dev.device_id);
  void* p_cu = arg_cu.data_ptr();
  void* p_xbuf = arg_xbuf.data_ptr();
  void* p_xflag = arg_xflag.data_ptr();
  int32_t v_nseq = (int32_t)arg_nseq;
  int32_t v_lcmin = (int32_t)arg_lcmin;
  int32_t v_jmax = (int32_t)arg_jmax;
  int32_t v_cslots = (int32_t)arg_cslots;
  void* kargs[] = {&p_cu, &p_xbuf, &p_xflag, &v_nseq, &v_lcmin, &v_jmax, &v_cslots};

  static auto kernel = EmbedCubinModule_cp_comb_b8a8a9102d::Global()->mod.GetKernelWithMaxDynamicSharedMemory("kernel_cp_comb", 135168);
  tvm::ffi::dim3 grid((uint32_t)grid_x, (uint32_t)grid_y, (uint32_t)grid_z);
  tvm::ffi::dim3 block(256u, 1u, 1u);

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
  config.sharedMemBytes = 135168u;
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
  config.dynamicSmemBytes = 135168u;
  config.stream = stream;
  config.attrs = attrs;
  config.numAttrs = n;
#endif
  TVM_FFI_CHECK_CUBIN_LAUNCHER_CUDA_ERROR(kernel.LaunchEx(kargs, config));
}

}  // namespace qla_host_shim

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, qla_host_shim::Run);
