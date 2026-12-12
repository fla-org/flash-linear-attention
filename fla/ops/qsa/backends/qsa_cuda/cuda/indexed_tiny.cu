// Copyright 2026 Co-developed by KDA (Kernel Design Agents)
typedef unsigned char      uint8_t;
typedef unsigned short     uint16_t;
typedef unsigned int       uint32_t;
typedef unsigned long long uint64_t;
typedef signed int         int32_t;
typedef short int          int16_t;
struct __align__(128) qsaTensorMap { uint64_t opaque[16]; };
template <int N>
struct __align__(128) qsaTensorMapPack { qsaTensorMap maps[N]; };

typedef struct __align__(64) { uint64_t opaque[16]; } CUtensorMap;

#include <cuda_bf16.h>

__device__ __forceinline__ int make_warp_uniform(int x) {
    int result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1F, 0xFFFFFFFF;"
                 : "=r"(result) : "r"(x));
    return result;
}

#define qsa_INF CUDART_INF_F
#define NUM_MAIN_STAGES 1
#define SMEM_SMEM_OFF 0
#define SMEM_SMEM_STAGE_BYTES 62464
#define SMEM_SMEM_STRIDE 62464
#define SMEM_SPART_OFF 40960
#define SMEM_SPART_STAGE_BYTES 20480
#define SMEM_SPART_STRIDE 20480
#define SMEM_SP_OFF 61440
#define SMEM_SP_STAGE_BYTES 1024
#define SMEM_SP_STRIDE 1024
#define SMEM_TOTAL 62464
#define THREADS 256

#include <math_constants.h>

__device__ __forceinline__ float approx_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}


__device__ __forceinline__ float approx_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}


__device__ __forceinline__ float max_noftz(float a, float b) {
    float c;
    asm("max.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
}

extern "C" {

__global__ __launch_bounds__(256) void
kernel_attention(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k, __nv_bfloat16* __restrict__ v, int* __restrict__ selection, int* __restrict__ lo, int* __restrict__ hi, int* __restrict__ block_base, int* __restrict__ token_base, __nv_bfloat16* __restrict__ output, float* __restrict__ output32, float* __restrict__ lse, int rows, int heads, int kv_heads, int width, float scale)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    // Kernel setup ops
    __nv_bfloat16* smem_1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 0);
    const int smem_addr = smem + 0;
    float* spart = reinterpret_cast<float*>(smem_raw + 40960);
    const int spart_addr = smem + 40960;
    __nv_bfloat16* sp = reinterpret_cast<__nv_bfloat16*>(smem_raw + 61440);
    const int sp_addr = smem + 61440;

    // === Task calls (dependency order) ===
    int _min_0 = ((lane >> 2) < (11) ? (lane >> 2) : (11));
    asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(smem_addr + (unsigned int)(warp * 1024) + (unsigned int)((lane >> 2) * 64 + (lane & 3 ^ lane >> 2 >> 1 & 3) * 16)), "l"(q + ((blockIdx.x / kv_heads * heads + blockIdx.x % kv_heads * 12 + _min_0) * 256 + warp * 32 + (lane & 3) * 8)), "r"((lane >> 2 < 12) ? 16 : 0));
    int _min_1 = ((8 + (lane >> 2)) < (11) ? (8 + (lane >> 2)) : (11));
    asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(smem_addr + (unsigned int)(warp * 1024) + (unsigned int)((8 + (lane >> 2)) * 64 + (lane & 3 ^ 8 + (lane >> 2) >> 1 & 3) * 16)), "l"(q + ((blockIdx.x / kv_heads * heads + blockIdx.x % kv_heads * 12 + _min_1) * 256 + warp * 32 + (lane & 3) * 8)), "r"((8 + (lane >> 2) < 12) ? 16 : 0));
    int _min_2 = ((lane >> 2) < (rows - 1) ? (lane >> 2) : (rows - 1));
    asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(smem_addr + 8192 + (unsigned int)(warp * 2048) + (unsigned int)((lane >> 2) * 64 + (lane & 3 ^ lane >> 2 >> 1 & 3) * 16)), "l"(k + ((_min_2 * kv_heads + blockIdx.x % kv_heads) * 256 + warp * 32 + (lane & 3) * 8)), "r"((lane >> 2 < rows) ? 16 : 0));
    asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(smem_addr + 24576 + (unsigned int)(warp * 2048) + (unsigned int)((lane >> 2) * 64 + (lane & 3 ^ lane >> 2 >> 1 & 3) * 16)), "l"(v + ((_min_2 * kv_heads + blockIdx.x % kv_heads) * 256 + warp * 32 + (lane & 3) * 8)), "r"((lane >> 2 < rows) ? 16 : 0));
    int _min_3 = ((8 + (lane >> 2)) < (rows - 1) ? (8 + (lane >> 2)) : (rows - 1));
    asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(smem_addr + 8192 + (unsigned int)(warp * 2048) + (unsigned int)((8 + (lane >> 2)) * 64 + (lane & 3 ^ 8 + (lane >> 2) >> 1 & 3) * 16)), "l"(k + ((_min_3 * kv_heads + blockIdx.x % kv_heads) * 256 + warp * 32 + (lane & 3) * 8)), "r"((8 + (lane >> 2) < rows) ? 16 : 0));
    asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(smem_addr + 24576 + (unsigned int)(warp * 2048) + (unsigned int)((8 + (lane >> 2)) * 64 + (lane & 3 ^ 8 + (lane >> 2) >> 1 & 3) * 16)), "l"(v + ((_min_3 * kv_heads + blockIdx.x % kv_heads) * 256 + warp * 32 + (lane & 3) * 8)), "r"((8 + (lane >> 2) < rows) ? 16 : 0));
    int _min_4 = ((16 + (lane >> 2)) < (rows - 1) ? (16 + (lane >> 2)) : (rows - 1));
    asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(smem_addr + 8192 + (unsigned int)(warp * 2048) + (unsigned int)((16 + (lane >> 2)) * 64 + (lane & 3 ^ 16 + (lane >> 2) >> 1 & 3) * 16)), "l"(k + ((_min_4 * kv_heads + blockIdx.x % kv_heads) * 256 + warp * 32 + (lane & 3) * 8)), "r"((16 + (lane >> 2) < rows) ? 16 : 0));
    asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(smem_addr + 24576 + (unsigned int)(warp * 2048) + (unsigned int)((16 + (lane >> 2)) * 64 + (lane & 3 ^ 16 + (lane >> 2) >> 1 & 3) * 16)), "l"(v + ((_min_4 * kv_heads + blockIdx.x % kv_heads) * 256 + warp * 32 + (lane & 3) * 8)), "r"((16 + (lane >> 2) < rows) ? 16 : 0));
    int _min_5 = ((24 + (lane >> 2)) < (rows - 1) ? (24 + (lane >> 2)) : (rows - 1));
    asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(smem_addr + 8192 + (unsigned int)(warp * 2048) + (unsigned int)((24 + (lane >> 2)) * 64 + (lane & 3 ^ 24 + (lane >> 2) >> 1 & 3) * 16)), "l"(k + ((_min_5 * kv_heads + blockIdx.x % kv_heads) * 256 + warp * 32 + (lane & 3) * 8)), "r"((24 + (lane >> 2) < rows) ? 16 : 0));
    asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
        :: "r"(smem_addr + 24576 + (unsigned int)(warp * 2048) + (unsigned int)((24 + (lane >> 2)) * 64 + (lane & 3 ^ 24 + (lane >> 2) >> 1 & 3) * 16)), "l"(v + ((_min_5 * kv_heads + blockIdx.x % kv_heads) * 256 + warp * 32 + (lane & 3) * 8)), "r"((24 + (lane >> 2) < rows) ? 16 : 0));
    asm volatile("cp.async.commit_group;");
    int valid = 0;
    unsigned int bits = 0;
    unsigned int one = 1;
    for (int base = 0; base < width; base += 32) {
        int _min_6 = ((base + lane) < (width - 1) ? (base + lane) : (width - 1));
        int s = selection[blockIdx.x / kv_heads * width + _min_6];
        if (base + lane < width && (s >= 0 && s < rows)) {
            bits = bits | one << (unsigned int)s;
        }
    }
    unsigned int _shfl_xor_0 = __shfl_xor_sync(0xFFFFFFFF, bits, 16);
    bits = bits | _shfl_xor_0;
    unsigned int _shfl_xor_1 = __shfl_xor_sync(0xFFFFFFFF, bits, 8);
    bits = bits | _shfl_xor_1;
    unsigned int _shfl_xor_2 = __shfl_xor_sync(0xFFFFFFFF, bits, 4);
    bits = bits | _shfl_xor_2;
    unsigned int _shfl_xor_3 = __shfl_xor_sync(0xFFFFFFFF, bits, 2);
    bits = bits | _shfl_xor_3;
    unsigned int _shfl_xor_4 = __shfl_xor_sync(0xFFFFFFFF, bits, 1);
    bits = bits | _shfl_xor_4;
    valid = (int)(bits >> (unsigned int)lane & one);
    asm volatile("cp.async.wait_group 0;");
    __syncwarp();
    unsigned int qf[8];
    unsigned int kf[16];
    float sacc[16];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(qf[0]), "=r"(qf[1]), "=r"(qf[2]), "=r"(qf[3])
        : "r"(smem_addr + (unsigned int)(warp * 1024) + (unsigned int)(((lane & 7) + (lane >> 3 & 1) * 8) * 64 + (lane >> 4 ^ (lane & 7) + (lane >> 3 & 1) * 8 >> 1 & 3) * 16))
        : "memory");
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(kf[0]), "=r"(kf[1]), "=r"(kf[2]), "=r"(kf[3])
        : "r"(smem_addr + 8192 + (unsigned int)(warp * 2048) + (unsigned int)(((lane & 7) + (lane >> 4) * 8) * 64 + (lane >> 3 & 1 ^ (lane & 7) + (lane >> 4) * 8 >> 1 & 3) * 16))
        : "memory");
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(kf[4]), "=r"(kf[5]), "=r"(kf[6]), "=r"(kf[7])
        : "r"(smem_addr + 8192 + (unsigned int)(warp * 2048) + (unsigned int)((16 + ((lane & 7) + (lane >> 4) * 8)) * 64 + (lane >> 3 & 1 ^ 16 + ((lane & 7) + (lane >> 4) * 8) >> 1 & 3) * 16))
        : "memory");
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(qf[4]), "=r"(qf[5]), "=r"(qf[6]), "=r"(qf[7])
        : "r"(smem_addr + (unsigned int)(warp * 1024) + (unsigned int)(((lane & 7) + (lane >> 3 & 1) * 8) * 64 + (2 + (lane >> 4) ^ (lane & 7) + (lane >> 3 & 1) * 8 >> 1 & 3) * 16))
        : "memory");
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(kf[8]), "=r"(kf[9]), "=r"(kf[10]), "=r"(kf[11])
        : "r"(smem_addr + 8192 + (unsigned int)(warp * 2048) + (unsigned int)(((lane & 7) + (lane >> 4) * 8) * 64 + (2 + (lane >> 3 & 1) ^ (lane & 7) + (lane >> 4) * 8 >> 1 & 3) * 16))
        : "memory");
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(kf[12]), "=r"(kf[13]), "=r"(kf[14]), "=r"(kf[15])
        : "r"(smem_addr + 8192 + (unsigned int)(warp * 2048) + (unsigned int)((16 + ((lane & 7) + (lane >> 4) * 8)) * 64 + (2 + (lane >> 3 & 1) ^ 16 + ((lane & 7) + (lane >> 4) * 8) >> 1 & 3) * 16))
        : "memory");
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {0f00000000, 0f00000000, 0f00000000, 0f00000000};\n"
        : "=f"(sacc[0]), "=f"(sacc[1]), "=f"(sacc[2]), "=f"(sacc[3])
        : "r"(qf[0]), "r"(qf[1]), "r"(qf[2]), "r"(qf[3]), "r"(kf[0]), "r"(kf[1]));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {0f00000000, 0f00000000, 0f00000000, 0f00000000};\n"
        : "=f"(sacc[4]), "=f"(sacc[(4) + 1]), "=f"(sacc[(4) + 2]), "=f"(sacc[(4) + 3])
        : "r"(qf[0]), "r"(qf[1]), "r"(qf[2]), "r"(qf[3]), "r"(kf[2]), "r"(kf[(2) + 1]));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {0f00000000, 0f00000000, 0f00000000, 0f00000000};\n"
        : "=f"(sacc[8]), "=f"(sacc[(8) + 1]), "=f"(sacc[(8) + 2]), "=f"(sacc[(8) + 3])
        : "r"(qf[0]), "r"(qf[1]), "r"(qf[2]), "r"(qf[3]), "r"(kf[4]), "r"(kf[(4) + 1]));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {0f00000000, 0f00000000, 0f00000000, 0f00000000};\n"
        : "=f"(sacc[12]), "=f"(sacc[(12) + 1]), "=f"(sacc[(12) + 2]), "=f"(sacc[(12) + 3])
        : "r"(qf[0]), "r"(qf[1]), "r"(qf[2]), "r"(qf[3]), "r"(kf[6]), "r"(kf[(6) + 1]));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3])
        : "r"(qf[4]), "r"(qf[(4) + 1]), "r"(qf[(4) + 2]), "r"(qf[(4) + 3]), "r"(kf[8]), "r"(kf[(8) + 1]));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(sacc[4]), "+f"(sacc[(4) + 1]), "+f"(sacc[(4) + 2]), "+f"(sacc[(4) + 3])
        : "r"(qf[4]), "r"(qf[(4) + 1]), "r"(qf[(4) + 2]), "r"(qf[(4) + 3]), "r"(kf[10]), "r"(kf[(10) + 1]));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(sacc[8]), "+f"(sacc[(8) + 1]), "+f"(sacc[(8) + 2]), "+f"(sacc[(8) + 3])
        : "r"(qf[4]), "r"(qf[(4) + 1]), "r"(qf[(4) + 2]), "r"(qf[(4) + 3]), "r"(kf[12]), "r"(kf[(12) + 1]));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(sacc[12]), "+f"(sacc[(12) + 1]), "+f"(sacc[(12) + 2]), "+f"(sacc[(12) + 3])
        : "r"(qf[4]), "r"(qf[(4) + 1]), "r"(qf[(4) + 2]), "r"(qf[(4) + 3]), "r"(kf[14]), "r"(kf[(14) + 1]));
    unsigned int vf[16];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(vf[0]), "=r"(vf[1]), "=r"(vf[2]), "=r"(vf[3])
        : "r"(smem_addr + 24576 + (unsigned int)(warp * 2048) + (unsigned int)(((lane & 7) + (lane >> 3 & 1) * 8) * 64 + (lane >> 4 ^ (lane & 7) + (lane >> 3 & 1) * 8 >> 1 & 3) * 16))
        : "memory");
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(vf[4]), "=r"(vf[5]), "=r"(vf[6]), "=r"(vf[7])
        : "r"(smem_addr + 24576 + (unsigned int)(warp * 2048) + (unsigned int)(((lane & 7) + (lane >> 3 & 1) * 8) * 64 + (2 + (lane >> 4) ^ (lane & 7) + (lane >> 3 & 1) * 8 >> 1 & 3) * 16))
        : "memory");
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(vf[8]), "=r"(vf[9]), "=r"(vf[10]), "=r"(vf[11])
        : "r"(smem_addr + 24576 + (unsigned int)(warp * 2048) + (unsigned int)((16 + ((lane & 7) + (lane >> 3 & 1) * 8)) * 64 + (lane >> 4 ^ 16 + ((lane & 7) + (lane >> 3 & 1) * 8) >> 1 & 3) * 16))
        : "memory");
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(vf[12]), "=r"(vf[13]), "=r"(vf[14]), "=r"(vf[15])
        : "r"(smem_addr + 24576 + (unsigned int)(warp * 2048) + (unsigned int)((16 + ((lane & 7) + (lane >> 3 & 1) * 8)) * 64 + (2 + (lane >> 4) ^ 16 + ((lane & 7) + (lane >> 3 & 1) * 8) >> 1 & 3) * 16))
        : "memory");
    asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(spart_addr + (unsigned int)(((warp * 16 + (lane >> 2)) * 40 + 2 * (lane & 3)) * 4)), "f"(sacc[0]), "f"(sacc[1]) : "memory");
    asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(spart_addr + (unsigned int)(((warp * 16 + (lane >> 2) + 8) * 40 + 2 * (lane & 3)) * 4)), "f"(sacc[2]), "f"(sacc[3]) : "memory");
    asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(spart_addr + (unsigned int)(((warp * 16 + (lane >> 2)) * 40 + (8 + 2 * (lane & 3))) * 4)), "f"(sacc[4]), "f"(sacc[5]) : "memory");
    asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(spart_addr + (unsigned int)(((warp * 16 + (lane >> 2) + 8) * 40 + (8 + 2 * (lane & 3))) * 4)), "f"(sacc[6]), "f"(sacc[7]) : "memory");
    asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(spart_addr + (unsigned int)(((warp * 16 + (lane >> 2)) * 40 + (16 + 2 * (lane & 3))) * 4)), "f"(sacc[8]), "f"(sacc[9]) : "memory");
    asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(spart_addr + (unsigned int)(((warp * 16 + (lane >> 2) + 8) * 40 + (16 + 2 * (lane & 3))) * 4)), "f"(sacc[10]), "f"(sacc[11]) : "memory");
    asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(spart_addr + (unsigned int)(((warp * 16 + (lane >> 2)) * 40 + (24 + 2 * (lane & 3))) * 4)), "f"(sacc[12]), "f"(sacc[13]) : "memory");
    asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(spart_addr + (unsigned int)(((warp * 16 + (lane >> 2) + 8) * 40 + (24 + 2 * (lane & 3))) * 4)), "f"(sacc[14]), "f"(sacc[15]) : "memory");
    __syncthreads();
    float part[16];
    part[0] = spart[2 * warp * 40 + lane];
    part[1] = spart[(16 + 2 * warp) * 40 + lane];
    part[2] = spart[(32 + 2 * warp) * 40 + lane];
    part[3] = spart[(48 + 2 * warp) * 40 + lane];
    part[4] = spart[(64 + 2 * warp) * 40 + lane];
    part[5] = spart[(80 + 2 * warp) * 40 + lane];
    part[6] = spart[(96 + 2 * warp) * 40 + lane];
    part[7] = spart[(112 + 2 * warp) * 40 + lane];
    part[8] = spart[(2 * warp + 1) * 40 + lane];
    part[9] = spart[(16 + 2 * warp + 1) * 40 + lane];
    part[10] = spart[(32 + 2 * warp + 1) * 40 + lane];
    part[11] = spart[(48 + 2 * warp + 1) * 40 + lane];
    part[12] = spart[(64 + 2 * warp + 1) * 40 + lane];
    part[13] = spart[(80 + 2 * warp + 1) * 40 + lane];
    part[14] = spart[(96 + 2 * warp + 1) * 40 + lane];
    part[15] = spart[(112 + 2 * warp + 1) * 40 + lane];
    float score[2];
    score[0] = ((valid != 0) ? (part[0] + part[1] + (part[2] + part[3]) + (part[4] + part[5] + (part[6] + part[7]))) * (scale * 1.4426950408889634f) : -qsa_INF);
    score[1] = ((valid != 0) ? (part[8] + part[9] + (part[10] + part[11]) + (part[12] + part[13] + (part[14] + part[15]))) * (scale * 1.4426950408889634f) : -qsa_INF);
    float maximum[2];
    maximum[0] = score[0];
    maximum[1] = score[1];
    float _shfl_xor_5 = __shfl_xor_sync(0xFFFFFFFF, maximum[0], 16);
    float _max_0 = max_noftz(maximum[0], _shfl_xor_5);
    maximum[0] = _max_0;
    float _shfl_xor_6 = __shfl_xor_sync(0xFFFFFFFF, maximum[1], 16);
    float _max_1 = max_noftz(maximum[1], _shfl_xor_6);
    maximum[1] = _max_1;
    float _shfl_xor_7 = __shfl_xor_sync(0xFFFFFFFF, maximum[0], 8);
    float _max_2 = max_noftz(maximum[0], _shfl_xor_7);
    maximum[0] = _max_2;
    float _shfl_xor_8 = __shfl_xor_sync(0xFFFFFFFF, maximum[1], 8);
    float _max_3 = max_noftz(maximum[1], _shfl_xor_8);
    maximum[1] = _max_3;
    float _shfl_xor_9 = __shfl_xor_sync(0xFFFFFFFF, maximum[0], 4);
    float _max_4 = max_noftz(maximum[0], _shfl_xor_9);
    maximum[0] = _max_4;
    float _shfl_xor_10 = __shfl_xor_sync(0xFFFFFFFF, maximum[1], 4);
    float _max_5 = max_noftz(maximum[1], _shfl_xor_10);
    maximum[1] = _max_5;
    float _shfl_xor_11 = __shfl_xor_sync(0xFFFFFFFF, maximum[0], 2);
    float _max_6 = max_noftz(maximum[0], _shfl_xor_11);
    maximum[0] = _max_6;
    float _shfl_xor_12 = __shfl_xor_sync(0xFFFFFFFF, maximum[1], 2);
    float _max_7 = max_noftz(maximum[1], _shfl_xor_12);
    maximum[1] = _max_7;
    float _shfl_xor_13 = __shfl_xor_sync(0xFFFFFFFF, maximum[0], 1);
    float _max_8 = max_noftz(maximum[0], _shfl_xor_13);
    maximum[0] = _max_8;
    float _shfl_xor_14 = __shfl_xor_sync(0xFFFFFFFF, maximum[1], 1);
    float _max_9 = max_noftz(maximum[1], _shfl_xor_14);
    maximum[1] = _max_9;
    float prob[2];
    float _exp2_0 = approx_exp2(score[0] - maximum[0]);
    prob[0] = ((valid != 0) ? _exp2_0 : 0.0f);
    sp[(2 * warp * 64 + (lane >> 3 ^ 2 * warp >> 1 & 3) * 16 + (lane & 7) * 2) / 2] = (__nv_bfloat16)prob[0];
    float _exp2_1 = approx_exp2(score[1] - maximum[1]);
    prob[1] = ((valid != 0) ? _exp2_1 : 0.0f);
    sp[((2 * warp + 1) * 64 + (lane >> 3 ^ 2 * warp + 1 >> 1 & 3) * 16 + (lane & 7) * 2) / 2] = (__nv_bfloat16)prob[1];
    float total[2];
    total[0] = prob[0];
    total[1] = prob[1];
    float _shfl_xor_15 = __shfl_xor_sync(0xFFFFFFFF, total[0], 16);
    total[0] = total[0] + _shfl_xor_15;
    float _shfl_xor_16 = __shfl_xor_sync(0xFFFFFFFF, total[1], 16);
    total[1] = total[1] + _shfl_xor_16;
    float _shfl_xor_17 = __shfl_xor_sync(0xFFFFFFFF, total[0], 8);
    total[0] = total[0] + _shfl_xor_17;
    float _shfl_xor_18 = __shfl_xor_sync(0xFFFFFFFF, total[1], 8);
    total[1] = total[1] + _shfl_xor_18;
    float _shfl_xor_19 = __shfl_xor_sync(0xFFFFFFFF, total[0], 4);
    total[0] = total[0] + _shfl_xor_19;
    float _shfl_xor_20 = __shfl_xor_sync(0xFFFFFFFF, total[1], 4);
    total[1] = total[1] + _shfl_xor_20;
    float _shfl_xor_21 = __shfl_xor_sync(0xFFFFFFFF, total[0], 2);
    total[0] = total[0] + _shfl_xor_21;
    float _shfl_xor_22 = __shfl_xor_sync(0xFFFFFFFF, total[1], 2);
    total[1] = total[1] + _shfl_xor_22;
    float _shfl_xor_23 = __shfl_xor_sync(0xFFFFFFFF, total[0], 1);
    total[0] = total[0] + _shfl_xor_23;
    float _shfl_xor_24 = __shfl_xor_sync(0xFFFFFFFF, total[1], 1);
    total[1] = total[1] + _shfl_xor_24;
    __syncthreads();
    unsigned int pf[8];
    float o[16];
    float lsum[4];
    unsigned int ones[2];
    ones[0] = 1065369472;
    ones[1] = 1065369472;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(pf[0]), "=r"(pf[1]), "=r"(pf[2]), "=r"(pf[3])
        : "r"(smem_addr + 61440 + (unsigned int)(((lane & 7) + (lane >> 3 & 1) * 8) * 64 + (lane >> 4 ^ (lane & 7) + (lane >> 3 & 1) * 8 >> 1 & 3) * 16))
        : "memory");
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(pf[4]), "=r"(pf[5]), "=r"(pf[6]), "=r"(pf[7])
        : "r"(smem_addr + 61440 + (unsigned int)(((lane & 7) + (lane >> 3 & 1) * 8) * 64 + (2 + (lane >> 4) ^ (lane & 7) + (lane >> 3 & 1) * 8 >> 1 & 3) * 16))
        : "memory");
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {0f00000000, 0f00000000, 0f00000000, 0f00000000};\n"
        : "=f"(o[0]), "=f"(o[1]), "=f"(o[2]), "=f"(o[3])
        : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[0]), "r"(vf[1]));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {0f00000000, 0f00000000, 0f00000000, 0f00000000};\n"
        : "=f"(o[4]), "=f"(o[(4) + 1]), "=f"(o[(4) + 2]), "=f"(o[(4) + 3])
        : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[2]), "r"(vf[(2) + 1]));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {0f00000000, 0f00000000, 0f00000000, 0f00000000};\n"
        : "=f"(o[8]), "=f"(o[(8) + 1]), "=f"(o[(8) + 2]), "=f"(o[(8) + 3])
        : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[4]), "r"(vf[(4) + 1]));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {0f00000000, 0f00000000, 0f00000000, 0f00000000};\n"
        : "=f"(o[12]), "=f"(o[(12) + 1]), "=f"(o[(12) + 2]), "=f"(o[(12) + 3])
        : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[6]), "r"(vf[(6) + 1]));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {0f00000000, 0f00000000, 0f00000000, 0f00000000};\n"
        : "=f"(lsum[0]), "=f"(lsum[1]), "=f"(lsum[2]), "=f"(lsum[3])
        : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(ones[0]), "r"(ones[1]));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3])
        : "r"(pf[4]), "r"(pf[(4) + 1]), "r"(pf[(4) + 2]), "r"(pf[(4) + 3]), "r"(vf[8]), "r"(vf[(8) + 1]));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(o[4]), "+f"(o[(4) + 1]), "+f"(o[(4) + 2]), "+f"(o[(4) + 3])
        : "r"(pf[4]), "r"(pf[(4) + 1]), "r"(pf[(4) + 2]), "r"(pf[(4) + 3]), "r"(vf[10]), "r"(vf[(10) + 1]));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(o[8]), "+f"(o[(8) + 1]), "+f"(o[(8) + 2]), "+f"(o[(8) + 3])
        : "r"(pf[4]), "r"(pf[(4) + 1]), "r"(pf[(4) + 2]), "r"(pf[(4) + 3]), "r"(vf[12]), "r"(vf[(12) + 1]));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(o[12]), "+f"(o[(12) + 1]), "+f"(o[(12) + 2]), "+f"(o[(12) + 3])
        : "r"(pf[4]), "r"(pf[(4) + 1]), "r"(pf[(4) + 2]), "r"(pf[(4) + 3]), "r"(vf[14]), "r"(vf[(14) + 1]));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(lsum[0]), "+f"(lsum[1]), "+f"(lsum[2]), "+f"(lsum[3])
        : "r"(pf[4]), "r"(pf[(4) + 1]), "r"(pf[(4) + 2]), "r"(pf[(4) + 3]), "r"(ones[0]), "r"(ones[1]));
    float l0 = lsum[0];
    float l1 = lsum[2];
    float _rcp_0 = approx_rcp(l0);
    float _rcp_1 = approx_rcp(l1);
    int obase0 = (blockIdx.x / kv_heads * heads + blockIdx.x % kv_heads * 12 + (lane >> 2)) * 256 + warp * 32 + 2 * (lane & 3);
    int obase1 = obase0 + 2048;
    o[0] = o[0] * ((l0 > 0.0f) ? _rcp_0 : 0.0f);
    o[1] = o[1] * ((l0 > 0.0f) ? _rcp_0 : 0.0f);
    o[2] = o[2] * ((l1 > 0.0f) ? _rcp_1 : 0.0f);
    o[3] = o[3] * ((l1 > 0.0f) ? _rcp_1 : 0.0f);
    {
        float2 _v2 = make_float2(o[0 + 0], o[0 + 1]);
        *reinterpret_cast<float2*>(output32 + obase0) = _v2;
    }
    if (lane >> 2 < 4) {
        {
            float2 _v2 = make_float2(o[2 + 0], o[2 + 1]);
            *reinterpret_cast<float2*>(output32 + obase1) = _v2;
        }
    }
    {
        __nv_bfloat162 _pk = __floats2bfloat162_rn(o[0 + 0], o[0 + 1]);
        *reinterpret_cast<__nv_bfloat162*>(&((__nv_bfloat16*)(output))[obase0]) = _pk;
    }
    if (lane >> 2 < 4) {
        {
            __nv_bfloat162 _pk = __floats2bfloat162_rn(o[2 + 0], o[2 + 1]);
            *reinterpret_cast<__nv_bfloat162*>(&((__nv_bfloat16*)(output))[obase1]) = _pk;
        }
    }
    o[4] = o[4] * ((l0 > 0.0f) ? _rcp_0 : 0.0f);
    o[5] = o[5] * ((l0 > 0.0f) ? _rcp_0 : 0.0f);
    o[6] = o[6] * ((l1 > 0.0f) ? _rcp_1 : 0.0f);
    o[7] = o[7] * ((l1 > 0.0f) ? _rcp_1 : 0.0f);
    {
        float2 _v2 = make_float2(o[4 + 0], o[4 + 1]);
        *reinterpret_cast<float2*>(output32 + obase0 + 8) = _v2;
    }
    if (lane >> 2 < 4) {
        {
            float2 _v2 = make_float2(o[6 + 0], o[6 + 1]);
            *reinterpret_cast<float2*>(output32 + obase1 + 8) = _v2;
        }
    }
    {
        __nv_bfloat162 _pk = __floats2bfloat162_rn(o[4 + 0], o[4 + 1]);
        *reinterpret_cast<__nv_bfloat162*>(&((__nv_bfloat16*)(output))[obase0 + 8]) = _pk;
    }
    if (lane >> 2 < 4) {
        {
            __nv_bfloat162 _pk = __floats2bfloat162_rn(o[6 + 0], o[6 + 1]);
            *reinterpret_cast<__nv_bfloat162*>(&((__nv_bfloat16*)(output))[obase1 + 8]) = _pk;
        }
    }
    o[8] = o[8] * ((l0 > 0.0f) ? _rcp_0 : 0.0f);
    o[9] = o[9] * ((l0 > 0.0f) ? _rcp_0 : 0.0f);
    o[10] = o[10] * ((l1 > 0.0f) ? _rcp_1 : 0.0f);
    o[11] = o[11] * ((l1 > 0.0f) ? _rcp_1 : 0.0f);
    {
        float2 _v2 = make_float2(o[8 + 0], o[8 + 1]);
        *reinterpret_cast<float2*>(output32 + obase0 + 16) = _v2;
    }
    if (lane >> 2 < 4) {
        {
            float2 _v2 = make_float2(o[10 + 0], o[10 + 1]);
            *reinterpret_cast<float2*>(output32 + obase1 + 16) = _v2;
        }
    }
    {
        __nv_bfloat162 _pk = __floats2bfloat162_rn(o[8 + 0], o[8 + 1]);
        *reinterpret_cast<__nv_bfloat162*>(&((__nv_bfloat16*)(output))[obase0 + 16]) = _pk;
    }
    if (lane >> 2 < 4) {
        {
            __nv_bfloat162 _pk = __floats2bfloat162_rn(o[10 + 0], o[10 + 1]);
            *reinterpret_cast<__nv_bfloat162*>(&((__nv_bfloat16*)(output))[obase1 + 16]) = _pk;
        }
    }
    o[12] = o[12] * ((l0 > 0.0f) ? _rcp_0 : 0.0f);
    o[13] = o[13] * ((l0 > 0.0f) ? _rcp_0 : 0.0f);
    o[14] = o[14] * ((l1 > 0.0f) ? _rcp_1 : 0.0f);
    o[15] = o[15] * ((l1 > 0.0f) ? _rcp_1 : 0.0f);
    {
        float2 _v2 = make_float2(o[12 + 0], o[12 + 1]);
        *reinterpret_cast<float2*>(output32 + obase0 + 24) = _v2;
    }
    if (lane >> 2 < 4) {
        {
            float2 _v2 = make_float2(o[14 + 0], o[14 + 1]);
            *reinterpret_cast<float2*>(output32 + obase1 + 24) = _v2;
        }
    }
    {
        __nv_bfloat162 _pk = __floats2bfloat162_rn(o[12 + 0], o[12 + 1]);
        *reinterpret_cast<__nv_bfloat162*>(&((__nv_bfloat16*)(output))[obase0 + 24]) = _pk;
    }
    if (lane >> 2 < 4) {
        {
            __nv_bfloat162 _pk = __floats2bfloat162_rn(o[14 + 0], o[14 + 1]);
            *reinterpret_cast<__nv_bfloat162*>(&((__nv_bfloat16*)(output))[obase1 + 24]) = _pk;
        }
    }
    if (lane == 0) {
        if (2 * warp < 12) {
            float _log2_0;
            asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(_log2_0) : "f"(total[0]));
            lse[(blockIdx.x % kv_heads * 12 + 2 * warp) * rows + blockIdx.x / kv_heads] = ((total[0] > 0.0f) ? (maximum[0] + _log2_0) * 0.6931471805599453f : -qsa_INF);
        }
        if (2 * warp + 1 < 12) {
            float _log2_1;
            asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(_log2_1) : "f"(total[1]));
            lse[(blockIdx.x % kv_heads * 12 + (2 * warp + 1)) * rows + blockIdx.x / kv_heads] = ((total[1] > 0.0f) ? (maximum[1] + _log2_1) * 0.6931471805599453f : -qsa_INF);
        }
    }
}

} // extern "C"
