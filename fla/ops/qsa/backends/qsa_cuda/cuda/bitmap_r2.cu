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
#define SMEM_SMEM_STAGE_BYTES 39232
#define SMEM_SMEM_STRIDE 39232
#define SMEM_SX_OFF 32768
#define SMEM_SX_STAGE_BYTES 4096
#define SMEM_SX_STRIDE 4096
#define SMEM_SFLAG_OFF 32768
#define SMEM_SFLAG_STAGE_BYTES 2176
#define SMEM_SFLAG_STRIDE 2176
#define SMEM_SROW_OFF 32768
#define SMEM_SROW_STAGE_BYTES 256
#define SMEM_SROW_STRIDE 256
#define SMEM_SLIST_OFF 36864
#define SMEM_SLIST_STAGE_BYTES 2368
#define SMEM_SLIST_STRIDE 2368
#define SMEM_SSTAGE_OFF 0
#define SMEM_SSTAGE_STAGE_BYTES 32768
#define SMEM_SSTAGE_STRIDE 32768
#define SMEM_TOTAL 39296
#define THREADS 64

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

__global__ __launch_bounds__(64) void
kernel_attention(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k, __nv_bfloat16* __restrict__ v, uint8_t* __restrict__ selection, int* __restrict__ lo, int* __restrict__ hi, int* __restrict__ block_base, int* __restrict__ token_base, __nv_bfloat16* __restrict__ output, float* __restrict__ output32, float* __restrict__ lse, int rows, int heads, int kv_heads, int width, float scale)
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
    float* sx = reinterpret_cast<float*>(smem_raw + 32768);
    const int sx_addr = smem + 32768;
    int* sflag = reinterpret_cast<int*>(smem_raw + 32768);
    const int sflag_addr = smem + 32768;
    uint8_t* srow = reinterpret_cast<uint8_t*>(smem_raw + 32768);
    const int srow_addr = smem + 32768;
    int* slist = reinterpret_cast<int*>(smem_raw + 36864);
    const int slist_addr = smem + 36864;
    float* sstage = reinterpret_cast<float*>(smem_raw + 0);
    const int sstage_addr = smem + 0;

    // === Task calls (dependency order) ===
    int kvh = blockIdx.x % kv_heads;
    int t = rows - 1 - blockIdx.x / kv_heads;
    int rlo = 0;
    int rhi = 0;
    int rbb = 0;
    int rtb = 0;
    {
        if (warp == 0) {
            rlo = lo[t];
            rhi = hi[t];
            rbb = block_base[t];
            rtb = token_base[t];
            if (width <= 256) {
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    int _min_0 = ((j * 32 + lane) < (width - 1) ? (j * 32 + lane) : (width - 1));
                    srow[j * 32 + lane] = selection[t * width + _min_0];
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 6; i++) {
        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
            :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((2 * i + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 2 * i + (lane >> 4) & 7) * 16)), "l"(q + ((t * heads + kvh * 12 + (2 * i + (lane >> 4))) * 256 + 128 * warp + (lane & 15) * 8)));
    }
    asm volatile("cp.async.commit_group;");
    if (warp == 0) {
        __syncwarp();
        unsigned int bits = 0;
        if (lane < 17) {
            int first = rbb + (lane * 32 - rtb >> 2);
            int phase = lane * 32 - rtb & 3;
            int picked[9];
            #pragma unroll
            for (int kb = 0; kb < 9; kb++) {
                int _max_0 = ((first + kb) > (0) ? (first + kb) : (0));
                int _min_1 = ((_max_0) < (width - 1) ? (_max_0) : (width - 1));
                int pos = _min_1;
                picked[kb] = srow[pos & 255];
                if (width > 256) {
                    picked[kb] = selection[t * width + pos];
                }
            }
            unsigned int nib = 15;
            unsigned int ones = 4294967295;
            unsigned int one = 1;
            #pragma unroll
            for (int kb_1 = 0; kb_1 < 9; kb_1++) {
                if (picked[kb_1] != 0) {
                    if (kb_1 == 0) {
                        bits = bits | nib >> (unsigned int)phase;
                    } else if (kb_1 < 8) {
                        bits = bits | nib << (unsigned int)(4 * kb_1 - phase);
                    } else {
                        if (phase > 0) {
                            bits = bits | nib << (unsigned int)(32 - phase);
                        }
                    }
                }
            }
            int _max_1 = ((rlo) > (0) ? (rlo) : (0));
            int a = _max_1 - lane * 32;
            int _min_2 = ((rhi) < (rows - 1) ? (rhi) : (rows - 1));
            int b = _min_2 - lane * 32;
            unsigned int upper = ones;
            if (b < 31) {
                upper = (one << (unsigned int)(b + 1)) - one;
            }
            int _max_2 = ((a) > (0) ? (a) : (0));
            unsigned int lower = ones ^ (one << (unsigned int)_max_2) - one;
            if (a <= b && (b >= 0 && a <= 31)) {
                bits = bits & upper & lower;
            } else {
                bits = 0;
            }
        }
        int count = 0;
        #pragma unroll
        for (int w = 0; w < 17; w++) {
            unsigned int _shfl_0 = __shfl_sync(0xFFFFFFFF, bits, w);
            unsigned int word = _shfl_0;
            if ((word >> (unsigned int)lane & 1) != 0) {
                unsigned int below = word & (unsigned int)((1 << lane) - 1);
                int _popc_0 = __popc(below);
                slist[count + _popc_0] = w * 32 + lane;
            }
            int _popc_1 = __popc(word);
            count = count + _popc_1;
        }
        slist[count + lane] = 0;
        if (lane == 0) {
            slist[584] = count;
        }
    }
    unsigned int qreg[32];
    asm volatile("cp.async.wait_group 0;");
    __syncwarp();
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(qreg[0]), "=r"(qreg[1]), "=r"(qreg[2]), "=r"(qreg[3])
        : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((((lane & 7) + (lane >> 3 & 1) * 8 >= 12) ? (lane & 7) + (lane >> 3 & 1) * 8 - 8 : (lane & 7) + (lane >> 3 & 1) * 8) * 256) + (unsigned int)((0 ^ (lane >> 4 ^ lane & 7)) * 16))
        : "memory");
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(qreg[4]), "=r"(qreg[5]), "=r"(qreg[6]), "=r"(qreg[7])
        : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((((lane & 7) + (lane >> 3 & 1) * 8 >= 12) ? (lane & 7) + (lane >> 3 & 1) * 8 - 8 : (lane & 7) + (lane >> 3 & 1) * 8) * 256) + (unsigned int)((2 ^ (lane >> 4 ^ lane & 7)) * 16))
        : "memory");
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(qreg[8]), "=r"(qreg[9]), "=r"(qreg[10]), "=r"(qreg[11])
        : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((((lane & 7) + (lane >> 3 & 1) * 8 >= 12) ? (lane & 7) + (lane >> 3 & 1) * 8 - 8 : (lane & 7) + (lane >> 3 & 1) * 8) * 256) + (unsigned int)((4 ^ (lane >> 4 ^ lane & 7)) * 16))
        : "memory");
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(qreg[12]), "=r"(qreg[13]), "=r"(qreg[14]), "=r"(qreg[15])
        : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((((lane & 7) + (lane >> 3 & 1) * 8 >= 12) ? (lane & 7) + (lane >> 3 & 1) * 8 - 8 : (lane & 7) + (lane >> 3 & 1) * 8) * 256) + (unsigned int)((6 ^ (lane >> 4 ^ lane & 7)) * 16))
        : "memory");
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(qreg[16]), "=r"(qreg[17]), "=r"(qreg[18]), "=r"(qreg[19])
        : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((((lane & 7) + (lane >> 3 & 1) * 8 >= 12) ? (lane & 7) + (lane >> 3 & 1) * 8 - 8 : (lane & 7) + (lane >> 3 & 1) * 8) * 256) + (unsigned int)((8 ^ (lane >> 4 ^ lane & 7)) * 16))
        : "memory");
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(qreg[20]), "=r"(qreg[21]), "=r"(qreg[22]), "=r"(qreg[23])
        : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((((lane & 7) + (lane >> 3 & 1) * 8 >= 12) ? (lane & 7) + (lane >> 3 & 1) * 8 - 8 : (lane & 7) + (lane >> 3 & 1) * 8) * 256) + (unsigned int)((10 ^ (lane >> 4 ^ lane & 7)) * 16))
        : "memory");
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(qreg[24]), "=r"(qreg[25]), "=r"(qreg[26]), "=r"(qreg[27])
        : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((((lane & 7) + (lane >> 3 & 1) * 8 >= 12) ? (lane & 7) + (lane >> 3 & 1) * 8 - 8 : (lane & 7) + (lane >> 3 & 1) * 8) * 256) + (unsigned int)((12 ^ (lane >> 4 ^ lane & 7)) * 16))
        : "memory");
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(qreg[28]), "=r"(qreg[29]), "=r"(qreg[30]), "=r"(qreg[31])
        : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((((lane & 7) + (lane >> 3 & 1) * 8 >= 12) ? (lane & 7) + (lane >> 3 & 1) * 8 - 8 : (lane & 7) + (lane >> 3 & 1) * 8) * 256) + (unsigned int)((14 ^ (lane >> 4 ^ lane & 7)) * 16))
        : "memory");
    __syncthreads();
    int nsel = slist[584];
    int dimoff = kvh * 256 + 128 * warp + (lane & 15) * 8;
    int kvstride = kv_heads * 256;
    float sacc[8];
    float o[64];
    unsigned int kf[8];
    unsigned int vf[8];
    unsigned int pf[4];
    #pragma unroll
    for (int n = 0; n < 64; n++) {
        o[n] = 0.0f;
    }
    float m0 = -qsa_INF;
    float m1 = -qsa_INF;
    float l0 = 0.0f;
    float l1 = 0.0f;
    if ((nsel + 16 - 1) / 16 > 0) {
        int keys[16];
        int _slist_reg_0[4];
        {
            const int* _smem_ptr = (const int*)(smem_raw + 36864);
            #pragma unroll
            for (int _lr = 0; _lr < 4; _lr++)
                _slist_reg_0[_lr] = _smem_ptr[_lr];
        }
        keys[0] = _slist_reg_0[0];
        keys[1] = _slist_reg_0[1];
        keys[2] = _slist_reg_0[2];
        keys[3] = _slist_reg_0[3];
        int _slist_reg_1[4];
        {
            const int* _smem_ptr = (const int*)(smem_raw + 36864 + 16);
            #pragma unroll
            for (int _lr = 0; _lr < 4; _lr++)
                _slist_reg_1[_lr] = _smem_ptr[_lr];
        }
        keys[4] = _slist_reg_1[0];
        keys[5] = _slist_reg_1[1];
        keys[6] = _slist_reg_1[2];
        keys[7] = _slist_reg_1[3];
        int _slist_reg_2[4];
        {
            const int* _smem_ptr = (const int*)(smem_raw + 36864 + 32);
            #pragma unroll
            for (int _lr = 0; _lr < 4; _lr++)
                _slist_reg_2[_lr] = _smem_ptr[_lr];
        }
        keys[8] = _slist_reg_2[0];
        keys[9] = _slist_reg_2[1];
        keys[10] = _slist_reg_2[2];
        keys[11] = _slist_reg_2[3];
        int _slist_reg_3[4];
        {
            const int* _smem_ptr = (const int*)(smem_raw + 36864 + 48);
            #pragma unroll
            for (int _lr = 0; _lr < 4; _lr++)
                _slist_reg_3[_lr] = _smem_ptr[_lr];
        }
        keys[12] = _slist_reg_3[0];
        keys[13] = _slist_reg_3[1];
        keys[14] = _slist_reg_3[2];
        keys[15] = _slist_reg_3[3];
        int key = ((lane >> 4 != 0) ? keys[1] : keys[0]);
        int off = key * kvstride + dimoff;
        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
            :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((lane >> 4) * 256) + (unsigned int)((lane & 15 ^ lane >> 4 & 7) * 16)), "l"(k + off), "r"((nsel > lane >> 4) ? 16 : 0));
        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
            :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((lane >> 4) * 256) + (unsigned int)((lane & 15 ^ lane >> 4 & 7) * 16) + 4096), "l"(v + off), "r"((nsel > lane >> 4) ? 16 : 0));
        int key_0 = ((lane >> 4 != 0) ? keys[3] : keys[2]);
        int off_1 = key_0 * kvstride + dimoff;
        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
            :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((2 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 2 + (lane >> 4) & 7) * 16)), "l"(k + off_1), "r"((nsel > 2 + (lane >> 4)) ? 16 : 0));
        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
            :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((2 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 2 + (lane >> 4) & 7) * 16) + 4096), "l"(v + off_1), "r"((nsel > 2 + (lane >> 4)) ? 16 : 0));
        int key_2 = ((lane >> 4 != 0) ? keys[5] : keys[4]);
        int off_3 = key_2 * kvstride + dimoff;
        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
            :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((4 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 4 + (lane >> 4) & 7) * 16)), "l"(k + off_3), "r"((nsel > 4 + (lane >> 4)) ? 16 : 0));
        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
            :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((4 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 4 + (lane >> 4) & 7) * 16) + 4096), "l"(v + off_3), "r"((nsel > 4 + (lane >> 4)) ? 16 : 0));
        int key_4 = ((lane >> 4 != 0) ? keys[7] : keys[6]);
        int off_5 = key_4 * kvstride + dimoff;
        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
            :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((6 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 6 + (lane >> 4) & 7) * 16)), "l"(k + off_5), "r"((nsel > 6 + (lane >> 4)) ? 16 : 0));
        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
            :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((6 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 6 + (lane >> 4) & 7) * 16) + 4096), "l"(v + off_5), "r"((nsel > 6 + (lane >> 4)) ? 16 : 0));
        int key_6 = ((lane >> 4 != 0) ? keys[9] : keys[8]);
        int off_7 = key_6 * kvstride + dimoff;
        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
            :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((8 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 8 + (lane >> 4) & 7) * 16)), "l"(k + off_7), "r"((nsel > 8 + (lane >> 4)) ? 16 : 0));
        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
            :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((8 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 8 + (lane >> 4) & 7) * 16) + 4096), "l"(v + off_7), "r"((nsel > 8 + (lane >> 4)) ? 16 : 0));
        int key_8 = ((lane >> 4 != 0) ? keys[11] : keys[10]);
        int off_9 = key_8 * kvstride + dimoff;
        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
            :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((10 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 10 + (lane >> 4) & 7) * 16)), "l"(k + off_9), "r"((nsel > 10 + (lane >> 4)) ? 16 : 0));
        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
            :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((10 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 10 + (lane >> 4) & 7) * 16) + 4096), "l"(v + off_9), "r"((nsel > 10 + (lane >> 4)) ? 16 : 0));
        int key_10 = ((lane >> 4 != 0) ? keys[13] : keys[12]);
        int off_11 = key_10 * kvstride + dimoff;
        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
            :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((12 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 12 + (lane >> 4) & 7) * 16)), "l"(k + off_11), "r"((nsel > 12 + (lane >> 4)) ? 16 : 0));
        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
            :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((12 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 12 + (lane >> 4) & 7) * 16) + 4096), "l"(v + off_11), "r"((nsel > 12 + (lane >> 4)) ? 16 : 0));
        int key_12 = ((lane >> 4 != 0) ? keys[15] : keys[14]);
        int off_13 = key_12 * kvstride + dimoff;
        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
            :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((14 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 14 + (lane >> 4) & 7) * 16)), "l"(k + off_13), "r"((nsel > 14 + (lane >> 4)) ? 16 : 0));
        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
            :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((14 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 14 + (lane >> 4) & 7) * 16) + 4096), "l"(v + off_13), "r"((nsel > 14 + (lane >> 4)) ? 16 : 0));
    }
    asm volatile("cp.async.commit_group;");
    for (int step = 0; step < (nsel + 16 - 1) / 16; step++) {
        if (step + 1 < (nsel + 16 - 1) / 16) {
            int keys_1[16];
            int _slist_reg_4[4];
            {
                const int* _smem_ptr = (const int*)(smem_raw + 36864 + (unsigned int)((step + 1) * 16 * 4));
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _slist_reg_4[_lr] = _smem_ptr[_lr];
            }
            keys_1[0] = _slist_reg_4[0];
            keys_1[1] = _slist_reg_4[1];
            keys_1[2] = _slist_reg_4[2];
            keys_1[3] = _slist_reg_4[3];
            int _slist_reg_5[4];
            {
                const int* _smem_ptr = (const int*)(smem_raw + 36864 + (unsigned int)(((step + 1) * 16 + 4) * 4));
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _slist_reg_5[_lr] = _smem_ptr[_lr];
            }
            keys_1[4] = _slist_reg_5[0];
            keys_1[5] = _slist_reg_5[1];
            keys_1[6] = _slist_reg_5[2];
            keys_1[7] = _slist_reg_5[3];
            int _slist_reg_6[4];
            {
                const int* _smem_ptr = (const int*)(smem_raw + 36864 + (unsigned int)(((step + 1) * 16 + 8) * 4));
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _slist_reg_6[_lr] = _smem_ptr[_lr];
            }
            keys_1[8] = _slist_reg_6[0];
            keys_1[9] = _slist_reg_6[1];
            keys_1[10] = _slist_reg_6[2];
            keys_1[11] = _slist_reg_6[3];
            int _slist_reg_7[4];
            {
                const int* _smem_ptr = (const int*)(smem_raw + 36864 + (unsigned int)(((step + 1) * 16 + 12) * 4));
                #pragma unroll
                for (int _lr = 0; _lr < 4; _lr++)
                    _slist_reg_7[_lr] = _smem_ptr[_lr];
            }
            keys_1[12] = _slist_reg_7[0];
            keys_1[13] = _slist_reg_7[1];
            keys_1[14] = _slist_reg_7[2];
            keys_1[15] = _slist_reg_7[3];
            int key_1 = ((lane >> 4 != 0) ? keys_1[1] : keys_1[0]);
            int off_2 = key_1 * kvstride + dimoff;
            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1 ^ 1) * 8192) + (unsigned int)((lane >> 4) * 256) + (unsigned int)((lane & 15 ^ lane >> 4 & 7) * 16)), "l"(k + off_2), "r"((nsel > (step + 1) * 16 + (lane >> 4)) ? 16 : 0));
            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1 ^ 1) * 8192) + (unsigned int)((lane >> 4) * 256) + (unsigned int)((lane & 15 ^ lane >> 4 & 7) * 16) + 4096), "l"(v + off_2), "r"((nsel > (step + 1) * 16 + (lane >> 4)) ? 16 : 0));
            int key_0_1 = ((lane >> 4 != 0) ? keys_1[3] : keys_1[2]);
            int off_1_1 = key_0_1 * kvstride + dimoff;
            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1 ^ 1) * 8192) + (unsigned int)((2 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 2 + (lane >> 4) & 7) * 16)), "l"(k + off_1_1), "r"((nsel > (step + 1) * 16 + (2 + (lane >> 4))) ? 16 : 0));
            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1 ^ 1) * 8192) + (unsigned int)((2 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 2 + (lane >> 4) & 7) * 16) + 4096), "l"(v + off_1_1), "r"((nsel > (step + 1) * 16 + (2 + (lane >> 4))) ? 16 : 0));
            int key_2_1 = ((lane >> 4 != 0) ? keys_1[5] : keys_1[4]);
            int off_3_1 = key_2_1 * kvstride + dimoff;
            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1 ^ 1) * 8192) + (unsigned int)((4 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 4 + (lane >> 4) & 7) * 16)), "l"(k + off_3_1), "r"((nsel > (step + 1) * 16 + (4 + (lane >> 4))) ? 16 : 0));
            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1 ^ 1) * 8192) + (unsigned int)((4 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 4 + (lane >> 4) & 7) * 16) + 4096), "l"(v + off_3_1), "r"((nsel > (step + 1) * 16 + (4 + (lane >> 4))) ? 16 : 0));
            int key_4_1 = ((lane >> 4 != 0) ? keys_1[7] : keys_1[6]);
            int off_5_1 = key_4_1 * kvstride + dimoff;
            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1 ^ 1) * 8192) + (unsigned int)((6 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 6 + (lane >> 4) & 7) * 16)), "l"(k + off_5_1), "r"((nsel > (step + 1) * 16 + (6 + (lane >> 4))) ? 16 : 0));
            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1 ^ 1) * 8192) + (unsigned int)((6 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 6 + (lane >> 4) & 7) * 16) + 4096), "l"(v + off_5_1), "r"((nsel > (step + 1) * 16 + (6 + (lane >> 4))) ? 16 : 0));
            int key_6_1 = ((lane >> 4 != 0) ? keys_1[9] : keys_1[8]);
            int off_7_1 = key_6_1 * kvstride + dimoff;
            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1 ^ 1) * 8192) + (unsigned int)((8 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 8 + (lane >> 4) & 7) * 16)), "l"(k + off_7_1), "r"((nsel > (step + 1) * 16 + (8 + (lane >> 4))) ? 16 : 0));
            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1 ^ 1) * 8192) + (unsigned int)((8 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 8 + (lane >> 4) & 7) * 16) + 4096), "l"(v + off_7_1), "r"((nsel > (step + 1) * 16 + (8 + (lane >> 4))) ? 16 : 0));
            int key_8_1 = ((lane >> 4 != 0) ? keys_1[11] : keys_1[10]);
            int off_9_1 = key_8_1 * kvstride + dimoff;
            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1 ^ 1) * 8192) + (unsigned int)((10 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 10 + (lane >> 4) & 7) * 16)), "l"(k + off_9_1), "r"((nsel > (step + 1) * 16 + (10 + (lane >> 4))) ? 16 : 0));
            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1 ^ 1) * 8192) + (unsigned int)((10 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 10 + (lane >> 4) & 7) * 16) + 4096), "l"(v + off_9_1), "r"((nsel > (step + 1) * 16 + (10 + (lane >> 4))) ? 16 : 0));
            int key_10_1 = ((lane >> 4 != 0) ? keys_1[13] : keys_1[12]);
            int off_11_1 = key_10_1 * kvstride + dimoff;
            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1 ^ 1) * 8192) + (unsigned int)((12 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 12 + (lane >> 4) & 7) * 16)), "l"(k + off_11_1), "r"((nsel > (step + 1) * 16 + (12 + (lane >> 4))) ? 16 : 0));
            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1 ^ 1) * 8192) + (unsigned int)((12 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 12 + (lane >> 4) & 7) * 16) + 4096), "l"(v + off_11_1), "r"((nsel > (step + 1) * 16 + (12 + (lane >> 4))) ? 16 : 0));
            int key_12_1 = ((lane >> 4 != 0) ? keys_1[15] : keys_1[14]);
            int off_13_1 = key_12_1 * kvstride + dimoff;
            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1 ^ 1) * 8192) + (unsigned int)((14 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 14 + (lane >> 4) & 7) * 16)), "l"(k + off_13_1), "r"((nsel > (step + 1) * 16 + (14 + (lane >> 4))) ? 16 : 0));
            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1 ^ 1) * 8192) + (unsigned int)((14 + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 14 + (lane >> 4) & 7) * 16) + 4096), "l"(v + off_13_1), "r"((nsel > (step + 1) * 16 + (14 + (lane >> 4))) ? 16 : 0));
        }
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 1;");
        __syncwarp();
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
            : "=r"(kf[0]), "=r"(kf[1]), "=r"(kf[2]), "=r"(kf[3])
            : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1) * 8192) + (unsigned int)(((lane & 7) + (lane >> 4) * 8) * 256) + (unsigned int)((lane >> 3 & 1 ^ lane & 7) * 16))
            : "memory");
        {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(kf[4]), "=r"(kf[5]), "=r"(kf[6]), "=r"(kf[7])
                : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1) * 8192) + (unsigned int)(((lane & 7) + (lane >> 4) * 8) * 256) + (unsigned int)((2 ^ (lane >> 3 & 1 ^ lane & 7)) * 16))
                : "memory");
        }
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {0f00000000, 0f00000000, 0f00000000, 0f00000000};\n"
            : "=f"(sacc[0]), "=f"(sacc[1]), "=f"(sacc[2]), "=f"(sacc[3])
            : "r"(qreg[0]), "r"(qreg[1]), "r"(qreg[2]), "r"(qreg[3]), "r"(kf[0]), "r"(kf[1]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {0f00000000, 0f00000000, 0f00000000, 0f00000000};\n"
            : "=f"(sacc[4]), "=f"(sacc[(4) + 1]), "=f"(sacc[(4) + 2]), "=f"(sacc[(4) + 3])
            : "r"(qreg[0]), "r"(qreg[1]), "r"(qreg[2]), "r"(qreg[3]), "r"(kf[2]), "r"(kf[(2) + 1]));
        {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(kf[0]), "=r"(kf[1]), "=r"(kf[2]), "=r"(kf[3])
                : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1) * 8192) + (unsigned int)(((lane & 7) + (lane >> 4) * 8) * 256) + (unsigned int)((4 ^ (lane >> 3 & 1 ^ lane & 7)) * 16))
                : "memory");
        }
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3])
            : "r"(qreg[4]), "r"(qreg[(4) + 1]), "r"(qreg[(4) + 2]), "r"(qreg[(4) + 3]), "r"(kf[4]), "r"(kf[(4) + 1]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(sacc[4]), "+f"(sacc[(4) + 1]), "+f"(sacc[(4) + 2]), "+f"(sacc[(4) + 3])
            : "r"(qreg[4]), "r"(qreg[(4) + 1]), "r"(qreg[(4) + 2]), "r"(qreg[(4) + 3]), "r"(kf[6]), "r"(kf[(6) + 1]));
        {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(kf[4]), "=r"(kf[5]), "=r"(kf[6]), "=r"(kf[7])
                : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1) * 8192) + (unsigned int)(((lane & 7) + (lane >> 4) * 8) * 256) + (unsigned int)((6 ^ (lane >> 3 & 1 ^ lane & 7)) * 16))
                : "memory");
        }
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3])
            : "r"(qreg[8]), "r"(qreg[(8) + 1]), "r"(qreg[(8) + 2]), "r"(qreg[(8) + 3]), "r"(kf[0]), "r"(kf[1]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(sacc[4]), "+f"(sacc[(4) + 1]), "+f"(sacc[(4) + 2]), "+f"(sacc[(4) + 3])
            : "r"(qreg[8]), "r"(qreg[(8) + 1]), "r"(qreg[(8) + 2]), "r"(qreg[(8) + 3]), "r"(kf[2]), "r"(kf[(2) + 1]));
        {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(kf[0]), "=r"(kf[1]), "=r"(kf[2]), "=r"(kf[3])
                : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1) * 8192) + (unsigned int)(((lane & 7) + (lane >> 4) * 8) * 256) + (unsigned int)((8 ^ (lane >> 3 & 1 ^ lane & 7)) * 16))
                : "memory");
        }
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3])
            : "r"(qreg[12]), "r"(qreg[(12) + 1]), "r"(qreg[(12) + 2]), "r"(qreg[(12) + 3]), "r"(kf[4]), "r"(kf[(4) + 1]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(sacc[4]), "+f"(sacc[(4) + 1]), "+f"(sacc[(4) + 2]), "+f"(sacc[(4) + 3])
            : "r"(qreg[12]), "r"(qreg[(12) + 1]), "r"(qreg[(12) + 2]), "r"(qreg[(12) + 3]), "r"(kf[6]), "r"(kf[(6) + 1]));
        {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(kf[4]), "=r"(kf[5]), "=r"(kf[6]), "=r"(kf[7])
                : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1) * 8192) + (unsigned int)(((lane & 7) + (lane >> 4) * 8) * 256) + (unsigned int)((10 ^ (lane >> 3 & 1 ^ lane & 7)) * 16))
                : "memory");
        }
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3])
            : "r"(qreg[16]), "r"(qreg[(16) + 1]), "r"(qreg[(16) + 2]), "r"(qreg[(16) + 3]), "r"(kf[0]), "r"(kf[1]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(sacc[4]), "+f"(sacc[(4) + 1]), "+f"(sacc[(4) + 2]), "+f"(sacc[(4) + 3])
            : "r"(qreg[16]), "r"(qreg[(16) + 1]), "r"(qreg[(16) + 2]), "r"(qreg[(16) + 3]), "r"(kf[2]), "r"(kf[(2) + 1]));
        {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(kf[0]), "=r"(kf[1]), "=r"(kf[2]), "=r"(kf[3])
                : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1) * 8192) + (unsigned int)(((lane & 7) + (lane >> 4) * 8) * 256) + (unsigned int)((12 ^ (lane >> 3 & 1 ^ lane & 7)) * 16))
                : "memory");
        }
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3])
            : "r"(qreg[20]), "r"(qreg[(20) + 1]), "r"(qreg[(20) + 2]), "r"(qreg[(20) + 3]), "r"(kf[4]), "r"(kf[(4) + 1]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(sacc[4]), "+f"(sacc[(4) + 1]), "+f"(sacc[(4) + 2]), "+f"(sacc[(4) + 3])
            : "r"(qreg[20]), "r"(qreg[(20) + 1]), "r"(qreg[(20) + 2]), "r"(qreg[(20) + 3]), "r"(kf[6]), "r"(kf[(6) + 1]));
        {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(kf[4]), "=r"(kf[5]), "=r"(kf[6]), "=r"(kf[7])
                : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1) * 8192) + (unsigned int)(((lane & 7) + (lane >> 4) * 8) * 256) + (unsigned int)((14 ^ (lane >> 3 & 1 ^ lane & 7)) * 16))
                : "memory");
        }
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3])
            : "r"(qreg[24]), "r"(qreg[(24) + 1]), "r"(qreg[(24) + 2]), "r"(qreg[(24) + 3]), "r"(kf[0]), "r"(kf[1]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(sacc[4]), "+f"(sacc[(4) + 1]), "+f"(sacc[(4) + 2]), "+f"(sacc[(4) + 3])
            : "r"(qreg[24]), "r"(qreg[(24) + 1]), "r"(qreg[(24) + 2]), "r"(qreg[(24) + 3]), "r"(kf[2]), "r"(kf[(2) + 1]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3])
            : "r"(qreg[28]), "r"(qreg[(28) + 1]), "r"(qreg[(28) + 2]), "r"(qreg[(28) + 3]), "r"(kf[4]), "r"(kf[(4) + 1]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(sacc[4]), "+f"(sacc[(4) + 1]), "+f"(sacc[(4) + 2]), "+f"(sacc[(4) + 3])
            : "r"(qreg[28]), "r"(qreg[(28) + 1]), "r"(qreg[(28) + 2]), "r"(qreg[(28) + 3]), "r"(kf[6]), "r"(kf[(6) + 1]));
        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(sx_addr + (unsigned int)((((step & 1) * 2 + warp) * 32 + lane) * 8 * 4)), "f"(sacc[0]), "f"(sacc[1]), "f"(sacc[2]), "f"(sacc[3]) : "memory");
        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(sx_addr + (unsigned int)((((step & 1) * 2 + warp) * 32 + lane) * 8 * 4 + 16)), "f"(sacc[4]), "f"(sacc[5]), "f"(sacc[6]), "f"(sacc[7]) : "memory");
        __syncthreads();
        float _sx_reg_0[4];
        {
            const float* _smem_ptr = (const float*)(smem_raw + 32768 + (unsigned int)((((step & 1) * 2 + 1 - warp) * 32 + lane) * 8 * 4));
            #pragma unroll
            for (int _lr = 0; _lr < 4; _lr++)
                _sx_reg_0[_lr] = _smem_ptr[_lr];
        }
        float _sx_reg_1[4];
        {
            const float* _smem_ptr = (const float*)(smem_raw + 32768 + (unsigned int)(((((step & 1) * 2 + 1 - warp) * 32 + lane) * 8 + 4) * 4));
            #pragma unroll
            for (int _lr = 0; _lr < 4; _lr++)
                _sx_reg_1[_lr] = _smem_ptr[_lr];
        }
        sacc[0] = sacc[0] + _sx_reg_0[0];
        sacc[4] = sacc[4] + _sx_reg_1[0];
        sacc[1] = sacc[1] + _sx_reg_0[1];
        sacc[5] = sacc[5] + _sx_reg_1[1];
        sacc[2] = sacc[2] + _sx_reg_0[2];
        sacc[6] = sacc[6] + _sx_reg_1[2];
        sacc[3] = sacc[3] + _sx_reg_0[3];
        sacc[7] = sacc[7] + _sx_reg_1[3];
        float mx0 = -qsa_INF;
        float mx1 = -qsa_INF;
        sacc[0] = ((2 * (lane & 3) < nsel - step * 16) ? sacc[0] * (scale * 1.4426950408889634f) : -qsa_INF);
        sacc[2] = ((2 * (lane & 3) < nsel - step * 16) ? sacc[2] * (scale * 1.4426950408889634f) : -qsa_INF);
        float _max_3 = max_noftz(mx0, sacc[0]);
        mx0 = _max_3;
        float _max_4 = max_noftz(mx1, sacc[2]);
        mx1 = _max_4;
        sacc[1] = ((1 + 2 * (lane & 3) < nsel - step * 16) ? sacc[1] * (scale * 1.4426950408889634f) : -qsa_INF);
        sacc[3] = ((1 + 2 * (lane & 3) < nsel - step * 16) ? sacc[3] * (scale * 1.4426950408889634f) : -qsa_INF);
        float _max_5 = max_noftz(mx0, sacc[1]);
        mx0 = _max_5;
        float _max_6 = max_noftz(mx1, sacc[3]);
        mx1 = _max_6;
        sacc[4] = ((8 + 2 * (lane & 3) < nsel - step * 16) ? sacc[4] * (scale * 1.4426950408889634f) : -qsa_INF);
        sacc[6] = ((8 + 2 * (lane & 3) < nsel - step * 16) ? sacc[6] * (scale * 1.4426950408889634f) : -qsa_INF);
        float _max_7 = max_noftz(mx0, sacc[4]);
        mx0 = _max_7;
        float _max_8 = max_noftz(mx1, sacc[6]);
        mx1 = _max_8;
        sacc[5] = ((9 + 2 * (lane & 3) < nsel - step * 16) ? sacc[5] * (scale * 1.4426950408889634f) : -qsa_INF);
        sacc[7] = ((9 + 2 * (lane & 3) < nsel - step * 16) ? sacc[7] * (scale * 1.4426950408889634f) : -qsa_INF);
        float _max_9 = max_noftz(mx0, sacc[5]);
        mx0 = _max_9;
        float _max_10 = max_noftz(mx1, sacc[7]);
        mx1 = _max_10;
        float _shfl_xor_0 = __shfl_xor_sync(0xFFFFFFFF, mx0, 1);
        float _max_11 = max_noftz(mx0, _shfl_xor_0);
        mx0 = _max_11;
        float _shfl_xor_1 = __shfl_xor_sync(0xFFFFFFFF, mx1, 1);
        float _max_12 = max_noftz(mx1, _shfl_xor_1);
        mx1 = _max_12;
        float _shfl_xor_2 = __shfl_xor_sync(0xFFFFFFFF, mx0, 2);
        float _max_13 = max_noftz(mx0, _shfl_xor_2);
        mx0 = _max_13;
        float _shfl_xor_3 = __shfl_xor_sync(0xFFFFFFFF, mx1, 2);
        float _max_14 = max_noftz(mx1, _shfl_xor_3);
        mx1 = _max_14;
        float _max_15 = max_noftz(m0, mx0);
        float _max_16 = max_noftz(m1, mx1);
        float _exp2_0 = approx_exp2(m0 - _max_15);
        float _exp2_1 = approx_exp2(m1 - _max_16);
        m0 = _max_15;
        m1 = _max_16;
        l0 = l0 * ((_max_15 == -qsa_INF) ? 1.0f : _exp2_0);
        l1 = l1 * ((_max_16 == -qsa_INF) ? 1.0f : _exp2_1);
        float _exp2_2 = approx_exp2(sacc[0] - ((_max_15 == -qsa_INF) ? 0.0f : _max_15));
        sacc[0] = _exp2_2;
        float _exp2_3 = approx_exp2(sacc[2] - ((_max_16 == -qsa_INF) ? 0.0f : _max_16));
        sacc[2] = _exp2_3;
        l0 = l0 + sacc[0];
        l1 = l1 + sacc[2];
        float _exp2_4 = approx_exp2(sacc[1] - ((_max_15 == -qsa_INF) ? 0.0f : _max_15));
        sacc[1] = _exp2_4;
        float _exp2_5 = approx_exp2(sacc[3] - ((_max_16 == -qsa_INF) ? 0.0f : _max_16));
        sacc[3] = _exp2_5;
        l0 = l0 + sacc[1];
        l1 = l1 + sacc[3];
        float _exp2_6 = approx_exp2(sacc[4] - ((_max_15 == -qsa_INF) ? 0.0f : _max_15));
        sacc[4] = _exp2_6;
        float _exp2_7 = approx_exp2(sacc[6] - ((_max_16 == -qsa_INF) ? 0.0f : _max_16));
        sacc[6] = _exp2_7;
        l0 = l0 + sacc[4];
        l1 = l1 + sacc[6];
        float _exp2_8 = approx_exp2(sacc[5] - ((_max_15 == -qsa_INF) ? 0.0f : _max_15));
        sacc[5] = _exp2_8;
        float _exp2_9 = approx_exp2(sacc[7] - ((_max_16 == -qsa_INF) ? 0.0f : _max_16));
        sacc[7] = _exp2_9;
        l0 = l0 + sacc[5];
        l1 = l1 + sacc[7];
        #pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(sacc[_lp*2 + 0], sacc[_lp*2+1 + 0]));
            pf[_lp] = *(uint32_t*)&_bf2;
        }
        int _vote_0 = __any_sync(0xFFFFFFFF, ((_max_15 == -qsa_INF) ? 1.0f : _exp2_0) != 1.0f || ((_max_16 == -qsa_INF) ? 1.0f : _exp2_1) != 1.0f);
        if (_vote_0 != 0) {
            #pragma unroll
            for (int n_1 = 0; n_1 < 16; n_1++) {
                o[4 * n_1] = o[4 * n_1] * ((_max_15 == -qsa_INF) ? 1.0f : _exp2_0);
                o[4 * n_1 + 1] = o[4 * n_1 + 1] * ((_max_15 == -qsa_INF) ? 1.0f : _exp2_0);
                o[4 * n_1 + 2] = o[4 * n_1 + 2] * ((_max_16 == -qsa_INF) ? 1.0f : _exp2_1);
                o[4 * n_1 + 3] = o[4 * n_1 + 3] * ((_max_16 == -qsa_INF) ? 1.0f : _exp2_1);
            }
        }
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
            : "=r"(vf[0]), "=r"(vf[1]), "=r"(vf[2]), "=r"(vf[3])
            : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1) * 8192) + 4096 + (unsigned int)(((lane & 7) + (lane >> 3 & 1) * 8) * 256) + (unsigned int)((lane >> 4 ^ lane & 7) * 16))
            : "memory");
        {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(vf[4]), "=r"(vf[5]), "=r"(vf[6]), "=r"(vf[7])
                : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1) * 8192) + 4096 + (unsigned int)(((lane & 7) + (lane >> 3 & 1) * 8) * 256) + (unsigned int)((2 ^ (lane >> 4 ^ lane & 7)) * 16))
                : "memory");
        }
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3])
            : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[0]), "r"(vf[1]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(o[4]), "+f"(o[(4) + 1]), "+f"(o[(4) + 2]), "+f"(o[(4) + 3])
            : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[2]), "r"(vf[(2) + 1]));
        {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(vf[0]), "=r"(vf[1]), "=r"(vf[2]), "=r"(vf[3])
                : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1) * 8192) + 4096 + (unsigned int)(((lane & 7) + (lane >> 3 & 1) * 8) * 256) + (unsigned int)((4 ^ (lane >> 4 ^ lane & 7)) * 16))
                : "memory");
        }
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(o[8]), "+f"(o[(8) + 1]), "+f"(o[(8) + 2]), "+f"(o[(8) + 3])
            : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[4]), "r"(vf[(4) + 1]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(o[12]), "+f"(o[(12) + 1]), "+f"(o[(12) + 2]), "+f"(o[(12) + 3])
            : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[6]), "r"(vf[(6) + 1]));
        {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(vf[4]), "=r"(vf[5]), "=r"(vf[6]), "=r"(vf[7])
                : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1) * 8192) + 4096 + (unsigned int)(((lane & 7) + (lane >> 3 & 1) * 8) * 256) + (unsigned int)((6 ^ (lane >> 4 ^ lane & 7)) * 16))
                : "memory");
        }
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(o[16]), "+f"(o[(16) + 1]), "+f"(o[(16) + 2]), "+f"(o[(16) + 3])
            : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[0]), "r"(vf[1]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(o[20]), "+f"(o[(20) + 1]), "+f"(o[(20) + 2]), "+f"(o[(20) + 3])
            : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[2]), "r"(vf[(2) + 1]));
        {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(vf[0]), "=r"(vf[1]), "=r"(vf[2]), "=r"(vf[3])
                : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1) * 8192) + 4096 + (unsigned int)(((lane & 7) + (lane >> 3 & 1) * 8) * 256) + (unsigned int)((8 ^ (lane >> 4 ^ lane & 7)) * 16))
                : "memory");
        }
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(o[24]), "+f"(o[(24) + 1]), "+f"(o[(24) + 2]), "+f"(o[(24) + 3])
            : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[4]), "r"(vf[(4) + 1]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(o[28]), "+f"(o[(28) + 1]), "+f"(o[(28) + 2]), "+f"(o[(28) + 3])
            : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[6]), "r"(vf[(6) + 1]));
        {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(vf[4]), "=r"(vf[5]), "=r"(vf[6]), "=r"(vf[7])
                : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1) * 8192) + 4096 + (unsigned int)(((lane & 7) + (lane >> 3 & 1) * 8) * 256) + (unsigned int)((10 ^ (lane >> 4 ^ lane & 7)) * 16))
                : "memory");
        }
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(o[32]), "+f"(o[(32) + 1]), "+f"(o[(32) + 2]), "+f"(o[(32) + 3])
            : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[0]), "r"(vf[1]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(o[36]), "+f"(o[(36) + 1]), "+f"(o[(36) + 2]), "+f"(o[(36) + 3])
            : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[2]), "r"(vf[(2) + 1]));
        {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(vf[0]), "=r"(vf[1]), "=r"(vf[2]), "=r"(vf[3])
                : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1) * 8192) + 4096 + (unsigned int)(((lane & 7) + (lane >> 3 & 1) * 8) * 256) + (unsigned int)((12 ^ (lane >> 4 ^ lane & 7)) * 16))
                : "memory");
        }
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(o[40]), "+f"(o[(40) + 1]), "+f"(o[(40) + 2]), "+f"(o[(40) + 3])
            : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[4]), "r"(vf[(4) + 1]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(o[44]), "+f"(o[(44) + 1]), "+f"(o[(44) + 2]), "+f"(o[(44) + 3])
            : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[6]), "r"(vf[(6) + 1]));
        {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(vf[4]), "=r"(vf[5]), "=r"(vf[6]), "=r"(vf[7])
                : "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((step & 1) * 8192) + 4096 + (unsigned int)(((lane & 7) + (lane >> 3 & 1) * 8) * 256) + (unsigned int)((14 ^ (lane >> 4 ^ lane & 7)) * 16))
                : "memory");
        }
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(o[48]), "+f"(o[(48) + 1]), "+f"(o[(48) + 2]), "+f"(o[(48) + 3])
            : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[0]), "r"(vf[1]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(o[52]), "+f"(o[(52) + 1]), "+f"(o[(52) + 2]), "+f"(o[(52) + 3])
            : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[2]), "r"(vf[(2) + 1]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(o[56]), "+f"(o[(56) + 1]), "+f"(o[(56) + 2]), "+f"(o[(56) + 3])
            : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[4]), "r"(vf[(4) + 1]));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(o[60]), "+f"(o[(60) + 1]), "+f"(o[(60) + 2]), "+f"(o[(60) + 3])
            : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[6]), "r"(vf[(6) + 1]));
        __syncwarp();
    }
    float _shfl_xor_4 = __shfl_xor_sync(0xFFFFFFFF, l0, 1);
    l0 = l0 + _shfl_xor_4;
    float _shfl_xor_5 = __shfl_xor_sync(0xFFFFFFFF, l1, 1);
    l1 = l1 + _shfl_xor_5;
    float _shfl_xor_6 = __shfl_xor_sync(0xFFFFFFFF, l0, 2);
    l0 = l0 + _shfl_xor_6;
    float _shfl_xor_7 = __shfl_xor_sync(0xFFFFFFFF, l1, 2);
    l1 = l1 + _shfl_xor_7;
    asm volatile("cp.async.wait_group 0;");
    __syncwarp();
    float _rcp_0 = approx_rcp(l0);
    float _rcp_1 = approx_rcp(l1);
    #pragma unroll
    for (int j_1 = 0; j_1 < 16; j_1++) {
        asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(sstage_addr + (unsigned int)(warp * 16384 + (lane >> 2) * 512 + (lane & 3) * 8 + (j_1 ^ lane >> 2 & 7) * 32)), "f"(o[4 * j_1] * ((l0 > 0.0f) ? _rcp_0 : 0.0f)), "f"(o[4 * j_1 + 1] * ((l0 > 0.0f) ? _rcp_0 : 0.0f)) : "memory");
        asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(sstage_addr + (unsigned int)(warp * 16384 + (lane >> 2) * 512 + (lane & 3) * 8 + (j_1 ^ lane >> 2 & 7) * 32 + 4096)), "f"(o[4 * j_1 + 2] * ((l1 > 0.0f) ? _rcp_1 : 0.0f)), "f"(o[4 * j_1 + 3] * ((l1 > 0.0f) ? _rcp_1 : 0.0f)) : "memory");
    }
    if (warp == 0 && (lane & 3) == 0) {
        float _log2_0;
        asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(_log2_0) : "f"(l0));
        lse[(kvh * 12 + (lane >> 2)) * rows + t] = ((l0 > 0.0f) ? (m0 + _log2_0) * 0.6931471805599453f : -qsa_INF);
        if ((lane >> 2) + 8 < 12) {
            float _log2_1;
            asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(_log2_1) : "f"(l1));
            lse[(kvh * 12 + (lane >> 2) + 8) * rows + t] = ((l1 > 0.0f) ? (m1 + _log2_1) * 0.6931471805599453f : -qsa_INF);
        }
    }
    __syncwarp();
    #pragma unroll
    for (int m = 0; m < 12; m++) {
        int gbase = (t * heads + kvh * 12 + m) * 256 + 128 * warp + lane * 4;
        int soff = warp * 16384 / 4 + m * 128 + (lane >> 1 ^ m & 7) * 8 + (lane & 1) * 4;
        float _sstage_reg_0[4];
        {
            const float* _smem_ptr = (const float*)(smem_raw + (unsigned int)(soff * 4));
            #pragma unroll
            for (int _lr = 0; _lr < 4; _lr++)
                _sstage_reg_0[_lr] = _smem_ptr[_lr];
        }
        {
            float4 _v4 = make_float4(_sstage_reg_0[0 + 0], _sstage_reg_0[0 + 1], _sstage_reg_0[0 + 2], _sstage_reg_0[0 + 3]);
            *reinterpret_cast<float4*>(output32 + gbase) = _v4;
        }
        {
            uint2 _pk2;
            __nv_bfloat162* _pk = reinterpret_cast<__nv_bfloat162*>(&_pk2);
            _pk[0] = __floats2bfloat162_rn(_sstage_reg_0[0 + 0], _sstage_reg_0[0 + 1]);
            _pk[1] = __floats2bfloat162_rn(_sstage_reg_0[0 + 2], _sstage_reg_0[0 + 3]);
            *reinterpret_cast<uint2*>(&((__nv_bfloat16*)(output))[gbase]) = _pk2;
        }
    }
}

} // extern "C"
