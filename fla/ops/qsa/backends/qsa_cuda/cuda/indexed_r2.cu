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
    #pragma unroll
    for (int i = 0; i < 6; i++) {
        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
            :: "r"(smem_addr + (unsigned int)(warp * 16384) + (unsigned int)((2 * i + (lane >> 4)) * 256) + (unsigned int)((lane & 15 ^ 2 * i + (lane >> 4) & 7) * 16)), "l"(q + ((t * heads + kvh * 12 + (2 * i + (lane >> 4))) * 256 + 128 * warp + (lane & 15) * 8)));
    }
    asm volatile("cp.async.commit_group;");
    #pragma unroll
    for (int it = 0; it < 9; it++) {
        if (it * 64 + (warp * 32 + lane) < 544) {
            sflag[it * 64 + (warp * 32 + lane)] = 0;
        }
    }
    __syncthreads();
    for (int base = 0; base < width; base += 256) {
        int _min_1 = ((base + (warp * 32 + lane) * 4) < (width - 4) ? (base + (warp * 32 + lane) * 4) : (width - 4));
        int _vec_load_0[4];
        {
            int4 _iv4 = *reinterpret_cast<const int4*>(selection + t * width + _min_1);
            _vec_load_0[0 + 0] = _iv4.x;
            _vec_load_0[0 + 1] = _iv4.y;
            _vec_load_0[0 + 2] = _iv4.z;
            _vec_load_0[0 + 3] = _iv4.w;
        }
        if (base + (warp * 32 + lane) * 4 < width) {
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int j = _vec_load_0[e];
                if (j >= 0 && j < rows) {
                    sflag[j] = 1;
                }
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
        int fl[17];
        fl[0] = sflag[lane];
        fl[1] = sflag[32 + lane];
        fl[2] = sflag[64 + lane];
        fl[3] = sflag[96 + lane];
        fl[4] = sflag[128 + lane];
        fl[5] = sflag[160 + lane];
        fl[6] = sflag[192 + lane];
        fl[7] = sflag[224 + lane];
        fl[8] = sflag[256 + lane];
        fl[9] = sflag[288 + lane];
        fl[10] = sflag[320 + lane];
        fl[11] = sflag[352 + lane];
        fl[12] = sflag[384 + lane];
        fl[13] = sflag[416 + lane];
        fl[14] = sflag[448 + lane];
        fl[15] = sflag[480 + lane];
        fl[16] = sflag[512 + lane];
        int count = 0;
        int flag = fl[0];
        unsigned int _vote_0 = __ballot_sync(0xFFFFFFFF, flag != 0);
        if (flag != 0) {
            unsigned int below = _vote_0 & (unsigned int)((1 << lane) - 1);
            int _popc_0 = __popc(below);
            slist[count + _popc_0] = lane;
        }
        int _popc_1 = __popc(_vote_0);
        count = count + _popc_1;
        int flag_0 = fl[1];
        unsigned int _vote_1 = __ballot_sync(0xFFFFFFFF, flag_0 != 0);
        if (flag_0 != 0) {
            unsigned int below_1 = _vote_1 & (unsigned int)((1 << lane) - 1);
            int _popc_2 = __popc(below_1);
            slist[count + _popc_2] = 32 + lane;
        }
        int _popc_3 = __popc(_vote_1);
        count = count + _popc_3;
        int flag_1 = fl[2];
        unsigned int _vote_2 = __ballot_sync(0xFFFFFFFF, flag_1 != 0);
        if (flag_1 != 0) {
            unsigned int below_2 = _vote_2 & (unsigned int)((1 << lane) - 1);
            int _popc_4 = __popc(below_2);
            slist[count + _popc_4] = 64 + lane;
        }
        int _popc_5 = __popc(_vote_2);
        count = count + _popc_5;
        int flag_2 = fl[3];
        unsigned int _vote_3 = __ballot_sync(0xFFFFFFFF, flag_2 != 0);
        if (flag_2 != 0) {
            unsigned int below_3 = _vote_3 & (unsigned int)((1 << lane) - 1);
            int _popc_6 = __popc(below_3);
            slist[count + _popc_6] = 96 + lane;
        }
        int _popc_7 = __popc(_vote_3);
        count = count + _popc_7;
        int flag_3 = fl[4];
        unsigned int _vote_4 = __ballot_sync(0xFFFFFFFF, flag_3 != 0);
        if (flag_3 != 0) {
            unsigned int below_4 = _vote_4 & (unsigned int)((1 << lane) - 1);
            int _popc_8 = __popc(below_4);
            slist[count + _popc_8] = 128 + lane;
        }
        int _popc_9 = __popc(_vote_4);
        count = count + _popc_9;
        int flag_4 = fl[5];
        unsigned int _vote_5 = __ballot_sync(0xFFFFFFFF, flag_4 != 0);
        if (flag_4 != 0) {
            unsigned int below_5 = _vote_5 & (unsigned int)((1 << lane) - 1);
            int _popc_10 = __popc(below_5);
            slist[count + _popc_10] = 160 + lane;
        }
        int _popc_11 = __popc(_vote_5);
        count = count + _popc_11;
        int flag_5 = fl[6];
        unsigned int _vote_6 = __ballot_sync(0xFFFFFFFF, flag_5 != 0);
        if (flag_5 != 0) {
            unsigned int below_6 = _vote_6 & (unsigned int)((1 << lane) - 1);
            int _popc_12 = __popc(below_6);
            slist[count + _popc_12] = 192 + lane;
        }
        int _popc_13 = __popc(_vote_6);
        count = count + _popc_13;
        int flag_6 = fl[7];
        unsigned int _vote_7 = __ballot_sync(0xFFFFFFFF, flag_6 != 0);
        if (flag_6 != 0) {
            unsigned int below_7 = _vote_7 & (unsigned int)((1 << lane) - 1);
            int _popc_14 = __popc(below_7);
            slist[count + _popc_14] = 224 + lane;
        }
        int _popc_15 = __popc(_vote_7);
        count = count + _popc_15;
        int flag_7 = fl[8];
        unsigned int _vote_8 = __ballot_sync(0xFFFFFFFF, flag_7 != 0);
        if (flag_7 != 0) {
            unsigned int below_8 = _vote_8 & (unsigned int)((1 << lane) - 1);
            int _popc_16 = __popc(below_8);
            slist[count + _popc_16] = 256 + lane;
        }
        int _popc_17 = __popc(_vote_8);
        count = count + _popc_17;
        int flag_8 = fl[9];
        unsigned int _vote_9 = __ballot_sync(0xFFFFFFFF, flag_8 != 0);
        if (flag_8 != 0) {
            unsigned int below_9 = _vote_9 & (unsigned int)((1 << lane) - 1);
            int _popc_18 = __popc(below_9);
            slist[count + _popc_18] = 288 + lane;
        }
        int _popc_19 = __popc(_vote_9);
        count = count + _popc_19;
        int flag_9 = fl[10];
        unsigned int _vote_10 = __ballot_sync(0xFFFFFFFF, flag_9 != 0);
        if (flag_9 != 0) {
            unsigned int below_10 = _vote_10 & (unsigned int)((1 << lane) - 1);
            int _popc_20 = __popc(below_10);
            slist[count + _popc_20] = 320 + lane;
        }
        int _popc_21 = __popc(_vote_10);
        count = count + _popc_21;
        int flag_10 = fl[11];
        unsigned int _vote_11 = __ballot_sync(0xFFFFFFFF, flag_10 != 0);
        if (flag_10 != 0) {
            unsigned int below_11 = _vote_11 & (unsigned int)((1 << lane) - 1);
            int _popc_22 = __popc(below_11);
            slist[count + _popc_22] = 352 + lane;
        }
        int _popc_23 = __popc(_vote_11);
        count = count + _popc_23;
        int flag_11 = fl[12];
        unsigned int _vote_12 = __ballot_sync(0xFFFFFFFF, flag_11 != 0);
        if (flag_11 != 0) {
            unsigned int below_12 = _vote_12 & (unsigned int)((1 << lane) - 1);
            int _popc_24 = __popc(below_12);
            slist[count + _popc_24] = 384 + lane;
        }
        int _popc_25 = __popc(_vote_12);
        count = count + _popc_25;
        int flag_12 = fl[13];
        unsigned int _vote_13 = __ballot_sync(0xFFFFFFFF, flag_12 != 0);
        if (flag_12 != 0) {
            unsigned int below_13 = _vote_13 & (unsigned int)((1 << lane) - 1);
            int _popc_26 = __popc(below_13);
            slist[count + _popc_26] = 416 + lane;
        }
        int _popc_27 = __popc(_vote_13);
        count = count + _popc_27;
        int flag_13 = fl[14];
        unsigned int _vote_14 = __ballot_sync(0xFFFFFFFF, flag_13 != 0);
        if (flag_13 != 0) {
            unsigned int below_14 = _vote_14 & (unsigned int)((1 << lane) - 1);
            int _popc_28 = __popc(below_14);
            slist[count + _popc_28] = 448 + lane;
        }
        int _popc_29 = __popc(_vote_14);
        count = count + _popc_29;
        int flag_14 = fl[15];
        unsigned int _vote_15 = __ballot_sync(0xFFFFFFFF, flag_14 != 0);
        if (flag_14 != 0) {
            unsigned int below_15 = _vote_15 & (unsigned int)((1 << lane) - 1);
            int _popc_30 = __popc(below_15);
            slist[count + _popc_30] = 480 + lane;
        }
        int _popc_31 = __popc(_vote_15);
        count = count + _popc_31;
        int flag_15 = fl[16];
        unsigned int _vote_16 = __ballot_sync(0xFFFFFFFF, flag_15 != 0);
        if (flag_15 != 0) {
            unsigned int below_16 = _vote_16 & (unsigned int)((1 << lane) - 1);
            int _popc_32 = __popc(below_16);
            slist[count + _popc_32] = 512 + lane;
        }
        int _popc_33 = __popc(_vote_16);
        count = count + _popc_33;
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
        float _max_0 = max_noftz(mx0, sacc[0]);
        mx0 = _max_0;
        float _max_1 = max_noftz(mx1, sacc[2]);
        mx1 = _max_1;
        sacc[1] = ((1 + 2 * (lane & 3) < nsel - step * 16) ? sacc[1] * (scale * 1.4426950408889634f) : -qsa_INF);
        sacc[3] = ((1 + 2 * (lane & 3) < nsel - step * 16) ? sacc[3] * (scale * 1.4426950408889634f) : -qsa_INF);
        float _max_2 = max_noftz(mx0, sacc[1]);
        mx0 = _max_2;
        float _max_3 = max_noftz(mx1, sacc[3]);
        mx1 = _max_3;
        sacc[4] = ((8 + 2 * (lane & 3) < nsel - step * 16) ? sacc[4] * (scale * 1.4426950408889634f) : -qsa_INF);
        sacc[6] = ((8 + 2 * (lane & 3) < nsel - step * 16) ? sacc[6] * (scale * 1.4426950408889634f) : -qsa_INF);
        float _max_4 = max_noftz(mx0, sacc[4]);
        mx0 = _max_4;
        float _max_5 = max_noftz(mx1, sacc[6]);
        mx1 = _max_5;
        sacc[5] = ((9 + 2 * (lane & 3) < nsel - step * 16) ? sacc[5] * (scale * 1.4426950408889634f) : -qsa_INF);
        sacc[7] = ((9 + 2 * (lane & 3) < nsel - step * 16) ? sacc[7] * (scale * 1.4426950408889634f) : -qsa_INF);
        float _max_6 = max_noftz(mx0, sacc[5]);
        mx0 = _max_6;
        float _max_7 = max_noftz(mx1, sacc[7]);
        mx1 = _max_7;
        float _shfl_xor_0 = __shfl_xor_sync(0xFFFFFFFF, mx0, 1);
        float _max_8 = max_noftz(mx0, _shfl_xor_0);
        mx0 = _max_8;
        float _shfl_xor_1 = __shfl_xor_sync(0xFFFFFFFF, mx1, 1);
        float _max_9 = max_noftz(mx1, _shfl_xor_1);
        mx1 = _max_9;
        float _shfl_xor_2 = __shfl_xor_sync(0xFFFFFFFF, mx0, 2);
        float _max_10 = max_noftz(mx0, _shfl_xor_2);
        mx0 = _max_10;
        float _shfl_xor_3 = __shfl_xor_sync(0xFFFFFFFF, mx1, 2);
        float _max_11 = max_noftz(mx1, _shfl_xor_3);
        mx1 = _max_11;
        float _max_12 = max_noftz(m0, mx0);
        float _max_13 = max_noftz(m1, mx1);
        float _exp2_0 = approx_exp2(m0 - _max_12);
        float _exp2_1 = approx_exp2(m1 - _max_13);
        m0 = _max_12;
        m1 = _max_13;
        l0 = l0 * ((_max_12 == -qsa_INF) ? 1.0f : _exp2_0);
        l1 = l1 * ((_max_13 == -qsa_INF) ? 1.0f : _exp2_1);
        float _exp2_2 = approx_exp2(sacc[0] - ((_max_12 == -qsa_INF) ? 0.0f : _max_12));
        sacc[0] = _exp2_2;
        float _exp2_3 = approx_exp2(sacc[2] - ((_max_13 == -qsa_INF) ? 0.0f : _max_13));
        sacc[2] = _exp2_3;
        l0 = l0 + sacc[0];
        l1 = l1 + sacc[2];
        float _exp2_4 = approx_exp2(sacc[1] - ((_max_12 == -qsa_INF) ? 0.0f : _max_12));
        sacc[1] = _exp2_4;
        float _exp2_5 = approx_exp2(sacc[3] - ((_max_13 == -qsa_INF) ? 0.0f : _max_13));
        sacc[3] = _exp2_5;
        l0 = l0 + sacc[1];
        l1 = l1 + sacc[3];
        float _exp2_6 = approx_exp2(sacc[4] - ((_max_12 == -qsa_INF) ? 0.0f : _max_12));
        sacc[4] = _exp2_6;
        float _exp2_7 = approx_exp2(sacc[6] - ((_max_13 == -qsa_INF) ? 0.0f : _max_13));
        sacc[6] = _exp2_7;
        l0 = l0 + sacc[4];
        l1 = l1 + sacc[6];
        float _exp2_8 = approx_exp2(sacc[5] - ((_max_12 == -qsa_INF) ? 0.0f : _max_12));
        sacc[5] = _exp2_8;
        float _exp2_9 = approx_exp2(sacc[7] - ((_max_13 == -qsa_INF) ? 0.0f : _max_13));
        sacc[7] = _exp2_9;
        l0 = l0 + sacc[5];
        l1 = l1 + sacc[7];
        #pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(sacc[_lp*2 + 0], sacc[_lp*2+1 + 0]));
            pf[_lp] = *(uint32_t*)&_bf2;
        }
        int _vote_17 = __any_sync(0xFFFFFFFF, ((_max_12 == -qsa_INF) ? 1.0f : _exp2_0) != 1.0f || ((_max_13 == -qsa_INF) ? 1.0f : _exp2_1) != 1.0f);
        if (_vote_17 != 0) {
            #pragma unroll
            for (int n_1 = 0; n_1 < 16; n_1++) {
                o[4 * n_1] = o[4 * n_1] * ((_max_12 == -qsa_INF) ? 1.0f : _exp2_0);
                o[4 * n_1 + 1] = o[4 * n_1 + 1] * ((_max_12 == -qsa_INF) ? 1.0f : _exp2_0);
                o[4 * n_1 + 2] = o[4 * n_1 + 2] * ((_max_13 == -qsa_INF) ? 1.0f : _exp2_1);
                o[4 * n_1 + 3] = o[4 * n_1 + 3] * ((_max_13 == -qsa_INF) ? 1.0f : _exp2_1);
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
