// Copyright 2026 Co-developed by KDA (Kernel Design Agents)
typedef unsigned char      uint8_t;
typedef unsigned short     uint16_t;
typedef unsigned int       uint32_t;
typedef unsigned long long uint64_t;
typedef signed int         int32_t;
typedef short int          int16_t;
struct __align__(128) qlaTensorMap { uint64_t opaque[16]; };
template <int N>
struct __align__(128) qlaTensorMapPack { qlaTensorMap maps[N]; };

typedef struct __align__(64) { uint64_t opaque[16]; } CUtensorMap;

#include <cuda_bf16.h>

__device__ __forceinline__ int make_warp_uniform(int x) {
    int result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1F, 0xFFFFFFFF;"
                 : "=r"(result) : "r"(x));
    return result;
}

#define qla_INF CUDART_INF_F
#define NUM_MAIN_STAGES 1
#define SMEM_XS_OFF 0
#define SMEM_XS_STAGE_BYTES 131072
#define SMEM_XS_STRIDE 131072
#define SMEM_CUR_OFF 131072
#define SMEM_CUR_STAGE_BYTES 16384
#define SMEM_CUR_STRIDE 16384
#define SMEM_TOTAL 147456
#define THREADS 256
#define HV 48

#include <math_constants.h>

extern "C" {

__global__ __launch_bounds__(256) void
kernel_cp_comb(int* __restrict__ cu, float* __restrict__ xbuf, int* __restrict__ xflag, int nseq, int lcmin, int jmax, int cslots)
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
    float* xs = reinterpret_cast<float*>(smem_raw + 0);
    const int xs_addr = smem + 0;
    float* cur = reinterpret_cast<float*>(smem_raw + 131072);
    const int cur_addr = smem + 131072;

    // === Task calls (dependency order) ===
    int h = blockIdx.y;
    int lc = 0;
    #pragma unroll 1
    for (int r = 0; r < 8; r++) {
        if (lc == 0) {
            int cand = lcmin + r * 32 + lane;
            int total = 0;
            #pragma unroll 1
            for (int s = 0; s < nseq; s++) {
                int nch = (cu[s + 1] - cu[s] + 64 - 1) / 64;
                int cnt = (nch + cand - 1) / cand;
                if (cnt < 1) {
                    cnt = 1;
                }
                total += cnt;
            }
            unsigned int _vote_0 = __ballot_sync(0xFFFFFFFF, total <= jmax);
            if (_vote_0 != 0) {
                int _ffs_0 = __ffs(_vote_0);
                lc = lcmin + r * 32 + _ffs_0 - 1;
            }
        }
    }
    if (lc == 0) {
        lc = 1048576;
    }
    int lc_0 = lc;
    int s_1 = blockIdx.z;
    int a = cu[s_1];
    int b = cu[s_1 + 1];
    int cnt_1 = ((b - a + 64 - 1) / 64 + lc_0 - 1) / lc_0;
    if (cnt_1 < 1) {
        cnt_1 = 1;
    }
    int nj = cnt_1;
    int base = a / 64 / lc_0 + s_1;
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int live = 0;
    if (nj >= 3) {
        #pragma unroll 1
        for (int jb = 1; jb < nj - 1; jb += 32) {
            int jf = jb + lane;
            int dead = 1;
            if (jf < nj - 1) {
                dead = xflag[(base + jf) * HV + h];
            }
            unsigned int _vote_1 = __ballot_sync(0xFFFFFFFF, dead == 0);
            if (_vote_1 != 0) {
                live = 1;
            }
        }
    }
    if (live == 1) {
        int krow = tid % 128;
        int half = tid / 128;
        int row = (h * 128 + krow) * 128 + blockIdx.x * 32 + half * 16;
        int xsrc = ((cslots + base + 1) * HV + h) * 128 * 128;
        #pragma unroll
        for (int r_1 = 0; r_1 < 16; r_1++) {
            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                :: "r"(xs_addr + (unsigned int)((r_1 * 256 + tid) * 16)), "l"(xbuf + (xsrc + (r_1 * 256 + tid) * 4)));
        }
        asm volatile("cp.async.commit_group;");
        float nxt[16];
        #pragma unroll
        for (int i4 = 0; i4 < 4; i4++) {
            {
                float4 _v4 = *reinterpret_cast<const float4*>(xbuf + (base + 1) * HV * 128 * 128 + row + i4 * 4);
                nxt[i4 * 4 + 0] = _v4.x;
                nxt[i4 * 4 + 1] = _v4.y;
                nxt[i4 * 4 + 2] = _v4.z;
                nxt[i4 * 4 + 3] = _v4.w;
            }
        }
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            cur[krow * 32 + half * 16 + i] = nxt[i];
        }
        #pragma unroll
        for (int i4_1 = 0; i4_1 < 4; i4_1++) {
            {
                float4 _v4 = *reinterpret_cast<const float4*>(xbuf + (base + 2) * HV * 128 * 128 + row + i4_1 * 4);
                nxt[i4_1 * 4 + 0] = _v4.x;
                nxt[i4_1 * 4 + 1] = _v4.y;
                nxt[i4_1 * 4 + 2] = _v4.z;
                nxt[i4_1 * 4 + 3] = _v4.w;
            }
        }
        #pragma unroll 1
        for (int jj = 2; jj < nj; jj++) {
            if (jj < nj - 1) {
                xsrc = ((cslots + base + jj) * HV + h) * 128 * 128;
                #pragma unroll
                for (int r_2 = 0; r_2 < 16; r_2++) {
                    asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                        :: "r"(xs_addr + (unsigned int)((jj + 1) % 2 * 128 * 128 * 4) + (unsigned int)((r_2 * 256 + tid) * 16)), "l"(xbuf + (xsrc + (r_2 * 256 + tid) * 4)));
                }
            }
            asm volatile("cp.async.commit_group;");
            float acc[16];
            #pragma unroll
            for (int i_1 = 0; i_1 < 16; i_1++) {
                acc[i_1] = nxt[i_1];
            }
            if (jj < nj - 1) {
                #pragma unroll
                for (int i4_2 = 0; i4_2 < 4; i4_2++) {
                    {
                        float4 _v4 = *reinterpret_cast<const float4*>(xbuf + (base + jj + 1) * HV * 128 * 128 + row + i4_2 * 4);
                        nxt[i4_2 * 4 + 0] = _v4.x;
                        nxt[i4_2 * 4 + 1] = _v4.y;
                        nxt[i4_2 * 4 + 2] = _v4.z;
                        nxt[i4_2 * 4 + 3] = _v4.w;
                    }
                }
            }
            int xoff = jj % 2 * 128 * 128 + krow;
            asm volatile("cp.async.wait_group 1;");
            __syncthreads();
            float bv[32];
            #pragma unroll
            for (int i4_3 = 0; i4_3 < 4; i4_3++) {
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&bv[i4_3 * 4])), "=r"(*reinterpret_cast<uint32_t*>(&bv[(i4_3 * 4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&bv[(i4_3 * 4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&bv[(i4_3 * 4) + 3]))
                    : "r"(cur_addr + (unsigned int)((half * 16 + i4_3 * 4) * 4)));
            }
            #pragma unroll
            for (int m = 0; m < 128; m++) {
                if (m + 1 < 128) {
                    #pragma unroll
                    for (int i4_4 = 0; i4_4 < 4; i4_4++) {
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&bv[(m + 1) % 2 * 16 + i4_4 * 4])), "=r"(*reinterpret_cast<uint32_t*>(&bv[((m + 1) % 2 * 16 + i4_4 * 4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&bv[((m + 1) % 2 * 16 + i4_4 * 4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&bv[((m + 1) % 2 * 16 + i4_4 * 4) + 3]))
                            : "r"(cur_addr + (unsigned int)(((m + 1) * 32 + half * 16 + i4_4 * 4) * 4)));
                    }
                }
                float xm = xs[xoff + m * 128];
                #pragma unroll
                for (int i_2 = 0; i_2 < 16; i_2++) {
                    acc[i_2] = acc[i_2] + xm * bv[m % 2 * 16 + i_2];
                }
            }
            __syncthreads();
            #pragma unroll
            for (int i_3 = 0; i_3 < 16; i_3++) {
                cur[krow * 32 + half * 16 + i_3] = acc[i_3];
            }
            #pragma unroll
            for (int i4_5 = 0; i4_5 < 4; i4_5++) {
                {
                    float4 _v4 = make_float4(acc[i4_5 * 4 + 0], acc[i4_5 * 4 + 1], acc[i4_5 * 4 + 2], acc[i4_5 * 4 + 3]);
                    *reinterpret_cast<float4*>(xbuf + ((base + jj) * HV * 128 * 128 + row + i4_5 * 4) + 0) = _v4;
                }
            }
        }
    }
}

} // extern "C"
