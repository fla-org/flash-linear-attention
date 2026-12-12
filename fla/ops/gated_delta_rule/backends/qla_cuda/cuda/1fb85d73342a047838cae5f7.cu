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

#define qla_INF CUDART_INF_F
#define TMEM_NCOLS 320
#define TMEM_TM_S_LO_OFFSET 0
#define TMEM_TM_S_HI_OFFSET 64
#define TMEM_TM_SB_LO_OFFSET 128
#define TMEM_TM_SB_HI_OFFSET 160
#define TMEM_TM_U_OFFSET 192
#define TMEM_TM_R_OFFSET 128
#define TMEM_TM_W_OFFSET 160
#define TMEM_TM_V_OFFSET 256
#define NUM_PIPE_STAGES 3
#define SMEM_SK_OFF 1024
#define SMEM_SK_STAGE_BYTES 16384
#define SMEM_SK_STRIDE 41984
#define SMEM_SV_OFF 17408
#define SMEM_SV_STAGE_BYTES 16384
#define SMEM_SV_STRIDE 41984
#define SMEM_SVT_OFF 17408
#define SMEM_SVT_STAGE_BYTES 16384
#define SMEM_SVT_STRIDE 41984
#define SMEM_SKT_LO_OFF 1024
#define SMEM_SKT_LO_STAGE_BYTES 8192
#define SMEM_SKT_LO_STRIDE 41984
#define SMEM_SKT_HI_OFF 9216
#define SMEM_SKT_HI_STAGE_BYTES 8192
#define SMEM_SKT_HI_STRIDE 41984
#define SMEM_SK_LO_OFF 1024
#define SMEM_SK_LO_STAGE_BYTES 8192
#define SMEM_SK_LO_STRIDE 41984
#define SMEM_SK_HI_OFF 9216
#define SMEM_SK_HI_STAGE_BYTES 8192
#define SMEM_SK_HI_STRIDE 41984
#define SMEM_SID_OFF 126976
#define SMEM_SID_STAGE_BYTES 8192
#define SMEM_SID_STRIDE 8192
#define SMEM_SID_W_OFF 126976
#define SMEM_SID_W_STAGE_BYTES 8192
#define SMEM_SID_W_STRIDE 8192
#define SMEM_SRED_OFF 126992
#define SMEM_SRED_STAGE_BYTES 16
#define SMEM_SRED_STRIDE 16
#define SMEM_SINV_OFF 33792
#define SMEM_SINV_STAGE_BYTES 8192
#define SMEM_SINV_STRIDE 41984
#define SMEM_SFAC_OFF 41984
#define SMEM_SFAC_STAGE_BYTES 1024
#define SMEM_SFAC_STRIDE 41984
#define SMEM_SF_ALL_OFF 1024
#define SMEM_SF_ALL_STAGE_BYTES 83968
#define SMEM_SF_ALL_STRIDE 83968
#define SMEM_TOTAL 135168
#define THREADS 160
#define HQ 32
#define HV 32
#define FLAG 2

#include <math_constants.h>

__device__ __forceinline__ uint32_t elect_sync() {
    uint32_t pred = 0;
    asm volatile(
        "{\n\t"
        ".reg .pred %%px;\n\t"
        "elect.sync _|%%px, %1;\n\t"
        "@%%px mov.s32 %0, 1;\n\t"
        "}\n"
        : "+r"(pred)
        : "r"(0xFFFFFFFF));
    return pred;
}


__device__ __forceinline__ void mbarrier_init(int mbar_addr, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
        :: "r"(mbar_addr), "r"(count));
}


__device__ __forceinline__ uint32_t mbarrier_try_wait(int mbar_addr, int phase) {
    uint32_t token;
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64"
        " P1, [%1], %2;\n\t"
        "selp.u32 %0, 1, 0, P1;\n\t"
        "}\n"
        : "=r"(token)
        : "r"(mbar_addr), "r"(phase) : "memory");
    return token;
}

__device__ __forceinline__ uint32_t mbarrier_try_wait_cluster(int mbar_addr, int phase) {
    uint32_t token;
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64"
        " P1, [%1], %2;\n\t"
        "selp.u32 %0, 1, 0, P1;\n\t"
        "}\n"
        : "=r"(token)
        : "r"(mbar_addr), "r"(phase) : "memory");
    return token;
}

__device__ __forceinline__ void mbarrier_wait(int mbar_addr, int phase) {
    uint32_t ticks = 0x989680;
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64"
        " P1, [%0], %1, %2;\n\t"
        "@P1 bra.uni DONE;\n\t"
        "bra.uni LAB_WAIT;\n\t"
        "DONE:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase), "r"(ticks) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_cluster(int mbar_addr, int phase) {
    uint32_t ticks = 0x989680;
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT_CLUSTER:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64"
        " P1, [%0], %1, %2;\n\t"
        "@P1 bra.uni DONE_CLUSTER;\n\t"
        "bra.uni LAB_WAIT_CLUSTER;\n\t"
        "DONE_CLUSTER:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase), "r"(ticks) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_token(int mbar_addr, int phase, uint32_t token) {
    if (token == 0) {
        mbarrier_wait(mbar_addr, phase);
    }
}

__device__ __forceinline__ void mbarrier_wait_token_cluster(int mbar_addr, int phase, uint32_t token) {
    if (token == 0) {
        mbarrier_wait_cluster(mbar_addr, phase);
    }
}


__device__ __forceinline__ void tcgen05_mma_f16(
    int taddr, uint64_t a_desc, uint64_t b_desc,
    uint32_t i_desc, int enable_input_d) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t"
        "}\n"
        :: "r"(taddr), "l"(a_desc), "l"(b_desc),
           "r"(i_desc), "r"(enable_input_d));
}


__device__ __forceinline__ uint64_t desc_encode(uint64_t x) {
    return (x & 0x3FFFFULL) >> 4ULL;
}


__device__ __forceinline__ void mma_ss_step(
    int a_lo, int b_lo, int taddr, uint32_t i_desc, int enable_d,
    uint32_t a_dhi, uint32_t b_dhi) {
    asm volatile(
        "{\n\t"
        ".reg .pred leader, p;\n\t"
        ".reg .b32 adhi, bdhi;\n\t"
        ".reg .b64 da, db;\n\t"
        "elect.sync _|leader, 0xFFFFFFFF;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "mov.b32 adhi, %5;\n\t"
        "mov.b32 bdhi, %6;\n\t"
        "mov.b64 da, {%0, adhi};\n\t"
        "mov.b64 db, {%1, bdhi};\n\t"
        "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, %3, p;\n\t"
        "}\n"
        :: "r"(a_lo), "r"(b_lo), "r"(taddr), "r"(i_desc), "r"(enable_d), "r"(a_dhi), "r"(b_dhi));
}


__device__ __forceinline__ void mma_ts_step(
    int taddr_out, int taddr_a, int b_lo, uint32_t b_dhi,
    uint32_t i_desc, int enable_d) {
    asm volatile(
        "{\n\t"
        ".reg .pred leader, p;\n\t"
        ".reg .b32 dhi;\n\t"
        ".reg .b64 db;\n\t"
        "elect.sync _|leader, 0xFFFFFFFF;\n\t"
        "setp.ne.b32 p, %5, 0;\n\t"
        "mov.b32 dhi, %3;\n\t"
        "mov.b64 db, {%2, dhi};\n\t"
        "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], db, %4, p;\n\t"
        "}\n"
        :: "r"(taddr_out), "r"(taddr_a), "r"(b_lo), "r"(b_dhi),
           "r"(i_desc), "r"(enable_d));
}


__device__ __forceinline__ void elect_commit(int mbar_addr) {
    asm volatile(
        "{\n\t"
        ".reg .pred leader;\n\t"
        "elect.sync _|leader, 0xFFFFFFFF;\n\t"
        "@leader tcgen05.commit.cta_group::1.mbarrier::arrive::one"
        ".shared::cluster.b64 [%0];\n\t"
        "}\n"
        :: "r"(mbar_addr));
}


__device__ __forceinline__ void mbarrier_arrive(int mbar_addr) {
    asm volatile(
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];"
        :: "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void mbarrier_arrive_expect_tx(int mbar_addr, uint32_t bytes) {
    asm volatile(
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
        :: "r"(mbar_addr), "r"(bytes) : "memory");
}


__device__ __forceinline__ void tmem_ld_x32(float* dst, int tmem_addr) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
        " {%0, %1, %2, %3, %4, %5, %6, %7,"
        "  %8, %9, %10, %11, %12, %13, %14, %15,"
        "  %16, %17, %18, %19, %20, %21, %22, %23,"
        "  %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
        : "=f"(dst[0]),  "=f"(dst[1]),  "=f"(dst[2]),  "=f"(dst[3]),
          "=f"(dst[4]),  "=f"(dst[5]),  "=f"(dst[6]),  "=f"(dst[7]),
          "=f"(dst[8]),  "=f"(dst[9]),  "=f"(dst[10]), "=f"(dst[11]),
          "=f"(dst[12]), "=f"(dst[13]), "=f"(dst[14]), "=f"(dst[15]),
          "=f"(dst[16]), "=f"(dst[17]), "=f"(dst[18]), "=f"(dst[19]),
          "=f"(dst[20]), "=f"(dst[21]), "=f"(dst[22]), "=f"(dst[23]),
          "=f"(dst[24]), "=f"(dst[25]), "=f"(dst[26]), "=f"(dst[27]),
          "=f"(dst[28]), "=f"(dst[29]), "=f"(dst[30]), "=f"(dst[31])
        : "r"(tmem_addr));
}


__device__ __forceinline__ void tmem_st_x32_f32(int tmem_addr, const float* src) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x32.b32"
        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8,"
        "  %9, %10, %11, %12, %13, %14, %15, %16,"
        "  %17, %18, %19, %20, %21, %22, %23, %24,"
        "  %25, %26, %27, %28, %29, %30, %31, %32};"
        :: "r"(tmem_addr),
           "f"(src[0]),  "f"(src[1]),  "f"(src[2]),  "f"(src[3]),
           "f"(src[4]),  "f"(src[5]),  "f"(src[6]),  "f"(src[7]),
           "f"(src[8]),  "f"(src[9]),  "f"(src[10]), "f"(src[11]),
           "f"(src[12]), "f"(src[13]), "f"(src[14]), "f"(src[15]),
           "f"(src[16]), "f"(src[17]), "f"(src[18]), "f"(src[19]),
           "f"(src[20]), "f"(src[21]), "f"(src[22]), "f"(src[23]),
           "f"(src[24]), "f"(src[25]), "f"(src[26]), "f"(src[27]),
           "f"(src[28]), "f"(src[29]), "f"(src[30]), "f"(src[31]));
}


__device__ __forceinline__ void mbarrier_init_pred(int mbar_addr, uint32_t count, uint32_t pred) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %2, 0;\n\t"
        "@p mbarrier.init.shared::cta.b64 [%0], %1;\n\t"
        "}\n" :: "r"(mbar_addr), "r"(count), "r"(pred));
}


__device__ __forceinline__ void fence_async_shared() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}


__device__ __forceinline__ uint64_t make_smem_desc(int addr) {
    const int SBO = 1024;
    return desc_encode(addr)
         | (desc_encode(SBO) << 32ULL)
         | (1ULL << 46ULL)
         | (2ULL << 61ULL);
}


__device__ __forceinline__ void tma_4d_gmem2smem(
    int dst, const void *tmap_ptr, int x, int y, int z, int w, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cta.global"
        ".mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3, %4, %5}], [%6];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(z), "r"(w),
           "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void cp_async_bulk_gmem2smem(
    unsigned smem_addr, const void* gmem_ptr, unsigned bytes, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [%0], [%1], %2, [%3];"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(bytes), "r"(mbar_addr)
        : "memory");
}


__device__ __forceinline__ void tcgen05_commit(int mbar_addr) {
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one"
        ".shared::cluster.b64 [%0];"
        :: "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ uint32_t make_warp_uniform(uint32_t val) {
    uint32_t result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xffffffff;"
        : "=r"(result) : "r"(val));
    return result;
}

extern "C" {

__global__ __launch_bounds__(160, 2) void
kernel_cp_state(float* __restrict__ initial, int* __restrict__ cu, __nv_bfloat16* __restrict__ inv, float* __restrict__ factors, float* __restrict__ xbuf, int* __restrict__ xflag, float* __restrict__ g, unsigned int* __restrict__ flags, int nseq, int slots, int cslots, int lcmin, int jmax, __grid_constant__ qlaTensorMapPack<2> const _qla_tma_params)
{
    uint64_t _qla_tma_param_base;
    asm volatile("mov.b64 %0, %1;" : "=l"(_qla_tma_param_base) : "l"((uint64_t)(&_qla_tma_params)));

    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    // Kernel setup ops
    __nv_bfloat16* sk = reinterpret_cast<__nv_bfloat16*>(smem_raw + 1024);
    const int sk_addr = smem + 1024;
    __nv_bfloat16* sv = reinterpret_cast<__nv_bfloat16*>(smem_raw + 17408);
    const int sv_addr = smem + 17408;
    __nv_bfloat16* svt = reinterpret_cast<__nv_bfloat16*>(smem_raw + 17408);
    const int svt_addr = smem + 17408;
    __nv_bfloat16* skt_lo = reinterpret_cast<__nv_bfloat16*>(smem_raw + 1024);
    const int skt_lo_addr = smem + 1024;
    __nv_bfloat16* skt_hi = reinterpret_cast<__nv_bfloat16*>(smem_raw + 9216);
    const int skt_hi_addr = smem + 9216;
    __nv_bfloat16* sk_lo = reinterpret_cast<__nv_bfloat16*>(smem_raw + 1024);
    const int sk_lo_addr = smem + 1024;
    __nv_bfloat16* sk_hi = reinterpret_cast<__nv_bfloat16*>(smem_raw + 9216);
    const int sk_hi_addr = smem + 9216;
    __nv_bfloat16* sid = reinterpret_cast<__nv_bfloat16*>(smem_raw + 126976);
    const int sid_addr = smem + 126976;
    unsigned int* sid_w = reinterpret_cast<unsigned int*>(smem_raw + 126976);
    const int sid_w_addr = smem + 126976;
    float* sred = reinterpret_cast<float*>(smem_raw + 126992);
    const int sred_addr = smem + 126992;
    __nv_bfloat16* sinv = reinterpret_cast<__nv_bfloat16*>(smem_raw + 33792);
    const int sinv_addr = smem + 33792;
    float* sfac = reinterpret_cast<float*>(smem_raw + 41984);
    const int sfac_addr = smem + 41984;
    float* sf_all = reinterpret_cast<float*>(smem_raw + 1024);
    const int sf_all_addr = smem + 1024;

    // Mbarrier init (7 groups, 11 barriers)
    // Mbarriers at smem_raw[0..88)

    if (warp == 0) {
        uint32_t leader = elect_sync();
        // --- pipeline 'pipe' ---
        // full: 3 barriers, init_count=1
        mbarrier_init_pred(smem + 0, 1, leader);
        mbarrier_init_pred(smem + 8, 1, leader);
        mbarrier_init_pred(smem + 16, 1, leader);
        // empty: 3 barriers, init_count=1
        mbarrier_init_pred(smem + 24, 1, leader);
        mbarrier_init_pred(smem + 32, 1, leader);
        mbarrier_init_pred(smem + 40, 1, leader);
        // bar_u: 1 barriers, init_count=1
        mbarrier_init_pred(smem + 48, 1, leader);
        // bar_v: 1 barriers, init_count=1
        mbarrier_init_pred(smem + 56, 1, leader);
        // bar_s: 1 barriers, init_count=1
        mbarrier_init_pred(smem + 64, 1, leader);
        // bar_s2: 1 barriers, init_count=1
        mbarrier_init_pred(smem + 72, 1, leader);
        // dec: 1 barriers, init_count=1
        mbarrier_init_pred(smem + 80, 1, leader);
        asm volatile("fence.mbarrier_init.release.cluster;");
    }

    __syncthreads();

    // TMEM alloc (512 columns, 320 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 88);
    if (warp == 0) {
        int _tmem_hold = smem + 88;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;");

    const int mbar_base = smem;
    #define full_addr (mbar_base + 0)
    #define empty_addr (mbar_base + 24)
    #define bar_u_addr (mbar_base + 48)
    #define bar_v_addr (mbar_base + 56)
    #define bar_s_addr (mbar_base + 64)
    #define bar_s2_addr (mbar_base + 72)
    #define dec_addr (mbar_base + 80)
    const int taddr = tmem_addr_storage[0];

    // Kernel post-init ops
    const int tmem_tm_s_lo = taddr;
    const int tmem_tm_s_hi = taddr + 64;
    const int tmem_tm_sb_lo = taddr + 128;
    const int tmem_tm_sb_hi = taddr + 160;
    const int tmem_tm_u = taddr + 192;
    const int tmem_tm_r = taddr + 128;
    const int tmem_tm_w = taddr + 160;
    const int tmem_tm_v = taddr + 256;

    // ---- Role: compute ----
    if (warp <= 3) {
        { // compute_main
            int h = blockIdx.x;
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
                    unsigned int _vote_1 = __ballot_sync(0xFFFFFFFF, total <= jmax);
                    if (_vote_1 != 0) {
                        int _ffs_1 = __ffs(_vote_1);
                        lc = lcmin + r * 32 + _ffs_1 - 1;
                    }
                }
            }
            if (lc == 0) {
                lc = 1048576;
            }
            int lc_0 = lc;
            int res = -1;
            int acc = 0;
            #pragma unroll 1
            for (int s_1 = 0; s_1 < nseq; s_1++) {
                int a0 = cu[s_1];
                int cnt_1 = ((cu[s_1 + 1] - a0 + 64 - 1) / 64 + lc_0 - 1) / lc_0;
                if (cnt_1 < 1) {
                    cnt_1 = 1;
                }
                int n0 = cnt_1;
                if (acc <= blockIdx.y && blockIdx.y < acc + n0 - 1) {
                    res = a0 / 64 / lc_0 + s_1 + blockIdx.y - acc;
                }
                acc += n0 - 1;
            }
            #pragma unroll 1
            for (int s_2 = 0; s_2 < nseq; s_2++) {
                int a1 = cu[s_2];
                int cnt_2 = ((cu[s_2 + 1] - a1 + 64 - 1) / 64 + lc_0 - 1) / lc_0;
                if (cnt_2 < 1) {
                    cnt_2 = 1;
                }
                int n1 = cnt_2;
                if (n1 >= 3) {
                    if (acc <= blockIdx.y && blockIdx.y < acc + n1 - 2) {
                        res = 1048576 + a1 / 64 / lc_0 + s_2 + 1 + blockIdx.y - acc;
                    }
                    acc += n1 - 2;
                }
            }
            int unit = res;
            int cslot = -1;
            int kind = 0;
            if (unit >= 0) {
                kind = unit >> 20;
                cslot = unit & 1048575;
            }
            int j = -1;
            int nj = 0;
            int seq = 0;
            int lo = 0;
            int tile0 = 0;
            #pragma unroll 1
            for (int s_3 = 0; s_3 < nseq; s_3++) {
                int a = cu[s_3];
                int b = cu[s_3 + 1];
                int cnt_3 = ((b - a + 64 - 1) / 64 + lc_0 - 1) / lc_0;
                if (cnt_3 < 1) {
                    cnt_3 = 1;
                }
                int cnt_0 = cnt_3;
                int base = a / 64 / lc_0 + s_3;
                if (cslot >= base && cslot < base + cnt_0) {
                    j = cslot - base;
                    nj = cnt_0;
                    seq = s_3;
                    lo = a;
                    tile0 = h * slots + a / 64 + s_3;
                }
            }
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            int skip = 0;
            if (kind == 1 && j >= 1 && j < nj - 1) {
                {
                    float acc_0 = 0.0f;
                    #pragma unroll 8
                    for (int i = tid; i < lc_0 * 64; i += 128) {
                        acc_0 += g[(lo + j * lc_0 * 64 + i) * HV + h];
                    }
                    #pragma unroll
                    for (int step = 0; step < 5; step++) {
                        float _shfl_xor_2 = __shfl_xor_sync(0xFFFFFFFF, acc_0, 1 << step);
                        acc_0 += _shfl_xor_2;
                    }
                    if (lane == 0) {
                        int warp_in_wg = warp % 4;
                        sred[warp_in_wg] = acc_0;
                    }
                    asm volatile("barrier.sync 8, 128;" ::: "memory");
                    float total_1 = sred[0] + sred[1] + sred[2] + sred[3];
                    int small = 0;
                    if (total_1 < -27.631021f) {
                        small = 1;
                    }
                    skip = small;
                    int warp_in_wg_1 = warp % 4;
                    if (warp_in_wg_1 == 0) {
                        if (elect_sync()) {
                            sid_w[0] = skip;
                            mbarrier_arrive(dec_addr);
                        }
                    }
                }
                if (tid == 0) {
                    xflag[cslot * HV + h] = skip;
                }
                if (skip == 1) {
                    float zero[4];
                    zero[0] = 0.0f;
                    zero[1] = 0.0f;
                    zero[2] = 0.0f;
                    zero[3] = 0.0f;
                    int zbase = ((cslots + cslot) * HV + h) * 128 * 128 + tid * 128;
                    #pragma unroll
                    for (int x4 = 0; x4 < 32; x4++) {
                        {
                            float4 _v4 = make_float4(zero[0 + 0], zero[0 + 1], zero[0 + 2], zero[0 + 3]);
                            *reinterpret_cast<float4*>(xbuf + (zbase + x4 * 4) + 0) = _v4;
                        }
                    }
                }
            }
            unsigned int _phase_full = 0;
            unsigned int _phase_bar_u_0 = 0;
            unsigned int _phase_bar_v_0 = 0;
            unsigned int _phase_bar_s_0 = 0;
            unsigned int _phase_bar_s2_0 = 0;
            if (j >= kind && j < nj - 1 && skip == 0) {
                int vrow = tid;
                int warp_in_wg_2 = warp % 4;
                int lanes = warp_in_wg_2 * 32 << 16;
                int state_base = (seq * HV + h) * 128 * 128 + vrow;
                #pragma unroll
                for (int blk = 0; blk < 4; blk++) {
                    float frag[32];
                    #pragma unroll
                    for (int x = 0; x < 32; x++) {
                        frag[x] = 0.0f;
                    }
                    if (kind == 0 && j == 0) {
                        #pragma unroll
                        for (int x_1 = 0; x_1 < 32; x_1++) {
                            frag[x_1] = initial[state_base + (blk * 32 + x_1) * 128];
                        }
                    }
                    if (kind == 1) {
                        #pragma unroll
                        for (int x_2 = 0; x_2 < 32; x_2++) {
                            if (blk * 32 + x_2 == vrow) {
                                frag[x_2] = 1.0f;
                            }
                        }
                    }
                    tmem_st_x32_f32(taddr + (unsigned int)lanes + (unsigned int)(blk * 32), frag);
                }
                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                if (kind == 0) {
                    #pragma unroll
                    for (int i_1 = 0; i_1 < 16; i_1++) {
                        sid_w[i_1 * 128 + tid] = 0;
                    }
                    asm volatile("barrier.sync 8, 128;" ::: "memory");
                    if (tid < 64) {
                        sid_w[(tid * 128 + (tid / 8 ^ tid % 8) * 16) / 4 + tid % 8 / 2] = 16256 << 16 * (tid % 2);
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile("barrier.sync 8, 128;" ::: "memory");
                }
                #pragma unroll
                for (int pair = 0; pair < 2; pair++) {
                    float _tmem_load_0[32];
                    tmem_ld_x32(&_tmem_load_0[0], taddr + (unsigned int)lanes + (unsigned int)(pair * 64));
                    float _tmem_load_1[32];
                    tmem_ld_x32(&_tmem_load_1[0], taddr + (unsigned int)lanes + (unsigned int)(pair * 64) + 32);
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    uint32_t _tmem_load_0_bf16[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_0[_lp*2 + 0], _tmem_load_0[_lp*2+1 + 0]));
                        _tmem_load_0_bf16[_lp] = *(uint32_t*)&_bf2;
                    }
                    uint32_t _tmem_load_1_bf16[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_1[_lp*2 + 0], _tmem_load_1[_lp*2+1 + 0]));
                        _tmem_load_1_bf16[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile(
                        "tcgen05.st.sync.aligned.32x32b.x16.b32"
                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                        :: "r"(taddr + 128 + (unsigned int)lanes + (unsigned int)(pair * 32)), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_0_bf16[0])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_0_bf16[1])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_0_bf16[2])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_0_bf16[3])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_0_bf16[4])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_0_bf16[5])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_0_bf16[6])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_0_bf16[7])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_0_bf16[8])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_0_bf16[9])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_0_bf16[10])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_0_bf16[11])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_0_bf16[12])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_0_bf16[13])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_0_bf16[14])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_0_bf16[15]))
                        : "memory");
                    asm volatile(
                        "tcgen05.st.sync.aligned.32x32b.x16.b32"
                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                        :: "r"(taddr + 128 + (unsigned int)lanes + (unsigned int)(pair * 32) + 16), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_1_bf16[0])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_1_bf16[1])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_1_bf16[2])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_1_bf16[3])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_1_bf16[4])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_1_bf16[5])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_1_bf16[6])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_1_bf16[7])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_1_bf16[8])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_1_bf16[9])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_1_bf16[10])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_1_bf16[11])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_1_bf16[12])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_1_bf16[13])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_1_bf16[14])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_1_bf16[15]))
                        : "memory");
                }
                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile("barrier.sync 8, 128;" ::: "memory");
                unsigned int st = 0;
                mbarrier_wait(full_addr + (st) * 8, _phase_full);
                if (tid < 32) {
                    if (kind == 0) {
                        int _mma_a_lo_0 = make_warp_uniform(((((svt_addr) >> 4) & 0x3FFF) | 0x2000000) + (st) * 2624);
                        int _mma_b_lo_0 = make_warp_uniform((((sid_addr) >> 4) & 0x3FFF) | 0x2000000);
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 135300240;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(_mma_a_lo_0), "r"(_mma_b_lo_0), "r"(tmem_tm_v), "r"(0));
                    }
                    int _mma_b_lo_1 = make_warp_uniform((((sk_lo_addr) >> 4) & 0x3FFF) + (st) * 2624);
                    asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, id;\n\t"
                    ".reg .b64 db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 dhi, 0x40004040;\n\t"
                    "mov.b32 id, 135267472;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2], db, id, p0;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 8], db, id, p1;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 16], db, id, p1;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 24], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_tm_u), "r"(_mma_b_lo_1), "r"(tmem_tm_sb_lo), "r"(0));
                    int _mma_b_lo_2 = make_warp_uniform((((sk_hi_addr) >> 4) & 0x3FFF) + (st) * 2624);
                    asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, id;\n\t"
                    ".reg .b64 db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 dhi, 0x40004040;\n\t"
                    "mov.b32 id, 135267472;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2], db, id, p0;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 8], db, id, p1;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 16], db, id, p1;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 24], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_tm_u), "r"(_mma_b_lo_2), "r"(tmem_tm_sb_hi), "r"(1));
                    elect_commit(bar_u_addr);
                }
                #pragma unroll 1
                for (int c = j * lc_0; c < j * lc_0 + lc_0; c++) {
                    int fbase = (st * 41984 + 32768 + 8192) / 4;
                    float decay = sf_all[fbase + 64 - 1];
                    float _tmem_load_2[32];
                    tmem_ld_x32(&_tmem_load_2[0], taddr + (unsigned int)lanes);
                    float _tmem_load_3[32];
                    tmem_ld_x32(&_tmem_load_3[0], taddr + (unsigned int)lanes + 32);
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    #pragma unroll
                    for (int x_3 = 0; x_3 < 32; x_3++) {
                        _tmem_load_2[x_3] = _tmem_load_2[x_3] * decay;
                        _tmem_load_3[x_3] = _tmem_load_3[x_3] * decay;
                    }
                    tmem_st_x32_f32(taddr + (unsigned int)lanes, _tmem_load_2);
                    tmem_st_x32_f32(taddr + (unsigned int)lanes + 32, _tmem_load_3);
                    mbarrier_wait(bar_u_addr, _phase_bar_u_0);
                    _phase_bar_u_0 ^= 1;
                    if (kind == 0) {
                        #pragma unroll
                        for (int half = 0; half < 2; half++) {
                            float _tmem_load_4[32];
                            tmem_ld_x32(&_tmem_load_4[0], taddr + 192 + (unsigned int)(half * 32) + (unsigned int)lanes);
                            float _tmem_load_5[32];
                            tmem_ld_x32(&_tmem_load_5[0], taddr + 256 + (unsigned int)(half * 32) + (unsigned int)lanes);
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                            #pragma unroll
                            for (int t = 0; t < 32; t++) {
                                float bt = sf_all[fbase + 64 + half * 32 + t];
                                float et = sf_all[fbase + half * 32 + t];
                                _tmem_load_4[t] = bt * (_tmem_load_5[t] - et * _tmem_load_4[t]);
                            }
                            uint32_t _tmem_load_4_bf16[16];
                            #pragma unroll
                            for (int _lp = 0; _lp < 16; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_4[_lp*2 + 0], _tmem_load_4[_lp*2+1 + 0]));
                                _tmem_load_4_bf16[_lp] = *(uint32_t*)&_bf2;
                            }
                            asm volatile(
                                "tcgen05.st.sync.aligned.32x32b.x16.b32"
                                " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                                :: "r"(taddr + 128 + (unsigned int)(half * 16) + (unsigned int)lanes), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[0])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[1])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[2])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[3])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[4])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[5])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[6])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[7])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[8])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[9])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[10])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[11])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[12])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[13])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[14])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[15]))
                                : "memory");
                        }
                    } else {
                        float _tmem_load_6[64];
                        tmem_ld_x32(&_tmem_load_6[0], taddr + 192 + (unsigned int)lanes);
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        tmem_ld_x32(&_tmem_load_6[32], taddr + 192 + (unsigned int)lanes + 32);
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        #pragma unroll
                        for (int t_1 = 0; t_1 < 64; t_1++) {
                            float bt_1 = sf_all[fbase + 64 + t_1];
                            float et_1 = sf_all[fbase + t_1];
                            _tmem_load_6[t_1] = bt_1 * (-(et_1 * _tmem_load_6[t_1]));
                        }
                        uint32_t _tmem_load_6_bf16[32];
                        #pragma unroll
                        for (int _lp = 0; _lp < 32; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_6[_lp*2 + 0], _tmem_load_6[_lp*2+1 + 0]));
                            _tmem_load_6_bf16[_lp] = *(uint32_t*)&_bf2;
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x32.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
                            :: "r"(taddr + 128 + (unsigned int)lanes), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[0])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[1])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[2])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[3])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[4])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[5])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[6])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[7])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[8])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[9])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[10])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[11])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[12])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[13])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[14])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[15])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[16])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[17])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[18])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[19])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[20])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[21])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[22])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[23])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[24])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[25])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[26])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[27])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[28])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[29])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[30])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_6_bf16[31]))
                            : "memory");
                    }
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile("barrier.sync 8, 128;" ::: "memory");
                    if (tid < 32) {
                        int _mma_b_lo_3 = make_warp_uniform((((sinv_addr) >> 4) & 0x3FFF) + (st) * 2624);
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, id;\n\t"
                    ".reg .b64 db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 dhi, 0x40004040;\n\t"
                    "mov.b32 id, 135267472;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2], db, id, p0;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 8], db, id, p1;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 16], db, id, p1;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 24], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_tm_u), "r"(_mma_b_lo_3), "r"(tmem_tm_r), "r"(0));
                        elect_commit(bar_v_addr);
                    }
                    float _tmem_load_7[32];
                    tmem_ld_x32(&_tmem_load_7[0], taddr + (unsigned int)lanes + 64);
                    float _tmem_load_8[32];
                    tmem_ld_x32(&_tmem_load_8[0], taddr + (unsigned int)lanes + 64 + 32);
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    #pragma unroll
                    for (int x_4 = 0; x_4 < 32; x_4++) {
                        _tmem_load_7[x_4] = _tmem_load_7[x_4] * decay;
                        _tmem_load_8[x_4] = _tmem_load_8[x_4] * decay;
                    }
                    tmem_st_x32_f32(taddr + (unsigned int)lanes + 64, _tmem_load_7);
                    tmem_st_x32_f32(taddr + (unsigned int)lanes + 64 + 32, _tmem_load_8);
                    mbarrier_wait(bar_v_addr, _phase_bar_v_0);
                    _phase_bar_v_0 ^= 1;
                    float _tmem_load_9[64];
                    tmem_ld_x32(&_tmem_load_9[0], taddr + 192 + (unsigned int)lanes);
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    tmem_ld_x32(&_tmem_load_9[32], taddr + 192 + (unsigned int)lanes + 32);
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    if (decay < 1e-20f) {
                        #pragma unroll
                        for (int t_2 = 0; t_2 < 64; t_2++) {
                            float ft = sf_all[fbase + 128 + t_2];
                            _tmem_load_9[t_2] = _tmem_load_9[t_2] * ft;
                        }
                    }
                    uint32_t _tmem_load_9_bf16[32];
                    #pragma unroll
                    for (int _lp = 0; _lp < 32; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_9[_lp*2 + 0], _tmem_load_9[_lp*2+1 + 0]));
                        _tmem_load_9_bf16[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile(
                        "tcgen05.st.sync.aligned.32x32b.x32.b32"
                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
                        :: "r"(taddr + 160 + (unsigned int)lanes), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[0])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[1])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[2])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[3])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[4])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[5])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[6])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[7])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[8])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[9])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[10])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[11])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[12])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[13])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[14])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[15])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[16])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[17])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[18])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[19])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[20])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[21])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[22])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[23])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[24])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[25])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[26])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[27])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[28])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[29])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[30])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_9_bf16[31]))
                        : "memory");
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile("barrier.sync 8, 128;" ::: "memory");
                    if (tid < 32) {
                        int _mma_b_lo_4 = make_warp_uniform(((((skt_lo_addr) >> 4) & 0x3FFF) | 0x2000000) + (st) * 2624);
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, id;\n\t"
                    ".reg .b64 db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 dhi, 0x40004040;\n\t"
                    "mov.b32 id, 135333008;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2], db, id, p0;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 8], db, id, p1;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 16], db, id, p1;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 24], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_tm_s_lo), "r"(_mma_b_lo_4), "r"(tmem_tm_w), "r"(1));
                        elect_commit(bar_s_addr);
                        int _mma_b_lo_5 = make_warp_uniform(((((skt_hi_addr) >> 4) & 0x3FFF) | 0x2000000) + (st) * 2624);
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, id;\n\t"
                    ".reg .b64 db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 dhi, 0x40004040;\n\t"
                    "mov.b32 id, 135333008;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2], db, id, p0;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 8], db, id, p1;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 16], db, id, p1;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 24], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_tm_s_hi), "r"(_mma_b_lo_5), "r"(tmem_tm_w), "r"(1));
                        elect_commit(bar_s2_addr);
                        elect_commit(empty_addr + (st) * 8);
                    }
                    st += 1;
                    if (st == 3) { st = 0; _phase_full ^= 1; }
                    int more = 0;
                    if (c + 1 < j * lc_0 + lc_0) {
                        more = 1;
                    }
                    if (more == 1) {
                        mbarrier_wait(full_addr + (st) * 8, _phase_full);
                        if (kind == 0 && tid < 32) {
                            int _mma_a_lo_6 = make_warp_uniform(((((svt_addr) >> 4) & 0x3FFF) | 0x2000000) + (st) * 2624);
                            int _mma_b_lo_6 = make_warp_uniform((((sid_addr) >> 4) & 0x3FFF) | 0x2000000);
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 135300240;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(_mma_a_lo_6), "r"(_mma_b_lo_6), "r"(tmem_tm_v), "r"(0));
                        }
                    }
                    mbarrier_wait(bar_s_addr, _phase_bar_s_0);
                    _phase_bar_s_0 ^= 1;
                    float _tmem_load_10[32];
                    tmem_ld_x32(&_tmem_load_10[0], taddr + (unsigned int)lanes);
                    float _tmem_load_11[32];
                    tmem_ld_x32(&_tmem_load_11[0], taddr + (unsigned int)lanes + 32);
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    uint32_t _tmem_load_10_bf16[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_10[_lp*2 + 0], _tmem_load_10[_lp*2+1 + 0]));
                        _tmem_load_10_bf16[_lp] = *(uint32_t*)&_bf2;
                    }
                    uint32_t _tmem_load_11_bf16[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_11[_lp*2 + 0], _tmem_load_11[_lp*2+1 + 0]));
                        _tmem_load_11_bf16[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile(
                        "tcgen05.st.sync.aligned.32x32b.x16.b32"
                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                        :: "r"(taddr + 128 + (unsigned int)lanes), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_10_bf16[0])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_10_bf16[1])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_10_bf16[2])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_10_bf16[3])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_10_bf16[4])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_10_bf16[5])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_10_bf16[6])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_10_bf16[7])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_10_bf16[8])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_10_bf16[9])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_10_bf16[10])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_10_bf16[11])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_10_bf16[12])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_10_bf16[13])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_10_bf16[14])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_10_bf16[15]))
                        : "memory");
                    asm volatile(
                        "tcgen05.st.sync.aligned.32x32b.x16.b32"
                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                        :: "r"(taddr + 128 + (unsigned int)lanes + 16), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_11_bf16[0])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_11_bf16[1])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_11_bf16[2])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_11_bf16[3])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_11_bf16[4])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_11_bf16[5])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_11_bf16[6])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_11_bf16[7])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_11_bf16[8])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_11_bf16[9])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_11_bf16[10])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_11_bf16[11])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_11_bf16[12])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_11_bf16[13])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_11_bf16[14])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_11_bf16[15]))
                        : "memory");
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile("barrier.sync 8, 128;" ::: "memory");
                    if (more == 1 && tid < 32) {
                        int _mma_b_lo_7 = make_warp_uniform((((sk_lo_addr) >> 4) & 0x3FFF) + (st) * 2624);
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, id;\n\t"
                    ".reg .b64 db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 dhi, 0x40004040;\n\t"
                    "mov.b32 id, 135267472;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2], db, id, p0;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 8], db, id, p1;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 16], db, id, p1;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 24], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_tm_u), "r"(_mma_b_lo_7), "r"(tmem_tm_sb_lo), "r"(0));
                    }
                    mbarrier_wait(bar_s2_addr, _phase_bar_s2_0);
                    _phase_bar_s2_0 ^= 1;
                    float _tmem_load_12[32];
                    tmem_ld_x32(&_tmem_load_12[0], taddr + (unsigned int)lanes + 64);
                    float _tmem_load_13[32];
                    tmem_ld_x32(&_tmem_load_13[0], taddr + (unsigned int)lanes + 64 + 32);
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    uint32_t _tmem_load_12_bf16[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_12[_lp*2 + 0], _tmem_load_12[_lp*2+1 + 0]));
                        _tmem_load_12_bf16[_lp] = *(uint32_t*)&_bf2;
                    }
                    uint32_t _tmem_load_13_bf16[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_13[_lp*2 + 0], _tmem_load_13[_lp*2+1 + 0]));
                        _tmem_load_13_bf16[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile(
                        "tcgen05.st.sync.aligned.32x32b.x16.b32"
                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                        :: "r"(taddr + 128 + (unsigned int)lanes + 32), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[0])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[1])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[2])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[3])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[4])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[5])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[6])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[7])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[8])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[9])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[10])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[11])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[12])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[13])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[14])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[15]))
                        : "memory");
                    asm volatile(
                        "tcgen05.st.sync.aligned.32x32b.x16.b32"
                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                        :: "r"(taddr + 128 + (unsigned int)lanes + 32 + 16), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_13_bf16[0])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_13_bf16[1])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_13_bf16[2])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_13_bf16[3])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_13_bf16[4])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_13_bf16[5])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_13_bf16[6])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_13_bf16[7])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_13_bf16[8])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_13_bf16[9])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_13_bf16[10])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_13_bf16[11])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_13_bf16[12])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_13_bf16[13])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_13_bf16[14])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_13_bf16[15]))
                        : "memory");
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile("barrier.sync 8, 128;" ::: "memory");
                    if (more == 1 && tid < 32) {
                        int _mma_b_lo_8 = make_warp_uniform((((sk_hi_addr) >> 4) & 0x3FFF) + (st) * 2624);
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, id;\n\t"
                    ".reg .b64 db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 dhi, 0x40004040;\n\t"
                    "mov.b32 id, 135267472;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2], db, id, p0;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 8], db, id, p1;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 16], db, id, p1;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 24], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_tm_u), "r"(_mma_b_lo_8), "r"(tmem_tm_sb_hi), "r"(1));
                        elect_commit(bar_u_addr);
                    }
                }
                if (kind == 0) {
                    int obase = ((cslot + 1) * HV + h) * 128 * 128 + vrow;
                    #pragma unroll
                    for (int blk_1 = 0; blk_1 < 4; blk_1++) {
                        float _tmem_load_14[32];
                        tmem_ld_x32(&_tmem_load_14[0], taddr + (unsigned int)lanes + (unsigned int)(blk_1 * 32));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        #pragma unroll
                        for (int x_5 = 0; x_5 < 32; x_5++) {
                            xbuf[obase + (blk_1 * 32 + x_5) * 128] = _tmem_load_14[x_5];
                        }
                    }
                } else {
                    int tbase = ((cslots + cslot) * HV + h) * 128 * 128 + vrow * 128;
                    #pragma unroll
                    for (int blk_2 = 0; blk_2 < 4; blk_2++) {
                        float _tmem_load_15[32];
                        tmem_ld_x32(&_tmem_load_15[0], taddr + (unsigned int)lanes + (unsigned int)(blk_2 * 32));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        #pragma unroll
                        for (int x4_1 = 0; x4_1 < 8; x4_1++) {
                            {
                                float4 _v4 = make_float4(_tmem_load_15[x4_1 * 4 + 0], _tmem_load_15[x4_1 * 4 + 1], _tmem_load_15[x4_1 * 4 + 2], _tmem_load_15[x4_1 * 4 + 3]);
                                *reinterpret_cast<float4*>(xbuf + (tbase + blk_2 * 32 + x4_1 * 4) + 0) = _v4;
                            }
                        }
                    }
                }
            }
        }
    // ---- Role: load ----
    } else if (warp == 4) {
        { // load_main
            {
                asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            }
            int h_1 = blockIdx.x;
            int lc_1 = 0;
            #pragma unroll 1
            for (int r_1 = 0; r_1 < 8; r_1++) {
                if (lc_1 == 0) {
                    int cand_1 = lcmin + r_1 * 32 + lane;
                    int total_2 = 0;
                    #pragma unroll 1
                    for (int s_4 = 0; s_4 < nseq; s_4++) {
                        int nch_1 = (cu[s_4 + 1] - cu[s_4] + 64 - 1) / 64;
                        int cnt_4 = (nch_1 + cand_1 - 1) / cand_1;
                        if (cnt_4 < 1) {
                            cnt_4 = 1;
                        }
                        total_2 += cnt_4;
                    }
                    unsigned int _vote_0 = __ballot_sync(0xFFFFFFFF, total_2 <= jmax);
                    if (_vote_0 != 0) {
                        int _ffs_0 = __ffs(_vote_0);
                        lc_1 = lcmin + r_1 * 32 + _ffs_0 - 1;
                    }
                }
            }
            if (lc_1 == 0) {
                lc_1 = 1048576;
            }
            int lc_0_1 = lc_1;
            int res_1 = -1;
            int acc_1 = 0;
            #pragma unroll 1
            for (int s_5 = 0; s_5 < nseq; s_5++) {
                int a0_1 = cu[s_5];
                int cnt_5 = ((cu[s_5 + 1] - a0_1 + 64 - 1) / 64 + lc_0_1 - 1) / lc_0_1;
                if (cnt_5 < 1) {
                    cnt_5 = 1;
                }
                int n0_1 = cnt_5;
                if (acc_1 <= blockIdx.y && blockIdx.y < acc_1 + n0_1 - 1) {
                    res_1 = a0_1 / 64 / lc_0_1 + s_5 + blockIdx.y - acc_1;
                }
                acc_1 += n0_1 - 1;
            }
            #pragma unroll 1
            for (int s_6 = 0; s_6 < nseq; s_6++) {
                int a1_1 = cu[s_6];
                int cnt_6 = ((cu[s_6 + 1] - a1_1 + 64 - 1) / 64 + lc_0_1 - 1) / lc_0_1;
                if (cnt_6 < 1) {
                    cnt_6 = 1;
                }
                int n1_1 = cnt_6;
                if (n1_1 >= 3) {
                    if (acc_1 <= blockIdx.y && blockIdx.y < acc_1 + n1_1 - 2) {
                        res_1 = 1048576 + a1_1 / 64 / lc_0_1 + s_6 + 1 + blockIdx.y - acc_1;
                    }
                    acc_1 += n1_1 - 2;
                }
            }
            int unit_1 = res_1;
            int cslot_1 = -1;
            int kind_1 = 0;
            if (unit_1 >= 0) {
                kind_1 = unit_1 >> 20;
                cslot_1 = unit_1 & 1048575;
            }
            int hk = h_1 / (HV / HQ);
            int j_1 = -1;
            int nj_1 = 0;
            int lo_1 = 0;
            int tile0_1 = 0;
            #pragma unroll 1
            for (int s_7 = 0; s_7 < nseq; s_7++) {
                int a_1 = cu[s_7];
                int b_1 = cu[s_7 + 1];
                int cnt_7 = ((b_1 - a_1 + 64 - 1) / 64 + lc_0_1 - 1) / lc_0_1;
                if (cnt_7 < 1) {
                    cnt_7 = 1;
                }
                int cnt_0_1 = cnt_7;
                int base_1 = a_1 / 64 / lc_0_1 + s_7;
                if (cslot_1 >= base_1 && cslot_1 < base_1 + cnt_0_1) {
                    j_1 = cslot_1 - base_1;
                    nj_1 = cnt_0_1;
                    lo_1 = a_1;
                    tile0_1 = h_1 * slots + a_1 / 64 + s_7;
                }
            }
            int skip_1 = 0;
            unsigned int _phase_dec_0 = 0;
            if (kind_1 == 1 && j_1 >= 1 && j_1 < nj_1 - 1) {
                {
                    mbarrier_wait(dec_addr, _phase_dec_0);
                    _phase_dec_0 ^= 1;
                    skip_1 = sid_w[0];
                }
            }
            unsigned int _phase_empty = 1;
            if (j_1 >= kind_1 && j_1 < nj_1 - 1 && skip_1 == 0) {
                unsigned int st_1 = 0;
                #pragma unroll 1
                for (int c_1 = j_1 * lc_0_1; c_1 < j_1 * lc_0_1 + lc_0_1; c_1++) {
                    mbarrier_wait(empty_addr + (st_1) * 8, _phase_empty);
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(full_addr + (st_1) * 8, 41984);
                        tma_4d_gmem2smem(sk_addr + st_1 * 41984, ((const void*)(_qla_tma_param_base + 0)), 0, lo_1 + c_1 * 64, hk, 0, full_addr + (st_1) * 8);
                        tma_4d_gmem2smem(sv_addr + st_1 * 41984, ((const void*)(_qla_tma_param_base + 128)), 0, lo_1 + c_1 * 64, h_1, 0, full_addr + (st_1) * 8);
                        {
                            {
                                unsigned int* _gca_p = reinterpret_cast<unsigned int*>(flags) + (tile0_1 + c_1);
                                while (true) {
                                    unsigned int _gca_v;
                                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_gca_v) : "l"(_gca_p));
                                    if (_gca_v >= (unsigned int)(1)) break;
                                }
                            }
                            asm volatile("fence.proxy.async;");
                        }
                        cp_async_bulk_gmem2smem(sinv_addr + st_1 * 20992 * 2, reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(inv) + ((unsigned long long)((tile0_1 + c_1) * 4096) * (unsigned long long)2)), 8192, full_addr + (st_1) * 8);
                        cp_async_bulk_gmem2smem(sfac_addr + st_1 * 10496 * 4, reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(factors) + ((unsigned long long)((tile0_1 + c_1) * 256) * (unsigned long long)4)), 1024, full_addr + (st_1) * 8);
                    }
                    st_1 += 1;
                    if (st_1 == 3) { st_1 = 0; _phase_empty ^= 1; }
                }
            }
            if (FLAG == 1 && h_1 == 0 && blockIdx.y == 0) {
                asm volatile("griddepcontrol.wait;" ::: "memory");
            }
        }
    }

    // Cleanup
    __syncthreads(); // barrier before TMEM dealloc

    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(512));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
}

} // extern "C"
