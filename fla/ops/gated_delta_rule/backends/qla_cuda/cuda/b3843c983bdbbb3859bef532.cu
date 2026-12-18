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
#define TMEM_NCOLS 512
#define TMEM_TM_S_OFFSET 0
#define TMEM_TM_SB_OFFSET 128
#define TMEM_TM_U_OFFSET 192
#define TMEM_TM_R_OFFSET 256
#define TMEM_TM_W_OFFSET 288
#define TMEM_TM_O_OFFSET 320
#define TMEM_TM_P_OFFSET 384
#define TMEM_TM_QK_OFFSET 384
#define TMEM_TM_V_OFFSET 448
#define NUM_PIPE_STAGES 2
#define SMEM_SK_OFF 1024
#define SMEM_SK_STAGE_BYTES 16384
#define SMEM_SK_STRIDE 67584
#define SMEM_SKT_OFF 1024
#define SMEM_SKT_STAGE_BYTES 16384
#define SMEM_SKT_STRIDE 67584
#define SMEM_SQ_OFF 17408
#define SMEM_SQ_STAGE_BYTES 16384
#define SMEM_SQ_STRIDE 67584
#define SMEM_SV_OFF 33792
#define SMEM_SV_STAGE_BYTES 16384
#define SMEM_SV_STRIDE 67584
#define SMEM_SVT_OFF 33792
#define SMEM_SVT_STAGE_BYTES 16384
#define SMEM_SVT_STRIDE 67584
#define SMEM_SINV_OFF 50176
#define SMEM_SINV_STAGE_BYTES 8192
#define SMEM_SINV_STRIDE 67584
#define SMEM_SMQK_OFF 58368
#define SMEM_SMQK_STAGE_BYTES 8192
#define SMEM_SMQK_STRIDE 67584
#define SMEM_SFAC_OFF 66560
#define SMEM_SFAC_STAGE_BYTES 1024
#define SMEM_SFAC_STRIDE 67584
#define SMEM_SO_OFF 136192
#define SMEM_SO_STAGE_BYTES 4096
#define SMEM_SO_STRIDE 4096
#define SMEM_SO_ALL_OFF 136192
#define SMEM_SO_ALL_STAGE_BYTES 32768
#define SMEM_SO_ALL_STRIDE 32768
#define SMEM_SID_OFF 168960
#define SMEM_SID_STAGE_BYTES 8192
#define SMEM_SID_STRIDE 8192
#define SMEM_SID_W_OFF 168960
#define SMEM_SID_W_STAGE_BYTES 8192
#define SMEM_SID_W_STRIDE 8192
#define SMEM_SE_OFF 177152
#define SMEM_SE_STAGE_BYTES 2048
#define SMEM_SE_STRIDE 2048
#define SMEM_SF_ALL_OFF 1024
#define SMEM_SF_ALL_STAGE_BYTES 135168
#define SMEM_SF_ALL_STRIDE 135168
#define SMEM_TOTAL 179200
#define THREADS 320
#define HQ 32
#define HV 32
#define FLAG 1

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


__device__ __forceinline__ void tma_3d_gmem2smem(
    int dst, const void *tmap_ptr, int x, int y, int z, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global"
        ".mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3, %4}], [%5];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(z),
           "r"(mbar_addr) : "memory");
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


__device__ __forceinline__ void tma_store_3d(
    const void *tmap, int x, int y, int z, unsigned smem_addr) {
    asm volatile(
        "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group"
        " [%0, {%1, %2, %3}], [%4];"
        :: "l"(tmap), "r"(x), "r"(y), "r"(z), "r"(smem_addr) : "memory");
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

__global__ __launch_bounds__(320) void
kernel_cp_out(float* __restrict__ initial, int* __restrict__ cu, __nv_bfloat16* __restrict__ inv, float* __restrict__ factors, float* __restrict__ xbuf, __nv_bfloat16* __restrict__ out, float* __restrict__ final, unsigned int* __restrict__ flags, int nseq, int slots, int lcmin, int jmax, float scale, __grid_constant__ qlaTensorMapPack<4> const _qla_tma_params)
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
    __nv_bfloat16* skt = reinterpret_cast<__nv_bfloat16*>(smem_raw + 1024);
    const int skt_addr = smem + 1024;
    __nv_bfloat16* sq = reinterpret_cast<__nv_bfloat16*>(smem_raw + 17408);
    const int sq_addr = smem + 17408;
    __nv_bfloat16* sv = reinterpret_cast<__nv_bfloat16*>(smem_raw + 33792);
    const int sv_addr = smem + 33792;
    __nv_bfloat16* svt = reinterpret_cast<__nv_bfloat16*>(smem_raw + 33792);
    const int svt_addr = smem + 33792;
    __nv_bfloat16* sinv = reinterpret_cast<__nv_bfloat16*>(smem_raw + 50176);
    const int sinv_addr = smem + 50176;
    __nv_bfloat16* smqk = reinterpret_cast<__nv_bfloat16*>(smem_raw + 58368);
    const int smqk_addr = smem + 58368;
    float* sfac = reinterpret_cast<float*>(smem_raw + 66560);
    const int sfac_addr = smem + 66560;
    __nv_bfloat16* so = reinterpret_cast<__nv_bfloat16*>(smem_raw + 136192);
    const int so_addr = smem + 136192;
    __nv_bfloat16* so_all = reinterpret_cast<__nv_bfloat16*>(smem_raw + 136192);
    const int so_all_addr = smem + 136192;
    __nv_bfloat16* sid = reinterpret_cast<__nv_bfloat16*>(smem_raw + 168960);
    const int sid_addr = smem + 168960;
    unsigned int* sid_w = reinterpret_cast<unsigned int*>(smem_raw + 168960);
    const int sid_w_addr = smem + 168960;
    float* se = reinterpret_cast<float*>(smem_raw + 177152);
    const int se_addr = smem + 177152;
    float* sf_all = reinterpret_cast<float*>(smem_raw + 1024);
    const int sf_all_addr = smem + 1024;

    // Mbarrier init (13 groups, 16 barriers)
    // Mbarriers at smem_raw[0..128)

    if (warp == 0) {
        uint32_t leader = elect_sync();
        // --- pipeline 'pipe' ---
        // full: 2 barriers, init_count=1
        mbarrier_init_pred(smem + 0, 1, leader);
        mbarrier_init_pred(smem + 8, 1, leader);
        // empty: 2 barriers, init_count=1
        mbarrier_init_pred(smem + 16, 1, leader);
        mbarrier_init_pred(smem + 24, 1, leader);
        // mqk_full: 2 barriers, init_count=4
        mbarrier_init_pred(smem + 32, 4, leader);
        mbarrier_init_pred(smem + 40, 4, leader);
        // bar_u: 1 barriers, init_count=1
        mbarrier_init_pred(smem + 48, 1, leader);
        // bar_v: 1 barriers, init_count=1
        mbarrier_init_pred(smem + 56, 1, leader);
        // bar_s: 1 barriers, init_count=1
        mbarrier_init_pred(smem + 64, 1, leader);
        // o_full: 1 barriers, init_count=1
        mbarrier_init_pred(smem + 72, 1, leader);
        // o_empty: 1 barriers, init_count=4
        mbarrier_init_pred(smem + 80, 4, leader);
        // qk_full: 1 barriers, init_count=1
        mbarrier_init_pred(smem + 88, 1, leader);
        // c_id: 1 barriers, init_count=4
        mbarrier_init_pred(smem + 96, 4, leader);
        // c_sb: 1 barriers, init_count=4
        mbarrier_init_pred(smem + 104, 4, leader);
        // c_r: 1 barriers, init_count=4
        mbarrier_init_pred(smem + 112, 4, leader);
        // c_w: 1 barriers, init_count=4
        mbarrier_init_pred(smem + 120, 4, leader);
        asm volatile("fence.mbarrier_init.release.cluster;");
    }

    __syncthreads();

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 128);
    if (warp == 0) {
        int _tmem_hold = smem + 128;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;");

    const int mbar_base = smem;
    #define full_addr (mbar_base + 0)
    #define empty_addr (mbar_base + 16)
    #define mqk_full_addr (mbar_base + 32)
    #define bar_u_addr (mbar_base + 48)
    #define bar_v_addr (mbar_base + 56)
    #define bar_s_addr (mbar_base + 64)
    #define o_full_addr (mbar_base + 72)
    #define o_empty_addr (mbar_base + 80)
    #define qk_full_addr (mbar_base + 88)
    #define c_id_addr (mbar_base + 96)
    #define c_sb_addr (mbar_base + 104)
    #define c_r_addr (mbar_base + 112)
    #define c_w_addr (mbar_base + 120)
    const int taddr = tmem_addr_storage[0];

    // Kernel post-init ops
    const int tmem_tm_s = taddr;
    const int tmem_tm_sb = taddr + 128;
    const int tmem_tm_u = taddr + 192;
    const int tmem_tm_r = taddr + 256;
    const int tmem_tm_w = taddr + 288;
    const int tmem_tm_o = taddr + 320;
    const int tmem_tm_p = taddr + 384;
    const int tmem_tm_qk = taddr + 384;
    const int tmem_tm_v = taddr + 448;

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
                    unsigned int _vote_2 = __ballot_sync(0xFFFFFFFF, total <= jmax);
                    if (_vote_2 != 0) {
                        int _ffs_2 = __ffs(_vote_2);
                        lc = lcmin + r * 32 + _ffs_2 - 1;
                    }
                }
            }
            if (lc == 0) {
                lc = 1048576;
            }
            int lc_0 = lc;
            int cslot = blockIdx.y;
            int j = -1;
            int nj = 0;
            int seq = 0;
            int lo = 0;
            int hi = 0;
            #pragma unroll 1
            for (int s_1 = 0; s_1 < nseq; s_1++) {
                int a = cu[s_1];
                int b = cu[s_1 + 1];
                int cnt_1 = ((b - a + 64 - 1) / 64 + lc_0 - 1) / lc_0;
                if (cnt_1 < 1) {
                    cnt_1 = 1;
                }
                int cnt_0 = cnt_1;
                int base = a / 64 / lc_0 + s_1;
                if (cslot >= base && cslot < base + cnt_0) {
                    j = cslot - base;
                    nj = cnt_0;
                    seq = s_1;
                    lo = a;
                    hi = b;
                }
            }
            asm volatile("griddepcontrol.wait;" ::: "memory");
            unsigned int _phase_full = 0;
            unsigned int _phase_bar_u_0 = 0;
            unsigned int _phase_bar_v_0 = 0;
            unsigned int _phase_bar_s_0 = 0;
            if (j >= 0) {
                int c1 = (hi - lo + 64 - 1) / 64;
                if (c1 > j * lc_0 + lc_0) {
                    c1 = j * lc_0 + lc_0;
                }
                int vrow = tid;
                int warp_in_wg = warp % 4;
                int lanes = warp_in_wg * 32 << 16;
                int state_base = (seq * HV + h) * 128 * 128 + vrow;
                int start_base = (cslot * HV + h) * 128 * 128 + vrow;
                #pragma unroll
                for (int blk = 0; blk < 4; blk++) {
                    float frag[32];
                    if (j == 0) {
                        #pragma unroll
                        for (int x = 0; x < 32; x++) {
                            frag[x] = initial[state_base + (blk * 32 + x) * 128];
                        }
                    } else {
                        #pragma unroll
                        for (int x_1 = 0; x_1 < 32; x_1++) {
                            frag[x_1] = xbuf[start_base + (blk * 32 + x_1) * 128];
                        }
                    }
                    tmem_st_x32_f32(taddr + (unsigned int)lanes + (unsigned int)(blk * 32), frag);
                }
                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                #pragma unroll
                for (int i = 0; i < 16; i++) {
                    sid_w[i * 128 + tid] = 0;
                }
                asm volatile("barrier.sync 8, 128;" ::: "memory");
                if (tid < 64) {
                    sid_w[(tid * 128 + (tid / 8 ^ tid % 8) * 16) / 4 + tid % 8 / 2] = 16256 << 16 * (tid % 2);
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("barrier.sync 8, 128;" ::: "memory");
                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                __syncwarp();
                if (elect_sync()) {
                    mbarrier_arrive(c_id_addr);
                }
                unsigned int st = 0;
                #pragma unroll 1
                for (int c = j * lc_0; c < c1; c++) {
                    mbarrier_wait(full_addr + (st) * 8, _phase_full);
                    int fbase = (st * 67584 + 65536) / 4;
                    #pragma unroll
                    for (int pair = 0; pair < 2; pair++) {
                        float _tmem_load_4[32];
                        tmem_ld_x32(&_tmem_load_4[0], taddr + (unsigned int)lanes + (unsigned int)(pair * 64));
                        float _tmem_load_5[32];
                        tmem_ld_x32(&_tmem_load_5[0], taddr + (unsigned int)lanes + (unsigned int)(pair * 64) + 32);
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        uint32_t _tmem_load_4_bf16[16];
                        #pragma unroll
                        for (int _lp = 0; _lp < 16; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_4[_lp*2 + 0], _tmem_load_4[_lp*2+1 + 0]));
                            _tmem_load_4_bf16[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _tmem_load_5_bf16[16];
                        #pragma unroll
                        for (int _lp = 0; _lp < 16; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_5[_lp*2 + 0], _tmem_load_5[_lp*2+1 + 0]));
                            _tmem_load_5_bf16[_lp] = *(uint32_t*)&_bf2;
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x16.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(taddr + 128 + (unsigned int)lanes + (unsigned int)(pair * 32)), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[0])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[1])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[2])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[3])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[4])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[5])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[6])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[7])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[8])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[9])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[10])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[11])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[12])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[13])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[14])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_4_bf16[15]))
                            : "memory");
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x16.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(taddr + 128 + (unsigned int)lanes + (unsigned int)(pair * 32) + 16), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_5_bf16[0])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_5_bf16[1])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_5_bf16[2])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_5_bf16[3])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_5_bf16[4])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_5_bf16[5])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_5_bf16[6])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_5_bf16[7])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_5_bf16[8])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_5_bf16[9])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_5_bf16[10])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_5_bf16[11])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_5_bf16[12])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_5_bf16[13])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_5_bf16[14])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_5_bf16[15]))
                            : "memory");
                    }
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(c_sb_addr);
                    }
                    float decay = sf_all[fbase + 64 - 1];
                    float _tmem_load_6[32];
                    tmem_ld_x32(&_tmem_load_6[0], taddr + (unsigned int)lanes);
                    float _tmem_load_7[32];
                    tmem_ld_x32(&_tmem_load_7[0], taddr + (unsigned int)lanes + 32);
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    #pragma unroll
                    for (int x_2 = 0; x_2 < 32; x_2++) {
                        _tmem_load_6[x_2] = _tmem_load_6[x_2] * decay;
                        _tmem_load_7[x_2] = _tmem_load_7[x_2] * decay;
                    }
                    tmem_st_x32_f32(taddr + (unsigned int)lanes, _tmem_load_6);
                    tmem_st_x32_f32(taddr + (unsigned int)lanes + 32, _tmem_load_7);
                    mbarrier_wait(bar_u_addr, _phase_bar_u_0);
                    _phase_bar_u_0 ^= 1;
                    #pragma unroll
                    for (int half = 0; half < 2; half++) {
                        float _tmem_load_8[32];
                        tmem_ld_x32(&_tmem_load_8[0], taddr + 192 + (unsigned int)(half * 32) + (unsigned int)lanes);
                        float _tmem_load_9[32];
                        tmem_ld_x32(&_tmem_load_9[0], taddr + 448 + (unsigned int)(half * 32) + (unsigned int)lanes);
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        #pragma unroll
                        for (int t = 0; t < 32; t++) {
                            float bt = sf_all[fbase + 64 + half * 32 + t];
                            float et = sf_all[fbase + half * 32 + t];
                            _tmem_load_8[t] = bt * (_tmem_load_9[t] - et * _tmem_load_8[t]);
                        }
                        uint32_t _tmem_load_8_bf16[16];
                        #pragma unroll
                        for (int _lp = 0; _lp < 16; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_8[_lp*2 + 0], _tmem_load_8[_lp*2+1 + 0]));
                            _tmem_load_8_bf16[_lp] = *(uint32_t*)&_bf2;
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x16.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(taddr + 256 + (unsigned int)(half * 16) + (unsigned int)lanes), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_8_bf16[0])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_8_bf16[1])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_8_bf16[2])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_8_bf16[3])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_8_bf16[4])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_8_bf16[5])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_8_bf16[6])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_8_bf16[7])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_8_bf16[8])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_8_bf16[9])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_8_bf16[10])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_8_bf16[11])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_8_bf16[12])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_8_bf16[13])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_8_bf16[14])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_8_bf16[15]))
                            : "memory");
                    }
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(c_r_addr);
                    }
                    float _tmem_load_10[32];
                    tmem_ld_x32(&_tmem_load_10[0], taddr + (unsigned int)lanes + 64);
                    float _tmem_load_11[32];
                    tmem_ld_x32(&_tmem_load_11[0], taddr + (unsigned int)lanes + 64 + 32);
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    #pragma unroll
                    for (int x_3 = 0; x_3 < 32; x_3++) {
                        _tmem_load_10[x_3] = _tmem_load_10[x_3] * decay;
                        _tmem_load_11[x_3] = _tmem_load_11[x_3] * decay;
                    }
                    tmem_st_x32_f32(taddr + (unsigned int)lanes + 64, _tmem_load_10);
                    tmem_st_x32_f32(taddr + (unsigned int)lanes + 64 + 32, _tmem_load_11);
                    mbarrier_wait(bar_v_addr, _phase_bar_v_0);
                    _phase_bar_v_0 ^= 1;
                    float _tmem_load_12[64];
                    tmem_ld_x32(&_tmem_load_12[0], taddr + 192 + (unsigned int)lanes);
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    tmem_ld_x32(&_tmem_load_12[32], taddr + 192 + (unsigned int)lanes + 32);
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    if (decay >= 1e-20f) {
                        uint32_t _tmem_load_12_bf16[32];
                        #pragma unroll
                        for (int _lp = 0; _lp < 32; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_12[_lp*2 + 0], _tmem_load_12[_lp*2+1 + 0]));
                            _tmem_load_12_bf16[_lp] = *(uint32_t*)&_bf2;
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x32.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
                            :: "r"(taddr + 288 + (unsigned int)lanes), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[0])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[1])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[2])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[3])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[4])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[5])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[6])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[7])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[8])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[9])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[10])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[11])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[12])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[13])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[14])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[15])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[16])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[17])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[18])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[19])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[20])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[21])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[22])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[23])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[24])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[25])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[26])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[27])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[28])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[29])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[30])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16[31]))
                            : "memory");
                    } else {
                        uint32_t _tmem_load_12_bf16_1[32];
                        #pragma unroll
                        for (int _lp = 0; _lp < 32; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_12[_lp*2 + 0], _tmem_load_12[_lp*2+1 + 0]));
                            _tmem_load_12_bf16_1[_lp] = *(uint32_t*)&_bf2;
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x32.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
                            :: "r"(taddr + 256 + (unsigned int)lanes), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[0])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[1])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[2])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[3])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[4])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[5])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[6])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[7])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[8])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[9])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[10])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[11])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[12])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[13])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[14])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[15])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[16])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[17])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[18])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[19])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[20])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[21])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[22])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[23])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[24])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[25])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[26])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[27])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[28])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[29])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[30])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_1[31]))
                            : "memory");
                        #pragma unroll
                        for (int t_1 = 0; t_1 < 64; t_1++) {
                            float ft = sf_all[fbase + 128 + t_1];
                            _tmem_load_12[t_1] = _tmem_load_12[t_1] * ft;
                        }
                        uint32_t _tmem_load_12_bf16_0[32];
                        #pragma unroll
                        for (int _lp = 0; _lp < 32; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_12[_lp*2 + 0], _tmem_load_12[_lp*2+1 + 0]));
                            _tmem_load_12_bf16_0[_lp] = *(uint32_t*)&_bf2;
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x32.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
                            :: "r"(taddr + 288 + (unsigned int)lanes), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[1])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[2])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[3])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[4])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[5])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[6])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[7])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[8])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[9])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[10])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[11])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[12])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[13])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[14])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[15])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[16])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[17])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[18])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[19])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[20])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[21])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[22])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[23])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[24])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[25])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[26])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[27])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[28])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[29])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[30])), "r"(*reinterpret_cast<const uint32_t*>(&_tmem_load_12_bf16_0[31]))
                            : "memory");
                    }
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(c_w_addr);
                    }
                    mbarrier_wait(bar_s_addr, _phase_bar_s_0);
                    _phase_bar_s_0 ^= 1;
                    st += 1;
                    if (st == 2) { st = 0; _phase_full ^= 1; }
                }
                if (j == nj - 1) {
                    #pragma unroll
                    for (int blk_1 = 0; blk_1 < 4; blk_1++) {
                        float _tmem_load_13[32];
                        tmem_ld_x32(&_tmem_load_13[0], taddr + (unsigned int)lanes + (unsigned int)(blk_1 * 32));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        #pragma unroll
                        for (int x_4 = 0; x_4 < 32; x_4++) {
                            final[state_base + (blk_1 * 32 + x_4) * 128] = _tmem_load_13[x_4];
                        }
                    }
                }
            }
        }
    // ---- Role: epi ----
    } else if (warp >= 4 && warp <= 7) {
        { // epi_main
            int h_1 = blockIdx.x;
            int lc_1 = 0;
            #pragma unroll 1
            for (int r_1 = 0; r_1 < 8; r_1++) {
                if (lc_1 == 0) {
                    int cand_1 = lcmin + r_1 * 32 + lane;
                    int total_1 = 0;
                    #pragma unroll 1
                    for (int s_2 = 0; s_2 < nseq; s_2++) {
                        int nch_1 = (cu[s_2 + 1] - cu[s_2] + 64 - 1) / 64;
                        int cnt_2 = (nch_1 + cand_1 - 1) / cand_1;
                        if (cnt_2 < 1) {
                            cnt_2 = 1;
                        }
                        total_1 += cnt_2;
                    }
                    unsigned int _vote_1 = __ballot_sync(0xFFFFFFFF, total_1 <= jmax);
                    if (_vote_1 != 0) {
                        int _ffs_1 = __ffs(_vote_1);
                        lc_1 = lcmin + r_1 * 32 + _ffs_1 - 1;
                    }
                }
            }
            if (lc_1 == 0) {
                lc_1 = 1048576;
            }
            int lc_0_1 = lc_1;
            int cslot_1 = blockIdx.y;
            int j_1 = -1;
            int lo_1 = 0;
            int hi_1 = 0;
            int tile0 = 0;
            #pragma unroll 1
            for (int s_3 = 0; s_3 < nseq; s_3++) {
                int a_1 = cu[s_3];
                int b_1 = cu[s_3 + 1];
                int cnt_3 = ((b_1 - a_1 + 64 - 1) / 64 + lc_0_1 - 1) / lc_0_1;
                if (cnt_3 < 1) {
                    cnt_3 = 1;
                }
                int cnt_0_1 = cnt_3;
                int base_1 = a_1 / 64 / lc_0_1 + s_3;
                if (cslot_1 >= base_1 && cslot_1 < base_1 + cnt_0_1) {
                    j_1 = cslot_1 - base_1;
                    lo_1 = a_1;
                    hi_1 = b_1;
                    tile0 = h_1 * slots + a_1 / 64 + s_3;
                }
            }
            asm volatile("griddepcontrol.wait;" ::: "memory");
            unsigned int _phase_full_1 = 0;
            unsigned int _phase_qk_full_0 = 0;
            unsigned int _phase_o_full_0 = 0;
            if (j_1 >= 0) {
                int c0 = j_1 * lc_0_1;
                int c1_1 = (hi_1 - lo_1 + 64 - 1) / 64;
                if (c1_1 > c0 + lc_0_1) {
                    c1_1 = c0 + lc_0_1;
                }
                int warp_in_wg_1 = warp % 4;
                int lanes_1 = warp_in_wg_1 * 32 << 16;
                int vrow_1 = warp_in_wg_1 * 32 + lane;
                int ew = warp_in_wg_1 * 64;
                unsigned int st_1 = 0;
                if (c1_1 > c0) {
                    mbarrier_wait(full_addr + (st_1) * 8, _phase_full_1);
                    mbarrier_wait(qk_full_addr, _phase_qk_full_0);
                    _phase_qk_full_0 ^= 1;
                    int lane_0 = lane;
                    int w = warp_in_wg_1;
                    float _tmem_load_0[32];
                    asm volatile(
                        "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[7])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[9])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[10])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[11])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[13])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[14])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[15])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[16])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[17])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[18])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[19])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[20])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[21])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[22])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[23])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[24])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[25])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[26])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[27])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[28])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[29])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[30])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[31]))
                        : "r"(taddr + 384 + (unsigned int)(w * 32 << 16))
                        : "memory");
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    se[ew + lane_0] = scale * sf_all[(st_1 * 67584 + 65536) / 4 + (unsigned int)lane_0];
                    se[ew + 32 + lane_0] = scale * sf_all[(st_1 * 67584 + 65536) / 4 + 32 + (unsigned int)lane_0];
                    int fq = lane_0 / 4;
                    int fc = 2 * (lane_0 % 4);
                    float gl = sf_all[(st_1 * 67584 + 65536) / 4 + 256 - 1];
                    float el = sf_all[(st_1 * 67584 + 65536) / 4 + 64 - 1];
                    #pragma unroll
                    for (int hi_2 = 0; hi_2 < 2; hi_2++) {
                        int tr = 16 * w + 8 * hi_2 + fq;
                        float gt = sf_all[(st_1 * 67584 + 65536) / 4 + 192 + (unsigned int)tr];
                        float vals[16];
                        if (el >= 1e-20f) {
                            float _expf_0 = __expf(gt - gl);
                            float qw = scale * _expf_0;
                            #pragma unroll
                            for (int nt = 0; nt < 8; nt++) {
                                #pragma unroll
                                for (int j_2 = 0; j_2 < 2; j_2++) {
                                    vals[2 * nt + j_2] = 0.0f;
                                    if (tr >= 8 * nt + fc + j_2) {
                                        vals[2 * nt + j_2] = qw * _tmem_load_0[nt * 4 + 2 * hi_2 + j_2];
                                    }
                                }
                            }
                        } else {
                            float _expf_1 = __expf(gt);
                            float qt = scale * _expf_1;
                            #pragma unroll
                            for (int nt_1 = 0; nt_1 < 8; nt_1++) {
                                #pragma unroll
                                for (int j_3 = 0; j_3 < 2; j_3++) {
                                    int s_4 = 8 * nt_1 + fc + j_3;
                                    vals[2 * nt_1 + j_3] = 0.0f;
                                    if (s_4 <= tr) {
                                        float gs = sf_all[(st_1 * 67584 + 65536) / 4 + 192 + (unsigned int)s_4];
                                        if (gl > -60.0f) {
                                            float _expf_2 = __expf(-gs);
                                            vals[2 * nt_1 + j_3] = qt * (_expf_2 * _tmem_load_0[nt_1 * 4 + 2 * hi_2 + j_3]);
                                        } else {
                                            float _expf_3 = __expf(gt - gs);
                                            vals[2 * nt_1 + j_3] = scale * _expf_3 * _tmem_load_0[nt_1 * 4 + 2 * hi_2 + j_3];
                                        }
                                    }
                                }
                            }
                        }
                        unsigned int packed[8];
                        #pragma unroll
                        for (int _lp = 0; _lp < 8; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals[_lp*2 + 0], vals[_lp*2+1 + 0]));
                            packed[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int nt_2 = 0; nt_2 < 8; nt_2++) {
                            asm volatile("st.shared.b32 [%0], %1;" :: "r"(smqk_addr + st_1 * 67584 + (unsigned int)(tr * 128) + (unsigned int)((nt_2 ^ fq) * 16) + (unsigned int)(lane_0 % 4 * 4)), "r"((packed[nt_2])));
                        }
                    }
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(mqk_full_addr + (st_1) * 8);
                    }
                    st_1 += 1;
                    if (st_1 == 2) { st_1 = 0; _phase_full_1 ^= 1; }
                }
                #pragma unroll 1
                for (int c_1 = c0; c_1 < c1_1; c_1++) {
                    mbarrier_wait(o_full_addr, _phase_o_full_0);
                    _phase_o_full_0 ^= 1;
                    float _tmem_load_1[64];
                    tmem_ld_x32(&_tmem_load_1[0], taddr + 320 + (unsigned int)lanes_1);
                    tmem_ld_x32(&_tmem_load_1[32], taddr + 320 + (unsigned int)lanes_1 + 32);
                    float _tmem_load_2[64];
                    tmem_ld_x32(&_tmem_load_2[0], taddr + 384 + (unsigned int)lanes_1);
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    tmem_ld_x32(&_tmem_load_2[32], taddr + 384 + (unsigned int)lanes_1 + 32);
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    if (elect_sync()) {
                        mbarrier_arrive(o_empty_addr);
                    }
                    int eb = se_addr + (unsigned int)(((c_1 - c0) % 2 * 4 * 64 + ew) * 4);
                    #pragma unroll
                    for (int t4 = 0; t4 < 16; t4++) {
                        float e4[4];
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&e4[0])), "=r"(*reinterpret_cast<uint32_t*>(&e4[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&e4[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&e4[(0) + 3]))
                            : "r"(eb + t4 * 16));
                        #pragma unroll
                        for (int i_1 = 0; i_1 < 4; i_1++) {
                            _tmem_load_1[4 * t4 + i_1] = e4[i_1] * _tmem_load_1[4 * t4 + i_1] + _tmem_load_2[4 * t4 + i_1];
                        }
                    }
                    if (hi_1 >= lo_1 + (c_1 + 1) * 64) {
                        int ow = (c_1 - c0) % 2 * 4 + warp_in_wg_1;
                        if (c_1 - c0 >= 2) {
                            asm volatile("cp.async.bulk.wait_group.read 1;");
                            __syncwarp();
                        }
                        #pragma unroll
                        for (int t_2 = 0; t_2 < 64; t_2++) {
                            so_all[(ow * 64 + t_2) * 32 + lane] = _tmem_load_1[t_2];
                        }
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        __syncwarp();
                        if (elect_sync()) {
                            tma_store_3d(((const void*)(_qla_tma_param_base + 384)), warp_in_wg_1 * 32, h_1, lo_1 + c_1 * 64, so_addr + (unsigned int)(ow * 4096));
                        }
                        asm volatile("cp.async.bulk.commit_group;");
                    } else {
                        #pragma unroll
                        for (int t_3 = 0; t_3 < 64; t_3++) {
                            int token = lo_1 + c_1 * 64 + t_3;
                            if (token < hi_1) {
                                out[(token * HV + h_1) * 128 + vrow_1] = _tmem_load_1[t_3];
                            }
                        }
                    }
                    if (c1_1 > c_1 + 1) {
                        mbarrier_wait(full_addr + (st_1) * 8, _phase_full_1);
                        mbarrier_wait(qk_full_addr, _phase_qk_full_0);
                        _phase_qk_full_0 ^= 1;
                        int lane_0_1 = lane;
                        int w_1 = warp_in_wg_1;
                        float _tmem_load_3[32];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[1])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[2])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[3])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[4])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[5])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[6])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[7])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[8])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[9])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[10])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[11])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[12])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[13])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[14])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[15])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[16])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[17])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[18])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[19])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[20])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[21])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[22])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[23])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[24])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[25])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[26])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[27])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[28])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[29])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[30])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[31]))
                            : "r"(taddr + 384 + (unsigned int)(w_1 * 32 << 16))
                            : "memory");
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        se[(c_1 + 1 - c0) % 2 * 4 * 64 + ew + lane_0_1] = scale * sf_all[(st_1 * 67584 + 65536) / 4 + (unsigned int)lane_0_1];
                        se[(c_1 + 1 - c0) % 2 * 4 * 64 + ew + 32 + lane_0_1] = scale * sf_all[(st_1 * 67584 + 65536) / 4 + 32 + (unsigned int)lane_0_1];
                        int fq_1 = lane_0_1 / 4;
                        int fc_1 = 2 * (lane_0_1 % 4);
                        float gl_1 = sf_all[(st_1 * 67584 + 65536) / 4 + 256 - 1];
                        float el_1 = sf_all[(st_1 * 67584 + 65536) / 4 + 64 - 1];
                        #pragma unroll
                        for (int hi_3 = 0; hi_3 < 2; hi_3++) {
                            int tr_1 = 16 * w_1 + 8 * hi_3 + fq_1;
                            float gt_1 = sf_all[(st_1 * 67584 + 65536) / 4 + 192 + (unsigned int)tr_1];
                            float vals_1[16];
                            if (el_1 >= 1e-20f) {
                                float _expf_4 = __expf(gt_1 - gl_1);
                                float qw_1 = scale * _expf_4;
                                #pragma unroll
                                for (int nt_3 = 0; nt_3 < 8; nt_3++) {
                                    #pragma unroll
                                    for (int j_4 = 0; j_4 < 2; j_4++) {
                                        vals_1[2 * nt_3 + j_4] = 0.0f;
                                        if (tr_1 >= 8 * nt_3 + fc_1 + j_4) {
                                            vals_1[2 * nt_3 + j_4] = qw_1 * _tmem_load_3[nt_3 * 4 + 2 * hi_3 + j_4];
                                        }
                                    }
                                }
                            } else {
                                float _expf_5 = __expf(gt_1);
                                float qt_1 = scale * _expf_5;
                                #pragma unroll
                                for (int nt_4 = 0; nt_4 < 8; nt_4++) {
                                    #pragma unroll
                                    for (int j_5 = 0; j_5 < 2; j_5++) {
                                        int s_5 = 8 * nt_4 + fc_1 + j_5;
                                        vals_1[2 * nt_4 + j_5] = 0.0f;
                                        if (s_5 <= tr_1) {
                                            float gs_1 = sf_all[(st_1 * 67584 + 65536) / 4 + 192 + (unsigned int)s_5];
                                            if (gl_1 > -60.0f) {
                                                float _expf_6 = __expf(-gs_1);
                                                vals_1[2 * nt_4 + j_5] = qt_1 * (_expf_6 * _tmem_load_3[nt_4 * 4 + 2 * hi_3 + j_5]);
                                            } else {
                                                float _expf_7 = __expf(gt_1 - gs_1);
                                                vals_1[2 * nt_4 + j_5] = scale * _expf_7 * _tmem_load_3[nt_4 * 4 + 2 * hi_3 + j_5];
                                            }
                                        }
                                    }
                                }
                            }
                            unsigned int packed_1[8];
                            #pragma unroll
                            for (int _lp = 0; _lp < 8; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 0], vals_1[_lp*2+1 + 0]));
                                packed_1[_lp] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int nt_5 = 0; nt_5 < 8; nt_5++) {
                                asm volatile("st.shared.b32 [%0], %1;" :: "r"(smqk_addr + st_1 * 67584 + (unsigned int)(tr_1 * 128) + (unsigned int)((nt_5 ^ fq_1) * 16) + (unsigned int)(lane_0_1 % 4 * 4)), "r"((packed_1[nt_5])));
                            }
                        }
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        __syncwarp();
                        if (elect_sync()) {
                            mbarrier_arrive(mqk_full_addr + (st_1) * 8);
                        }
                        st_1 += 1;
                        if (st_1 == 2) { st_1 = 0; _phase_full_1 ^= 1; }
                    }
                }
                asm volatile("cp.async.bulk.wait_group 0;");
            }
        }
    // ---- Role: load ----
    } else if (warp == 8) {
        { // load_main
            int h_2 = blockIdx.x;
            int lc_2 = 0;
            #pragma unroll 1
            for (int r_2 = 0; r_2 < 8; r_2++) {
                if (lc_2 == 0) {
                    int cand_2 = lcmin + r_2 * 32 + lane;
                    int total_2 = 0;
                    #pragma unroll 1
                    for (int s_6 = 0; s_6 < nseq; s_6++) {
                        int nch_2 = (cu[s_6 + 1] - cu[s_6] + 64 - 1) / 64;
                        int cnt_4 = (nch_2 + cand_2 - 1) / cand_2;
                        if (cnt_4 < 1) {
                            cnt_4 = 1;
                        }
                        total_2 += cnt_4;
                    }
                    unsigned int _vote_0 = __ballot_sync(0xFFFFFFFF, total_2 <= jmax);
                    if (_vote_0 != 0) {
                        int _ffs_0 = __ffs(_vote_0);
                        lc_2 = lcmin + r_2 * 32 + _ffs_0 - 1;
                    }
                }
            }
            if (lc_2 == 0) {
                lc_2 = 1048576;
            }
            int lc_0_2 = lc_2;
            int cslot_2 = blockIdx.y;
            int hk = h_2 / (HV / HQ);
            int j_6 = -1;
            int lo_2 = 0;
            int hi_4 = 0;
            int tile0_1 = 0;
            #pragma unroll 1
            for (int s_7 = 0; s_7 < nseq; s_7++) {
                int a_2 = cu[s_7];
                int b_2 = cu[s_7 + 1];
                int cnt_5 = ((b_2 - a_2 + 64 - 1) / 64 + lc_0_2 - 1) / lc_0_2;
                if (cnt_5 < 1) {
                    cnt_5 = 1;
                }
                int cnt_0_2 = cnt_5;
                int base_2 = a_2 / 64 / lc_0_2 + s_7;
                if (cslot_2 >= base_2 && cslot_2 < base_2 + cnt_0_2) {
                    j_6 = cslot_2 - base_2;
                    lo_2 = a_2;
                    hi_4 = b_2;
                    tile0_1 = h_2 * slots + a_2 / 64 + s_7;
                }
            }
            asm volatile("griddepcontrol.wait;" ::: "memory");
            unsigned int _phase_empty = 1;
            if (j_6 >= 0) {
                int c1_2 = (hi_4 - lo_2 + 64 - 1) / 64;
                if (c1_2 > j_6 * lc_0_2 + lc_0_2) {
                    c1_2 = j_6 * lc_0_2 + lc_0_2;
                }
                {
                    #pragma unroll 1
                    for (int cr = j_6 * lc_0_2 + lane; cr < c1_2; cr += 32) {
                        flags[tile0_1 + cr] = 0;
                    }
                }
                unsigned int st_2 = 0;
                #pragma unroll 1
                for (int c_2 = j_6 * lc_0_2; c_2 < c1_2; c_2++) {
                    mbarrier_wait(empty_addr + (st_2) * 8, _phase_empty);
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(full_addr + (st_2) * 8, 58368);
                        tma_4d_gmem2smem(sk_addr + st_2 * 67584, ((const void*)(_qla_tma_param_base + 128)), 0, lo_2 + c_2 * 64, hk, 0, full_addr + (st_2) * 8);
                        tma_4d_gmem2smem(sq_addr + st_2 * 67584, ((const void*)(_qla_tma_param_base + 0)), 0, lo_2 + c_2 * 64, hk, 0, full_addr + (st_2) * 8);
                        tma_4d_gmem2smem(sv_addr + st_2 * 67584, ((const void*)(_qla_tma_param_base + 256)), 0, lo_2 + c_2 * 64, h_2, 0, full_addr + (st_2) * 8);
                        cp_async_bulk_gmem2smem(sinv_addr + st_2 * 33792 * 2, reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(inv) + ((unsigned long long)((tile0_1 + c_2) * 4096) * (unsigned long long)2)), 8192, full_addr + (st_2) * 8);
                        cp_async_bulk_gmem2smem(sfac_addr + st_2 * 16896 * 4, reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(factors) + ((unsigned long long)((tile0_1 + c_2) * 256) * (unsigned long long)4)), 1024, full_addr + (st_2) * 8);
                    }
                    st_2 += 1;
                    if (st_2 == 2) { st_2 = 0; _phase_empty ^= 1; }
                }
            }
        }
    // ---- Role: mma ----
    } else if (warp == 9) {
        { // mma_main
            int h_3 = blockIdx.x;
            int lc_3 = 0;
            #pragma unroll 1
            for (int r_3 = 0; r_3 < 8; r_3++) {
                if (lc_3 == 0) {
                    int cand_3 = lcmin + r_3 * 32 + lane;
                    int total_3 = 0;
                    #pragma unroll 1
                    for (int s_8 = 0; s_8 < nseq; s_8++) {
                        int nch_3 = (cu[s_8 + 1] - cu[s_8] + 64 - 1) / 64;
                        int cnt_6 = (nch_3 + cand_3 - 1) / cand_3;
                        if (cnt_6 < 1) {
                            cnt_6 = 1;
                        }
                        total_3 += cnt_6;
                    }
                    unsigned int _vote_3 = __ballot_sync(0xFFFFFFFF, total_3 <= jmax);
                    if (_vote_3 != 0) {
                        int _ffs_3 = __ffs(_vote_3);
                        lc_3 = lcmin + r_3 * 32 + _ffs_3 - 1;
                    }
                }
            }
            if (lc_3 == 0) {
                lc_3 = 1048576;
            }
            int lc_0_3 = lc_3;
            int cslot_3 = blockIdx.y;
            int j_7 = -1;
            int lo_3 = 0;
            int hi_5 = 0;
            #pragma unroll 1
            for (int s_9 = 0; s_9 < nseq; s_9++) {
                int a_3 = cu[s_9];
                int b_3 = cu[s_9 + 1];
                int cnt_7 = ((b_3 - a_3 + 64 - 1) / 64 + lc_0_3 - 1) / lc_0_3;
                if (cnt_7 < 1) {
                    cnt_7 = 1;
                }
                int cnt_0_3 = cnt_7;
                int base_3 = a_3 / 64 / lc_0_3 + s_9;
                if (cslot_3 >= base_3 && cslot_3 < base_3 + cnt_0_3) {
                    j_7 = cslot_3 - base_3;
                    lo_3 = a_3;
                    hi_5 = b_3;
                }
            }
            asm volatile("griddepcontrol.wait;" ::: "memory");
            unsigned int _phase_c_id_0 = 0;
            unsigned int _phase_full_2 = 0;
            unsigned int _phase_c_sb_0 = 0;
            unsigned int _phase_o_empty_0 = 1;
            unsigned int _phase_c_r_0 = 0;
            unsigned int _phase_c_w_0 = 0;
            unsigned int _phase_mqk_full = 0;
            if (j_7 >= 0) {
                int c1_3 = (hi_5 - lo_3 + 64 - 1) / 64;
                if (c1_3 > j_7 * lc_0_3 + lc_0_3) {
                    c1_3 = j_7 * lc_0_3 + lc_0_3;
                }
                mbarrier_wait(c_id_addr, _phase_c_id_0);
                _phase_c_id_0 ^= 1;
                unsigned int st_3 = 0;
                #pragma unroll 1
                for (int c_3 = j_7 * lc_0_3; c_3 < c1_3; c_3++) {
                    mbarrier_wait(full_addr + (st_3) * 8, _phase_full_2);
                    int fbase_1 = (st_3 * 67584 + 65536) / 4;
                    float decay_1 = sf_all[fbase_1 + 64 - 1];
                    int _mma_a_lo_0 = make_warp_uniform(((((svt_addr) >> 4) & 0x3FFF) | 0x2000000) + (st_3) * 4224);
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
                    mbarrier_wait(c_sb_addr, _phase_c_sb_0);
                    _phase_c_sb_0 ^= 1;
                    int _mma_b_lo_1 = make_warp_uniform((((sk_addr) >> 4) & 0x3FFF) + (st_3) * 4224);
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
                    "add.u32 blo, blo, 506;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 32], db, id, p1;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 40], db, id, p1;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 48], db, id, p1;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 56], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_tm_u), "r"(_mma_b_lo_1), "r"(tmem_tm_sb), "r"(0));
                    elect_commit(bar_u_addr);
                    mbarrier_wait(o_empty_addr, _phase_o_empty_0);
                    _phase_o_empty_0 ^= 1;
                    int _mma_a_lo_2 = make_warp_uniform((((sq_addr) >> 4) & 0x3FFF) + (st_3) * 4224);
                    int _mma_b_lo_2 = make_warp_uniform((((sk_addr) >> 4) & 0x3FFF) + (st_3) * 4224);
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
                    "mov.b32 id, 68158608;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 506;\n\t"
                    "add.u32 blo, blo, 506;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(_mma_a_lo_2), "r"(_mma_b_lo_2), "r"(tmem_tm_qk), "r"(0));
                    elect_commit(qk_full_addr);
                    mbarrier_wait(c_r_addr, _phase_c_r_0);
                    _phase_c_r_0 ^= 1;
                    int _mma_b_lo_3 = make_warp_uniform((((sinv_addr) >> 4) & 0x3FFF) + (st_3) * 4224);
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
                    int _mma_b_lo_4 = make_warp_uniform((((sq_addr) >> 4) & 0x3FFF) + (st_3) * 4224);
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
                    "add.u32 blo, blo, 506;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 32], db, id, p1;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 40], db, id, p1;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 48], db, id, p1;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [%2 + 56], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_tm_o), "r"(_mma_b_lo_4), "r"(tmem_tm_sb), "r"(0));
                    mbarrier_wait(c_w_addr, _phase_c_w_0);
                    _phase_c_w_0 ^= 1;
                    int _mma_b_lo_5 = make_warp_uniform(((((skt_addr) >> 4) & 0x3FFF) | 0x2000000) + (st_3) * 4224);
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
                    "mov.b32 id, 136381584;\n\t"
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
                    :: "r"(tmem_tm_s), "r"(_mma_b_lo_5), "r"(tmem_tm_w), "r"(1));
                    elect_commit(bar_s_addr);
                    mbarrier_wait(mqk_full_addr + (st_3) * 8, _phase_mqk_full);
                    if (decay_1 >= 1e-20f) {
                        int _mma_b_lo_6 = make_warp_uniform((((smqk_addr) >> 4) & 0x3FFF) + (st_3) * 4224);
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
                    :: "r"(tmem_tm_p), "r"(_mma_b_lo_6), "r"(tmem_tm_w), "r"(0));
                    } else {
                        int _mma_b_lo_7 = make_warp_uniform((((smqk_addr) >> 4) & 0x3FFF) + (st_3) * 4224);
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
                    :: "r"(tmem_tm_p), "r"(_mma_b_lo_7), "r"(tmem_tm_r), "r"(0));
                    }
                    elect_commit(o_full_addr);
                    elect_commit(empty_addr + (st_3) * 8);
                    st_3 += 1;
                    if (st_3 == 2) { st_3 = 0; _phase_full_2 ^= 1; _phase_mqk_full ^= 1; }
                }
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
