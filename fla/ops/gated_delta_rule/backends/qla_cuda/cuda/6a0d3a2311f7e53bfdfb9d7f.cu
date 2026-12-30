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
#define SMEM_SA_OFF 0
#define SMEM_SA_STAGE_BYTES 16384
#define SMEM_SA_STRIDE 16384
#define SMEM_SL_OFF 0
#define SMEM_SL_STAGE_BYTES 17408
#define SMEM_SL_STRIDE 17408
#define SMEM_SX_OFF 0
#define SMEM_SX_STAGE_BYTES 17408
#define SMEM_SX_STRIDE 17408
#define SMEM_ST_OFF 17408
#define SMEM_ST_STAGE_BYTES 4608
#define SMEM_ST_STRIDE 4608
#define SMEM_SG_OFF 22016
#define SMEM_SG_STAGE_BYTES 1024
#define SMEM_SG_STRIDE 1024
#define SMEM_TOTAL 23040
#define THREADS 128
#define HQ 16
#define HV 64

#include <math_constants.h>

extern "C" {

__global__ __launch_bounds__(128, 5) void
kernel_gdn_prep_cp1(__nv_bfloat16* __restrict__ k, float* __restrict__ g, float* __restrict__ beta, int* __restrict__ cu, __nv_bfloat16* __restrict__ inv, float* __restrict__ factors, unsigned int* __restrict__ flags, unsigned int* __restrict__ done, int nseq, int slots, int lcmin, int jmax)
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
    __nv_bfloat16* sa = reinterpret_cast<__nv_bfloat16*>(smem_raw + 0);
    const int sa_addr = smem + 0;
    float* sl = reinterpret_cast<float*>(smem_raw + 0);
    const int sl_addr = smem + 0;
    float* sx = reinterpret_cast<float*>(smem_raw + 0);
    const int sx_addr = smem + 0;
    float* st = reinterpret_cast<float*>(smem_raw + 17408);
    const int st_addr = smem + 17408;
    float* sg = reinterpret_cast<float*>(smem_raw + 22016);
    const int sg_addr = smem + 22016;

    // === Task calls (dependency order) ===
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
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
    int na = 0;
    int nbl = 0;
    #pragma unroll 1
    for (int s_1 = 0; s_1 < nseq; s_1++) {
        int nch_1 = (cu[s_1 + 1] - cu[s_1] + 64 - 1) / 64;
        int cnt_1 = (nch_1 + lc_0 - 1) / lc_0;
        if (cnt_1 < 1) {
            cnt_1 = 1;
        }
        int cnt_0 = cnt_1;
        if (cnt_0 >= 1) {
            na += cnt_0 - 1;
            nbl += nch_1 - (cnt_0 - 1) * lc_0;
        }
    }
    int counts = na * 1048576 + nbl;
    int na_1 = counts >> 20;
    int total_1 = (lc_0 * na_1 + (counts & 1048575)) * HQ;
    int m = bid;
    if (m < total_1) {
        int seq = -1;
        int c = 0;
        int r_1 = m / HQ;
        if (r_1 < lc_0 * na_1) {
            int a = r_1 % na_1;
            int acc = 0;
            #pragma unroll 1
            for (int s_2 = 0; s_2 < nseq; s_2++) {
                int cnt_2 = ((cu[s_2 + 1] - cu[s_2] + 64 - 1) / 64 + lc_0 - 1) / lc_0;
                if (cnt_2 < 1) {
                    cnt_2 = 1;
                }
                int ca = cnt_2;
                if (ca >= 2 && a >= acc && a < acc + ca - 1) {
                    seq = s_2;
                    c = (a - acc) * lc_0 + r_1 / na_1;
                }
                if (ca >= 1) {
                    acc += ca - 1;
                }
            }
        } else {
            int rb = r_1 - lc_0 * na_1;
            #pragma unroll 1
            for (int s_3 = 0; s_3 < nseq; s_3++) {
                int nch_2 = (cu[s_3 + 1] - cu[s_3] + 64 - 1) / 64;
                int cnt_3 = (nch_2 + lc_0 - 1) / lc_0;
                if (cnt_3 < 1) {
                    cnt_3 = 1;
                }
                int cb = cnt_3;
                if (cb >= 1) {
                    int lb = nch_2 - (cb - 1) * lc_0;
                    if (seq < 0 && rb < lb) {
                        seq = s_3;
                        c = (cb - 1) * lc_0 + rb;
                    }
                    rb -= lb;
                }
            }
        }
        int packed = seq * 1048576 + c;
        if (packed >= 0) {
            int seq_0 = packed >> 20;
            int c_1 = packed & 1048575;
            int lo = cu[seq_0];
            int slot = lo / 64 + seq_0 + c_1;
            int lane_2 = tid % 32;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                int flat = i * 128 + tid;
                int row = flat / 16;
                int kc = flat % 16;
                int token = lo + c_1 * 64 + row;
                int swz = (kc % 8 * 16 ^ (row & 7) << 4);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(sa_addr + (unsigned int)(kc / 8 * 8192) + (unsigned int)(row * 128) + (unsigned int)swz), "l"(k + ((token * HQ + m % HQ) * 128 + kc * 8)), "r"((token < cu[seq_0 + 1]) ? 16 : 0));
            }
            asm volatile("cp.async.commit_group;");
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            int warp_1 = tid / 32;
            float acc_1[32];
            acc_1[0] = 0.0f;
            acc_1[1] = 0.0f;
            acc_1[2] = 0.0f;
            acc_1[3] = 0.0f;
            acc_1[4] = 0.0f;
            acc_1[5] = 0.0f;
            acc_1[6] = 0.0f;
            acc_1[7] = 0.0f;
            acc_1[8] = 0.0f;
            acc_1[9] = 0.0f;
            acc_1[10] = 0.0f;
            acc_1[11] = 0.0f;
            acc_1[12] = 0.0f;
            acc_1[13] = 0.0f;
            acc_1[14] = 0.0f;
            acc_1[15] = 0.0f;
            acc_1[16] = 0.0f;
            acc_1[17] = 0.0f;
            acc_1[18] = 0.0f;
            acc_1[19] = 0.0f;
            acc_1[20] = 0.0f;
            acc_1[21] = 0.0f;
            acc_1[22] = 0.0f;
            acc_1[23] = 0.0f;
            acc_1[24] = 0.0f;
            acc_1[25] = 0.0f;
            acc_1[26] = 0.0f;
            acc_1[27] = 0.0f;
            acc_1[28] = 0.0f;
            acc_1[29] = 0.0f;
            acc_1[30] = 0.0f;
            acc_1[31] = 0.0f;
            int arow = 16 * warp_1 + lane_2 % 8 + 8 * (lane_2 / 8 % 2);
            #pragma unroll
            for (int kk = 0; kk < 8; kk++) {
                unsigned int a0[4];
                int akc = 2 * kk + lane_2 / 16;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a0[0]), "=r"(a0[1]), "=r"(a0[2]), "=r"(a0[3])
                    : "r"(sa_addr + (unsigned int)(akc / 8 * 8192) + (unsigned int)(arow * 128) + (unsigned int)((akc % 8 ^ arow % 8) * 16))
                    : "memory");
                #pragma unroll
                for (int np = 0; np < 4; np++) {
                    if (warp_1 >= np) {
                        unsigned int bf[4];
                        int brow = 16 * np + lane_2 % 8 + 8 * (lane_2 / 16);
                        int bkc = 2 * kk + lane_2 / 8 % 2;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(bf[0]), "=r"(bf[1]), "=r"(bf[2]), "=r"(bf[3])
                            : "r"(sa_addr + (unsigned int)(bkc / 8 * 8192) + (unsigned int)(brow * 128) + (unsigned int)((bkc % 8 ^ brow % 8) * 16))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"((acc_1 + 2 * np * 4)[0]), "+f"((acc_1 + 2 * np * 4)[1]), "+f"((acc_1 + 2 * np * 4)[2]), "+f"((acc_1 + 2 * np * 4)[3])
                            : "r"(a0[0]), "r"(a0[1]), "r"(a0[2]), "r"(a0[3]), "r"(bf[0]), "r"(bf[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"((acc_1 + (2 * np + 1) * 4)[0]), "+f"((acc_1 + (2 * np + 1) * 4)[1]), "+f"((acc_1 + (2 * np + 1) * 4)[2]), "+f"((acc_1 + (2 * np + 1) * 4)[3])
                            : "r"(a0[0]), "r"(a0[1]), "r"(a0[2]), "r"(a0[3]), "r"(bf[2]), "r"(bf[(2) + 1]));
                    }
                }
            }
            int t = tid % 64;
            int fq = lane_2 / 4;
            int fc = 2 * (lane_2 % 4);
            #pragma unroll 1
            for (int head = 0; head < HV / HQ; head++) {
                int h = m % HQ * (HV / HQ) + head;
                int tile = h * slots + slot;
                float gv = 0.0f;
                float bv = 0.0f;
                if (tid < 64 && lo + c_1 * 64 + tid < cu[seq_0 + 1]) {
                    gv = g[(lo + c_1 * 64 + tid) * HV + h];
                    bv = beta[(lo + c_1 * 64 + tid) * HV + h];
                }
                #pragma unroll
                for (int step = 0; step < 5; step++) {
                    float _shfl_up_0 = __shfl_up_sync(0xFFFFFFFF, gv, 1 << step, 32);
                    if (lane_2 >= 1 << step) {
                        gv += _shfl_up_0;
                    }
                }
                if (tid < 32) {
                    sg[tid] = gv;
                }
                __syncthreads();
                if (tid >= 32 && tid < 64) {
                    gv += sg[31];
                    sg[tid] = gv;
                }
                if (tid < 64) {
                    float _expf_0 = __expf(-gv);
                    sg[64 + tid] = _expf_0;
                    float _expf_1 = __expf(gv);
                    sg[128 + tid] = bv * _expf_1;
                    sg[192 + tid] = bv;
                }
                __syncthreads();
                float gl = sg[63];
                float _expf_2 = __expf(gl);
                float el = _expf_2;
                if (gl > -60.0f) {
                    int tr0 = 16 * warp_1 + fq;
                    float at0 = sg[128 + tr0];
                    float at1 = sg[128 + tr0 + 8];
                    #pragma unroll
                    for (int nt = 0; nt < 8; nt++) {
                        #pragma unroll
                        for (int j = 0; j < 2; j++) {
                            int s_4 = 8 * nt + fc + j;
                            float es = sg[64 + s_4];
                            if (s_4 < tr0) {
                                sl[s_4 * 68 + tr0] = at0 * (es * acc_1[nt * 4 + j]);
                            }
                            if (s_4 < tr0 + 8) {
                                sl[s_4 * 68 + tr0 + 8] = at1 * (es * acc_1[nt * 4 + 2 + j]);
                            }
                        }
                    }
                }
                #pragma unroll
                for (int hi = 0; hi < 2; hi++) {
                    int tr = 16 * warp_1 + 8 * hi + fq;
                    if (gl <= -60.0f) {
                        float bt = sg[192 + tr];
                        float gt = sg[tr];
                        #pragma unroll
                        for (int nt_1 = 0; nt_1 < 8; nt_1++) {
                            #pragma unroll
                            for (int j_1 = 0; j_1 < 2; j_1++) {
                                int s_5 = 8 * nt_1 + fc + j_1;
                                if (s_5 < tr) {
                                    float _expf_3 = __expf(gt - sg[s_5]);
                                    sl[s_5 * 68 + tr] = bt * _expf_3 * acc_1[nt_1 * 4 + 2 * hi + j_1];
                                }
                            }
                        }
                    }
                }
                if (tid < 64) {
                    float _expf_4 = __expf(gv);
                    factors[tile * 256 + t] = _expf_4;
                    factors[tile * 256 + 64 + t] = bv;
                    float _expf_5 = __expf(gl - gv);
                    factors[tile * 256 + 128 + t] = _expf_5;
                    factors[tile * 256 + 192 + t] = gv;
                }
                __syncthreads();
                float x[16];
                if (tid < 64) {
                    int b = tid / 16;
                    int c_0 = tid % 16;
                    #pragma unroll
                    for (int r_2 = 0; r_2 < 16; r_2++) {
                        x[r_2] = 0.0f;
                        if (r_2 == c_0) {
                            x[r_2] = 1.0f;
                        }
                    }
                    #pragma unroll
                    for (int s_6 = 0; s_6 < 15; s_6++) {
                        #pragma unroll
                        for (int r_3 = s_6 + 1; r_3 < 16; r_3++) {
                            x[r_3] = x[r_3] - sl[(16 * b + s_6) * 68 + 16 * b + r_3] * x[s_6];
                        }
                    }
                }
                __syncthreads();
                if (tid < 64) {
                    #pragma unroll
                    for (int r_4 = 0; r_4 < 16; r_4++) {
                        sx[(16 * (tid / 16) + r_4) * 68 + tid] = x[r_4];
                    }
                }
                __syncthreads();
                int sg8 = lane_2 / 4;
                int sq4 = lane_2 % 4;
                int sp = warp_1 / 2;
                int sh = warp_1 % 2;
                int srb = 16 * (2 * sp + 1);
                int scb = 32 * sp;
                float sacc[4];
                sacc[0] = 0.0f;
                sacc[1] = 0.0f;
                sacc[2] = 0.0f;
                sacc[3] = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 2; ks++) {
                    if (sh <= ks) {
                        int sk0 = scb + 8 * ks + sq4;
                        float sla[4];
                        sla[0] = sl[sk0 * 68 + srb + sg8];
                        sla[1] = sl[sk0 * 68 + srb + sg8 + 8];
                        sla[2] = sl[(sk0 + 4) * 68 + srb + sg8];
                        sla[3] = sl[(sk0 + 4) * 68 + srb + sg8 + 8];
                        unsigned int slap[4];
                        #pragma unroll
                        for (int _lp = 0; _lp < 4; _lp++) {
                            asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(slap[_lp]) : "f"(sla[_lp + 0]));
                        }
                        float sxb[2];
                        sxb[0] = sx[sk0 * 68 + scb + 8 * sh + sg8];
                        sxb[1] = sx[(sk0 + 4) * 68 + scb + 8 * sh + sg8];
                        unsigned int sxbp[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(sxbp[_lp]) : "f"(sxb[_lp + 0]));
                        }
                        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3])
                            : "r"(slap[0]), "r"(slap[1]), "r"(slap[2]), "r"(slap[3]), "r"(sxbp[0]), "r"(sxbp[1]));
                    }
                }
                int stc = 8 * sh + 2 * sq4;
                st[(16 * sp + sg8) * 36 + stc] = sacc[0];
                st[(16 * sp + sg8) * 36 + stc + 1] = sacc[1];
                st[(16 * sp + sg8 + 8) * 36 + stc] = sacc[2];
                st[(16 * sp + sg8 + 8) * 36 + stc + 1] = sacc[3];
                __syncwarp();
                sacc[0] = 0.0f;
                sacc[1] = 0.0f;
                sacc[2] = 0.0f;
                sacc[3] = 0.0f;
                #pragma unroll
                for (int ks_1 = 0; ks_1 < 2; ks_1++) {
                    int sxk = srb + 8 * ks_1 + sq4;
                    float sxa[4];
                    sxa[0] = sx[(srb + sg8) * 68 + sxk];
                    sxa[1] = sx[(srb + sg8 + 8) * 68 + sxk];
                    sxa[2] = sx[(srb + sg8) * 68 + sxk + 4];
                    sxa[3] = sx[(srb + sg8 + 8) * 68 + sxk + 4];
                    unsigned int sxap[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(sxap[_lp]) : "f"(sxa[_lp + 0]));
                    }
                    float stb[2];
                    stb[0] = st[(16 * sp + 8 * ks_1 + sq4) * 36 + 8 * sh + sg8];
                    stb[1] = st[(16 * sp + 8 * ks_1 + sq4 + 4) * 36 + 8 * sh + sg8];
                    unsigned int stbp[2];
                    #pragma unroll
                    for (int _lp = 0; _lp < 2; _lp++) {
                        asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(stbp[_lp]) : "f"(stb[_lp + 0]));
                    }
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3])
                        : "r"(sxap[0]), "r"(sxap[1]), "r"(sxap[2]), "r"(sxap[3]), "r"(stbp[0]), "r"(stbp[1]));
                }
                int sxc = scb + 8 * sh + 2 * sq4;
                sx[(srb + sg8) * 68 + sxc] = -sacc[0];
                sx[(srb + sg8) * 68 + sxc + 1] = -sacc[1];
                sx[(srb + sg8 + 8) * 68 + sxc] = -sacc[2];
                sx[(srb + sg8 + 8) * 68 + sxc + 1] = -sacc[3];
                __syncthreads();
                int mg = lane_2 / 4;
                int mq = lane_2 % 4;
                int mt = warp_1 / 2;
                int nb = 2 * (warp_1 % 2);
                float tacc[8];
                tacc[0] = 0.0f;
                tacc[1] = 0.0f;
                tacc[2] = 0.0f;
                tacc[3] = 0.0f;
                tacc[4] = 0.0f;
                tacc[5] = 0.0f;
                tacc[6] = 0.0f;
                tacc[7] = 0.0f;
                #pragma unroll
                for (int ks_2 = 0; ks_2 < 4; ks_2++) {
                    int mk = 8 * ks_2 + mq;
                    int mr = 32 + 16 * mt + mg;
                    float la[4];
                    la[0] = sl[mk * 68 + mr];
                    la[1] = sl[mk * 68 + mr + 8];
                    la[2] = sl[(mk + 4) * 68 + mr];
                    la[3] = sl[(mk + 4) * 68 + mr + 8];
                    unsigned int lap[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(lap[_lp]) : "f"(la[_lp + 0]));
                    }
                    #pragma unroll
                    for (int j_2 = 0; j_2 < 2; j_2++) {
                        if (ks_2 >= nb + j_2) {
                            float xb[2];
                            int mn = 8 * (nb + j_2) + mg;
                            xb[0] = sx[mk * 68 + mn];
                            xb[1] = sx[(mk + 4) * 68 + mn];
                            if (mn > mk) {
                                xb[0] = 0.0f;
                            }
                            if (mn > mk + 4) {
                                xb[1] = 0.0f;
                            }
                            unsigned int xbp[2];
                            #pragma unroll
                            for (int _lp = 0; _lp < 2; _lp++) {
                                asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(xbp[_lp]) : "f"(xb[_lp + 0]));
                            }
                            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"((tacc + 4 * j_2)[0]), "+f"((tacc + 4 * j_2)[1]), "+f"((tacc + 4 * j_2)[2]), "+f"((tacc + 4 * j_2)[3])
                                : "r"(lap[0]), "r"(lap[1]), "r"(lap[2]), "r"(lap[3]), "r"(xbp[0]), "r"(xbp[1]));
                        }
                    }
                }
                #pragma unroll
                for (int j_3 = 0; j_3 < 2; j_3++) {
                    int tcol = 8 * (nb + j_3) + 2 * mq;
                    int trow = 16 * mt + mg;
                    st[trow * 36 + tcol] = tacc[4 * j_3];
                    st[trow * 36 + tcol + 1] = tacc[4 * j_3 + 1];
                    st[(trow + 8) * 36 + tcol] = tacc[4 * j_3 + 2];
                    st[(trow + 8) * 36 + tcol + 1] = tacc[4 * j_3 + 3];
                }
                __syncthreads();
                float xacc[8];
                xacc[0] = 0.0f;
                xacc[1] = 0.0f;
                xacc[2] = 0.0f;
                xacc[3] = 0.0f;
                xacc[4] = 0.0f;
                xacc[5] = 0.0f;
                xacc[6] = 0.0f;
                xacc[7] = 0.0f;
                #pragma unroll
                for (int ks_3 = 0; ks_3 < 4; ks_3++) {
                    if (ks_3 <= 2 * mt + 1) {
                        int xr = 16 * mt + mg;
                        int xk = 8 * ks_3 + mq;
                        float xa[4];
                        xa[0] = sx[(32 + xr) * 68 + 32 + xk];
                        xa[1] = sx[(40 + xr) * 68 + 32 + xk];
                        xa[2] = sx[(32 + xr) * 68 + 36 + xk];
                        xa[3] = sx[(40 + xr) * 68 + 36 + xk];
                        if (xk > xr) {
                            xa[0] = 0.0f;
                        }
                        if (xk > xr + 8) {
                            xa[1] = 0.0f;
                        }
                        if (xr < xk + 4) {
                            xa[2] = 0.0f;
                        }
                        if (xk + 4 > xr + 8) {
                            xa[3] = 0.0f;
                        }
                        unsigned int xap[4];
                        #pragma unroll
                        for (int _lp = 0; _lp < 4; _lp++) {
                            asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(xap[_lp]) : "f"(xa[_lp + 0]));
                        }
                        #pragma unroll
                        for (int j_4 = 0; j_4 < 2; j_4++) {
                            float tb[2];
                            int tn = 8 * (nb + j_4) + mg;
                            tb[0] = st[xk * 36 + tn];
                            tb[1] = st[(xk + 4) * 36 + tn];
                            unsigned int tbp[2];
                            #pragma unroll
                            for (int _lp = 0; _lp < 2; _lp++) {
                                asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(tbp[_lp]) : "f"(tb[_lp + 0]));
                            }
                            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"((xacc + 4 * j_4)[0]), "+f"((xacc + 4 * j_4)[1]), "+f"((xacc + 4 * j_4)[2]), "+f"((xacc + 4 * j_4)[3])
                                : "r"(xap[0]), "r"(xap[1]), "r"(xap[2]), "r"(xap[3]), "r"(tbp[0]), "r"(tbp[1]));
                        }
                    }
                }
                #pragma unroll
                for (int j_5 = 0; j_5 < 2; j_5++) {
                    int xcol = 8 * (nb + j_5) + 2 * mq;
                    int xrow = 32 + 16 * mt + mg;
                    sx[xrow * 68 + xcol] = -xacc[4 * j_5];
                    sx[xrow * 68 + xcol + 1] = -xacc[4 * j_5 + 1];
                    sx[(xrow + 8) * 68 + xcol] = -xacc[4 * j_5 + 2];
                    sx[(xrow + 8) * 68 + xcol + 1] = -xacc[4 * j_5 + 3];
                }
                __syncthreads();
                int orow = tid / 32 * 16 + tid % 16;
                float fo = 1.0f;
                if (el >= 1e-20f) {
                    float _expf_6 = __expf(gl - sg[orow]);
                    fo = _expf_6;
                }
                #pragma unroll
                for (int j_6 = 0; j_6 < 4; j_6++) {
                    int chunk = 2 * j_6 + tid % 32 / 16;
                    float vec[8];
                    if (j_6 <= tid / 32) {
                        #pragma unroll
                        for (int e = 0; e < 8; e++) {
                            vec[e] = sx[orow * 68 + chunk * 8 + e] * fo;
                        }
                    } else {
                        vec[0] = 0.0f;
                        vec[1] = 0.0f;
                        vec[2] = 0.0f;
                        vec[3] = 0.0f;
                        vec[4] = 0.0f;
                        vec[5] = 0.0f;
                        vec[6] = 0.0f;
                        vec[7] = 0.0f;
                    }
                    {
                        __nv_bfloat162 _pk[4];
                        _pk[0] = __floats2bfloat162_rn(vec[0 + 0], vec[0 + 1]);
                        _pk[1] = __floats2bfloat162_rn(vec[0 + 2], vec[0 + 3]);
                        _pk[2] = __floats2bfloat162_rn(vec[0 + 4], vec[0 + 5]);
                        _pk[3] = __floats2bfloat162_rn(vec[0 + 6], vec[0 + 7]);
                        *reinterpret_cast<uint4*>(&((__nv_bfloat16*)(inv + (tile * 4096 + orow * 64 + (chunk ^ orow % 8) * 8)))[0]) = *reinterpret_cast<uint4*>(&_pk[0]);
                    }
                }
                __syncthreads();
            }
            if (tid < HV / HQ) {
                __threadfence();
                atomicAdd(reinterpret_cast<unsigned int*>(flags) + ((m % HQ * (HV / HQ) + tid) * slots + slot), 1u);
            }
        }
    }
    if (tid == 0) {
        unsigned int _atomic_old_0 = atomicAdd(&done[0], 1);
        if (_atomic_old_0 == (unsigned int)(num_bids - 1)) {
            done[0] = 0;
            asm volatile("griddepcontrol.wait;" ::: "memory");
        }
    }
}

} // extern "C"
