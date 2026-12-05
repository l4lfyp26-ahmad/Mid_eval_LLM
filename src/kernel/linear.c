#include "../../include/kernel/linear.h"
#include "../../include/backend.h"
#include "../../include/backend.h"
#include "../../include/llm/tensor.h"
#include "../../include/llm/precision.h"
#include "../../include/kernel/quant.h"
#include <stddef.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define HAVE_X86_INTRINSICS 1
#else
#define HAVE_X86_INTRINSICS 0
#endif

void linear_set_avx2_row_limit(size_t limit){engine_execution_context_current()->linear_avx2_row_limit=limit;}
void linear_set_use_portable(int enabled){engine_execution_context_current()->linear_use_portable=enabled!=0;}

void linear_blis(const float *x,const float *w,const float *b,float *y,
                 size_t rows,size_t in_dim,size_t out_dim) {
    if(!x||!w||!y||!rows||!in_dim||!out_dim)return;
    const float one=1.f,zero=0.f;
    engine_sgemm(BLIS_NO_TRANSPOSE,BLIS_NO_TRANSPOSE,(dim_t)rows,(dim_t)out_dim,(dim_t)in_dim,
              &one,x,(inc_t)in_dim,1,w,(inc_t)out_dim,1,&zero,y,(inc_t)out_dim,1);
    if(b)for(size_t r=0;r<rows;r++)for(size_t o=0;o<out_dim;o++)y[r*out_dim+o]+=b[o];
}

void linear_portable(const float *x,const float *w,const float *b,float *y,
                     size_t rows,size_t in_dim,size_t out_dim) {
    if(!x||!w||!y||!rows||!in_dim||!out_dim)return;
    const float one=1.f,zero=0.f;
    engine_sgemm_portable(BLIS_NO_TRANSPOSE,BLIS_NO_TRANSPOSE,(dim_t)rows,(dim_t)out_dim,(dim_t)in_dim,
                          &one,x,(inc_t)in_dim,1,w,(inc_t)out_dim,1,&zero,y,(inc_t)out_dim,1);
    if(b)for(size_t r=0;r<rows;r++)for(size_t o=0;o<out_dim;o++)y[r*out_dim+o]+=b[o];
}

#if HAVE_X86_INTRINSICS
__attribute__((target("avx2,fma")))
static void linear_avx2_impl(const float*x,const float*w,const float*b,float*y,
                             size_t rows,size_t in_dim,size_t out_dim) {
    for(size_t r=0;r<rows;r++){
        const float *xr=x+r*in_dim;float *yr=y+r*out_dim;size_t o=0;
        for(;o+8<=out_dim;o+=8){
            __m256 a0=_mm256_setzero_ps(),a1=a0,a2=a0,a3=a0;size_t i=0;
            for(;i+4<=in_dim;i+=4){
                a0=_mm256_fmadd_ps(_mm256_set1_ps(xr[i]),_mm256_loadu_ps(w+i*out_dim+o),a0);
                a1=_mm256_fmadd_ps(_mm256_set1_ps(xr[i+1]),_mm256_loadu_ps(w+(i+1)*out_dim+o),a1);
                a2=_mm256_fmadd_ps(_mm256_set1_ps(xr[i+2]),_mm256_loadu_ps(w+(i+2)*out_dim+o),a2);
                a3=_mm256_fmadd_ps(_mm256_set1_ps(xr[i+3]),_mm256_loadu_ps(w+(i+3)*out_dim+o),a3);
            }
            __m256 sum=_mm256_add_ps(_mm256_add_ps(a0,a1),_mm256_add_ps(a2,a3));
            for(;i<in_dim;i++)sum=_mm256_fmadd_ps(_mm256_set1_ps(xr[i]),_mm256_loadu_ps(w+i*out_dim+o),sum);
            if(b)sum=_mm256_add_ps(sum,_mm256_loadu_ps(b+o));
            _mm256_storeu_ps(yr+o,sum);
        }
        for(;o<out_dim;o++){
            float sum=b?b[o]:0.f;
            for(size_t i=0;i<in_dim;i++)sum+=xr[i]*w[i*out_dim+o];
            yr[o]=sum;
        }
    }
}
#endif

static int avx2_available(void) {
#if HAVE_X86_INTRINSICS && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();return __builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma");
#else
    return 0;
#endif
}

static int fp16_avx2_available(void) {
#if HAVE_X86_INTRINSICS && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c");
#else
    return 0;
#endif
}

#if HAVE_X86_INTRINSICS
__attribute__((target("avx2,fma,f16c")))
static void linear_f16_avx2_impl(const float *x, const uint16_t *w,
                                 const Tensor *bias, float *y, size_t rows,
                                 size_t in_dim, size_t out_dim)
{
    for (size_t r = 0; r < rows; ++r) {
        const float *xr = x + r * in_dim;
        float *yr = y + r * out_dim;
        size_t o = 0;
        for (; o + 8 <= out_dim; o += 8) {
            __m256 accum = _mm256_setzero_ps();
            for (size_t i = 0; i < in_dim; ++i) {
                /* Eight FP16 values become eight FP32 lanes in registers. */
                __m128i packed = _mm_loadu_si128(
                    (const __m128i *)(const void *)(w + i * out_dim + o));
                __m256 weights = _mm256_cvtph_ps(packed);
                accum = _mm256_fmadd_ps(_mm256_set1_ps(xr[i]), weights, accum);
            }
            if (bias) {
                __m256 bv;
                if (bias->dtype == LLM_DTYPE_F16) {
                    __m128i packed = _mm_loadu_si128(
                        (const __m128i *)(const void *)((const uint16_t *)bias->storage + o));
                    bv = _mm256_cvtph_ps(packed);
                } else {
                    bv = _mm256_loadu_ps(bias->data + o);
                }
                accum = _mm256_add_ps(accum, bv);
            }
            _mm256_storeu_ps(yr + o, accum);
        }
        for (; o < out_dim; ++o) {
            float sum = bias ? tensor_value_f32(bias, o) : 0.f;
            for (size_t i = 0; i < in_dim; ++i)
                sum = fmaf(xr[i], llm_fp16_to_float((uint16_t)w[i * out_dim + o]), sum);
            yr[o] = sum;
        }
    }
}
#endif

void linear_tensor_portable(const float *x, const Tensor *weight,
                            const Tensor *bias, float *y, size_t rows,
                            size_t in_dim, size_t out_dim)
{
    if (!x || !weight || !y || !rows || !in_dim || !out_dim ||
        in_dim > SIZE_MAX / out_dim || rows > SIZE_MAX / out_dim ||
        rows > SIZE_MAX / in_dim)
        return;
    for (size_t r = 0; r < rows; ++r)
        for (size_t o = 0; o < out_dim; ++o) {
            float sum = bias ? tensor_value_f32(bias, o) : 0.f;
            for (size_t i = 0; i < in_dim; ++i)
                sum += x[r * in_dim + i] * tensor_value_f32(weight, i * out_dim + o);
            y[r * out_dim + o] = sum;
        }
}
void linear_avx2(const float*x,const float*w,const float*b,float*y,
                 size_t rows,size_t in_dim,size_t out_dim) {
    if(!x||!w||!y||!rows||!in_dim||!out_dim)return;
#if HAVE_X86_INTRINSICS
    if(avx2_available()){linear_avx2_impl(x,w,b,y,rows,in_dim,out_dim);return;}
#endif
    linear_blis(x,w,b,y,rows,in_dim,out_dim);
}
void linear(const float*x,const float*w,const float*b,float*y,
            size_t rows,size_t in_dim,size_t out_dim) {
    EngineExecutionContext *context=engine_execution_context_current();
    if(context->linear_avx2_row_limit&&rows<=context->linear_avx2_row_limit)linear_avx2(x,w,b,y,rows,in_dim,out_dim);
    else if(context->linear_use_portable)linear_portable(x,w,b,y,rows,in_dim,out_dim);
    else linear_blis(x,w,b,y,rows,in_dim,out_dim);
}

static int quant_linear(const float *x, const Tensor *w, float *y,
                        size_t rows, size_t in_dim, size_t out_dim);

/* Adds a bias row to every output row. F32 biases are read directly because
   the per-element accessor was slow. */
static int add_bias(float *y, const Tensor *bias, size_t rows, size_t out_dim)
{
    if (!bias) return 0;
    if (bias->element_count < out_dim) return -1;
    const float *b = bias->data ? bias->data :
        (bias->dtype == LLM_DTYPE_F32 || bias->dtype == LLM_DTYPE_UNSPECIFIED) ? (const float *)bias->storage : NULL;
    for (size_t r = 0; r < rows; ++r) {
        float *yr = y + r * out_dim;
        if (b) for (size_t o = 0; o < out_dim; ++o) yr[o] += b[o];
        else for (size_t o = 0; o < out_dim; ++o) yr[o] += tensor_value_f32(bias, o);
    }
    return 0;
}

int linear_tensor(const float *x, const Tensor *weight, const Tensor *bias,
                  float *y, size_t rows, size_t in_dim, size_t out_dim)
{
    if (!x || !weight || !y || !rows || !in_dim || !out_dim ||
        in_dim > SIZE_MAX / out_dim)
        return -1;
    if (weight->dtype == LLM_DTYPE_GGML_QUANT) {
        /* Native quantized path: blocks are unpacked inside the dot product. */
        if (quant_linear(x, weight, y, rows, in_dim, out_dim)) return -1;
        return add_bias(y, bias, rows, out_dim);
    }
    const int weight_f32 = weight->dtype == LLM_DTYPE_F32 ||
                           weight->dtype == LLM_DTYPE_UNSPECIFIED;
    const int bias_f32 = !bias || bias->dtype == LLM_DTYPE_F32 ||
                         bias->dtype == LLM_DTYPE_UNSPECIFIED;
    if ((!weight_f32 && weight->dtype != LLM_DTYPE_F16) ||
        (bias && !bias_f32 && bias->dtype != LLM_DTYPE_F16))
        return -1;
    if (rows > SIZE_MAX / in_dim ||
        (weight->element_count && weight->element_count < in_dim * out_dim) ||
        (bias && bias->element_count && bias->element_count < out_dim))
        return -1;
    if (weight_f32 && bias_f32 && weight->data && (!bias || bias->data)) {
        linear(x, weight->data, bias ? bias->data : NULL, y, rows, in_dim, out_dim);
        return 0;
    }
    if (weight->element_count < in_dim * out_dim ||
        (bias && bias->element_count < out_dim))
        return -1;
    if (!weight->storage || (bias && !bias->storage && !bias->data)) return -1;
    if (weight->dtype == LLM_DTYPE_F16 &&
        (in_dim * out_dim > SIZE_MAX / sizeof(uint16_t) ||
         weight->nbytes < in_dim * out_dim * sizeof(uint16_t))) return -1;
    if (bias && bias->dtype == LLM_DTYPE_F16 &&
        (out_dim > SIZE_MAX / sizeof(uint16_t) ||
         bias->nbytes < out_dim * sizeof(uint16_t))) return -1;
#if HAVE_X86_INTRINSICS
    if (weight->dtype == LLM_DTYPE_F16 && weight->storage && fp16_avx2_available() &&
        out_dim >= 8 && (!bias || bias->dtype == LLM_DTYPE_F16 || bias->data)) {
        linear_f16_avx2_impl(x, (const uint16_t *)weight->storage, bias, y,
                             rows, in_dim, out_dim);
        return 0;
    }
#endif
    linear_tensor_portable(x, weight, bias, y, rows, in_dim, out_dim);
    return 0;
}

#if HAVE_X86_INTRINSICS
/* Each output is a dot product with one contiguous FP16 weight row. */
__attribute__((target("avx2,fma,f16c")))
static void linear_rows_f16_avx2_impl(const float *x, const uint16_t *w, float *y,
                                      size_t rows, size_t in_dim, size_t out_dim)
{
    for (size_t r = 0; r < rows; ++r) {
        const float *xr = x + r * in_dim;
        for (size_t o = 0; o < out_dim; ++o) {
            const uint16_t *wr = w + o * in_dim;
            __m256 a0 = _mm256_setzero_ps(), a1 = a0;
            size_t i = 0;
            for (; i + 16 <= in_dim; i += 16) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(xr + i),
                    _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(wr + i))), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(xr + i + 8),
                    _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(wr + i + 8))), a1);
            }
            float lanes[8];
            _mm256_storeu_ps(lanes, _mm256_add_ps(a0, a1));
            float sum = 0.f;
            for (int l = 0; l < 8; ++l) sum += lanes[l];
            for (; i < in_dim; ++i) sum = fmaf(xr[i], llm_fp16_to_float(wr[i]), sum);
            y[r * out_dim + o] = sum;
        }
    }
}
#endif

/* Tile height (weight rows) for the prefill dequantize + GEMM path. */
#define QUANT_GEMM_TILE 64

static pthread_once_t quant_policy_once = PTHREAD_ONCE_INIT;
static uint32_t quant_forced_threads;   /* LLM_QUANT_THREADS, 0 when unset */
static uint32_t quant_default_threads;  /* effective physical cores */

static void quant_policy_init(void)
{
    EngineCpuTopology t;
    engine_get_cpu_topology(&t);
    /* The pool never uses more threads than the process may run at once. */
    quant_set_thread_limit(t.effective_logical ? t.effective_logical : 1);
    quant_default_threads = t.effective_physical ? t.effective_physical : 1;
    const char *env = getenv("LLM_QUANT_THREADS");
    if (env && *env) {
        char *end = NULL;
        unsigned long v = strtoul(env, &end, 10);
        if (end && !*end && v >= 1)
            quant_forced_threads = v > t.effective_logical ? t.effective_logical : (uint32_t)v;
    }
}

uint32_t quant_threads_for(const EngineExecutionContext *c, uint64_t weights)
{
    pthread_once(&quant_policy_once, quant_policy_init);
    if (quant_forced_threads) return quant_forced_threads;
    if (!c || !c->quant_class_count) return quant_default_threads;
    /* Nearest tuned size class on a log scale. */
    double best = 1e300, lw = log((double)(weights ? weights : 1));
    uint32_t threads = quant_default_threads;
    for (uint32_t i = 0; i < c->quant_class_count && i < 4; ++i) {
        double d = fabs(lw - log((double)c->quant_class_size[i]));
        if (d < best) { best = d; threads = c->quant_class_threads[i]; }
    }
    return threads ? threads : 1;
}

/* ---- parallel tiled prefill ------------------------------------------- */

typedef struct {
    const Tensor *w;
    const float *x;
    float *y;
    size_t rows, in, out, tile;
    EngineExecutionContext *ctx;   /* caller's choices, bound in each worker */
    atomic_int failed;
} TiledGemm;

/* Per-thread scratch tile, reused across calls. */
static _Thread_local float *tile_scratch;
static _Thread_local size_t tile_scratch_floats;

/* Tile height: QUANT_GEMM_TILE, the tuned value, or LLM_QUANT_TILE (tests). */
static size_t quant_tile_rows(const EngineExecutionContext *ctx, size_t in_dim)
{
    static long env_tile = -1;
    if (env_tile < 0) {
        const char *v = getenv("LLM_QUANT_TILE");
        env_tile = v && *v ? strtol(v, NULL, 10) : 0;
    }
    if (env_tile > 0) return (size_t)env_tile;
    if (ctx && ctx->quant_gemm_tile) return ctx->quant_gemm_tile;
    /* Default: the largest multiple of 8 rows whose FP32 tile fits in one
       core's L2, clamped to [8, 64]. */
    static size_t l2_bytes = (size_t)-1;
    if (l2_bytes == (size_t)-1) {
        EngineHardwareInfo hw;
        engine_get_hardware_info(&hw);
        l2_bytes = 0;
        for (uint32_t i = 0; i < hw.cache_count; ++i)
            if (hw.caches[i].level == 2 && strcmp(hw.caches[i].type, "Instruction"))
                l2_bytes = (size_t)hw.caches[i].size_bytes;
    }
    if (!l2_bytes || !in_dim) return QUANT_GEMM_TILE;
    size_t rows = l2_bytes / (in_dim * sizeof(float)) / 8 * 8;
    return rows < 8 ? 8 : rows > QUANT_GEMM_TILE ? QUANT_GEMM_TILE : rows;
}

static void tiled_gemm_range(void *arg, size_t begin, size_t end)
{
    TiledGemm *g = arg;
    const size_t need = g->tile * g->in;
    if (need > tile_scratch_floats) {
        float *grown = realloc(tile_scratch, need * sizeof(float));
        if (!grown) { atomic_store(&g->failed, 1); return; }
        tile_scratch = grown;
        tile_scratch_floats = need;
    }
    EngineExecutionScope scope;
    engine_execution_context_bind(g->ctx, &scope);
    const float one = 1.f, zero = 0.f;
    for (size_t t = begin; t < end && !atomic_load(&g->failed); ++t) {
        const size_t o0 = t * g->tile;
        const size_t n = g->out - o0 < g->tile ? g->out - o0 : g->tile;
        if (quant_dequantize_rows(g->w->quant_type, g->w->storage, (size_t)g->w->row_bytes,
                                  g->in, o0, n, tile_scratch)) {
            atomic_store(&g->failed, 1);
            break;
        }
        engine_sgemm_with_threads(BLIS_NO_TRANSPOSE, BLIS_TRANSPOSE, (dim_t)g->rows, (dim_t)n,
                                  (dim_t)g->in, &one, g->x, (inc_t)g->in, 1, tile_scratch,
                                  (inc_t)g->in, 1, &zero, g->y + o0, (inc_t)g->out, 1, 1);
    }
    engine_execution_context_restore(&scope);
}

/* Quantized weights are stored by output row, so both functions reduce to
   the same row-dot code. */
static int quant_linear(const float *x, const Tensor *w, float *y,
                        size_t rows, size_t in_dim, size_t out_dim)
{
    if (!w->storage || !w->row_bytes || w->element_count != (uint64_t)in_dim * out_dim ||
        w->row_bytes * out_dim > w->nbytes)
        return -1;
    const EngineExecutionContext *ctx = engine_execution_context_current();
    const int simd = !ctx->quant_use_portable;
    if (!ctx->quant_gemm_min_rows || rows < ctx->quant_gemm_min_rows ||
        in_dim > SIZE_MAX / sizeof(float) / QUANT_GEMM_TILE)
        return quant_matmul_threads(w->quant_type, w->storage, (size_t)w->row_bytes, x, y, rows,
                                    in_dim, out_dim, simd,
                                    quant_threads_for(ctx, (uint64_t)in_dim * out_dim));
    /* Prefill: each pool thread dequantizes a tile of output rows into its own
       buffer and runs a single-threaded GEMM on it while it is in cache. The
       full matrix is never expanded and no BLIS team runs inside the pool. */
    TiledGemm job = { w, x, y, rows, in_dim, out_dim, quant_tile_rows(ctx, in_dim),
                      (EngineExecutionContext *)ctx, 0 };  /* only read by the workers */
    const size_t tiles = (out_dim + job.tile - 1) / job.tile;
    quant_parallel_for(tiles, tiled_gemm_range, &job, quant_threads_for(ctx, (uint64_t)in_dim * out_dim));
    if (atomic_load(&job.failed))
        return quant_matmul_threads(w->quant_type, w->storage, (size_t)w->row_bytes, x, y, rows,
                                    in_dim, out_dim, simd,
                                    quant_threads_for(ctx, (uint64_t)in_dim * out_dim));
    return 0;
}

int linear_tensor_rows(const float *x, const Tensor *weight, float *y,
                       size_t rows, size_t in_dim, size_t out_dim)
{
    if (weight && weight->dtype == LLM_DTYPE_GGML_QUANT)
        return x && y && rows && in_dim && out_dim ? quant_linear(x, weight, y, rows, in_dim, out_dim) : -1;
    if (!x || !weight || !y || !rows || !in_dim || !out_dim ||
        in_dim > SIZE_MAX / out_dim || rows > SIZE_MAX / out_dim ||
        weight->element_count < in_dim * out_dim)
        return -1;
    const int weight_f32 = weight->dtype == LLM_DTYPE_F32 ||
                           weight->dtype == LLM_DTYPE_UNSPECIFIED;
    if (weight_f32) {
        const float *w = weight->data ? weight->data : (const float *)weight->storage;
        if (!w) return -1;
        const float one = 1.f, zero = 0.f;
        EngineExecutionContext *context = engine_execution_context_current();
        if (context->linear_use_portable)
            engine_sgemm_portable(BLIS_NO_TRANSPOSE, BLIS_TRANSPOSE, (dim_t)rows, (dim_t)out_dim,
                                  (dim_t)in_dim, &one, x, (inc_t)in_dim, 1, w, (inc_t)in_dim, 1,
                                  &zero, y, (inc_t)out_dim, 1);
        else
            engine_sgemm(BLIS_NO_TRANSPOSE, BLIS_TRANSPOSE, (dim_t)rows, (dim_t)out_dim,
                         (dim_t)in_dim, &one, x, (inc_t)in_dim, 1, w, (inc_t)in_dim, 1,
                         &zero, y, (inc_t)out_dim, 1);
        return 0;
    }
    if (weight->dtype != LLM_DTYPE_F16 || !weight->storage ||
        in_dim * out_dim > SIZE_MAX / sizeof(uint16_t) ||
        weight->nbytes < in_dim * out_dim * sizeof(uint16_t))
        return -1;
    const uint16_t *w = (const uint16_t *)weight->storage;
#if HAVE_X86_INTRINSICS
    if (fp16_avx2_available()) {
        linear_rows_f16_avx2_impl(x, w, y, rows, in_dim, out_dim);
        return 0;
    }
#endif
    for (size_t r = 0; r < rows; ++r)
        for (size_t o = 0; o < out_dim; ++o) {
            float sum = 0.f;
            for (size_t i = 0; i < in_dim; ++i)
                sum += x[r * in_dim + i] * llm_fp16_to_float(w[o * in_dim + i]);
            y[r * out_dim + o] = sum;
        }
    return 0;
}

int linear_tensor_multi(const float *x, size_t rows, size_t in_dim, size_t n,
                        const Tensor *const *weights, const Tensor *const *biases,
                        float *const *ys, const size_t *outs)
{
    if (!x || !weights || !ys || !outs || !n) return -1;
    const EngineExecutionContext *ctx = engine_execution_context_current();
    /* One dispatch for all matrices, only for quantized weights on the direct
       path. */
    int batch = n >= 2 && n <= 4 && (!ctx->quant_gemm_min_rows || rows < ctx->quant_gemm_min_rows);
    uint32_t types[4];
    const void *ws[4];
    size_t rbs[4], total = 0;
    for (size_t i = 0; batch && i < n; ++i) {
        const Tensor *w = weights[i];
        if (!w || w->dtype != LLM_DTYPE_GGML_QUANT || !w->storage || !w->row_bytes || !outs[i] ||
            w->element_count != (uint64_t)in_dim * outs[i] || w->row_bytes * outs[i] > w->nbytes) {
            batch = 0;
            break;
        }
        types[i] = w->quant_type; ws[i] = w->storage; rbs[i] = (size_t)w->row_bytes; total += outs[i];
    }
    if (!batch) {
        for (size_t i = 0; i < n; ++i)
            if (linear_tensor(x, weights[i], biases ? biases[i] : NULL, ys[i], rows, in_dim, outs[i]))
                return -1;
        return 0;
    }
    if (quant_matmul_multi(n, types, ws, rbs, outs, ys, x, rows, in_dim, !ctx->quant_use_portable,
                           quant_threads_for(ctx, (uint64_t)in_dim * total)))
        return -1;
    for (size_t i = 0; i < n; ++i)
        if (add_bias(ys[i], biases ? biases[i] : NULL, rows, outs[i])) return -1;
    return 0;
}
