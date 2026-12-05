#include "../../include/kernel/attention.h"
#include "../../include/kernel/softmax.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define HAVE_X86_INTRINSICS 1
#else
#define HAVE_X86_INTRINSICS 0
#endif

#include "../../include/backend.h"
#include "../../include/kernel/quant.h"
#include <stdatomic.h>

void attention_set_avx2_seq_limit(size_t limit){engine_execution_context_current()->attention_avx2_seq_limit=limit;}
void attention_set_use_portable(int enabled){engine_execution_context_current()->attention_use_portable=enabled!=0;}

/* Causal self-attention for one head. row_stride is the distance between
   token rows; cs is the channel stride. */
typedef void (*AttentionGemm)(int,int,dim_t,dim_t,dim_t,const float*,const float*,inc_t,inc_t,
                              const float*,inc_t,inc_t,const float*,float*,inc_t,inc_t);

static void attention_gemm_impl(const float *q, const float *k, const float *v, float *out,
                                float *temp, size_t seq_len, size_t head_dim,
                                inc_t rs, inc_t cs, AttentionGemm gemm)
{
    if (seq_len == 0 || head_dim == 0 || rs == 0 ||
        q == NULL || k == NULL || v == NULL || out == NULL || temp == NULL)
        return;

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const float scale = 1.0f / sqrtf((float)head_dim);
    const inc_t score_rs = (inc_t)seq_len;
    const inc_t score_cs = 1;

    /* scores = Q K^T, with each source row strided by the full hidden size. */
    gemm(BLIS_NO_TRANSPOSE, BLIS_TRANSPOSE,
              (dim_t)seq_len, (dim_t)seq_len, (dim_t)head_dim,
              &alpha, q, rs, cs, k, rs, cs, &beta,
              temp, score_rs, score_cs);

    /* Scale scores and mask future positions, retaining the diagonal. */
    for (size_t i = 0; i < seq_len; ++i) {
        for (size_t j = 0; j < seq_len; ++j) {
            float *score = &temp[i * seq_len + j];
            *score = j > i ? -INFINITY : *score * scale;
        }
    }

    softmax(temp, seq_len, seq_len, score_rs, score_cs);

    /* out = softmax(scores) V. */
    gemm(BLIS_NO_TRANSPOSE, BLIS_NO_TRANSPOSE,
              (dim_t)seq_len, (dim_t)head_dim, (dim_t)seq_len,
              &alpha, temp, score_rs, score_cs,
              v, rs, cs, &beta, out, rs, cs);
}

void attention_blis(const float *q, const float *k, const float *v, float *out,
                    float *temp, size_t seq_len, size_t head_dim,
                    inc_t rs, inc_t cs)
{
    attention_gemm_impl(q,k,v,out,temp,seq_len,head_dim,rs,cs,engine_sgemm);
}

void attention_portable(const float *q, const float *k, const float *v, float *out,
                        float *temp, size_t seq_len, size_t head_dim,
                        inc_t rs, inc_t cs)
{
    attention_gemm_impl(q,k,v,out,temp,seq_len,head_dim,rs,cs,engine_sgemm_portable);
}

#if HAVE_X86_INTRINSICS
__attribute__((target("avx2,fma")))
static void attention_avx2_impl(const float*q,const float*k,const float*v,float*out,
                                float*temp,size_t n,size_t d,size_t rs,size_t cs){
    const float scale=1.f/sqrtf((float)d);
    for(size_t i=0;i<n;i++)for(size_t j=0;j<n;j++){
        const float *a=q+i*rs,*b=k+j*rs;__m256 s0=_mm256_setzero_ps(),s1=s0;size_t z=0;
        for(;z+16<=d;z+=16){s0=_mm256_fmadd_ps(_mm256_loadu_ps(a+z*cs),_mm256_loadu_ps(b+z*cs),s0);s1=_mm256_fmadd_ps(_mm256_loadu_ps(a+(z+8)*cs),_mm256_loadu_ps(b+(z+8)*cs),s1);}
        __m256 sumv=_mm256_add_ps(s0,s1);float lanes[8];_mm256_storeu_ps(lanes,sumv);float sum=0;for(int x=0;x<8;x++)sum+=lanes[x];
        for(;z<d;z++)
            sum+=a[z*cs]*b[z*cs];
        temp[i*n+j]=j>i?-INFINITY:sum*scale;
    }
    softmax(temp,n,n,(inc_t)n,1);
    for(size_t i=0;i<n;i++)for(size_t z=0;z<d;z+=8){__m256 acc=_mm256_setzero_ps();size_t width=d-z<8?d-z:8;
        if(width==8){for(size_t j=0;j<n;j++)acc=_mm256_fmadd_ps(_mm256_set1_ps(temp[i*n+j]),_mm256_loadu_ps(v+j*rs+z*cs),acc);_mm256_storeu_ps(out+i*rs+z*cs,acc);}
        else {float lanes[8];_mm256_storeu_ps(lanes,acc);for(size_t x=0;x<width;x++){float s=0;for(size_t j=0;j<n;j++)s+=temp[i*n+j]*v[j*rs+(z+x)*cs];out[i*rs+(z+x)*cs]=s;}}
    }
}
#endif
void attention_avx2(const float*q,const float*k,const float*v,float*out,float*temp,
                    size_t n,size_t d,inc_t rs,inc_t cs){
    if(!q||!k||!v||!out||!temp||!n||!d)return;
#if HAVE_X86_INTRINSICS && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();if(cs==1&&__builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma")){attention_avx2_impl(q,k,v,out,temp,n,d,(size_t)rs,(size_t)cs);return;}
#endif
    attention_blis(q,k,v,out,temp,n,d,rs,cs);
}
void attention(const float*q,const float*k,const float*v,float*out,float*temp,
               size_t n,size_t d,inc_t rs,inc_t cs){
    /* Direct AVX2 avoids BLAS thread/setup overhead for short autoregressive contexts. */
    EngineExecutionContext *context=engine_execution_context_current();
    if(context->attention_avx2_seq_limit&&n<=context->attention_avx2_seq_limit)attention_avx2(q,k,v,out,temp,n,d,rs,cs);
    else if(context->attention_use_portable)attention_portable(q,k,v,out,temp,n,d,rs,cs);
    else attention_blis(q,k,v,out,temp,n,d,rs,cs);
}

int attention_cached_reference(const float *q, size_t q_stride,
                     const float *keys, const float *values, size_t kv_stride,
                     float *out, size_t out_stride, float *scores,
                     size_t count, size_t past, size_t heads, size_t kv_heads,
                     size_t head_dim, size_t window)
{
    if (!q || !keys || !values || !out || !scores || !count || !heads ||
        !kv_heads || heads % kv_heads || !head_dim || past > SIZE_MAX - count)
        return -1;
    const size_t total = past + count, group = heads / kv_heads;
    const float one = 1.f, zero = 0.f, scale = 1.f / sqrtf((float)head_dim);
    for (size_t head = 0; head < heads; ++head) {
        const size_t kv_head = head / group;
        const float *qh = q + head * head_dim;
        const float *kh = keys + kv_head * head_dim;
        const float *vh = values + kv_head * head_dim;
        /* scores[count, total] = Q_head * K_head^T */
        engine_sgemm(BLIS_NO_TRANSPOSE, BLIS_TRANSPOSE, (dim_t)count, (dim_t)total,
                     (dim_t)head_dim, &one, qh, (inc_t)q_stride, 1, kh,
                     (inc_t)kv_stride, 1, &zero, scores, (inc_t)total, 1);
        for (size_t p = 0; p < count; ++p) {
            float *row = scores + p * total;
            const size_t pos = past + p;
            float maximum = -INFINITY;
            for (size_t j = 0; j < total; ++j) {
                if (j > pos || (window && j + window <= pos))
                    row[j] = -INFINITY;
                else {
                    row[j] *= scale;
                    if (row[j] > maximum) maximum = row[j];
                }
            }
            double sum = 0.0;
            for (size_t j = 0; j < total; ++j) {
                row[j] = isinf(row[j]) ? 0.f : expf(row[j] - maximum);
                sum += row[j];
            }
            if (!(sum > 0.0)) return -1;
            const float inverse = (float)(1.0 / sum);
            for (size_t j = 0; j < total; ++j) row[j] *= inverse;
        }
        /* out_head[count, head_dim] = scores * V_head */
        engine_sgemm(BLIS_NO_TRANSPOSE, BLIS_NO_TRANSPOSE, (dim_t)count, (dim_t)head_dim,
                     (dim_t)total, &one, scores, (inc_t)total, 1, vh, (inc_t)kv_stride, 1,
                     &zero, out + head * head_dim, (inc_t)out_stride, 1);
    }
    return 0;
}

/* Cached attention with an online softmax: keys are visited in chunks, so no
   full score matrix is built. GQA heads sharing a KV head are processed
   together. Prefill splits work by (KV head, query block); decode splits by
   (KV head, key range) and merges the partial results. */

#define ATTN_KEY_CHUNK 64
#define ATTN_MAX_GROUP 16
#define ATTN_MAX_HEAD_DIM 256

#if HAVE_X86_INTRINSICS
/* exp for x <= 0 (Cephes-style polynomial, ~1e-7 relative error). */
__attribute__((target("avx2,fma")))
static inline __m256 exp256_ps(__m256 x)
{
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.3f));
    __m256 fx = _mm256_floor_ps(_mm256_fmadd_ps(x, _mm256_set1_ps(1.44269504088896341f), _mm256_set1_ps(0.5f)));
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.f)));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}

__attribute__((target("avx2,fma")))
static inline float hsum256(__m256 v)
{
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
#endif

typedef struct {
    const float *q, *keys, *values;
    float *out;
    size_t q_stride, kv_stride, out_stride, count, past, heads, kv_heads, head_dim, window, group;
    float scale;
    int simd;
    size_t row_block;      /* prefill: query rows per work item */
    size_t key_splits;     /* decode: key ranges per KV head (1 = no split) */
    float *partial;        /* decode split: [kv_heads][splits][group][head_dim + 2] */
} AttnJob;

/* Online-softmax attention of ng query heads over keys [lo, hi] of one KV
   head. The portable and AVX2 versions are separate functions so the
   portable one never gets AVX instructions. */
static void attend_keys_scalar(const AttnJob *j, const float *const *qs, int ng, const float *kbase,
                               const float *vbase, size_t lo, size_t hi, float *m, float *l, float *acc)
{
    const size_t d = j->head_dim;
    float s[ATTN_MAX_GROUP][ATTN_KEY_CHUNK];
    for (size_t j0 = lo; j0 <= hi; j0 += ATTN_KEY_CHUNK) {
        const size_t jn = hi - j0 + 1 < ATTN_KEY_CHUNK ? hi - j0 + 1 : ATTN_KEY_CHUNK;
        for (size_t t = 0; t < jn; ++t) {
            const float *kr = kbase + (j0 + t) * j->kv_stride;
            for (int g = 0; g < ng; ++g) {
                float a = 0.f;
                for (size_t z = 0; z < d; ++z) a += qs[g][z] * kr[z];
                s[g][t] = a * j->scale;
            }
        }
        for (int g = 0; g < ng; ++g) {
            float cmax = s[g][0];
            for (size_t t = 1; t < jn; ++t) if (s[g][t] > cmax) cmax = s[g][t];
            const float mnew = cmax > m[g] ? cmax : m[g];
            const float corr = m[g] == -INFINITY ? 0.f : expf(m[g] - mnew);
            float psum = 0.f;
            for (size_t t = 0; t < jn; ++t) { s[g][t] = expf(s[g][t] - mnew); psum += s[g][t]; }
            l[g] = l[g] * corr + psum;
            m[g] = mnew;
            float *ag = acc + (size_t)g * d;
            for (size_t z = 0; z < d; ++z) {
                float a = ag[z] * corr;
                for (size_t t = 0; t < jn; ++t) a += s[g][t] * vbase[(j0 + t) * j->kv_stride + z];
                ag[z] = a;
            }
        }
    }
}

#if HAVE_X86_INTRINSICS
__attribute__((target("avx2,fma")))
static void attend_keys_avx2(const AttnJob *j, const float *const *qs, int ng, const float *kbase,
                             const float *vbase, size_t lo, size_t hi, float *m, float *l, float *acc)
{
    const size_t d = j->head_dim;   /* multiple of 8 (checked by the caller) */
    float s[ATTN_MAX_GROUP][ATTN_KEY_CHUNK];
    for (size_t j0 = lo; j0 <= hi; j0 += ATTN_KEY_CHUNK) {
        const size_t jn = hi - j0 + 1 < ATTN_KEY_CHUNK ? hi - j0 + 1 : ATTN_KEY_CHUNK;
        /* scores: each K row is loaded once for all heads of the group */
        for (size_t t = 0; t < jn; ++t) {
            const float *kr = kbase + (j0 + t) * j->kv_stride;
            for (int g = 0; g < ng; ++g) {
                __m256 a = _mm256_setzero_ps();
                for (size_t z = 0; z < d; z += 8)
                    a = _mm256_fmadd_ps(_mm256_loadu_ps(qs[g] + z), _mm256_loadu_ps(kr + z), a);
                s[g][t] = hsum256(a) * j->scale;
            }
        }
        for (int g = 0; g < ng; ++g) {
            float cmax = s[g][0];
            for (size_t t = 1; t < jn; ++t) if (s[g][t] > cmax) cmax = s[g][t];
            const float mnew = cmax > m[g] ? cmax : m[g];
            const float corr = m[g] == -INFINITY ? 0.f : expf(m[g] - mnew);
            const __m256 vm = _mm256_set1_ps(mnew);
            size_t t = 0;
            for (; t + 8 <= jn; t += 8)
                _mm256_storeu_ps(&s[g][t], exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(&s[g][t]), vm)));
            for (; t < jn; ++t) s[g][t] = expf(s[g][t] - mnew);
            float psum = 0.f;
            for (t = 0; t < jn; ++t) psum += s[g][t];
            l[g] = l[g] * corr + psum;
            m[g] = mnew;
            float *ag = acc + (size_t)g * d;
            for (size_t z = 0; z < d; z += 8) {
                __m256 a = _mm256_mul_ps(_mm256_loadu_ps(ag + z), _mm256_set1_ps(corr));
                for (t = 0; t < jn; ++t)
                    a = _mm256_fmadd_ps(_mm256_set1_ps(s[g][t]),
                                        _mm256_loadu_ps(vbase + (j0 + t) * j->kv_stride + z), a);
                _mm256_storeu_ps(ag + z, a);
            }
        }
    }
}
#endif

static void attend_keys(const AttnJob *j, const float *const *qs, int ng, const float *kbase,
                        const float *vbase, size_t lo, size_t hi, float *m, float *l, float *acc)
{
#if HAVE_X86_INTRINSICS
    if (j->simd && j->head_dim % 8 == 0) {
        attend_keys_avx2(j, qs, ng, kbase, vbase, lo, hi, m, l, acc);
        return;
    }
#endif
    attend_keys_scalar(j, qs, ng, kbase, vbase, lo, hi, m, l, acc);
}

static size_t key_low(const AttnJob *j, size_t pos)
{
    return j->window && pos + 1 > j->window ? pos + 1 - j->window : 0;
}

/* Prefill item: one KV head x a block of query rows, full causal key range. */
static void attn_rows_item(void *arg, size_t begin, size_t end)
{
    const AttnJob *j = arg;
    const size_t blocks = (j->count + j->row_block - 1) / j->row_block, d = j->head_dim;
    float m[ATTN_MAX_GROUP], l[ATTN_MAX_GROUP], acc[ATTN_MAX_GROUP * ATTN_MAX_HEAD_DIM];
    for (size_t it = begin; it < end; ++it) {
        const size_t kvh = it / blocks, p0 = (it % blocks) * j->row_block;
        const size_t p1 = p0 + j->row_block < j->count ? p0 + j->row_block : j->count;
        const float *kbase = j->keys + kvh * d, *vbase = j->values + kvh * d;
        for (size_t p = p0; p < p1; ++p) {
            const size_t pos = j->past + p;
            const float *qs[ATTN_MAX_GROUP];
            for (size_t g = 0; g < j->group; ++g) {
                qs[g] = j->q + p * j->q_stride + (kvh * j->group + g) * d;
                m[g] = -INFINITY; l[g] = 0.f;
            }
            memset(acc, 0, j->group * d * sizeof(float));
            attend_keys(j, qs, (int)j->group, kbase, vbase, key_low(j, pos), pos, m, l, acc);
            for (size_t g = 0; g < j->group; ++g) {
                float *o = j->out + p * j->out_stride + (kvh * j->group + g) * d;
                const float inv = l[g] > 0.f ? 1.f / l[g] : 0.f;
                for (size_t z = 0; z < d; ++z) o[z] = acc[g * d + z] * inv;
            }
        }
    }
}

/* Decode item: one KV head x one key range; writes partial (m, l, acc). */
static void attn_split_item(void *arg, size_t begin, size_t end)
{
    const AttnJob *j = arg;
    const size_t d = j->head_dim, pos = j->past, lo0 = key_low(j, pos);
    const size_t span = pos - lo0 + 1, per = (span + j->key_splits - 1) / j->key_splits;
    for (size_t it = begin; it < end; ++it) {
        const size_t kvh = it / j->key_splits, sp = it % j->key_splits;
        float *part = j->partial + it * j->group * (d + 2);
        for (size_t g = 0; g < j->group; ++g) { part[g * (d + 2)] = -INFINITY; part[g * (d + 2) + 1] = 0.f; }
        const size_t lo = lo0 + sp * per;
        if (lo > pos) continue;                      /* empty range */
        const size_t hi = lo + per - 1 < pos ? lo + per - 1 : pos;
        const float *qs[ATTN_MAX_GROUP];
        float m[ATTN_MAX_GROUP], l[ATTN_MAX_GROUP], acc[ATTN_MAX_GROUP * ATTN_MAX_HEAD_DIM];
        for (size_t g = 0; g < j->group; ++g) { qs[g] = j->q + (kvh * j->group + g) * d; m[g] = -INFINITY; l[g] = 0.f; }
        memset(acc, 0, j->group * d * sizeof(float));
        attend_keys(j, qs, (int)j->group, j->keys + kvh * d, j->values + kvh * d, lo, hi, m, l, acc);
        for (size_t g = 0; g < j->group; ++g) {
            part[g * (d + 2)] = m[g];
            part[g * (d + 2) + 1] = l[g];
            memcpy(part + g * (d + 2) + 2, acc + g * d, d * sizeof(float));
        }
    }
}

/* Threads worth using: never give a thread less than the measured GEMM
   work floor. */
static uint32_t attn_threads(uint64_t macs)
{
    const EngineExecutionContext *c = engine_execution_context_current();
    uint64_t floor_work = c->gemm_min_work_per_thread;
    if (!floor_work) {
        EngineHardwareInfo hw;
        engine_get_hardware_info(&hw);
        for (uint32_t i = 0; i < hw.cache_count; ++i)
            if (hw.caches[i].level == 2) floor_work = hw.caches[i].size_bytes;
        if (!floor_work) floor_work = 262144;
    }
    EngineCpuTopology t;
    engine_get_cpu_topology(&t);
    uint64_t want = macs / floor_work;
    uint32_t cap = t.effective_physical ? t.effective_physical : 1;
    return want < 1 ? 1 : want > cap ? cap : (uint32_t)want;
}

int attention_cached(const float *q, size_t q_stride,
                     const float *keys, const float *values, size_t kv_stride,
                     float *out, size_t out_stride, float *scores,
                     size_t count, size_t past, size_t heads, size_t kv_heads,
                     size_t head_dim, size_t window)
{
    (void)scores; /* unused: kept so existing callers still compile */
    if (!q || !keys || !values || !out || !count || !heads || !kv_heads || heads % kv_heads ||
        !head_dim || past > SIZE_MAX - count)
        return -1;
    const size_t group = heads / kv_heads;
    if (group > ATTN_MAX_GROUP || head_dim > ATTN_MAX_HEAD_DIM) {
        /* Too big for the stack buffers: use the GEMM path. */
        const size_t total = past + count;
        if (total > SIZE_MAX / sizeof(float) / count) return -1;
        float *tmp = malloc(count * total * sizeof(float));
        if (!tmp) return -1;
        int rc = attention_cached_reference(q, q_stride, keys, values, kv_stride, out, out_stride,
                                            tmp, count, past, heads, kv_heads, head_dim, window);
        free(tmp);
        return rc;
    }
    AttnJob j = {q, keys, values, out, q_stride, kv_stride, out_stride, count, past, heads, kv_heads,
                 head_dim, window, group, 1.f / sqrtf((float)head_dim), 0, 0, 1, NULL};
#if HAVE_X86_INTRINSICS
    j.simd = !engine_execution_context_current()->attention_use_portable &&
             quant_simd_available();
#endif
    /* Work: visible keys x heads x head_dim x 2 (scores and output). */
    const size_t span_last = past + count - key_low(&j, past + count - 1);
    const uint64_t macs = (uint64_t)count * span_last * heads * head_dim * 2;
    uint32_t threads = attn_threads(macs);
    if (count > 1) {
        /* Prefill: blocks small enough that every thread gets several. */
        size_t blocks_wanted = (size_t)threads * 8 / kv_heads + 1;
        j.row_block = (count + blocks_wanted - 1) / blocks_wanted;
        if (j.row_block < 1) j.row_block = 1;
        const size_t items = kv_heads * ((count + j.row_block - 1) / j.row_block);
        quant_parallel_for(items, attn_rows_item, &j, threads);
        return 0;
    }
    /* Decode: split the key range when there are fewer KV heads than threads. */
    const size_t span = past + 1 - key_low(&j, past);
    j.key_splits = threads > kv_heads ? (threads + kv_heads - 1) / kv_heads : 1;
    if (j.key_splits > span / ATTN_KEY_CHUNK) j.key_splits = span / ATTN_KEY_CHUNK ? span / ATTN_KEY_CHUNK : 1;
    float stack_part[2 * ATTN_MAX_GROUP * (ATTN_MAX_HEAD_DIM + 2)];
    const size_t part_floats = kv_heads * j.key_splits * group * (head_dim + 2);
    j.partial = part_floats <= sizeof(stack_part) / sizeof(float) ? stack_part : malloc(part_floats * sizeof(float));
    if (!j.partial) return -1;
    quant_parallel_for(kv_heads * j.key_splits, attn_split_item, &j, threads);
    /* Merge partial softmax results: out = sum(exp(m_s - M) acc_s) / sum(exp(m_s - M) l_s). */
    for (size_t kvh = 0; kvh < kv_heads; ++kvh)
        for (size_t g = 0; g < group; ++g) {
            float M = -INFINITY;
            for (size_t sp = 0; sp < j.key_splits; ++sp) {
                const float ms = j.partial[((kvh * j.key_splits + sp) * group + g) * (head_dim + 2)];
                if (ms > M) M = ms;
            }
            float *o = out + (kvh * group + g) * head_dim, L = 0.f;
            memset(o, 0, head_dim * sizeof(float));
            for (size_t sp = 0; sp < j.key_splits; ++sp) {
                const float *pp = j.partial + ((kvh * j.key_splits + sp) * group + g) * (head_dim + 2);
                if (pp[0] == -INFINITY) continue;
                const float w = expf(pp[0] - M);
                L += w * pp[1];
                for (size_t z = 0; z < head_dim; ++z) o[z] += w * pp[2 + z];
            }
            const float inv = L > 0.f ? 1.f / L : 0.f;
            for (size_t z = 0; z < head_dim; ++z) o[z] *= inv;
        }
    if (j.partial != stack_part) free(j.partial);
    return 0;
}
