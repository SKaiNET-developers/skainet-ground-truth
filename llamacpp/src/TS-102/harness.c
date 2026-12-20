// Reference data for GGUF quantizers: the blocks llama.cpp writes for given floats.
//
// Links against llama.cpp's own ggml-quants.c and prints, per type, a few signals together with
// the blocks quantize_<type> returns for them. These are the functions ggml_quantize_chunk calls,
// so the blocks are what `llama-quantize` writes into a GGUF file for such a row.
// Output: JSON on stdout. Built and run by the runner (llamaref).
//
// Q8_1 and Q8_K are absent: they are intermediates of a dot product and never written to a file.
#include "ggml.h"
#include "ggml-common.h"
#include "ggml-quants.h"

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

// imatrix: 1 when the quantizer refuses to run without an importance matrix. It then gets one
// of ones, which is what the case records.
typedef struct { enum ggml_type type; const char * name; size_t block_bytes; int block_elems; int imatrix; } type_info;

static const type_info TYPES[] = {
    { GGML_TYPE_Q4_0,    "Q4_0",    sizeof(block_q4_0),    QK4_0, 0 },
    { GGML_TYPE_Q4_1,    "Q4_1",    sizeof(block_q4_1),    QK4_1, 0 },
    { GGML_TYPE_Q5_0,    "Q5_0",    sizeof(block_q5_0),    QK5_0, 0 },
    { GGML_TYPE_Q5_1,    "Q5_1",    sizeof(block_q5_1),    QK5_1, 0 },
    { GGML_TYPE_Q8_0,    "Q8_0",    sizeof(block_q8_0),    QK8_0, 0 },
    { GGML_TYPE_Q2_K,    "Q2_K",    sizeof(block_q2_K),    QK_K, 0 },
    { GGML_TYPE_Q3_K,    "Q3_K",    sizeof(block_q3_K),    QK_K, 0 },
    { GGML_TYPE_Q4_K,    "Q4_K",    sizeof(block_q4_K),    QK_K, 0 },
    { GGML_TYPE_Q5_K,    "Q5_K",    sizeof(block_q5_K),    QK_K, 0 },
    { GGML_TYPE_Q6_K,    "Q6_K",    sizeof(block_q6_K),    QK_K, 0 },
    { GGML_TYPE_IQ2_XXS, "IQ2_XXS", sizeof(block_iq2_xxs), QK_K, 1 },
    { GGML_TYPE_IQ2_XS,  "IQ2_XS",  sizeof(block_iq2_xs),  QK_K, 1 },
    { GGML_TYPE_IQ2_S,   "IQ2_S",   sizeof(block_iq2_s),   QK_K, 0 },
    { GGML_TYPE_IQ3_XXS, "IQ3_XXS", sizeof(block_iq3_xxs), QK_K, 0 },
    { GGML_TYPE_IQ3_S,   "IQ3_S",   sizeof(block_iq3_s),   QK_K, 0 },
    { GGML_TYPE_IQ1_S,   "IQ1_S",   sizeof(block_iq1_s),   QK_K, 1 },
    { GGML_TYPE_IQ1_M,   "IQ1_M",   sizeof(block_iq1_m),   QK_K, 0 },
    { GGML_TYPE_IQ4_NL,  "IQ4_NL",  sizeof(block_iq4_nl),  QK4_NL, 0 },
    { GGML_TYPE_IQ4_XS,  "IQ4_XS",  sizeof(block_iq4_xs),  QK_K, 0 },
    { GGML_TYPE_TQ1_0,   "TQ1_0",   sizeof(block_tq1_0),   QK_K, 0 },
    { GGML_TYPE_TQ2_0,   "TQ2_0",   sizeof(block_tq2_0),   QK_K, 0 },
    { GGML_TYPE_MXFP4,   "MXFP4",   sizeof(block_mxfp4),   QK_MXFP4, 0 },
    { GGML_TYPE_NVFP4,   "NVFP4",   sizeof(block_nvfp4),   QK_NVFP4, 0 },
    { GGML_TYPE_Q1_0,    "Q1_0",    sizeof(block_q1_0),    QK1_0, 0 },
    { GGML_TYPE_Q2_0,    "Q2_0",    sizeof(block_q2_0),    QK2_0, 0 },
    { GGML_TYPE_F8_E4M3, "F8_E4M3", sizeof(ggml_fp8_e4m3_t), 1, 0 },
};
#define N_TYPES ((int)(sizeof(TYPES) / sizeof(TYPES[0])))

static const type_info * info_of(enum ggml_type t) {
    for (int i = 0; i < N_TYPES; ++i) if (TYPES[i].type == t) return &TYPES[i];
    fprintf(stderr, "harness: no size known for ggml type %d\n", (int) t);
    exit(2);
}

// ---- the four ggml.c symbols ggml-quants.c needs --------------------------------------------

void ggml_abort(const char * file, int line, const char * fmt, ...) {
    va_list ap; va_start(ap, fmt);
    fprintf(stderr, "%s:%d: ", file, line); vfprintf(stderr, fmt, ap); fputc('\n', stderr);
    va_end(ap);
    exit(3);
}
size_t ggml_type_size(enum ggml_type t) { return info_of(t)->block_bytes; }
const char * ggml_type_name(enum ggml_type t) { return info_of(t)->name; }
size_t ggml_row_size(enum ggml_type t, int64_t ne) {
    const type_info * i = info_of(t);
    return i->block_bytes * (size_t) ne / (size_t) i->block_elems;
}

// What ggml_quantize_init does in ggml.c, which is not linked here.
static void ggml_quantize_init_for(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ1_S:   case GGML_TYPE_IQ1_M:   iq2xs_init_impl(type); break;
        case GGML_TYPE_IQ3_XXS: iq3xs_init_impl(256); break;
        case GGML_TYPE_IQ3_S:   iq3xs_init_impl(512); break;
        default: break;
    }
}

static size_t quantize(enum ggml_type type, const float * src, uint8_t * dst, int64_t n, const float * imatrix) {
    switch (type) {
        case GGML_TYPE_MXFP4:   return quantize_mxfp4  (src, dst, 1, n, imatrix);
        case GGML_TYPE_IQ2_XXS: return quantize_iq2_xxs(src, dst, 1, n, imatrix);
        case GGML_TYPE_IQ2_XS:  return quantize_iq2_xs (src, dst, 1, n, imatrix);
        case GGML_TYPE_IQ2_S:   return quantize_iq2_s  (src, dst, 1, n, imatrix);
        case GGML_TYPE_IQ3_XXS: return quantize_iq3_xxs(src, dst, 1, n, imatrix);
        case GGML_TYPE_IQ3_S:   return quantize_iq3_s  (src, dst, 1, n, imatrix);
        case GGML_TYPE_IQ1_S:   return quantize_iq1_s  (src, dst, 1, n, imatrix);
        case GGML_TYPE_IQ1_M:   return quantize_iq1_m  (src, dst, 1, n, imatrix);
        case GGML_TYPE_IQ4_NL:  return quantize_iq4_nl (src, dst, 1, n, imatrix);
        case GGML_TYPE_IQ4_XS:  return quantize_iq4_xs (src, dst, 1, n, imatrix);
        case GGML_TYPE_Q4_0:    return quantize_q4_0   (src, dst, 1, n, imatrix);
        case GGML_TYPE_Q4_1:    return quantize_q4_1   (src, dst, 1, n, imatrix);
        case GGML_TYPE_Q5_0:    return quantize_q5_0   (src, dst, 1, n, imatrix);
        case GGML_TYPE_Q5_1:    return quantize_q5_1   (src, dst, 1, n, imatrix);
        case GGML_TYPE_Q8_0:    return quantize_q8_0   (src, dst, 1, n, imatrix);
        case GGML_TYPE_Q2_K:    return quantize_q2_K   (src, dst, 1, n, imatrix);
        case GGML_TYPE_Q3_K:    return quantize_q3_K   (src, dst, 1, n, imatrix);
        case GGML_TYPE_Q4_K:    return quantize_q4_K   (src, dst, 1, n, imatrix);
        case GGML_TYPE_Q5_K:    return quantize_q5_K   (src, dst, 1, n, imatrix);
        case GGML_TYPE_Q6_K:    return quantize_q6_K   (src, dst, 1, n, imatrix);
        case GGML_TYPE_TQ1_0:   return quantize_tq1_0  (src, dst, 1, n, imatrix);
        case GGML_TYPE_TQ2_0:   return quantize_tq2_0  (src, dst, 1, n, imatrix);
        case GGML_TYPE_NVFP4:   return quantize_nvfp4  (src, dst, 1, n, imatrix);
        case GGML_TYPE_Q1_0:    return quantize_q1_0   (src, dst, 1, n, imatrix);
        case GGML_TYPE_Q2_0:    return quantize_q2_0   (src, dst, 1, n, imatrix);
        case GGML_TYPE_F8_E4M3: return quantize_f8_e4m3(src, dst, 1, n, imatrix);
        default: exit(2);
    }
}


// ---- deterministic input ----------------------------------------------------------------------

static uint64_t rng_state;
static uint32_t rng_next(void) {            // xorshift64*, same sequence on every platform
    rng_state ^= rng_state >> 12; rng_state ^= rng_state << 25; rng_state ^= rng_state >> 27;
    return (uint32_t) ((rng_state * 0x2545F4914F6CDD1DULL) >> 32);
}
static float uniform(void) { return (float) (rng_next() >> 8) * (1.0f / 16777216.0f); }   // [0, 1)
static float bell(void) {                   // sum of 4 uniforms: bell-shaped, in (-2, 2)
    float s = 0.0f;
    for (int k = 0; k < 4; ++k) s += uniform() - 0.5f;
    return s;
}

enum { N = 512 };                           // a multiple of every block size

typedef struct { const char * name; const char * what; } signal_info;
static const signal_info SIGNALS[] = {
    { "random",        "pseudo-random, bell-shaped values in (-0.2, 0.2)" },
    { "zeros",         "all zero: the scale of every block is zero" },
    { "ramp",          "a straight line from -1 to 1" },
    { "negative_peak", "pseudo-random values in (-1, 0.5): the largest magnitude of a block is negative" },
    { "ties",          "127, -127 and odd multiples of 0.5 between them: a scale of 1 puts values halfway between two codes" },
    { "large",         "pseudo-random, bell-shaped values in (-2e6, 2e6): a scale above the largest half float" },
    { "small",         "pseudo-random, bell-shaped values in (-2e-6, 2e-6): a scale among the subnormal half floats" },
};
#define N_SIGNALS ((int)(sizeof(SIGNALS) / sizeof(SIGNALS[0])))

static void fill(int signal, float * x) {
    for (int i = 0; i < N; ++i) {
        switch (signal) {
            case 0: x[i] = bell() * 0.1f; break;
            case 1: x[i] = 0.0f; break;
            case 2: x[i] = -1.0f + 2.0f * (float) i / (float) (N - 1); break;
            case 3: x[i] = uniform() * 1.5f - 1.0f; break;
            case 4: {
                const int j = i % 32;       // every block of 32 has 127 and -127, so its scale is 1
                if (j == 0) x[i] = 127.0f;
                else if (j == 1) x[i] = -127.0f;
                else {
                    const float half_step = (float) (rng_next() % 126) + 0.5f;     // 0.5 .. 125.5
                    x[i] = (j % 2) ? -half_step : half_step;
                }
                break;
            }
            case 5: x[i] = bell() * 1.0e6f; break;
            case 6: x[i] = bell() * 1.0e-6f; break;
        }
    }
}

static void print_hex(const uint8_t * p, size_t n) {
    for (size_t i = 0; i < n; ++i) printf("%02x", p[i]);
}

int main(void) {
    const uint16_t endian_probe = 1;
    if (*(const uint8_t *) &endian_probe != 1) { fprintf(stderr, "harness: little-endian host required\n"); return 2; }

    float ones[N];
    for (int i = 0; i < N; ++i) ones[i] = 1.0f;

    printf("{\n  \"types\": [");
    for (int ti = 0; ti < N_TYPES; ++ti) {
        const type_info * t = &TYPES[ti];
        const int nblocks = N / t->block_elems;
        printf("%s\n    {\"name\": \"%s\", \"ggml_type\": %d, \"block_bytes\": %zu, \"block_elements\": %d, \"imatrix\": \"%s\", \"cases\": [",
               ti ? "," : "", t->name, (int) t->type, t->block_bytes, t->block_elems, t->imatrix ? "ones" : "none");
        ggml_quantize_init_for(t->type);
        for (int s = 0; s < N_SIGNALS; ++s) {
            // The same signal for every type: the seed depends on the signal only.
            rng_state = 0x9E3779B97F4A7C15ULL ^ ((uint64_t) (s + 1) * 0x100000001B3ULL);
            float x[N];
            fill(s, x);
            // The quantizer runs in a child process: llama.cpp asserts on input it does not
            // accept (a value too large for its rounding, for example), and then there is no
            // reference. Such a case is recorded as refused, with no blocks.
            const size_t size = (size_t) nblocks * t->block_bytes;
            uint8_t * blocks = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
            if (blocks == MAP_FAILED) { perror("mmap"); return 2; }
            fflush(stdout);
            const pid_t child = fork();
            if (child < 0) { perror("fork"); return 2; }
            if (child == 0) {
                fclose(stderr);                               // the assertion text is not part of the output
                const size_t written = quantize(t->type, x, blocks, N, t->imatrix ? ones : NULL);
                _exit(written == size ? 0 : 4);
            }
            int status = 0;
            waitpid(child, &status, 0);
            if (WIFEXITED(status) && WEXITSTATUS(status) == 4) {
                fprintf(stderr, "harness: %s wrote a wrong number of bytes for %s\n", t->name, SIGNALS[s].name);
                return 2;
            }
            const int accepted = WIFEXITED(status) && WEXITSTATUS(status) == 0;
            printf("%s\n      {\"name\": \"%s\", \"description\": \"%s\", \"blocks\": %d, \"accepted\": %s,\n       \"f32le\": \"",
                   s ? "," : "", SIGNALS[s].name, SIGNALS[s].what, nblocks, accepted ? "true" : "false");
            print_hex((const uint8_t *) x, sizeof(x));        // little-endian host, checked above
            printf("\",\n       \"bytes\": \"");
            if (accepted) print_hex(blocks, size);
            printf("\"}");
            munmap(blocks, size);
        }
        printf("\n    ]}");
    }
    printf("\n  ]\n}\n");
    return 0;
}
