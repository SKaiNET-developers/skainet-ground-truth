// Two commands, both printing JSON:
//
//   readback <file.gguf>
//     What llama.cpp's own GGUF reader sees in a file: for every tensor its ggml type, its
//     dimensions (`ne`, fastest-changing first) and its payload bytes.
//
//   readback --quantize <source.gguf> <tensor> <type>
//     The bytes llama.cpp writes when it quantizes the F32 tensor <tensor> of <source.gguf> to
//     <type> (a ggml type name, any case: q8_0, Q4_0, f16, ...). It calls ggml_quantize_chunk
//     row by row, as llama-quantize does, without an importance matrix.
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include "ggml.h"
#include "gguf.h"

static void print_hex(const uint8_t * bytes, size_t size) {
    for (size_t b = 0; b < size; b++) printf("%02x", bytes[b]);
}

static struct gguf_context * open_file(const char * path, struct ggml_context ** data) {
    struct gguf_init_params params = { .no_alloc = false, .ctx = data };
    struct gguf_context * ctx = gguf_init_from_file(path, params);
    if (!ctx) { fprintf(stderr, "llama.cpp cannot read %s\n", path); exit(1); }
    return ctx;
}

static int quantize(const char * path, const char * name, const char * type_name) {
    struct ggml_context * data = NULL;
    struct gguf_context * ctx = open_file(path, &data);
    const struct ggml_tensor * t = ggml_get_tensor(data, name);
    if (!t) { fprintf(stderr, "%s has no tensor %s\n", path, name); return 1; }
    if (t->type != GGML_TYPE_F32) { fprintf(stderr, "%s: %s is %s, the source must be f32\n", path, name, ggml_type_name(t->type)); return 1; }
    int type = -1;
    for (int i = 0; i < GGML_TYPE_COUNT; i++) {
        const char * candidate = ggml_type_name((enum ggml_type) i);
        if (candidate && strcasecmp(candidate, type_name) == 0) type = i;
    }
    if (type < 0) { fprintf(stderr, "llama.cpp has no tensor type %s\n", type_name); return 1; }

    // A row is the fastest-changing dimension, as in llama-quantize.
    const int64_t n_per_row = t->ne[0];
    const int64_t nrows = ggml_nelements(t) / n_per_row;
    const size_t size = ggml_row_size((enum ggml_type) type, n_per_row) * (size_t) nrows;
    uint8_t * blocks = calloc(size ? size : 1, 1);
    const size_t written = ggml_quantize_chunk((enum ggml_type) type, (const float *) t->data, blocks, 0, nrows, n_per_row, NULL);
    if (written != size) { fprintf(stderr, "llama.cpp wrote %zu bytes for %s, expected %zu\n", written, name, size); return 1; }
    printf("{\"type\":\"%s\",\"bytes\":\"", ggml_type_name((enum ggml_type) type));
    print_hex(blocks, size);
    printf("\"}\n");
    free(blocks);
    ggml_quantize_free();
    gguf_free(ctx);
    ggml_free(data);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc == 5 && strcmp(argv[1], "--quantize") == 0) return quantize(argv[2], argv[3], argv[4]);
    if (argc != 2) { fprintf(stderr, "usage: readback <file.gguf> | readback --quantize <source.gguf> <tensor> <type>\n"); return 2; }
    struct ggml_context * data = NULL;
    struct gguf_context * ctx = open_file(argv[1], &data);
    printf("{\"version\":%u,\"alignment\":%zu,\"tensors\":[", gguf_get_version(ctx), gguf_get_alignment(ctx));
    const int64_t n = gguf_get_n_tensors(ctx);
    for (int64_t i = 0; i < n; i++) {
        const char * name = gguf_get_tensor_name(ctx, i);
        const struct ggml_tensor * t = ggml_get_tensor(data, name);
        printf("%s{\"name\":\"%s\",\"type\":\"%s\",\"ne\":[", i ? "," : "", name, ggml_type_name(t->type));
        const int dims = ggml_n_dims(t);
        for (int d = 0; d < dims; d++) printf("%s%lld", d ? "," : "", (long long) t->ne[d]);
        printf("],\"bytes\":\"");
        print_hex((const uint8_t *) t->data, ggml_nbytes(t));
        printf("\"}");
    }
    printf("]}\n");
    gguf_free(ctx);
    ggml_free(data);
    return 0;
}
