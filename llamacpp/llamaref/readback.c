// Prints, as JSON, what llama.cpp's own GGUF reader sees in a file: for every tensor its ggml
// type, its dimensions (`ne`, fastest-changing first) and its payload bytes.
#include <stdio.h>
#include <stdint.h>
#include "ggml.h"
#include "gguf.h"

int main(int argc, char ** argv) {
    if (argc != 2) { fprintf(stderr, "usage: readback <file.gguf>\n"); return 2; }
    struct ggml_context * data = NULL;
    struct gguf_init_params params = { .no_alloc = false, .ctx = &data };
    struct gguf_context * ctx = gguf_init_from_file(argv[1], params);
    if (!ctx) { fprintf(stderr, "llama.cpp cannot read %s\n", argv[1]); return 1; }
    printf("{\"version\":%u,\"alignment\":%zu,\"tensors\":[", gguf_get_version(ctx), gguf_get_alignment(ctx));
    const int64_t n = gguf_get_n_tensors(ctx);
    for (int64_t i = 0; i < n; i++) {
        const char * name = gguf_get_tensor_name(ctx, i);
        const struct ggml_tensor * t = ggml_get_tensor(data, name);
        printf("%s{\"name\":\"%s\",\"type\":\"%s\",\"ne\":[", i ? "," : "", name, ggml_type_name(t->type));
        const int dims = ggml_n_dims(t);
        for (int d = 0; d < dims; d++) printf("%s%lld", d ? "," : "", (long long) t->ne[d]);
        printf("],\"bytes\":\"");
        const uint8_t * bytes = (const uint8_t *) t->data;
        const size_t size = ggml_nbytes(t);
        for (size_t b = 0; b < size; b++) printf("%02x", bytes[b]);
        printf("\"}");
    }
    printf("]}\n");
    gguf_free(ctx);
    ggml_free(data);
    return 0;
}
