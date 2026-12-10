/* A host in C: loads a verified turbovec pack and asks for the neighbours of one query.
 *
 *   cc -I<dir with cartridge_abi.h> tools/host_example.c -ldl -o host_example
 *   ./host_example <pack_dir> <runtime library inside the pack>
 *
 * The host knows the Runtime ABI and what the descriptor says about the bytes (io.input: float32 [n, attributes.embedding_dimensions];
 * io.output: 12-byte records, uint64 id + float32 score, little-endian). It knows nothing about the runtime's
 * language. Verify the pack first (./gradlew verifyCartridge): dlopen already runs the library's code.
 */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cartridge_abi.h"

#define SYM(name) __typeof__(&name) name##_ = (__typeof__(&name))dlsym(lib, #name)
#define DIM 256   /* descriptor: attributes.embedding_dimensions */
#define TOP_K 10  /* descriptor: attributes.top_k  */

int main(int argc, char** argv) {
  if (argc != 3) return fprintf(stderr, "usage: %s <pack_dir> <runtime .so>\n", argv[0]), 2;
  void* lib = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
  if (!lib) return fprintf(stderr, "%s\n", dlerror()), 1;
  SYM(ctg_abi_version); SYM(ctg_preflight); SYM(ctg_open); SYM(ctg_close); SYM(ctg_session_begin);
  SYM(ctg_session_end); SYM(ctg_infer); SYM(ctg_result_get_payload); SYM(ctg_result_release); SYM(ctg_last_error);

  if (ctg_abi_version_() >> 16 != CTG_ABI_MAJOR) return fprintf(stderr, "ABI major differs\n"), 1;
  ctg_preflight_report report = {.size = sizeof report};
  if (ctg_preflight_(argv[1], &report) != CTG_OK) return fprintf(stderr, "preflight: %s\n", report.detail), 1;

  ctg_cartridge* cartridge = NULL;
  ctg_session* session = NULL;
  if (ctg_open_(argv[1], NULL, &cartridge) != CTG_OK) return fprintf(stderr, "open: %s\n", ctg_last_error_(NULL)), 1;
  if (ctg_session_begin_(cartridge, NULL, &session) != CTG_OK) return fprintf(stderr, "session: %s\n", ctg_last_error_(cartridge)), 1;

  float query[DIM];                       /* the host owns the input and lends it for the call */
  for (int i = 0; i < DIM; i++) query[i] = (float)((i * 37) % 17) - 8.0f;
  ctg_buffer input = {.size = sizeof input, .data = query, .len = sizeof query};
  ctg_result* result = NULL;
  if (ctg_infer_(session, &input, &result) != CTG_OK) return fprintf(stderr, "infer: %s\n", ctg_last_error_(session)), 1;

  ctg_buffer out = {.size = sizeof out};  /* a view the cartridge owns until the result is released */
  ctg_result_get_payload_(result, &out);
  for (size_t i = 0; i < out.len / 12 && i < TOP_K; i++) {
    unsigned long long id; float score;
    memcpy(&id, (const char*)out.data + 12 * i, 8);
    memcpy(&score, (const char*)out.data + 12 * i + 8, 4);
    printf("%2zu  id %llu  score %.4f\n", i + 1, id, score);
  }
  ctg_result_release_(result);
  ctg_session_end_(session);
  ctg_close_(cartridge);
  return 0;
}
