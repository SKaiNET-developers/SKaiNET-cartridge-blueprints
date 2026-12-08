/* Compiles against the unmodified spec header and links the Rust runtime:
 * proves the exported symbols match the normative prototypes.
 *   cc -I <SKaiNET-cartridge>/cartridge-abi/include tests/abi_check.c \
 *      -L target/release -lturbovec_cartridge -o target/abi_check
 */
#include <stdio.h>
#include <string.h>
#include "cartridge_abi.h"

int main(void) {
  if (ctg_abi_version() != ((CTG_ABI_MAJOR << 16) | CTG_ABI_MINOR)) return 1;
  const char* d = ctg_descriptor_json();
  if (!d || d[0] != '{') return 2;
  ctg_preflight_report r = { sizeof r, -1, NULL };
  if (ctg_preflight("/nonexistent-pack", &r) != CTG_E_PREFLIGHT || r.ok != 0 || !r.detail) return 3;
  ctg_cartridge* c = NULL;
  if (ctg_open("/nonexistent-pack", NULL, &c) != CTG_E_LOAD || c != NULL) return 4;
  if (strlen(ctg_last_error(NULL)) == 0) return 5;
  ctg_preflight_report small = { 1, -1, NULL };
  if (ctg_preflight("/nonexistent-pack", &small) != CTG_E_ABI_MISMATCH) return 6;
  printf("abi_check ok: %zu descriptor bytes, preflight detail: %s\n", strlen(d), r.detail);
  return 0;
}
