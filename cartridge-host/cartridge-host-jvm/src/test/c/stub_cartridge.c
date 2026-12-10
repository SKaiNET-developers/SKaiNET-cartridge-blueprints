/* The test cartridge of cartridge-host-jvm: every function of cartridge_abi.h, with behaviour simple enough to
 * predict from a test. Not a model, and not a conformant cartridge: it answers both the batch and the streaming calls.
 *
 *   ctg_infer   returns the input reversed. An empty input is CTG_E_INVALID_ARG. The input "wait" blocks until
 *               ctg_cancel (CTG_E_CANCELLED), or 10 s (CTG_E_BACKEND).
 *   ctg_push    queues the chunk; ctg_pull returns queued chunks as PARTIAL results, oldest first.
 *   ctg_flush   after the queue is drained, one FINAL result: the number of bytes pushed, as 8 bytes little-endian.
 *   A file .stub-fail-preflight or .stub-fail-open in pack_dir makes that call fail. (Entries at the pack root
 *   whose name begins with a dot are outside the manifest, ADR-012.)
 */
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "cartridge_abi.h"
#include "stub_descriptor.h"

#define EXPORT __attribute__((visibility("default")))
#define ERR_LEN 160
#define QUEUE 8

/* Both handles begin with the message buffer, so ctg_last_error can read it from either. */
struct ctg_cartridge { char err[ERR_LEN]; };
struct ctg_session {
  char err[ERR_LEN];
  atomic_int cancelled;
  int flushed, final_sent;
  uint64_t pushed;
  ctg_result* queue[QUEUE];
  int head, count;
};
struct ctg_result { ctg_result_kind kind; size_t len; unsigned char* data; };

static char process_err[ERR_LEN];
static char preflight_detail[ERR_LEN];

static ctg_status fail(char* err, ctg_status status, const char* message) {
  snprintf(err, ERR_LEN, "%s", message);
  return status;
}

static int marker(const char* pack_dir, const char* name) {
  char path[4096];
  snprintf(path, sizeof path, "%s/%s", pack_dir, name);
  return access(path, F_OK) == 0;
}

static ctg_result* result_new(ctg_result_kind kind, const unsigned char* data, size_t len) {
  ctg_result* r = malloc(sizeof *r);
  r->kind = kind;
  r->len = len;
  r->data = malloc(len ? len : 1);
  if (len) memcpy(r->data, data, len);
  return r;
}

EXPORT uint32_t ctg_abi_version(void) { return ((uint32_t)STUB_ABI_MAJOR << 16) | CTG_ABI_MINOR; }

EXPORT const char* ctg_descriptor_json(void) { return STUB_DESCRIPTOR; }

EXPORT ctg_status ctg_preflight(const char* pack_dir, ctg_preflight_report* report) {
  if (!pack_dir || !report || report->size < sizeof *report) return fail(process_err, CTG_E_INVALID_ARG, "stub: bad preflight arguments");
  if (marker(pack_dir, ".stub-fail-preflight")) {
    snprintf(preflight_detail, sizeof preflight_detail, "stub: this machine lacks the imaginary accelerator");
    report->ok = 0;
    report->detail = preflight_detail;
    return CTG_E_PREFLIGHT;
  }
  report->ok = 1;
  report->detail = NULL;
  return CTG_OK;
}

EXPORT ctg_status ctg_open(const char* pack_dir, const ctg_open_options* opts, ctg_cartridge** out) {
  (void)opts;
  if (!pack_dir || !out) return fail(process_err, CTG_E_INVALID_ARG, "stub: bad open arguments");
  if (marker(pack_dir, ".stub-fail-open")) return fail(process_err, CTG_E_LOAD, "stub: the model file is damaged");
  *out = calloc(1, sizeof **out);
  return CTG_OK;
}

EXPORT ctg_status ctg_close(ctg_cartridge* cartridge) {
  if (!cartridge) return fail(process_err, CTG_E_INVALID_ARG, "stub: close of NULL");
  free(cartridge);
  return CTG_OK;
}

EXPORT ctg_status ctg_session_begin(ctg_cartridge* cartridge, const ctg_session_options* opts, ctg_session** out) {
  (void)opts;
  if (!cartridge || !out) return fail(process_err, CTG_E_INVALID_ARG, "stub: bad session arguments");
  *out = calloc(1, sizeof **out);
  return CTG_OK;
}

EXPORT void ctg_result_release(ctg_result* result) {
  if (!result) return;
  free(result->data);
  free(result);
}

EXPORT ctg_status ctg_session_end(ctg_session* session) {
  if (!session) return fail(process_err, CTG_E_INVALID_ARG, "stub: end of NULL");
  for (int i = 0; i < session->count; i++) ctg_result_release(session->queue[(session->head + i) % QUEUE]);
  free(session);
  return CTG_OK;
}

EXPORT ctg_result_kind ctg_result_get_kind(const ctg_result* result) { return result->kind; }

EXPORT ctg_status ctg_result_get_payload(const ctg_result* result, ctg_buffer* out_view) {
  if (!result || !out_view || out_view->size < sizeof *out_view) return CTG_E_INVALID_ARG;
  out_view->data = result->data;
  out_view->len = result->len;
  return CTG_OK;
}

EXPORT ctg_status ctg_infer(ctg_session* session, const ctg_buffer* input, ctg_result** out) {
  if (!session || !input || !out || input->size < sizeof *input) return CTG_E_INVALID_ARG;
  if (atomic_load(&session->cancelled)) return fail(session->err, CTG_E_STATE, "stub: the session was cancelled");
  if (input->len == 0) return fail(session->err, CTG_E_INVALID_ARG, "stub: empty input");
  if (input->len == 4 && memcmp(input->data, "wait", 4) == 0) {
    for (int i = 0; i < 10000; i++) {
      if (atomic_load(&session->cancelled)) return fail(session->err, CTG_E_CANCELLED, "stub: cancelled while waiting");
      usleep(1000);
    }
    return fail(session->err, CTG_E_BACKEND, "stub: nobody cancelled");
  }
  ctg_result* r = result_new(CTG_RESULT_FINAL, input->data, input->len);
  for (size_t i = 0; i < r->len / 2; i++) {
    unsigned char t = r->data[i];
    r->data[i] = r->data[r->len - 1 - i];
    r->data[r->len - 1 - i] = t;
  }
  *out = r;
  return CTG_OK;
}

EXPORT ctg_status ctg_push(ctg_session* session, const ctg_buffer* chunk) {
  if (!session || !chunk || chunk->size < sizeof *chunk) return CTG_E_INVALID_ARG;
  if (session->flushed) return fail(session->err, CTG_E_STATE, "stub: push after flush");
  if (session->count == QUEUE) return fail(session->err, CTG_E_BACKEND, "stub: queue full, pull first");
  session->queue[(session->head + session->count++) % QUEUE] = result_new(CTG_RESULT_PARTIAL, chunk->data, chunk->len);
  session->pushed += chunk->len;
  return CTG_OK;
}

EXPORT ctg_status ctg_pull(ctg_session* session, ctg_result** out) {
  if (!session || !out) return CTG_E_INVALID_ARG;
  *out = NULL;
  if (session->count > 0) {
    *out = session->queue[session->head];
    session->head = (session->head + 1) % QUEUE;
    session->count--;
  } else if (session->flushed && !session->final_sent) {
    unsigned char total[8];
    for (int i = 0; i < 8; i++) total[i] = (unsigned char)(session->pushed >> (8 * i));
    *out = result_new(CTG_RESULT_FINAL, total, sizeof total);
    session->final_sent = 1;
  }
  return CTG_OK;
}

EXPORT ctg_status ctg_flush(ctg_session* session) {
  if (!session) return CTG_E_INVALID_ARG;
  session->flushed = 1;
  return CTG_OK;
}

EXPORT ctg_status ctg_cancel(ctg_session* session) {
  if (!session) return CTG_E_INVALID_ARG;
  atomic_store(&session->cancelled, 1);
  return CTG_OK;
}

EXPORT const char* ctg_last_error(const void* cartridge_or_session) {
  return cartridge_or_session ? (const char*)cartridge_or_session : process_err;
}
