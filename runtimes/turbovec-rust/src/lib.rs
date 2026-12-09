//! Cartridge Runtime ABI 0.1 (`cartridge_abi.h`) over a frozen turbovec index.
//!
//! Spike for the question "can a non-Kotlin runtime be a cartridge?". The pack
//! is read-only: `ctg_open` loads `artifacts/other/index.tvim`, `ctg_infer`
//! takes `nq × dim` little-endian f32 and returns `nq × top_k` records of
//! `(id u64, score f32)`. `top_k` and `dim` come from the embedded descriptor,
//! because the ABI has no per-call options.

use std::ffi::{c_char, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use turbovec::IdMapIndex;

const DESCRIPTOR: &str = concat!(include_str!(concat!(env!("OUT_DIR"), "/descriptor.json")), "\0");
const INDEX_REL: &str = "artifacts/other/index.tvim";

const CTG_ABI_MAJOR: u32 = 0;
const CTG_ABI_MINOR: u32 = 1;

pub type CtgStatus = i32;
const CTG_OK: CtgStatus = 0;
const CTG_E_INVALID_ARG: CtgStatus = -1;
const CTG_E_UNSUPPORTED: CtgStatus = -2;
const CTG_E_PREFLIGHT: CtgStatus = -3;
const CTG_E_LOAD: CtgStatus = -4;
const CTG_E_BACKEND: CtgStatus = -5;
const CTG_E_CANCELLED: CtgStatus = -6;
const CTG_E_STATE: CtgStatus = -7;
const CTG_E_ABI_MISMATCH: CtgStatus = -8;
const CTG_E_INTERNAL: CtgStatus = -99;

const CTG_RESULT_FINAL: i32 = 2;

#[repr(C)]
pub struct CtgPreflightReport {
    size: usize,
    ok: i32,
    detail: *const c_char,
}

#[repr(C)]
pub struct CtgOpenOptions {
    size: usize,
    flags: u32,
}

#[repr(C)]
pub struct CtgSessionOptions {
    size: usize,
    flags: u32,
}

#[repr(C)]
pub struct CtgBuffer {
    size: usize,
    data: *const c_void,
    len: usize,
}

const MAGIC_CARTRIDGE: u32 = 0x4354_4743; // "CTGC"
const MAGIC_SESSION: u32 = 0x4354_4753; // "CTGS"

/// First field of both handle types is the magic, so `ctg_last_error` can
/// tell a cartridge from a session through a `const void*`.
#[repr(C)]
pub struct Cartridge {
    magic: u32,
    index: IdMapIndex,
    dim: usize,
    top_k: usize,
    sessions: AtomicUsize,
    last_error: Mutex<CString>,
}

#[repr(C)]
pub struct Session {
    magic: u32,
    cartridge: *const Cartridge,
    cancelled: AtomicBool,
    last_error: Mutex<CString>,
}

pub struct CtgResult {
    payload: Vec<u8>,
}

static PROCESS_ERROR: Mutex<Option<CString>> = Mutex::new(None);
static PREFLIGHT_DETAIL: Mutex<Option<CString>> = Mutex::new(None);

fn cstring(msg: &str) -> CString {
    CString::new(msg.replace('\0', " ")).unwrap_or_default()
}

fn set_process_error(msg: &str) {
    if let Ok(mut g) = PROCESS_ERROR.lock() {
        *g = Some(cstring(msg));
    }
}

fn set_handle_error(slot: &Mutex<CString>, msg: &str) {
    if let Ok(mut g) = slot.lock() {
        *g = cstring(msg);
    }
}

/// Run `f`, turning a panic into `CTG_E_INTERNAL` so it never unwinds into C.
fn guard(f: impl FnOnce() -> CtgStatus) -> CtgStatus {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(s) => s,
        Err(_) => {
            set_process_error("internal panic");
            CTG_E_INTERNAL
        }
    }
}

/// Integer value of `"key":<digits>` in the embedded compact descriptor.
fn descriptor_uint(key: &str) -> Option<usize> {
    let needle = format!("\"{key}\":");
    let rest = DESCRIPTOR[DESCRIPTOR.find(&needle)? + needle.len()..].trim_start();
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

unsafe fn pack_path(pack_dir: *const c_char) -> Result<PathBuf, String> {
    if pack_dir.is_null() {
        return Err("pack_dir is NULL".into());
    }
    let s = CStr::from_ptr(pack_dir)
        .to_str()
        .map_err(|_| "pack_dir is not UTF-8".to_string())?;
    Ok(PathBuf::from(s))
}

/// Checks that need no index load: the pack's descriptor is the embedded one
/// and the index artifact is present.
fn check_pack(pack: &Path) -> Result<(), String> {
    let on_disk = std::fs::read_to_string(pack.join("descriptor.json"))
        .map_err(|e| format!("descriptor.json: {e}"))?;
    let embedded = DESCRIPTOR.trim_end_matches('\0').trim_end();
    if on_disk.trim_end() != embedded {
        return Err("descriptor.json differs from the descriptor embedded in the runtime".into());
    }
    let index = pack.join(INDEX_REL);
    if !index.is_file() {
        return Err(format!("{INDEX_REL} is missing"));
    }
    Ok(())
}

// ---------------------------------------------------------------- identity --

#[no_mangle]
pub extern "C" fn ctg_abi_version() -> u32 {
    (CTG_ABI_MAJOR << 16) | CTG_ABI_MINOR
}

#[no_mangle]
pub extern "C" fn ctg_descriptor_json() -> *const c_char {
    DESCRIPTOR.as_ptr().cast()
}

// --------------------------------------------------------------- preflight --

/// # Safety
/// `pack_dir` must be a NUL-terminated string and `report` a valid pointer.
#[no_mangle]
pub unsafe extern "C" fn ctg_preflight(
    pack_dir: *const c_char,
    report: *mut CtgPreflightReport,
) -> CtgStatus {
    guard(|| {
        if report.is_null() {
            return CTG_E_INVALID_ARG;
        }
        if (*report).size < std::mem::size_of::<CtgPreflightReport>() {
            return CTG_E_ABI_MISMATCH;
        }
        let outcome = pack_path(pack_dir).and_then(|p| check_pack(&p));
        match outcome {
            Ok(()) => {
                (*report).ok = 1;
                (*report).detail = std::ptr::null();
                CTG_OK
            }
            Err(msg) => {
                (*report).ok = 0;
                let mut g = PREFLIGHT_DETAIL.lock().unwrap_or_else(|e| e.into_inner());
                *g = Some(cstring(&msg));
                (*report).detail = g.as_ref().map_or(std::ptr::null(), |c| c.as_ptr());
                set_process_error(&msg);
                CTG_E_PREFLIGHT
            }
        }
    })
}

// --------------------------------------------------------------- lifecycle --

/// # Safety
/// `pack_dir` must be a NUL-terminated string, `opts` NULL or valid, `out` valid.
#[no_mangle]
pub unsafe extern "C" fn ctg_open(
    pack_dir: *const c_char,
    opts: *const CtgOpenOptions,
    out: *mut *mut Cartridge,
) -> CtgStatus {
    guard(|| {
        if out.is_null() {
            return CTG_E_INVALID_ARG;
        }
        *out = std::ptr::null_mut();
        if !opts.is_null() && (*opts).size < std::mem::size_of::<CtgOpenOptions>() {
            return CTG_E_ABI_MISMATCH;
        }
        let pack = match pack_path(pack_dir) {
            Ok(p) => p,
            Err(msg) => {
                set_process_error(&msg);
                return CTG_E_INVALID_ARG;
            }
        };
        if let Err(msg) = check_pack(&pack) {
            set_process_error(&msg);
            return CTG_E_LOAD;
        }
        let (Some(top_k), Some(dim)) = (
            descriptor_uint("top_k"),
            descriptor_uint("embedding_dimensions"),
        ) else {
            set_process_error("descriptor lacks attributes.top_k or embedding_dimensions");
            return CTG_E_LOAD;
        };
        let index = match IdMapIndex::load(pack.join(INDEX_REL)) {
            Ok(i) => i,
            Err(e) => {
                set_process_error(&format!("{INDEX_REL}: {e}"));
                return CTG_E_LOAD;
            }
        };
        if index.dim_opt() != Some(dim) {
            set_process_error(&format!(
                "index dim {:?} does not match descriptor dim {dim}",
                index.dim_opt()
            ));
            return CTG_E_LOAD;
        }
        *out = Box::into_raw(Box::new(Cartridge {
            magic: MAGIC_CARTRIDGE,
            index,
            dim,
            top_k,
            sessions: AtomicUsize::new(0),
            last_error: Mutex::new(CString::default()),
        }));
        CTG_OK
    })
}

/// # Safety
/// `cartridge` must come from `ctg_open` and not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn ctg_close(cartridge: *mut Cartridge) -> CtgStatus {
    guard(|| {
        if cartridge.is_null() || (*cartridge).magic != MAGIC_CARTRIDGE {
            return CTG_E_INVALID_ARG;
        }
        if (*cartridge).sessions.load(Ordering::SeqCst) != 0 {
            set_handle_error(&(*cartridge).last_error, "sessions are still open");
            return CTG_E_STATE;
        }
        (*cartridge).magic = 0;
        drop(Box::from_raw(cartridge));
        CTG_OK
    })
}

/// # Safety
/// `cartridge` must be a live handle, `opts` NULL or valid, `out` valid.
#[no_mangle]
pub unsafe extern "C" fn ctg_session_begin(
    cartridge: *mut Cartridge,
    opts: *const CtgSessionOptions,
    out: *mut *mut Session,
) -> CtgStatus {
    guard(|| {
        if cartridge.is_null() || out.is_null() || (*cartridge).magic != MAGIC_CARTRIDGE {
            return CTG_E_INVALID_ARG;
        }
        *out = std::ptr::null_mut();
        if !opts.is_null() && (*opts).size < std::mem::size_of::<CtgSessionOptions>() {
            return CTG_E_ABI_MISMATCH;
        }
        (*cartridge).sessions.fetch_add(1, Ordering::SeqCst);
        *out = Box::into_raw(Box::new(Session {
            magic: MAGIC_SESSION,
            cartridge,
            cancelled: AtomicBool::new(false),
            last_error: Mutex::new(CString::default()),
        }));
        CTG_OK
    })
}

/// # Safety
/// `session` must come from `ctg_session_begin` and not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn ctg_session_end(session: *mut Session) -> CtgStatus {
    guard(|| {
        if session.is_null() || (*session).magic != MAGIC_SESSION {
            return CTG_E_INVALID_ARG;
        }
        (*(*session).cartridge).sessions.fetch_sub(1, Ordering::SeqCst);
        (*session).magic = 0;
        drop(Box::from_raw(session));
        CTG_OK
    })
}

// ----------------------------------------------------------------- results --

/// # Safety
/// `result` must be a live result handle.
#[no_mangle]
pub unsafe extern "C" fn ctg_result_get_kind(_result: *const CtgResult) -> i32 {
    CTG_RESULT_FINAL
}

/// # Safety
/// `result` must be a live result handle and `out_view` valid.
#[no_mangle]
pub unsafe extern "C" fn ctg_result_get_payload(
    result: *const CtgResult,
    out_view: *mut CtgBuffer,
) -> CtgStatus {
    guard(|| {
        if result.is_null() || out_view.is_null() {
            return CTG_E_INVALID_ARG;
        }
        if (*out_view).size < std::mem::size_of::<CtgBuffer>() {
            return CTG_E_ABI_MISMATCH;
        }
        (*out_view).data = (*result).payload.as_ptr().cast();
        (*out_view).len = (*result).payload.len();
        CTG_OK
    })
}

/// # Safety
/// `result` must come from `ctg_infer` and not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn ctg_result_release(result: *mut CtgResult) {
    if !result.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(Box::from_raw(result))));
    }
}

// --------------------------------------------------------------- io: batch --

/// # Safety
/// `session` must be a live handle, `input` a valid buffer view, `out` valid.
#[no_mangle]
pub unsafe extern "C" fn ctg_infer(
    session: *mut Session,
    input: *const CtgBuffer,
    out: *mut *mut CtgResult,
) -> CtgStatus {
    guard(|| {
        if session.is_null() || (*session).magic != MAGIC_SESSION {
            return CTG_E_INVALID_ARG;
        }
        let sess = &*session;
        let fail = |status: CtgStatus, msg: &str| {
            set_handle_error(&sess.last_error, msg);
            status
        };
        if out.is_null() || input.is_null() {
            return fail(CTG_E_INVALID_ARG, "input or out is NULL");
        }
        *out = std::ptr::null_mut();
        if (*input).size < std::mem::size_of::<CtgBuffer>() {
            return fail(CTG_E_ABI_MISMATCH, "ctg_buffer.size too small");
        }
        if sess.cancelled.load(Ordering::SeqCst) {
            return fail(CTG_E_CANCELLED, "session was cancelled");
        }
        let cart = &*sess.cartridge;
        let row_bytes = cart.dim * 4;
        let len = (*input).len;
        if (*input).data.is_null() || len == 0 || len % row_bytes != 0 {
            return fail(
                CTG_E_INVALID_ARG,
                &format!("input must be a non-empty multiple of {row_bytes} bytes (f32 x {})", cart.dim),
            );
        }
        // Borrowed bytes may be unaligned: decode instead of casting.
        let bytes = std::slice::from_raw_parts((*input).data.cast::<u8>(), len);
        let queries: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let nq = len / row_bytes;

        let found = match cart.index.try_search(&queries, cart.top_k) {
            Ok(r) => r,
            Err(e) => return fail(CTG_E_BACKEND, &format!("search failed: {e:?}")),
        };
        if sess.cancelled.load(Ordering::SeqCst) {
            return fail(CTG_E_CANCELLED, "session was cancelled");
        }

        // Fixed shape nq x top_k; slots the index could not fill are padded.
        let mut payload = Vec::with_capacity(nq * cart.top_k * 12);
        for q in 0..nq {
            for j in 0..cart.top_k {
                let (id, score) = if q < found.nq && j < found.k {
                    (found.ids[q * found.k + j], found.scores[q * found.k + j])
                } else {
                    (u64::MAX, f32::NEG_INFINITY)
                };
                payload.extend_from_slice(&id.to_le_bytes());
                payload.extend_from_slice(&score.to_le_bytes());
            }
        }
        *out = Box::into_raw(Box::new(CtgResult { payload }));
        CTG_OK
    })
}

// ----------------------------------------------------------- io: streaming --

#[no_mangle]
pub extern "C" fn ctg_push(_session: *mut Session, _chunk: *const CtgBuffer) -> CtgStatus {
    CTG_E_UNSUPPORTED
}

#[no_mangle]
pub extern "C" fn ctg_pull(_session: *mut Session, _out: *mut *mut CtgResult) -> CtgStatus {
    CTG_E_UNSUPPORTED
}

#[no_mangle]
pub extern "C" fn ctg_flush(_session: *mut Session) -> CtgStatus {
    CTG_E_UNSUPPORTED
}

// ----------------------------------------------------------------- control --

/// # Safety
/// `session` must be a live handle. This is the only call legal from another thread.
#[no_mangle]
pub unsafe extern "C" fn ctg_cancel(session: *mut Session) -> CtgStatus {
    if session.is_null() || (*session).magic != MAGIC_SESSION {
        return CTG_E_INVALID_ARG;
    }
    (*session).cancelled.store(true, Ordering::SeqCst);
    CTG_OK
}

// ------------------------------------------------------------------ errors --

/// # Safety
/// `handle` must be NULL or a live cartridge or session handle.
#[no_mangle]
pub unsafe extern "C" fn ctg_last_error(handle: *const c_void) -> *const c_char {
    const EMPTY: &[u8] = b"\0";
    if handle.is_null() {
        return match PROCESS_ERROR.lock() {
            Ok(g) => g.as_ref().map_or(EMPTY.as_ptr().cast(), |c| c.as_ptr()),
            Err(_) => EMPTY.as_ptr().cast(),
        };
    }
    let slot = match *handle.cast::<u32>() {
        MAGIC_CARTRIDGE => &(*handle.cast::<Cartridge>()).last_error,
        MAGIC_SESSION => &(*handle.cast::<Session>()).last_error,
        _ => return EMPTY.as_ptr().cast(),
    };
    // The CString lives in the handle; the pointer stays valid until the next
    // failing call on the same handle replaces it.
    let ptr = match slot.lock() {
        Ok(g) => g.as_ptr(),
        Err(_) => EMPTY.as_ptr().cast(),
    };
    ptr
}
