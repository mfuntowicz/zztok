use std::ptr;

use tokbench_core::{Build, Class, Engine, Ids, Info, Model, Padding, Unsupported};

const ZZ_OK: ZzStatus = 0;
const ZZ_ERR_SPACE_LEFT: ZzStatus = 5;
const DEFAULT_CACHE_CAPACITY: usize = 4096;
const MAX_ENCODE_RETRIES: usize = 2;

type ZzStatus = std::os::raw::c_int;

#[repr(C)]
struct ZztokModelOpaque {
    _private: [u8; 0],
}

#[repr(C)]
struct ZztokWorkerOpaque {
    _private: [u8; 0],
}

#[repr(C)]
struct ZztokWorkerOptions {
    cache_capacity: u32,
    backend: u32,
}

extern "C" {
    fn zztok_model_from_json(
        json: *const u8,
        json_len: usize,
        out_model: *mut *mut ZztokModelOpaque,
    ) -> ZzStatus;
    fn zztok_model_destroy(model: *mut ZztokModelOpaque);
    fn zztok_worker_new(
        model: *const ZztokModelOpaque,
        options: ZztokWorkerOptions,
        out_worker: *mut *mut ZztokWorkerOpaque,
    ) -> ZzStatus;
    fn zztok_worker_destroy(worker: *mut ZztokWorkerOpaque);
    // Engine::encode supplies &str, so its bytes satisfy the trusted UTF-8
    // precondition and remain borrowed for exactly the duration of the call.
    fn zztok_encode_valid_utf8(
        worker: *mut ZztokWorkerOpaque,
        text: *const u8,
        text_len: usize,
        out_ids: *mut u32,
        out_cap: usize,
        out_len: *mut usize,
        required_ids: *mut usize,
    ) -> ZzStatus;
    fn zztok_decode(
        worker: *mut ZztokWorkerOpaque,
        ids: *const u32,
        id_count: usize,
        out_bytes: *mut u8,
        out_cap: usize,
        out_len: *mut usize,
        required_bytes: *mut usize,
    ) -> ZzStatus;
}

struct ModelHandle(*mut ZztokModelOpaque);

// The C ABI guarantees that a constructed model is immutable and read-only
// when shared by any number of workers.
unsafe impl Send for ModelHandle {}
unsafe impl Sync for ModelHandle {}

impl Drop for ModelHandle {
    fn drop(&mut self) {
        unsafe { zztok_model_destroy(self.0) }
    }
}

struct WorkerHandle(*mut ZztokWorkerOpaque);

// A worker owns heap scratch rather than borrowing from itself or its model.
// Moving this handle therefore moves no internal pointers; Engine::encode and
// Engine::decode still require exclusive access because workers are not
// thread-safe.
unsafe impl Send for WorkerHandle {}

impl Drop for WorkerHandle {
    fn drop(&mut self) {
        unsafe { zztok_worker_destroy(self.0) }
    }
}

pub struct Adapter {
    worker: Option<WorkerHandle>,
    _model: ModelHandle,
    name: &'static str,
}

impl Adapter {
    fn build_named(
        model: &Model,
        cache_capacity: usize,
        name: &'static str,
    ) -> Result<Box<dyn Engine>, Unsupported> {
        let path = model.tokenizer_json();
        let json = std::fs::read(&path).map_err(|error| {
            Unsupported(format!("cannot read {}: {error}", path.display()))
        })?;
        let cache_capacity = u32::try_from(cache_capacity).map_err(|_| {
            Unsupported(format!(
                "cache capacity {cache_capacity} exceeds the C ABI's u32 limit"
            ))
        })?;

        let mut model_pointer = ptr::null_mut();
        let status = unsafe {
            zztok_model_from_json(json.as_ptr(), json.len(), &mut model_pointer)
        };
        if status != ZZ_OK {
            return Err(status_error("zztok_model_from_json", status));
        }
        if model_pointer.is_null() {
            return Err(Unsupported(
                "zztok_model_from_json returned ZZ_OK with a null model".into(),
            ));
        }
        let model = ModelHandle(model_pointer);

        let options = ZztokWorkerOptions {
            cache_capacity,
            backend: 0, // ZZTOK_BACKEND_AUTO.
        };
        let mut worker_pointer = ptr::null_mut();
        let status = unsafe { zztok_worker_new(model.0, options, &mut worker_pointer) };
        if status != ZZ_OK {
            return Err(status_error("zztok_worker_new", status));
        }
        if worker_pointer.is_null() {
            return Err(Unsupported(
                "zztok_worker_new returned ZZ_OK with a null worker".into(),
            ));
        }

        Ok(Box::new(Adapter {
            worker: Some(WorkerHandle(worker_pointer)),
            _model: model,
            name,
        }))
    }

    fn worker(&mut self) -> *mut ZztokWorkerOpaque {
        self.worker
            .as_mut()
            .expect("worker is present until Adapter::drop")
            .0
    }
}

impl Build for Adapter {
    fn build(model: &Model) -> Result<Box<dyn Engine>, Unsupported> {
        Self::build_named(model, DEFAULT_CACHE_CAPACITY, "zztok")
    }

    fn build_with_cache_capacity(
        model: &Model,
        cache_capacity: Option<usize>,
    ) -> Result<Box<dyn Engine>, Unsupported> {
        match cache_capacity {
            Some(capacity) => Self::build_named(model, capacity, "zztok"),
            None => Self::build(model),
        }
    }

    fn build_without_cache(model: &Model) -> Result<Box<dyn Engine>, Unsupported> {
        Self::build_named(model, 0, "zztok-no-cache")
    }
}

impl Engine for Adapter {
    fn info(&self) -> Info {
        Info {
            name: self.name,
            version: "0.1.0 (zig 0.17.1)",
            lang: "zig",
            class: Class::Native,
            url: "https://github.com/mfuntowicz/zztok",
            also_computes: "",
            internally_parallel: false,
        }
    }

    fn encode(&mut self, text: &str, out: &mut Ids) {
        let initial_capacity = text.len().saturating_mul(2).saturating_add(64);
        out.reserve(initial_capacity);

        let mut retries = 0;
        loop {
            let previous_len = out.len();
            let available = out.capacity() - previous_len;
            let mut written = 0usize;
            let mut required = 0usize;
            let status = unsafe {
                zztok_encode_valid_utf8(
                    self.worker(),
                    text.as_ptr(),
                    text.len(),
                    out.as_mut_ptr().add(previous_len),
                    available,
                    &mut written,
                    &mut required,
                )
            };

            if status == ZZ_OK {
                assert!(
                    written <= available,
                    "zztok_encode_valid_utf8 overfilled its output"
                );
                unsafe { out.set_len(previous_len + written) };
                return;
            }
            if status != ZZ_ERR_SPACE_LEFT {
                panic!(
                    "zztok_encode_valid_utf8 failed with {}",
                    status_description(status)
                );
            }
            if retries == MAX_ENCODE_RETRIES {
                panic!(
                    "zztok_encode_valid_utf8 still requested space after \
                     {MAX_ENCODE_RETRIES} retries: \
                     {required} ids required for {} text bytes",
                    text.len()
                );
            }
            if required <= available {
                panic!(
                    "zztok_encode_valid_utf8 returned ZZ_ERR_SPACE_LEFT although {required} \
                     ids fit in \
                     {available} slots"
                );
            }

            // Vec::reserve is relative to len, so reserve the whole required
            // count rather than only the shortfall against the old capacity.
            out.reserve(required);
            retries += 1;
        }
    }

    fn decode(&mut self, ids: &[u32], out: &mut String) -> Result<(), Unsupported> {
        // Leave ample room above tokbench's loose four-bytes-per-id estimate,
        // then use the ABI's exact SPACE_LEFT response only for unusually long
        // or fragmented tokens. Spare capacity avoids zeroing unused memory.
        let initial_capacity = ids.len().saturating_mul(8).saturating_add(64);
        let mut scratch = Vec::with_capacity(initial_capacity);
        let mut retries = 0;
        loop {
            let mut written = 0usize;
            let mut required = 0usize;
            let status = unsafe {
                zztok_decode(
                    self.worker(),
                    ids.as_ptr(),
                    ids.len(),
                    scratch.as_mut_ptr(),
                    scratch.capacity(),
                    &mut written,
                    &mut required,
                )
            };
            if status == ZZ_OK {
                if written > scratch.capacity() {
                    return Err(Unsupported(format!(
                        "zztok_decode reported {written} bytes in a {}-byte buffer",
                        scratch.capacity()
                    )));
                }
                // SAFETY: ZZ_OK guarantees that exactly `written` bytes at the
                // start of the spare capacity were initialized by zztok_decode.
                unsafe { scratch.set_len(written) };

                let decoded = match String::from_utf8(scratch) {
                    Ok(decoded) => decoded,
                    Err(error) => {
                        // Provisional until docs/oracle-semantics.md pins invalid-UTF-8
                        // decode behavior; tokenizers exposes a Rust String, so lossy
                        // conversion is the default interoperability behavior.
                        String::from_utf8_lossy(error.as_bytes()).into_owned()
                    }
                };
                out.push_str(&decoded);
                return Ok(());
            }
            if status != ZZ_ERR_SPACE_LEFT {
                return Err(status_error("zztok_decode", status));
            }
            if retries == 2 {
                return Err(Unsupported(format!(
                    "zztok_decode still requested space after 2 retries: \
                     {required} bytes required for {} ids",
                    ids.len()
                )));
            }
            if required <= scratch.capacity() {
                return Err(Unsupported(format!(
                    "zztok_decode returned ZZ_ERR_SPACE_LEFT although {required} bytes fit in \
                     {} bytes",
                    scratch.capacity()
                )));
            }

            // The length is still zero, so this reserves the full exact size
            // reported by the ABI rather than merely adding a shortfall.
            scratch.reserve(required);
            retries += 1;
        }
    }

    fn set_threads(&mut self, _threads: usize) -> bool {
        false
    }

    fn has_native_batch(&self) -> bool {
        false
    }

    fn set_padding(&mut self, padding: Padding) -> bool {
        matches!(padding, Padding::Off)
    }

    // encode_batch intentionally uses the trait's default scalar loop.
}

impl Drop for Adapter {
    fn drop(&mut self) {
        // The model must outlive its worker; take() destroys the worker before
        // the remaining fields are dropped in declaration order.
        drop(self.worker.take());
    }
}

fn status_error(operation: &str, status: ZzStatus) -> Unsupported {
    Unsupported(format!(
        "{operation} failed with {}",
        status_description(status)
    ))
}

fn status_description(status: ZzStatus) -> String {
    match status {
        0 => "ZZ_OK".into(),
        1 => "ZZ_ERR_NOMEM".into(),
        2 => "ZZ_ERR_INVALID_ARG".into(),
        3 => "ZZ_ERR_BAD_IMAGE".into(),
        4 => "ZZ_ERR_UNSUPPORTED_MODEL".into(),
        5 => "ZZ_ERR_SPACE_LEFT".into(),
        6 => "ZZ_ERR_INVALID_ID".into(),
        7 => "ZZ_ERR_IO".into(),
        _ => format!("ZZ_ERR_UNKNOWN({status})"),
    }
}
