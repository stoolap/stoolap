// Copyright 2025 Stoolap Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Error storage for FFI: the error a handle keeps, and the global error for
//! `stoolap_open` failures.

use std::cell::RefCell;
use std::ffi::CString;
use std::os::raw::c_char;

use crate::core::Error;

/// A failure as the C API reports it: its message, its kind (the name
/// `Error::kind()` gives) and whether running it again may succeed
pub(crate) struct LastError {
    message: CString,
    kind: CString,
    retryable: bool,
}

impl LastError {
    fn new(message: &str, kind: &str, retryable: bool) -> Self {
        LastError {
            message: CString::new(message.replace('\0', "\\0")).unwrap_or_default(),
            kind: CString::new(kind).unwrap_or_default(),
            retryable,
        }
    }
}

impl From<&Error> for LastError {
    fn from(e: &Error) -> Self {
        LastError::new(&e.to_string(), e.kind(), e.is_retryable())
    }
}

impl From<Error> for LastError {
    fn from(e: Error) -> Self {
        LastError::from(&e)
    }
}

/// A bad argument the C API itself refuses, with its own message
pub(crate) fn invalid_argument(message: &str) -> LastError {
    LastError::new(message, Error::InvalidArgument(String::new()).kind(), false)
}

/// A call on a transaction handle that was already committed or rolled back
pub(crate) fn transaction_ended() -> LastError {
    LastError::new(
        "transaction already ended",
        Error::TransactionEnded.kind(),
        false,
    )
}

/// A panic caught at the C API boundary, during `call`
pub(crate) fn panicked(call: &str) -> LastError {
    LastError::new(
        &format!("panic during {call}"),
        Error::internal(String::new()).kind(),
        false,
    )
}

pub(crate) fn message_ptr(error: &Option<LastError>) -> *const c_char {
    match error {
        Some(e) => e.message.as_ptr(),
        None => empty_cstr(),
    }
}

pub(crate) fn kind_ptr(error: &Option<LastError>) -> *const c_char {
    match error {
        Some(e) => e.kind.as_ptr(),
        None => empty_cstr(),
    }
}

pub(crate) fn retryable(error: &Option<LastError>) -> i32 {
    matches!(error, Some(e) if e.retryable) as i32
}

// Thread-local error for stoolap_open() failures (before a handle exists)
// and for stoolap_tx_commit/stoolap_tx_rollback failures (handle consumed).
// Thread-local storage ensures the returned pointer remains valid until the
// next API call on the same thread, without cross-thread races.
thread_local! {
    static THREAD_ERROR: RefCell<Option<LastError>> = const { RefCell::new(None) };
}

pub(crate) fn set_global_error(error: impl Into<LastError>) {
    let error = error.into();
    THREAD_ERROR.with(|cell| {
        *cell.borrow_mut() = Some(error);
    });
}

/// Called on entry by every call that reports its failure in the thread
/// slot, so the slot never answers with an earlier call's error
pub(crate) fn clear_global_error() {
    THREAD_ERROR.with(|cell| {
        cell.borrow_mut().take();
    });
}

pub(crate) fn set_global_panic(call: &str) {
    set_global_error(panicked(call));
}

pub(crate) fn global_error_ptr() -> *const c_char {
    THREAD_ERROR.with(|cell| message_ptr(&cell.borrow()))
}

pub(crate) fn global_kind_ptr() -> *const c_char {
    THREAD_ERROR.with(|cell| kind_ptr(&cell.borrow()))
}

pub(crate) fn global_retryable() -> i32 {
    THREAD_ERROR.with(|cell| retryable(&cell.borrow()))
}

/// Returns a pointer to a static empty C string.
pub(crate) fn empty_cstr() -> *const c_char {
    // SAFETY: b"\0" is a valid null-terminated C string.
    static EMPTY: &[u8] = b"\0";
    EMPTY.as_ptr() as *const c_char
}
