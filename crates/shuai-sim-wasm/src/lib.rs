//! Runs a [`Sandbox`](shuai_sim::sandbox::Sandbox) from JavaScript, without bindings to
//! generate. An instance of the module holds one game.
//!
//! JavaScript writes a JSON [`Request`](request::Request) into a buffer from
//! [`allocate`] and passes it to [`call`], which returns a JSON reply. Both numbers of
//! that reply's location are packed into one 64-bit result. [`release`] frees it.

pub mod request;

use std::cell::RefCell;

thread_local! {
    static HOST: RefCell<request::Host> = RefCell::default();
}

/// Reserves `length` bytes that the caller fills with a request.
#[unsafe(no_mangle)]
pub extern "C" fn allocate(length: usize) -> *mut u8 {
    Box::into_raw(vec![0_u8; length].into_boxed_slice()).cast()
}

/// Frees a buffer from [`allocate`] or a reply from [`call`].
///
/// # Safety
/// `start` and `length` must describe one such buffer, which nothing uses afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn release(start: *mut u8, length: usize) {
    let buffer = std::ptr::slice_from_raw_parts_mut(start, length);
    // SAFETY: Every buffer this module hands out is a boxed slice of this length.
    drop(unsafe { Box::from_raw(buffer) });
}

/// Handles the request in a buffer from [`allocate`], and frees that buffer.
///
/// Returns the reply's address in the upper 32 bits and its length in the lower ones.
///
/// # Safety
/// `start` and `length` must describe a buffer from [`allocate`], which nothing uses
/// afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn call(start: *mut u8, length: usize) -> u64 {
    // SAFETY: The caller keeps the same promise.
    unsafe { reply(start, length, request::Host::handle) }
}

/// Loads the network of the bot `shuai` from a buffer like [`call`], and replies like it.
///
/// # Safety
/// `start` and `length` must describe a buffer from [`allocate`], which nothing uses
/// afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn load_network(start: *mut u8, length: usize) -> u64 {
    // SAFETY: The caller keeps the same promise.
    unsafe { reply(start, length, request::Host::load_network) }
}

unsafe fn reply(
    start: *mut u8,
    length: usize,
    answer: impl FnOnce(&mut request::Host, &[u8]) -> Vec<u8>,
) -> u64 {
    let buffer = std::ptr::slice_from_raw_parts_mut(start, length);
    // SAFETY: The caller passes a boxed slice from `allocate`.
    let request = unsafe { Box::from_raw(buffer) };
    let reply = HOST.with_borrow_mut(|host| answer(host, &request));
    let length = reply.len() as u64;
    let start = Box::into_raw(reply.into_boxed_slice()).cast::<u8>();
    (start as u64) << 32 | length
}
