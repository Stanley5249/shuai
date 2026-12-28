//! A fork-join pool whose helpers borrow from the caller's stack.
#![expect(unsafe_code, reason = "tasks borrow from a stack that waits for them")]

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

struct Completion {
    remaining: AtomicUsize,
    notified: std::sync::atomic::AtomicBool,
    lock: Mutex<()>,
    cv: Condvar,
    panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
}

impl Completion {
    fn new(count: usize) -> Self {
        Self {
            remaining: AtomicUsize::new(count),
            notified: std::sync::atomic::AtomicBool::new(count == 0),
            lock: Mutex::new(()),
            cv: Condvar::new(),
            panic: Mutex::new(None),
        }
    }

    fn record_panic(&self, payload: Box<dyn std::any::Any + Send>) {
        let mut slot = self
            .panic
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if slot.is_none() {
            *slot = Some(payload);
        }
    }

    fn take_panic(&self) -> Option<Box<dyn std::any::Any + Send>> {
        self.panic
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }

    fn finish_one(&self) {
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            {
                let _guard = self.lock.lock().expect("completion lock not poisoned");
                self.cv.notify_one();
            }
            // Final access to `self`; `wait()` never returns before observing `true`.
            self.notified.store(true, Ordering::Release);
        }
    }

    fn wait(&self) {
        for _ in 0..4_000 {
            if self.notified.load(Ordering::Acquire) {
                return;
            }
            std::hint::spin_loop();
        }
        {
            let mut guard = self.lock.lock().expect("completion lock not poisoned");
            while self.remaining.load(Ordering::Acquire) > 0 {
                guard = self.cv.wait(guard).expect("completion lock not poisoned");
            }
        }
        while !self.notified.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
    }
}

struct WaitOnDrop<'a>(&'a Completion);

impl Drop for WaitOnDrop<'_> {
    fn drop(&mut self) {
        self.0.wait();
    }
}

struct FinishOnDrop(*const Completion);

impl Drop for FinishOnDrop {
    fn drop(&mut self) {
        // SAFETY: caller's `WaitOnDrop` keeps `*self.0` alive until `finish_one()` completes.
        unsafe { (*self.0).finish_one() };
    }
}

struct RawTask {
    func: unsafe fn(usize, usize),
    ctx: usize,
    chunk: usize,
    done: *const Completion,
}

// SAFETY: `RawTask` is only waited on synchronously inside `ForkPool::parallel_for` before
// any referenced stack data goes out of scope.
unsafe impl Send for RawTask {}

struct ForkQueue {
    tasks: VecDeque<RawTask>,
    shutdown: bool,
}

/// Threads that help one another with the parts of a forward pass, so that few games still use
/// the whole machine.
pub struct ForkPool {
    total_threads: usize,
    games: usize,
    queue: Arc<(Mutex<ForkQueue>, Condvar)>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl std::fmt::Debug for ForkPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ForkPool")
            .field("total_threads", &self.total_threads)
            .finish_non_exhaustive()
    }
}

impl ForkPool {
    /// Starts the helpers for `games` at the same time, which share the threads evenly.
    ///
    /// # Panics
    /// Panics if a thread cannot start.
    #[must_use]
    pub fn start(total_threads: usize, games: usize) -> Arc<Self> {
        let queue = Arc::new((
            Mutex::new(ForkQueue {
                tasks: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let helper_count = total_threads.saturating_sub(1);
        let mut workers = Vec::with_capacity(helper_count);
        for _ in 0..helper_count {
            let queue = Arc::clone(&queue);
            workers.push(std::thread::spawn(move || {
                loop {
                    let task = {
                        let (lock, cv) = &*queue;
                        let mut q = lock.lock().expect("fork queue not poisoned");
                        while q.tasks.is_empty() && !q.shutdown {
                            q = cv.wait(q).expect("fork queue not poisoned");
                        }
                        if q.tasks.is_empty() && q.shutdown {
                            return;
                        }
                        q.tasks.pop_front()
                    };
                    if let Some(task) = task {
                        // Ensure `finish_one` always executes and worker survives task panics.
                        let _finish = FinishOnDrop(task.done);
                        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            // SAFETY: caller's `WaitOnDrop` blocks on `done` until all chunks end.
                            unsafe { (task.func)(task.ctx, task.chunk) };
                        }));
                        if let Err(payload) = res {
                            // SAFETY: `task.done` remains live until `_finish` drops below.
                            unsafe { (*task.done).record_panic(payload) };
                        }
                    }
                }
            }));
        }
        Arc::new(Self {
            total_threads,
            games,
            queue,
            workers,
        })
    }

    pub(super) fn desired_split(&self, max_chunks: usize) -> usize {
        if self.total_threads <= 1 || max_chunks <= 1 {
            return 1;
        }
        (self.total_threads / self.games.max(1)).clamp(1, max_chunks)
    }

    /// Runs `f(chunk_idx, split)` for `chunk_idx in 0..split` in parallel across idle helpers.
    pub(super) fn parallel_chunks<F>(&self, split: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        struct Ctx<'a, F> {
            f: &'a F,
            split: usize,
        }
        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(ctx_ptr: usize, chunk: usize) {
            // SAFETY: `ctx_ptr` points to live `Ctx` on caller's stack until `done.wait()`.
            let ctx = unsafe { &*(ctx_ptr as *const Ctx<'_, F>) };
            (ctx.f)(chunk, ctx.split);
        }

        if split <= 1 {
            f(0, 1);
            return;
        }

        let ctx = Ctx { f: &f, split };
        let ctx_addr = (&raw const ctx) as usize;
        let done = Completion::new(split - 1);
        let done_ptr = &raw const done;
        {
            let (lock, cv) = &*self.queue;
            let mut q = lock.lock().expect("fork queue not poisoned");
            for chunk in 1..split {
                q.tasks.push_back(RawTask {
                    func: trampoline::<F>,
                    ctx: ctx_addr,
                    chunk,
                    done: done_ptr,
                });
            }
            if split == 2 {
                cv.notify_one();
            } else {
                cv.notify_all();
            }
        }
        // Always wait for all helpers before unwinding `ctx` and `done` off the stack.
        let wait_guard = WaitOnDrop(&done);
        f(0, split);
        drop(wait_guard);
        if let Some(payload) = done.take_panic() {
            std::panic::resume_unwind(payload);
        }
    }
}

impl Drop for ForkPool {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.queue;
            let mut q = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            q.shutdown = true;
            cv.notify_all();
        }
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}
