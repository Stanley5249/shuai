//! Threads that share many short jobs with little delay.
//!
//! PPO hands out work every few milliseconds. Rayon's threads give up their cores in between, and
//! Linux then runs several of them on one core, or lets another thread run for milliseconds.
//! These threads keep their cores while they wait for the next job, and [`Cores`] keeps other
//! threads away from them.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// How long threads wait on their cores for the next job. It is longer than the card needs for a
/// pass, so that they only sleep between phases.
const PATIENCE: Duration = Duration::from_millis(20);
/// How long they wait when other threads want the same cores.
const SHORT_PATIENCE: Duration = Duration::from_micros(50);

type Job = &'static (dyn Fn(usize) + Sync);

#[derive(Default)]
struct Shared {
    /// Counts the jobs. A new number starts the threads.
    turn: AtomicUsize,
    /// The current job, until no item is left. Threads join a job under this lock, so that the
    /// caller never waits for one that has not started.
    job: Mutex<Option<(Job, usize)>>,
    wake: Condvar,
    next: AtomicUsize,
    /// Helpers in the current job.
    busy: AtomicUsize,
    has_failed: AtomicBool,
    is_over: AtomicBool,
}

impl Shared {
    fn work(&self, job: &(dyn Fn(usize) + Sync), count: usize) {
        let work = || {
            loop {
                let index = self.next.fetch_add(1, Ordering::Relaxed);
                if index >= count {
                    break;
                }
                job(index);
            }
        };
        if catch_unwind(AssertUnwindSafe(work)).is_err() {
            self.has_failed.store(true, Ordering::Relaxed);
        }
    }

    /// Runs on every helper until the team ends.
    fn help(&self, patience: Duration) {
        let mut seen = 0;
        loop {
            let start = Instant::now();
            while self.turn.load(Ordering::Acquire) == seen {
                if start.elapsed() > patience {
                    let job = self.job.lock().expect("jobs run outside the lock");
                    drop(
                        self.wake
                            .wait_while(job, |_| self.turn.load(Ordering::Acquire) == seen),
                    );
                }
                std::hint::spin_loop();
            }
            seen = self.turn.load(Ordering::Acquire);
            if self.is_over.load(Ordering::Relaxed) {
                return;
            }
            let slot = self.job.lock().expect("jobs run outside the lock");
            let Some((job, count)) = *slot else { continue };
            self.busy.fetch_add(1, Ordering::Relaxed);
            drop(slot);
            self.work(job, count);
            self.busy.fetch_sub(1, Ordering::Release);
        }
    }
}

/// Splits the cores between a team and everything else that the trainer starts.
pub struct Cores {
    team: Vec<usize>,
    others: Vec<usize>,
}

impl Cores {
    /// Leaves `spare` of the cores that this process may use to other threads.
    #[must_use]
    pub fn split(spare: usize) -> Self {
        let mut team = allowed_cores();
        let others = team.split_off(team.len().saturating_sub(spare).max(1));
        Self { team, others }
    }

    /// Keeps the calling thread, and all threads and processes that it starts, off the team's
    /// cores.
    pub fn leave_team(&self) {
        // Too few cores for a split leave nothing apart.
        if !self.others.is_empty() {
            stay_on(&self.others);
        }
    }
}

/// A caller and its helpers.
pub struct Team {
    shared: Arc<Shared>,
    helpers: Vec<JoinHandle<()>>,
}

impl Team {
    /// Starts a thread on each core of the team but the first, which the caller takes.
    #[must_use]
    pub fn on(cores: &Cores) -> Self {
        let helpers = cores.team.iter().skip(1).map(|&core| Some(core));
        let team = Self::start(helpers, PATIENCE);
        stay_on(&cores.team[..1]);
        team
    }

    /// Starts a team of `threads`, one of which is the caller, on any cores.
    #[must_use]
    pub fn new(threads: usize) -> Self {
        Self::start((1..threads).map(|_| None), SHORT_PATIENCE)
    }

    fn start(helpers: impl Iterator<Item = Option<usize>>, patience: Duration) -> Self {
        let shared = Arc::new(Shared::default());
        let helpers = helpers
            .map(|core| {
                let shared = Arc::clone(&shared);
                std::thread::spawn(move || {
                    if let Some(core) = core {
                        stay_on(&[core]);
                    }
                    shared.help(patience);
                })
            })
            .collect();
        Self { shared, helpers }
    }

    /// Calls `job` once with each number below `count`.
    ///
    /// # Panics
    /// Panics if a job panics, after the other threads have stopped.
    fn run(&mut self, count: usize, job: &(dyn Fn(usize) + Sync)) {
        let shared = &*self.shared;
        // SAFETY: Helpers only take the job from the slot. This function empties the slot and
        // waits for every helper that took it. Panics of jobs do not skip that.
        #[expect(unsafe_code, reason = "helpers outlive the borrows of a job")]
        let lasting = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(job) };
        shared.next.store(0, Ordering::Relaxed);
        {
            let mut slot = shared.job.lock().expect("jobs run outside the lock");
            *slot = Some((lasting, count));
            shared.turn.fetch_add(1, Ordering::Release);
        }
        shared.wake.notify_all();
        shared.work(job, count);
        *shared.job.lock().expect("jobs run outside the lock") = None;
        while shared.busy.load(Ordering::Acquire) > 0 {
            std::hint::spin_loop();
        }
        assert!(
            !shared.has_failed.swap(false, Ordering::Relaxed),
            "a job of the team panicked"
        );
    }

    /// Maps the items on all threads and keeps their order.
    ///
    /// # Panics
    /// Panics if `map` panics, after the other threads have stopped.
    pub fn map<T: Send, R: Send>(
        &mut self,
        items: impl IntoIterator<Item = T>,
        map: impl Fn(T) -> R + Sync,
    ) -> Vec<R> {
        let cells: Vec<_> = (items.into_iter())
            .map(|item| Mutex::new((Some(item), None)))
            .collect();
        self.run(cells.len(), &|index| {
            let mut cell = cells[index].lock().expect("each item has one owner");
            let item = cell.0.take().expect("each item comes once");
            cell.1 = Some(map(item));
        });
        (cells.into_iter())
            .map(|cell| {
                let (_, result) = cell.into_inner().expect("no job failed");
                result.expect("every item is mapped")
            })
            .collect()
    }
}

impl Drop for Team {
    fn drop(&mut self) {
        self.shared.is_over.store(true, Ordering::Relaxed);
        {
            let _slot = self.shared.job.lock();
            self.shared.turn.fetch_add(1, Ordering::Release);
        }
        self.shared.wake.notify_all();
        for helper in self.helpers.drain(..) {
            let _ = helper.join();
        }
    }
}

/// Lets the calling thread run only on cores that nothing else wants.
#[cfg(target_os = "linux")]
pub fn run_when_idle() {
    // SAFETY: All bytes of the parameter may be zero, and the call only reads it.
    #[expect(unsafe_code, reason = "the standard library has no scheduling classes")]
    unsafe {
        let parameter: libc::sched_param = std::mem::zeroed();
        // Plans only take longer to arrive without this.
        let _ = libc::sched_setscheduler(0, libc::SCHED_IDLE, &raw const parameter);
    }
}

#[cfg(target_os = "linux")]
fn allowed_cores() -> Vec<usize> {
    // SAFETY: A set of zeros is valid, and the call writes at most its size.
    #[expect(unsafe_code, reason = "the standard library does not list cores")]
    let set = unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::sched_getaffinity(0, size_of_val(&set), &raw mut set);
        set
    };
    let limit = libc::CPU_SETSIZE as usize;
    // SAFETY: Every index is below the size of the set.
    #[expect(unsafe_code, reason = "the standard library does not list cores")]
    let cores: Vec<usize> = (0..limit)
        .filter(|&core| unsafe { libc::CPU_ISSET(core, &set) })
        .collect();
    if cores.is_empty() { vec![0] } else { cores }
}

#[cfg(target_os = "linux")]
fn stay_on(cores: &[usize]) {
    // SAFETY: A set of zeros is valid, and `allowed_cores` only lists cores that fit.
    #[expect(unsafe_code, reason = "the standard library cannot bind threads")]
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for &core in cores {
            libc::CPU_SET(core, &mut set);
        }
        // Work is only slower without this.
        let _ = libc::sched_setaffinity(0, size_of_val(&set), &raw const set);
    }
}

/// Other systems place threads well enough by themselves.
#[cfg(not(target_os = "linux"))]
pub fn run_when_idle() {}

#[cfg(not(target_os = "linux"))]
fn allowed_cores() -> Vec<usize> {
    let count = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    (0..count).collect()
}

#[cfg(not(target_os = "linux"))]
fn stay_on(_cores: &[usize]) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_team_maps_every_item_in_order() {
        let mut team = Team::new(4);
        for count in [0, 1, 3, 1000] {
            let mut numbers: Vec<usize> = (0..count).collect();
            let squares = team.map(&mut numbers, |number| {
                *number += 1;
                *number * *number
            });
            assert_eq!(
                squares,
                (1..=count)
                    .map(|number| number * number)
                    .collect::<Vec<_>>()
            );
            assert_eq!(numbers, (1..=count).collect::<Vec<_>>());
        }
        // Helpers that have gone to sleep still take the next job.
        std::thread::sleep(3 * PATIENCE);
        assert_eq!(team.map(0..100, |number| number).len(), 100);
    }

    #[test]
    fn a_failed_job_does_not_stop_the_team() {
        let mut team = Team::new(3);
        let fail = catch_unwind(AssertUnwindSafe(|| {
            team.map(0..100, |number| assert_ne!(number, 50));
        }));
        assert!(fail.is_err());
        assert_eq!(team.map(0..5, |number| number), [0, 1, 2, 3, 4]);
    }
}
