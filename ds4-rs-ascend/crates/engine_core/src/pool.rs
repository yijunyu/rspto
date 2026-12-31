//! A persistent worker pool for the parallel matvec sites.
//!
//! WHY, measured on the 910b host in round 245: a std::thread scoped
//! spawn+join costs 54.9 us there, and a scope creates its workers one after
//! another on the CALLER's thread, so that cost sits on the critical path. The
//! decode step was creating 119872 workers per token -- 6.58 s of a 9.1 s step
//! -- while the arithmetic those workers did would take 0.36 s spread over 192
//! of them. The fix is to create the threads once and hand them index ranges.
//!
//! Shape: [`par_for`] runs job(i) for every i < n_jobs and does not return
//! until all of them have finished. The submitting thread claims jobs too, so a
//! batch never waits on a handoff it could have done itself.
//!
//! REENTRANCY: one batch runs at a time and a second submitter waits for the
//! first, so a job that submitted its own batch would wait for a batch that
//! cannot finish until it returns. Rather than leave that as a rule to remember,
//! [`par_for`] detects it with a thread-local flag and runs the nested batch
//! SERIALLY on the calling thread. No call site in this crate nests today; the
//! guard is there so that adding one costs parallelism instead of a deadlock.

use std::cell::Cell;
use std::marker::PhantomData;
use std::panic::AssertUnwindSafe;
use std::sync::{Condvar, Mutex, OnceLock};

/// A batch's job with its lifetime erased.
///
/// SAFETY CONTRACT: `data` points at the `&F` that [`par_for`] was given.
/// `par_for` publishes it under the lock, and clears it only after every
/// claimed job has returned and before it returns itself, so no worker can
/// dereference it outside that borrow.
#[derive(Clone, Copy)]
struct RawJob {
    data: *const (),
    call: unsafe fn(*const (), usize),
}

// SAFETY: the pointee is Sync (par_for requires F: Sync) and the batch protocol
// confines every dereference to the submitter's borrow.
unsafe impl Send for RawJob {}
unsafe impl Sync for RawJob {}

struct State {
    /// None means no batch is in flight; a submitter may install one.
    job: Option<RawJob>,
    /// Jobs in the batch, and the next index nobody has claimed.
    n: usize,
    next: usize,
    /// Claimed jobs still running. The batch is finished when next >= n and
    /// active == 0.
    active: usize,
    /// Set when a job unwound, so the submitter can fail instead of swallowing it.
    panicked: bool,
}

struct Pool {
    mu: Mutex<State>,
    /// Workers wait here for a batch with unclaimed indices.
    cv_work: Condvar,
    /// Notified when a job finishes and when a batch is cleared; the submitter
    /// waits on it for stragglers, and another submitter for the batch slot.
    cv_done: Condvar,
    workers: usize,
}

static POOL: OnceLock<&'static Pool> = OnceLock::new();

thread_local! {
    /// Set while this thread is running a pool job. A nested par_for runs its
    /// jobs serially rather than waiting for a batch slot it is itself holding.
    static IN_JOB: Cell<bool> = const { Cell::new(false) };
}

/// Run one job with the reentrancy flag set, catching an unwind so a panicking
/// job cannot leave the flag set or the batch's active count unbalanced.
fn run_job(job: RawJob, i: usize) -> bool {
    let prev = IN_JOB.with(|c| c.replace(true));
    // SAFETY: the batch protocol keeps job.data valid until every claimed job
    // has returned, and the caller has claimed this one.
    let r = std::panic::catch_unwind(AssertUnwindSafe(|| unsafe { (job.call)(job.data, i) }));
    IN_JOB.with(|c| c.set(prev));
    r.is_err()
}

/// Workers to create, once per process. DS4_POOL_THREADS overrides it.
///
/// HALF the cores on a big box, which is measured rather than chosen. Sweeping
/// the pool width on 910b (192 cores) over one greedy V4.1 token, at 8 rows per
/// job:
///
/// ```text
///    48 workers   5.4 s     expert_matvec_streamed 2134 ms
///    96 workers   4.6 s     expert_matvec_streamed 2137 ms   <- knee
///   144 workers   5.2 s     expert_matvec_streamed 2762 ms
///   192 workers   5.8 s     expert_matvec_streamed 3358 ms
/// ```
///
/// The streamed expert matvec stops scaling at 48, and past 96 the whole step
/// gets WORSE: the per-row dequantisation buffers (20 KiB each, 6.2 M of them per
/// token) and the DRAM streams they feed are the shared resource, not the cores.
/// So the knee belongs to this workload on this box -- a host with spare
/// bandwidth, or a decoder that stops allocating per row, moves it. That is why
/// the override exists and why this is not called optimal.
fn worker_count() -> usize {
    if let Some(n) = std::env::var("DS4_POOL_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
    {
        return n.max(1);
    }
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    if cores > 32 { cores / 2 } else { cores }.max(1)
}

fn pool() -> &'static Pool {
    *POOL.get_or_init(|| {
        let p: &'static Pool = Box::leak(Box::new(Pool {
            mu: Mutex::new(State {
                job: None,
                n: 0,
                next: 0,
                active: 0,
                panicked: false,
            }),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
            workers: worker_count(),
        }));
        for i in 0..p.workers {
            // 256 KiB stacks: jobs keep their buffers on the heap, and 192
            // default 2 MiB stacks would reserve 384 MiB of address space.
            let spawned = std::thread::Builder::new()
                .name(format!("ds4-pool-{i}"))
                .stack_size(256 * 1024)
                .spawn(move || worker_loop(p));
            // A pool with fewer threads than asked for still computes the right
            // answer -- the submitter runs every job it cannot hand off -- so a
            // failed spawn is reported, not fatal.
            if let Err(e) = spawned {
                eprintln!("ds4 pool: worker {i} did not start ({e}); continuing with fewer");
            }
        }
        crate::op_timer::count_spawn(p.workers as u64);
        p
    })
}

fn worker_loop(p: &'static Pool) {
    let mut guard = p.mu.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let claimed = match guard.job {
            Some(job) if guard.next < guard.n => {
                let i = guard.next;
                guard.next += 1;
                guard.active += 1;
                Some((job, i))
            }
            _ => None,
        };
        match claimed {
            Some((job, i)) => {
                drop(guard);
                let failed = run_job(job, i);
                guard = p.mu.lock().unwrap_or_else(|e| e.into_inner());
                guard.active -= 1;
                if failed {
                    guard.panicked = true;
                }
                if guard.active == 0 && guard.next >= guard.n {
                    p.cv_done.notify_all();
                }
            }
            None => {
                guard = p
                    .cv_work
                    .wait(guard)
                    .unwrap_or_else(|e| e.into_inner());
            }
        }
    }
}

/// Run job(i) for every i < n_jobs on the pool, returning once all have
/// finished. Panics if any job panicked, after the batch has drained.
pub fn par_for<F>(n_jobs: usize, job: &F)
where
    F: Fn(usize) + Sync,
{
    if n_jobs == 0 {
        return;
    }
    if n_jobs == 1 {
        job(0);
        return;
    }
    // A job that submits its own batch would wait for the slot its own batch
    // holds. Run the nested batch here instead; serial, but finite.
    if IN_JOB.with(|c| c.get()) {
        for i in 0..n_jobs {
            job(i);
        }
        return;
    }
    unsafe fn call_it<F: Fn(usize) + Sync>(data: *const (), i: usize) {
        // SAFETY: data came from a &F in the par_for frame below, which is
        // still borrowed for the whole batch.
        (*(data as *const F))(i)
    }
    let raw = RawJob {
        data: job as *const F as *const (),
        call: call_it::<F>,
    };
    let p = pool();
    let mut guard = p.mu.lock().unwrap_or_else(|e| e.into_inner());
    // One batch at a time. Production submits only from the decode thread; the
    // tests submit concurrently on purpose, and they queue here.
    while guard.job.is_some() {
        guard = p.cv_done.wait(guard).unwrap_or_else(|e| e.into_inner());
    }
    guard.job = Some(raw);
    guard.n = n_jobs;
    guard.next = 0;
    guard.active = 0;
    guard.panicked = false;
    drop(guard);
    p.cv_work.notify_all();

    loop {
        let mut g = p.mu.lock().unwrap_or_else(|e| e.into_inner());
        if g.next >= g.n {
            // Nothing left to claim: wait out the stragglers, then release the
            // batch slot for the next submitter.
            while g.active > 0 {
                g = p.cv_done.wait(g).unwrap_or_else(|e| e.into_inner());
            }
            let panicked = g.panicked;
            g.job = None;
            g.n = 0;
            g.next = 0;
            g.panicked = false;
            drop(g);
            p.cv_done.notify_all();
            assert!(!panicked, "a pool job panicked");
            return;
        }
        let i = g.next;
        g.next += 1;
        g.active += 1;
        drop(g);
        let failed = run_job(raw, i);
        let mut g = p.mu.lock().unwrap_or_else(|e| e.into_inner());
        g.active -= 1;
        if failed {
            g.panicked = true;
        }
        if g.active == 0 && g.next >= g.n {
            p.cv_done.notify_all();
        }
    }
}

/// How many workers the pool holds, for sizing a batch.
pub fn width() -> usize {
    pool().workers
}

/// A mutable slice handed to pool jobs that write DISJOINT ranges of it.
///
/// This is the one thing std cannot express: `split_at_mut` needs the pieces
/// handed out before the closures are built, while a pool job computes its own
/// range from its index.
pub struct DisjointMut<'a, T> {
    ptr: *mut T,
    len: usize,
    _m: PhantomData<&'a mut [T]>,
}

// SAFETY: the only accessor is unsafe and documents the disjointness the caller
// must guarantee; the lifetime keeps the borrow alive for the batch.
unsafe impl<T: Send> Send for DisjointMut<'_, T> {}
unsafe impl<T: Send> Sync for DisjointMut<'_, T> {}

impl<'a, T> DisjointMut<'a, T> {
    pub fn new(s: &'a mut [T]) -> Self {
        Self {
            ptr: s.as_mut_ptr(),
            len: s.len(),
            _m: PhantomData,
        }
    }

    /// The elements in [start, end).
    ///
    /// SAFETY: every concurrent caller must take a range that overlaps no
    /// other, and no range may be taken twice while another is alive.
    pub unsafe fn range(&self, start: usize, end: usize) -> &'a mut [T] {
        assert!(
            start <= end && end <= self.len,
            "DisjointMut range {start}..{end} out of 0..{}",
            self.len
        );
        std::slice::from_raw_parts_mut(self.ptr.add(start), end - start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn par_for_runs_every_job_exactly_once() {
        for n in [0usize, 1, 2, 3, 7, 64, 193, 1000] {
            let seen: Vec<AtomicUsize> = (0..n.max(1)).map(|_| AtomicUsize::new(0)).collect();
            par_for(n, &|i| {
                seen[i].fetch_add(1, Ordering::Relaxed);
            });
            for (i, c) in seen.iter().enumerate().take(n) {
                assert_eq!(c.load(Ordering::Relaxed), 1, "job {i} of {n} ran twice or not at all");
            }
        }
    }

    #[test]
    fn par_for_writes_disjoint_ranges_of_one_slice() {
        // The pattern every call site uses: chunk an output slice by job index.
        let n_out = 5000usize;
        let jobs = 37usize;
        let chunk = n_out.div_ceil(jobs);
        let mut out = vec![0u64; n_out];
        {
            let view = DisjointMut::new(&mut out);
            par_for(jobs, &|c| {
                let start = c * chunk;
                if start >= n_out {
                    return;
                }
                let end = (start + chunk).min(n_out);
                // SAFETY: job c owns [start, end) and the ranges of distinct c
                // do not overlap.
                let slots = unsafe { view.range(start, end) };
                for (k, slot) in slots.iter_mut().enumerate() {
                    *slot = (start + k) as u64 * 3;
                }
            });
        }
        for (i, v) in out.iter().enumerate() {
            assert_eq!(*v, i as u64 * 3, "slot {i} was not written by its own job");
        }
    }

    #[test]
    fn par_for_is_safe_to_submit_from_several_threads_at_once() {
        // Batches queue: each submitter must still see all of its own jobs run.
        std::thread::scope(|s| {
            for t in 0..6u64 {
                s.spawn(move || {
                    for _ in 0..20 {
                        let acc = AtomicUsize::new(0);
                        par_for(50, &|i| {
                            acc.fetch_add(i + t as usize, Ordering::Relaxed);
                        });
                        let want: usize = (0..50).map(|i| i + t as usize).sum();
                        assert_eq!(acc.load(Ordering::Relaxed), want);
                    }
                });
            }
        });
    }

    #[test]
    fn a_nested_par_for_runs_serially_instead_of_deadlocking() {
        // Every call site submits from outside a job today, so this guards the
        // next one: without it, the inner batch would wait for the slot the
        // outer batch holds and the process would hang.
        let acc = AtomicUsize::new(0);
        par_for(8, &|_| {
            par_for(5, &|_| {
                acc.fetch_add(1, Ordering::Relaxed);
            });
        });
        assert_eq!(acc.load(Ordering::Relaxed), 40, "every nested job must still run");
    }

    #[test]
    fn a_panicking_job_fails_the_submitter_instead_of_hanging_the_pool() {
        let r = std::panic::catch_unwind(|| {
            par_for(40, &|i| {
                if i == 17 {
                    panic!("job 17 is unhappy");
                }
            });
        });
        assert!(r.is_err(), "par_for must not swallow a job's panic");
        // And the pool must still work afterwards: the batch slot was released.
        let acc = AtomicUsize::new(0);
        par_for(100, &|_| {
            acc.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(acc.load(Ordering::Relaxed), 100, "the pool did not survive a panicking job");
    }
}
