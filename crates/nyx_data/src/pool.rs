//! Reusable work-sharing thread pool for independent columnar tasks.
//!
//! Join probing and output-column gathers, and filter column compaction are
//! embarrassingly parallel once row indices are fixed.  A small persistent
//! pool avoids per-call OS thread creation while idle workers park on a
//! condvar after a short spin window.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

type Job = Arc<dyn Fn(usize) + Send + Sync + 'static>;

struct PoolState {
    job: Option<Job>,
    remaining: usize,
    participants: usize,
    busy: bool,
}

struct ThreadPool {
    state: Mutex<PoolState>,
    start_cv: Condvar,
    done_cv: Condvar,
    generation: AtomicU64,
    remaining: AtomicUsize,
    workers: AtomicUsize,
}

fn lock_state(m: &Mutex<PoolState>) -> std::sync::MutexGuard<'_, PoolState> {
    match m.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn wait_state<'a>(
    cv: &Condvar,
    g: std::sync::MutexGuard<'a, PoolState>,
) -> std::sync::MutexGuard<'a, PoolState> {
    match cv.wait(g) {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Number of worker threads available to data kernels.  Honours
/// `NYXO_NUM_THREADS` (a positive integer) and otherwise uses the logical CPU
/// count reported by the operating system.
pub(crate) fn configured_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        let env = std::env::var("NYXO_NUM_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0);
        env.unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        })
    })
}

fn pool() -> &'static Arc<ThreadPool> {
    static POOL: OnceLock<Arc<ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let planned = configured_threads().saturating_sub(1);
        let p = Arc::new(ThreadPool {
            state: Mutex::new(PoolState {
                job: None,
                remaining: 0,
                participants: 1,
                busy: false,
            }),
            start_cv: Condvar::new(),
            done_cv: Condvar::new(),
            generation: AtomicU64::new(0),
            remaining: AtomicUsize::new(0),
            workers: AtomicUsize::new(planned),
        });
        for idx in 0..planned {
            let pc = Arc::clone(&p);
            let spawned = std::thread::Builder::new()
                .name(format!("nyx-data-{}", idx + 1))
                .spawn(move || worker_loop(pc, idx + 1));
            if spawned.is_err() {
                p.workers.fetch_sub(1, Ordering::Relaxed);
            }
        }
        p
    })
}

const WORKER_SPIN_WINDOW: std::time::Duration = std::time::Duration::from_micros(100);
const DISPATCHER_SPIN_WINDOW: std::time::Duration = std::time::Duration::from_micros(100);

fn worker_loop(pool: Arc<ThreadPool>, id: usize) {
    let mut seen = 0u64;
    loop {
        let deadline = std::time::Instant::now() + WORKER_SPIN_WINDOW;
        loop {
            if pool.generation.load(Ordering::Acquire) != seen {
                break;
            }
            let mut spins = 0u32;
            let mut ready = false;
            while spins < 256 {
                if pool.generation.load(Ordering::Acquire) != seen {
                    ready = true;
                    break;
                }
                spins += 1;
                std::hint::spin_loop();
            }
            if ready {
                break;
            }
            if std::time::Instant::now() >= deadline {
                let mut st = lock_state(&pool.state);
                while pool.generation.load(Ordering::Acquire) == seen {
                    st = wait_state(&pool.start_cv, st);
                }
                break;
            }
        }
        let gen = pool.generation.load(Ordering::Acquire);
        if gen == seen {
            continue;
        }
        seen = gen;
        let (job, participants) = {
            let st = lock_state(&pool.state);
            match st.job.clone() {
                Some(j) => (j, st.participants),
                None => continue,
            }
        };
        if id < participants {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job(id)));
            pool.remaining.fetch_sub(1, Ordering::AcqRel);
            let mut st = lock_state(&pool.state);
            if st.remaining > 0 {
                st.remaining -= 1;
                if st.remaining == 0 {
                    st.busy = false;
                    pool.done_cv.notify_all();
                }
            }
        }
    }
}

fn dispatch_pool(threads: usize, job: Job) {
    let p = pool();
    let capacity = p.workers.load(Ordering::Relaxed).saturating_add(1);
    let participants = threads.min(capacity).max(1);
    if participants <= 1 {
        job(0);
        return;
    }
    let mut st = lock_state(&p.state);
    while st.busy {
        st = wait_state(&p.done_cv, st);
    }
    st.busy = true;
    st.participants = participants;
    st.remaining = participants - 1;
    st.job = Some(Arc::clone(&job));
    p.remaining.store(participants - 1, Ordering::Release);
    p.generation.fetch_add(1, Ordering::Release);
    p.start_cv.notify_all();
    drop(st);

    // Task 0 runs on the calling thread.
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job(0))).is_err();

    let deadline = std::time::Instant::now() + DISPATCHER_SPIN_WINDOW;
    while p.remaining.load(Ordering::Acquire) != 0 {
        if std::time::Instant::now() >= deadline {
            break;
        }
        std::hint::spin_loop();
    }
    let mut st = lock_state(&p.state);
    while st.busy {
        st = wait_state(&p.done_cv, st);
    }
    st.job = None;
    drop(st);
    if panicked {
        panic!("nyx_data parallel job panicked");
    }
}

/// Run `f(task)` for `task` in `0..n_tasks` across at most `threads` workers.
/// Tasks are claimed from a shared counter so uneven per-column work balances
/// automatically; the call returns only after every task has completed.
pub(crate) fn parallel_for<F: Fn(usize) + Sync>(n_tasks: usize, threads: usize, f: F) {
    if n_tasks == 0 {
        return;
    }
    let threads = threads.max(1).min(n_tasks);
    if threads == 1 {
        for t in 0..n_tasks {
            f(t);
        }
        return;
    }
    let next = AtomicUsize::new(0);
    // SAFETY: `dispatch_pool` does not return until all workers have finished,
    // so the borrowed closure outlives every use of the erased reference.
    let f_dyn: &(dyn Fn(usize) + Sync) = &f;
    let f_static: &'static (dyn Fn(usize) + Sync + 'static) = unsafe { std::mem::transmute(f_dyn) };
    let job: Job = Arc::new(move |_wid: usize| loop {
        let t = next.fetch_add(1, Ordering::Relaxed);
        if t >= n_tasks {
            break;
        }
        f_static(t);
    });
    dispatch_pool(threads, job);
}
