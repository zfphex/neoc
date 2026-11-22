use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

pub type Job = Box<dyn FnOnce() + Send + 'static>;

pub struct TaskSync {
    pub done: AtomicBool,
    pub lock: Mutex<()>,
    pub cond: Condvar,
}

impl TaskSync {
    pub fn new() -> Self {
        Self {
            done: AtomicBool::new(false),
            lock: Mutex::new(()),
            cond: Condvar::new(),
        }
    }

    pub fn mark_done(&self) {
        let _guard = self.lock.lock().unwrap();
        self.done.store(true, Ordering::Release);
        self.cond.notify_all();
    }

    pub fn is_done(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }

    pub fn wait_done(&self) {
        if self.is_done() {
            return;
        }
        let mut guard = self.lock.lock().unwrap();
        while !self.is_done() {
            guard = self.cond.wait(guard).unwrap();
        }
    }
}

impl Default for TaskSync {
    fn default() -> Self {
        Self::new()
    }
}

pub struct WorkerThreadPool {
    workers: Vec<JoinHandle<()>>,
    queue: Arc<Mutex<VecDeque<Job>>>,
    condvar: Arc<Condvar>,
    shutdown: Arc<AtomicBool>,
    num_threads: usize,
}

impl WorkerThreadPool {
    pub fn new(num_threads: usize) -> Self {
        let queue: Arc<Mutex<VecDeque<Job>>> = Arc::new(Mutex::new(VecDeque::new()));
        let condvar = Arc::new(Condvar::new());
        let shutdown = Arc::new(AtomicBool::new(false));
        let mut workers = Vec::with_capacity(num_threads);

        for id in 0..num_threads {
            let q = Arc::clone(&queue);
            let cv = Arc::clone(&condvar);
            let sd = Arc::clone(&shutdown);

            let handle = thread::Builder::new()
                .name(format!("neolang-worker-{}", id))
                .spawn(move || loop {
                    let job = {
                        let mut lock = q.lock().unwrap();
                        while lock.is_empty() && !sd.load(Ordering::Acquire) {
                            lock = cv.wait(lock).unwrap();
                        }
                        if sd.load(Ordering::Acquire) && lock.is_empty() {
                            break;
                        }
                        let j = lock.pop_front();
                        if !lock.is_empty() {
                            cv.notify_one();
                        }
                        j
                    };

                    if let Some(job) = job {
                        job();
                    }
                })
                .expect("Failed to spawn neolang worker thread");
            workers.push(handle);
        }

        Self {
            workers,
            queue,
            condvar,
            shutdown,
            num_threads,
        }
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    pub fn submit<F>(&self, job: F)
    where
        F: FnOnce() + Send + 'static,
    {
        {
            let mut q = self.queue.lock().unwrap();
            q.push_back(Box::new(job));
        }
        self.condvar.notify_one();
    }

    /// Try to run one pending task from the queue on the calling thread.
    /// Returns true if a task was popped and executed, false if the queue was empty.
    pub fn try_run_one(&self) -> bool {
        let job = {
            let mut q = self.queue.lock().unwrap();
            q.pop_front()
        };
        if let Some(job) = job {
            job();
            true
        } else {
            false
        }
    }
}

impl Drop for WorkerThreadPool {
    fn drop(&mut self) {
        {
            let _lock = self.queue.lock().unwrap();
            self.shutdown.store(true, Ordering::Release);
        }
        self.condvar.notify_all();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

static GLOBAL_POOL: OnceLock<WorkerThreadPool> = OnceLock::new();

pub fn global_thread_pool() -> &'static WorkerThreadPool {
    GLOBAL_POOL.get_or_init(|| {
        let count = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .max(2);
        WorkerThreadPool::new(count)
    })
}

#[cfg(target_os = "windows")]
#[link(name = "synchronization")]
unsafe extern "system" {
    fn WaitOnAddress(
        address: *const std::ffi::c_void,
        compare_address: *const std::ffi::c_void,
        address_size: usize,
        milliseconds: u32,
    ) -> i32;
    fn WakeByAddressAll(address: *const std::ffi::c_void);
    fn WakeByAddressSingle(address: *const std::ffi::c_void);
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn __ulock_wait(operation: u32, addr: *const std::ffi::c_void, value: u64, timeout: u32) -> i32;
    fn __ulock_wake(operation: u32, addr: *const std::ffi::c_void, wake_value: u64) -> i32;
}

#[cfg(target_os = "windows")]
#[inline(always)]
fn futex_wait(atom: &AtomicU32, expected: u32) {
    unsafe {
        WaitOnAddress(
            atom as *const AtomicU32 as *const std::ffi::c_void,
            &expected as *const u32 as *const std::ffi::c_void,
            4,
            u32::MAX,
        );
    }
}

#[cfg(target_os = "windows")]
#[inline(always)]
fn futex_wake_all(atom: &AtomicU32) {
    unsafe {
        WakeByAddressAll(atom as *const AtomicU32 as *const std::ffi::c_void);
    }
}

#[cfg(target_os = "windows")]
#[inline(always)]
fn futex_wake_one(atom: &AtomicU32) {
    unsafe {
        WakeByAddressSingle(atom as *const AtomicU32 as *const std::ffi::c_void);
    }
}

#[cfg(target_os = "macos")]
#[inline(always)]
fn futex_wait(atom: &AtomicU32, expected: u32) {
    const UL_COMPARE_AND_WAIT: u32 = 1;
    const ULF_NO_ERRNO: u32 = 0x0100_0000;
    unsafe {
        __ulock_wait(
            UL_COMPARE_AND_WAIT | ULF_NO_ERRNO,
            atom as *const AtomicU32 as *const std::ffi::c_void,
            expected as u64,
            0,
        );
    }
}

#[cfg(target_os = "macos")]
#[inline(always)]
fn futex_wake_all(atom: &AtomicU32) {
    const UL_COMPARE_AND_WAIT: u32 = 1;
    const ULF_WAKE_ALL: u32 = 0x0000_0100;
    const ULF_NO_ERRNO: u32 = 0x0100_0000;
    unsafe {
        __ulock_wake(
            UL_COMPARE_AND_WAIT | ULF_WAKE_ALL | ULF_NO_ERRNO,
            atom as *const AtomicU32 as *const std::ffi::c_void,
            0,
        );
    }
}

#[cfg(target_os = "macos")]
#[inline(always)]
fn futex_wake_one(atom: &AtomicU32) {
    const UL_COMPARE_AND_WAIT: u32 = 1;
    const ULF_NO_ERRNO: u32 = 0x0100_0000;
    unsafe {
        __ulock_wake(
            UL_COMPARE_AND_WAIT | ULF_NO_ERRNO,
            atom as *const AtomicU32 as *const std::ffi::c_void,
            0,
        );
    }
}

#[cfg(not(any(target_os = "windows", target_os = "macos")))]
static FALLBACK_FUTEX: OnceLock<(Mutex<()>, Condvar)> = OnceLock::new();

#[cfg(not(any(target_os = "windows", target_os = "macos")))]
#[inline(always)]
fn futex_wait(atom: &AtomicU32, expected: u32) {
    let (m, cv) = FALLBACK_FUTEX.get_or_init(|| (Mutex::new(()), Condvar::new()));
    let guard = m.lock().unwrap();
    if atom.load(Ordering::Acquire) == expected {
        let _ = cv.wait(guard).unwrap();
    }
}

#[cfg(not(any(target_os = "windows", target_os = "macos")))]
#[inline(always)]
fn futex_wake_all(_atom: &AtomicU32) {
    let (m, cv) = FALLBACK_FUTEX.get_or_init(|| (Mutex::new(()), Condvar::new()));
    let _guard = m.lock().unwrap();
    cv.notify_all();
}

#[cfg(not(any(target_os = "windows", target_os = "macos")))]
#[inline(always)]
fn futex_wake_one(_atom: &AtomicU32) {
    let (m, cv) = FALLBACK_FUTEX.get_or_init(|| (Mutex::new(()), Condvar::new()));
    let _guard = m.lock().unwrap();
    cv.notify_one();
}

pub type ParWorkerFn = extern "C" fn(ctx: *mut u8, next_ptr: *mut i64, chunk: i64, end: i64);

#[repr(C, align(64))]
struct ParLoopState {
    next_idx: AtomicI64,
    end: AtomicI64,
    chunk_size: AtomicI64,
    worker_fn: AtomicUsize,
    ctx: AtomicUsize,
    epoch: AtomicU32,
    remaining: AtomicU32,
    busy: AtomicBool,
    shutdown: AtomicBool,
}

thread_local! {
    static IN_PAR_WORKER: Cell<bool> = const { Cell::new(false) };
}

pub struct ParLoopPool {
    state: Arc<ParLoopState>,
    workers: Vec<JoinHandle<()>>,
    num_threads: usize,
}

impl ParLoopPool {
    pub fn new(num_threads: usize) -> Self {
        let num_threads = num_threads.max(1);
        let worker_count = num_threads - 1;
        let state = Arc::new(ParLoopState {
            next_idx: AtomicI64::new(0),
            end: AtomicI64::new(0),
            chunk_size: AtomicI64::new(1),
            worker_fn: AtomicUsize::new(0),
            ctx: AtomicUsize::new(0),
            epoch: AtomicU32::new(0),
            remaining: AtomicU32::new(0),
            busy: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
        });

        let mut workers = Vec::with_capacity(worker_count);
        for id in 0..worker_count {
            let st = Arc::clone(&state);
            let handle = thread::Builder::new()
                .name(format!("neolang-par-{}", id))
                .spawn(move || {
                    let mut seen_epoch = 0u32;
                    loop {
                        let mut cur = st.epoch.load(Ordering::Acquire);
                        while cur == seen_epoch {
                            if st.shutdown.load(Ordering::Acquire) {
                                return;
                            }
                            futex_wait(&st.epoch, seen_epoch);
                            cur = st.epoch.load(Ordering::Acquire);
                        }
                        seen_epoch = cur;
                        if st.shutdown.load(Ordering::Acquire) {
                            return;
                        }
                        let fn_addr = st.worker_fn.load(Ordering::Relaxed);
                        let ctx_addr = st.ctx.load(Ordering::Relaxed);
                        let chunk = st.chunk_size.load(Ordering::Relaxed);
                        let end = st.end.load(Ordering::Relaxed);
                        let next_ptr = &st.next_idx as *const AtomicI64 as *mut i64;
                        let f: ParWorkerFn = unsafe { std::mem::transmute(fn_addr) };

                        IN_PAR_WORKER.with(|c| c.set(true));
                        let mark = crate::runtime::RUNTIME_REGION.with(|r| r.borrow().checkpoint());
                        f(ctx_addr as *mut u8, next_ptr, chunk, end);
                        crate::runtime::RUNTIME_REGION.with(|r| r.borrow_mut().restore_watermark(mark));
                        IN_PAR_WORKER.with(|c| c.set(false));

                        if st.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                            futex_wake_one(&st.remaining);
                        }
                    }
                })
                .expect("Failed to spawn neolang par worker");
            workers.push(handle);
        }

        Self {
            state,
            workers,
            num_threads,
        }
    }

    pub fn dispatch(&self, start: i64, end: i64, ctx: *mut u8, worker_fn: ParWorkerFn) {
        let total_items = end - start;
        if total_items <= 0 {
            return;
        }
        let nested = IN_PAR_WORKER.with(|c| c.get());
        if total_items < 2
            || self.workers.is_empty()
            || nested
            || self.state.busy.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_err()
        {
            let mut local_next = start;
            worker_fn(ctx, &mut local_next as *mut i64, total_items, end);
            return;
        }

        let target_chunks = (self.num_threads as i64) * 4;
        let chunk_size = (total_items / target_chunks).max(1);
        let worker_count = self.workers.len() as u32;

        self.state.next_idx.store(start, Ordering::Relaxed);
        self.state.end.store(end, Ordering::Relaxed);
        self.state.chunk_size.store(chunk_size, Ordering::Relaxed);
        self.state.worker_fn.store(worker_fn as usize, Ordering::Relaxed);
        self.state.ctx.store(ctx as usize, Ordering::Relaxed);
        self.state.remaining.store(worker_count, Ordering::Release);

        self.state.epoch.fetch_add(1, Ordering::Release);
        futex_wake_all(&self.state.epoch);

        let next_ptr = &self.state.next_idx as *const AtomicI64 as *mut i64;
        IN_PAR_WORKER.with(|c| c.set(true));
        worker_fn(ctx, next_ptr, chunk_size, end);
        IN_PAR_WORKER.with(|c| c.set(false));

        let mut spins = 0u32;
        loop {
            let rem = self.state.remaining.load(Ordering::Acquire);
            if rem == 0 {
                break;
            }
            if spins < 64 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                futex_wait(&self.state.remaining, rem);
            }
        }

        self.state.busy.store(false, Ordering::Release);
    }
}

impl Drop for ParLoopPool {
    fn drop(&mut self) {
        self.state.shutdown.store(true, Ordering::Release);
        self.state.epoch.fetch_add(1, Ordering::Release);
        futex_wake_all(&self.state.epoch);
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

static GLOBAL_PAR_POOL: OnceLock<ParLoopPool> = OnceLock::new();

pub fn global_par_loop_pool() -> &'static ParLoopPool {
    GLOBAL_PAR_POOL.get_or_init(|| {
        let count = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .max(2);
        ParLoopPool::new(count)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn test_worker_thread_pool_basic() {
        let pool = WorkerThreadPool::new(4);
        let counter = Arc::new(AtomicUsize::new(0));

        let tasks = 20;
        let mut syncs = Vec::new();

        for _ in 0..tasks {
            let c = Arc::clone(&counter);
            let s = Arc::new(TaskSync::new());
            let s_clone = Arc::clone(&s);
            pool.submit(move || {
                c.fetch_add(1, Ordering::SeqCst);
                s_clone.mark_done();
            });
            syncs.push(s);
        }

        for s in syncs {
            while !s.is_done() {
                if !pool.try_run_one() {
                    s.wait_done();
                }
            }
        }

        assert_eq!(counter.load(Ordering::SeqCst), tasks);
    }
}
