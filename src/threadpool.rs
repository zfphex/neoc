use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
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
                .spawn(move || {
                    loop {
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
        self.shutdown.store(true, Ordering::Release);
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
