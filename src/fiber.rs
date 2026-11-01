use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::VecDeque;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FiberState {
    Ready,
    Running,
    Suspended,
    Done,
}

pub struct Fiber {
    pub id: u32,
    pub stack_base: *mut u8,
    pub stack_layout: Layout,
    pub sp: *mut u8,
    pub state: FiberState,
}

#[allow(dead_code)]
extern "C" fn fiber_exit() {
    std::process::abort();
}

impl Fiber {
    pub fn new(id: u32, stack_size: usize, entry: extern "C" fn()) -> Self {
        let size = (stack_size + 4095) & !4095;
        let layout = Layout::from_size_align(size, 16).unwrap();
        let stack_base = unsafe { alloc_zeroed(layout) };
        assert!(!stack_base.is_null(), "OOM in Fiber stack allocation");

        let stack_top = unsafe { stack_base.add(size) };
        let mut sp = stack_top;

        #[cfg(target_arch = "x86_64")]
        unsafe {
            sp = sp.sub(8);
            *(sp as *mut usize) = fiber_exit as *const () as usize;
            sp = sp.sub(8);
            *(sp as *mut usize) = entry as *const () as usize;

            sp = sp.sub(8);
            *(sp as *mut usize) = 0;
            sp = sp.sub(8);
            *(sp as *mut usize) = 0;
            sp = sp.sub(8);
            *(sp as *mut usize) = 0;
            sp = sp.sub(8);
            *(sp as *mut usize) = 0;
            sp = sp.sub(8);
            *(sp as *mut usize) = 0;
            sp = sp.sub(8);
            *(sp as *mut usize) = 0;
        }

        #[cfg(target_arch = "aarch64")]
        unsafe {
            sp = sp.sub(160);
            let slots = sp as *mut usize;
            for i in 0..20 {
                *slots.add(i) = 0;
            }
            // Slot 9 is x30 (Link Register / return address)
            *slots.add(9) = entry as *const () as usize;
        }

        Self {
            id,
            stack_base,
            stack_layout: layout,
            sp,
            state: FiberState::Ready,
        }
    }
}

impl Drop for Fiber {
    fn drop(&mut self) {
        if !self.stack_base.is_null() {
            unsafe {
                dealloc(self.stack_base, self.stack_layout);
            }
        }
    }
}

pub struct FiberScheduler {
    pub fibers: Vec<Fiber>,
    pub ready_queue: VecDeque<u32>,
    pub current_fiber: u32,
    pub host_sp: *mut u8,
}

impl FiberScheduler {
    pub fn new() -> Self {
        Self {
            fibers: Vec::with_capacity(64),
            ready_queue: VecDeque::with_capacity(64),
            current_fiber: 0,
            host_sp: std::ptr::null_mut(),
        }
    }

    pub fn spawn(&mut self, entry: extern "C" fn()) -> u32 {
        let id = self.fibers.len() as u32;
        let fiber = Fiber::new(id, 64 * 1024, entry);
        self.fibers.push(fiber);
        self.ready_queue.push_back(id);
        id
    }

    pub fn run_all(&mut self) {
        while let Some(next_id) = self.ready_queue.pop_front() {
            self.current_fiber = next_id;
            let fiber = &mut self.fibers[next_id as usize];
            fiber.state = FiberState::Running;

            unsafe {
                switch_context(&mut self.host_sp, fiber.sp);
            }

            let fiber = &mut self.fibers[next_id as usize];
            if fiber.state == FiberState::Ready {
                self.ready_queue.push_back(next_id);
            }
        }
    }

    pub fn yield_now(&mut self) {
        if let Some(&_next_id) = self.ready_queue.front() {
            let curr = self.current_fiber;
            let fiber = &mut self.fibers[curr as usize];
            fiber.state = FiberState::Ready;

            unsafe {
                switch_context(&mut fiber.sp, self.host_sp);
            }
        }
    }
}

#[inline(never)]
pub unsafe fn switch_context(from_sp: *mut *mut u8, to_sp: *mut u8) {
    #[cfg(target_arch = "x86_64")]
    {
        unsafe {
            std::arch::asm!(
                "push rbp",
                "push rbx",
                "push r12",
                "push r13",
                "push r14",
                "push r15",
                "mov [{from_sp}], rsp",
                "mov rsp, {to_sp}",
                "pop r15",
                "pop r14",
                "pop r13",
                "pop r12",
                "pop rbx",
                "pop rbp",
                from_sp = in(reg) from_sp,
                to_sp = in(reg) to_sp,
            );
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            std::arch::asm!(
                "stp x19, x20, [sp, -16]!",
                "stp x21, x22, [sp, -16]!",
                "stp x23, x24, [sp, -16]!",
                "stp x25, x26, [sp, -16]!",
                "stp x27, x28, [sp, -16]!",
                "stp x29, x30, [sp, -16]!",
                "stp d8,  d9,  [sp, -16]!",
                "stp d10, d11, [sp, -16]!",
                "stp d12, d13, [sp, -16]!",
                "stp d14, d15, [sp, -16]!",
                "mov {tmp}, sp",
                "str {tmp}, [{from_sp}]",
                "mov sp, {to_sp}",
                "ldp d14, d15, [sp], 16",
                "ldp d12, d13, [sp], 16",
                "ldp d10, d11, [sp], 16",
                "ldp d8,  d9,  [sp], 16",
                "ldp x29, x30, [sp], 16",
                "ldp x27, x28, [sp], 16",
                "ldp x25, x26, [sp], 16",
                "ldp x23, x24, [sp], 16",
                "ldp x21, x22, [sp], 16",
                "ldp x19, x20, [sp], 16",
                "ret",
                from_sp = in(reg) from_sp,
                to_sp = in(reg) to_sp,
                tmp = out(reg) _,
            );
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (from_sp, to_sp);
    }
}
