use std::alloc::{alloc, dealloc, Layout};
use std::ptr::null_mut;

pub struct Region {
    chunk_size: usize,
    current_ptr: *mut u8,
    end_ptr: *mut u8,
    blocks: Vec<(*mut u8, usize)>,
}

impl Region {
    pub fn new() -> Self {
        Self::with_chunk_size(64 * 1024)
    }

    pub fn with_chunk_size(chunk_size: usize) -> Self {
        Self {
            chunk_size,
            current_ptr: null_mut(),
            end_ptr: null_mut(),
            blocks: Vec::with_capacity(8),
        }
    }

    pub fn alloc(&mut self, size: usize, align: usize) -> *mut u8 {
        if size == 0 {
            return std::ptr::NonNull::dangling().as_ptr();
        }
        let align = align.max(1);
        let align_mask = align - 1;
        let curr = self.current_ptr as usize;
        let aligned = (curr + align_mask) & !align_mask;
        let needed_end = aligned + size;

        if needed_end <= self.end_ptr as usize && !self.current_ptr.is_null() {
            self.current_ptr = needed_end as *mut u8;
            return aligned as *mut u8;
        }

        let alloc_size = self.chunk_size.max(size + align);
        let layout = Layout::from_size_align(alloc_size, 64).unwrap();
        let new_block = unsafe { alloc(layout) };
        assert!(!new_block.is_null(), "OOM in Region allocator");

        self.blocks.push((new_block, alloc_size));
        self.end_ptr = unsafe { new_block.add(alloc_size) };

        let block_addr = new_block as usize;
        let aligned_addr = (block_addr + align_mask) & !align_mask;
        self.current_ptr = (aligned_addr + size) as *mut u8;

        aligned_addr as *mut u8
    }

    pub fn alloc_slice<T: Copy>(&mut self, items: &[T]) -> &mut [T] {
        if items.is_empty() {
            return &mut [];
        }
        let size = std::mem::size_of::<T>() * items.len();
        let align = std::mem::align_of::<T>();
        let ptr = self.alloc(size, align) as *mut T;
        unsafe {
            std::ptr::copy_nonoverlapping(items.as_ptr(), ptr, items.len());
            std::slice::from_raw_parts_mut(ptr, items.len())
        }
    }

    pub fn checkpoint(&self) -> usize {
        if self.blocks.is_empty() {
            return 0;
        }
        let block_idx = (self.blocks.len() - 1) as u64;
        let block_start = self.blocks.last().unwrap().0 as usize;
        let curr = self.current_ptr as usize;
        let offset = if curr >= block_start { (curr - block_start) as u64 } else { 0 };
        (((block_idx + 1) << 32) | (offset & 0xFFFF_FFFF)) as usize
    }

    pub fn restore_watermark(&mut self, mark: usize) {
        if mark == 0 {
            self.reset();
            return;
        }
        let mark = mark as u64;
        let block_idx = ((mark >> 32) as usize).saturating_sub(1);
        let offset = (mark & 0xFFFF_FFFF) as usize;
        if block_idx < self.blocks.len() {
            for &(ptr, size) in &self.blocks[block_idx + 1..] {
                let layout = Layout::from_size_align(size, 64).unwrap();
                unsafe { dealloc(ptr, layout) };
            }
            self.blocks.truncate(block_idx + 1);
            let (ptr, size) = self.blocks[block_idx];
            self.end_ptr = unsafe { ptr.add(size) };
            self.current_ptr = unsafe { ptr.add(offset.min(size)) };
        }
    }

    pub fn reset(&mut self) {
        if self.blocks.is_empty() {
            return;
        }
        for &(ptr, size) in &self.blocks[1..] {
            let layout = Layout::from_size_align(size, 64).unwrap();
            unsafe { dealloc(ptr, layout) };
        }
        self.blocks.truncate(1);
        let first = self.blocks[0];
        self.current_ptr = first.0;
        self.end_ptr = unsafe { first.0.add(first.1) };
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        for &(ptr, size) in &self.blocks {
            let layout = Layout::from_size_align(size, 64).unwrap();
            unsafe { dealloc(ptr, layout) };
        }
        self.blocks.clear();
        self.current_ptr = null_mut();
        self.end_ptr = null_mut();
    }
}
