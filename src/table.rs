use std::alloc::{alloc_zeroed, dealloc, Layout};

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Handle {
    pub slot_idx: u32,
    pub generation: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Slot {
    pub dense_idx: u32,
    pub generation: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TableHeader {
    pub count: u32,
    pub capacity: u32,
    pub free_head: u32,
    pub slots: *mut Slot,
    pub dense_to_slot: *mut u32,
    pub columns: *mut *mut u8,
}

#[repr(C)]
pub struct TableStorage {
    pub header: TableHeader,
    pub num_columns: u32,
    pub slots_capacity: u32,
    pub is_region: bool,
    pub col_sizes_ptr: *mut usize,
    pub columns: Vec<*mut u8>,
    pub column_elem_sizes: Vec<usize>,
}

impl std::ops::Deref for TableStorage {
    type Target = TableHeader;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.header
    }
}

impl std::ops::DerefMut for TableStorage {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.header
    }
}

impl TableStorage {
    pub fn new(column_elem_sizes: &[usize], initial_cap: u32) -> Self {
        let capacity = if initial_cap == 0 { 64 } else { (initial_cap + 15) & !15 };
        let num_columns = column_elem_sizes.len() as u32;

        let slots_layout = Layout::array::<Slot>(capacity as usize).unwrap();
        let slots = unsafe { alloc_zeroed(slots_layout) as *mut Slot };

        let dense_layout = Layout::array::<u32>(capacity as usize).unwrap();
        let dense_to_slot = unsafe { alloc_zeroed(dense_layout) as *mut u32 };

        unsafe {
            for i in 0..capacity {
                let next = if i + 1 < capacity { i + 1 } else { u32::MAX };
                (*slots.add(i as usize)).dense_idx = next;
                (*slots.add(i as usize)).generation = 1;
            }
        }

        let mut columns = Vec::with_capacity(num_columns as usize);
        for &elem_size in column_elem_sizes {
            let padded_rows = ((capacity + 15) & !15) as usize;
            let col_bytes = ((padded_rows * elem_size + 63) & !63).max(64);
            let layout = Layout::from_size_align(col_bytes, 64).unwrap();
            let col_ptr = unsafe { alloc_zeroed(layout) };
            columns.push(col_ptr);
        }

        let header = TableHeader {
            count: 0,
            capacity,
            free_head: 0,
            slots,
            dense_to_slot,
            columns: columns.as_mut_ptr(),
        };

        let mut storage = Self {
            header,
            num_columns,
            slots_capacity: capacity,
            is_region: false,
            col_sizes_ptr: std::ptr::null_mut(),
            columns,
            column_elem_sizes: column_elem_sizes.to_vec(),
        };
        storage.col_sizes_ptr = storage.column_elem_sizes.as_mut_ptr();
        storage
    }

    pub fn new_in_region(
        region: &mut crate::region::Region,
        column_elem_sizes: &[usize],
        initial_cap: u32,
    ) -> *mut TableHeader {
        let capacity = if initial_cap == 0 { 64 } else { (initial_cap + 15) & !15 };
        let num_columns = column_elem_sizes.len() as u32;

        let slots_bytes = (capacity as usize) * std::mem::size_of::<Slot>();
        let slots = region.alloc(slots_bytes, std::mem::align_of::<Slot>()) as *mut Slot;
        unsafe {
            std::ptr::write_bytes(slots as *mut u8, 0, slots_bytes);
            for i in 0..capacity {
                let next = if i + 1 < capacity { i + 1 } else { u32::MAX };
                (*slots.add(i as usize)).dense_idx = next;
                (*slots.add(i as usize)).generation = 1;
            }
        }

        let dense_bytes = (capacity as usize) * std::mem::size_of::<u32>();
        let dense_to_slot = region.alloc(dense_bytes, std::mem::align_of::<u32>()) as *mut u32;
        unsafe {
            std::ptr::write_bytes(dense_to_slot as *mut u8, 0, dense_bytes);
        }

        let cols_array_bytes = (num_columns as usize) * std::mem::size_of::<*mut u8>();
        let columns_ptr = region.alloc(cols_array_bytes.max(8), 8) as *mut *mut u8;

        let sizes_array_bytes = (num_columns as usize) * std::mem::size_of::<usize>();
        let elem_sizes_ptr = region.alloc(sizes_array_bytes.max(8), 8) as *mut usize;

        unsafe {
            for (i, &elem_size) in column_elem_sizes.iter().enumerate() {
                *elem_sizes_ptr.add(i) = elem_size;
                let padded_rows = ((capacity + 15) & !15) as usize;
                let col_bytes = ((padded_rows * elem_size + 63) & !63).max(64);
                let col_ptr = region.alloc(col_bytes, 64);
                std::ptr::write_bytes(col_ptr, 0, col_bytes);
                *columns_ptr.add(i) = col_ptr;
            }
        }

        let header = TableHeader {
            count: 0,
            capacity,
            free_head: 0,
            slots,
            dense_to_slot,
            columns: columns_ptr,
        };

        let storage_ptr = region.alloc(
            std::mem::size_of::<TableStorage>(),
            std::mem::align_of::<TableStorage>(),
        ) as *mut TableStorage;

        unsafe {
            std::ptr::write(
                storage_ptr,
                TableStorage {
                    header,
                    num_columns,
                    slots_capacity: capacity,
                    is_region: true,
                    col_sizes_ptr: elem_sizes_ptr,
                    columns: Vec::new(),
                    column_elem_sizes: Vec::new(),
                },
            );
            &mut (*storage_ptr).header as *mut TableHeader
        }
    }

    pub fn reserve(&mut self, new_cap: u32) {
        if new_cap <= self.header.capacity {
            return;
        }
        let padded_cap = ((new_cap + 15) & !15) as usize;

        if self.is_region {
            crate::runtime::RUNTIME_REGION.with(|r| {
                let mut reg = r.borrow_mut();
                let new_slots_bytes = padded_cap * std::mem::size_of::<Slot>();
                let new_slots = reg.alloc(new_slots_bytes, std::mem::align_of::<Slot>()) as *mut Slot;
                unsafe {
                    std::ptr::copy_nonoverlapping(self.header.slots, new_slots, self.slots_capacity as usize);
                    for i in self.slots_capacity as usize..padded_cap {
                        let next = if i + 1 < padded_cap { (i + 1) as u32 } else { self.header.free_head };
                        (*new_slots.add(i)).dense_idx = next;
                        (*new_slots.add(i)).generation = 1;
                    }
                }
                self.header.free_head = self.slots_capacity;
                self.header.slots = new_slots;

                let new_dense_bytes = padded_cap * std::mem::size_of::<u32>();
                let new_dense = reg.alloc(new_dense_bytes, std::mem::align_of::<u32>()) as *mut u32;
                unsafe {
                    std::ptr::copy_nonoverlapping(self.header.dense_to_slot, new_dense, self.header.count as usize);
                }
                self.header.dense_to_slot = new_dense;

                for c_idx in 0..self.num_columns as usize {
                    let elem_size = unsafe { *self.col_sizes_ptr.add(c_idx) };
                    let new_bytes = ((padded_cap * elem_size + 63) & !63).max(64);
                    let new_col = reg.alloc(new_bytes, 64);
                    unsafe {
                        std::ptr::write_bytes(new_col, 0, new_bytes);
                        let old_col = *self.header.columns.add(c_idx);
                        std::ptr::copy_nonoverlapping(old_col, new_col, self.header.count as usize * elem_size);
                        *self.header.columns.add(c_idx) = new_col;
                    }
                }

                self.header.capacity = padded_cap as u32;
                self.slots_capacity = padded_cap as u32;
            });
            return;
        }

        let old_slots_layout = Layout::array::<Slot>(self.slots_capacity as usize).unwrap();
        let new_slots_layout = Layout::array::<Slot>(padded_cap).unwrap();
        let new_slots = unsafe { alloc_zeroed(new_slots_layout) as *mut Slot };

        unsafe {
            std::ptr::copy_nonoverlapping(self.header.slots, new_slots, self.slots_capacity as usize);
            for i in self.slots_capacity as usize..padded_cap {
                let next = if i + 1 < padded_cap { (i + 1) as u32 } else { self.header.free_head };
                (*new_slots.add(i)).dense_idx = next;
                (*new_slots.add(i)).generation = 1;
            }
            dealloc(self.header.slots as *mut u8, old_slots_layout);
        }
        self.header.free_head = self.slots_capacity;
        self.header.slots = new_slots;

        let old_dense_layout = Layout::array::<u32>(self.header.capacity as usize).unwrap();
        let new_dense_layout = Layout::array::<u32>(padded_cap).unwrap();
        let new_dense = unsafe { alloc_zeroed(new_dense_layout) as *mut u32 };
        unsafe {
            std::ptr::copy_nonoverlapping(self.header.dense_to_slot, new_dense, self.header.count as usize);
            dealloc(self.header.dense_to_slot as *mut u8, old_dense_layout);
        }
        self.header.dense_to_slot = new_dense;

        for (c_idx, col_ptr) in self.columns.iter_mut().enumerate() {
            let elem_size = self.column_elem_sizes[c_idx];
            let old_bytes = (((self.header.capacity + 15) & !15) as usize * elem_size + 63) & !63;
            let old_bytes = old_bytes.max(64);
            let new_bytes = ((padded_cap * elem_size + 63) & !63).max(64);

            let old_layout = Layout::from_size_align(old_bytes, 64).unwrap();
            let new_layout = Layout::from_size_align(new_bytes, 64).unwrap();

            let new_col = unsafe { alloc_zeroed(new_layout) };
            unsafe {
                std::ptr::copy_nonoverlapping(*col_ptr, new_col, self.header.count as usize * elem_size);
                dealloc(*col_ptr, old_layout);
            }
            *col_ptr = new_col;
        }

        self.header.capacity = padded_cap as u32;
        self.slots_capacity = padded_cap as u32;
        self.header.columns = self.columns.as_mut_ptr();
        self.col_sizes_ptr = self.column_elem_sizes.as_mut_ptr();
    }

    pub fn spawn(&mut self) -> Handle {
        if self.header.count >= self.header.capacity {
            self.reserve(self.header.capacity * 2);
        }

        let slot_idx = self.header.free_head;
        assert!(slot_idx != u32::MAX, "Table slots exhausted");

        let dense_idx = self.header.count;
        self.header.count += 1;

        unsafe {
            let slot = &mut *self.header.slots.add(slot_idx as usize);
            self.header.free_head = slot.dense_idx;
            slot.dense_idx = dense_idx;
            let generation = slot.generation;

            *self.header.dense_to_slot.add(dense_idx as usize) = slot_idx;

            Handle {
                slot_idx,
                generation,
            }
        }
    }

    pub fn append_all(&mut self, other: &TableStorage) {
        if other.header.count == 0 {
            return;
        }
        let total_count = self.header.count + other.header.count;
        if total_count > self.header.capacity {
            self.reserve(total_count);
        }

        let start_dense = self.header.count as usize;
        let append_count = other.header.count as usize;

        let cols_to_copy = (self.num_columns as usize).min(other.num_columns as usize);
        for c_idx in 0..cols_to_copy {
            let elem_size = if self.is_region {
                unsafe { *self.col_sizes_ptr.add(c_idx) }
            } else {
                self.column_elem_sizes[c_idx]
            };
            unsafe {
                let dst_col = *self.header.columns.add(c_idx);
                let src_col = *other.header.columns.add(c_idx);
                std::ptr::copy_nonoverlapping(
                    src_col,
                    dst_col.add(start_dense * elem_size),
                    append_count * elem_size,
                );
            }
        }

        for i in 0..append_count {
            let dense_idx = (start_dense + i) as u32;
            let slot_idx = self.header.free_head;
            if slot_idx != u32::MAX {
                unsafe {
                    let slot = &mut *self.header.slots.add(slot_idx as usize);
                    self.header.free_head = slot.dense_idx;
                    slot.dense_idx = dense_idx;
                    *self.header.dense_to_slot.add(dense_idx as usize) = slot_idx;
                }
            } else {
                unsafe {
                    *self.header.dense_to_slot.add(dense_idx as usize) = dense_idx;
                }
            }
        }

        self.header.count = total_count;
    }

    pub fn destroy(&mut self, handle: Handle) -> bool {
        if handle.slot_idx >= self.slots_capacity || self.header.count == 0 {
            return false;
        }

        unsafe {
            let slot = &mut *self.header.slots.add(handle.slot_idx as usize);
            if slot.generation != handle.generation {
                return false;
            }

            let victim_dense = slot.dense_idx;
            if victim_dense >= self.header.count || *self.header.dense_to_slot.add(victim_dense as usize) != handle.slot_idx {
                return false;
            }

            let last_dense = self.header.count - 1;

            if victim_dense != last_dense {
                for c_idx in 0..self.num_columns as usize {
                    let elem_size = *self.col_sizes_ptr.add(c_idx);
                    let col_ptr = *self.header.columns.add(c_idx);
                    let src = col_ptr.add(last_dense as usize * elem_size);
                    let dst = col_ptr.add(victim_dense as usize * elem_size);
                    std::ptr::copy_nonoverlapping(src, dst, elem_size);
                }

                let moved_slot_idx = *self.header.dense_to_slot.add(last_dense as usize);
                *self.header.dense_to_slot.add(victim_dense as usize) = moved_slot_idx;
                (*self.header.slots.add(moved_slot_idx as usize)).dense_idx = victim_dense;
            }

            self.header.count -= 1;
            slot.generation = slot.generation.wrapping_add(1);
            if slot.generation == 0 {
                slot.generation = 1;
            }
            slot.dense_idx = self.header.free_head;
            self.header.free_head = handle.slot_idx;

            true
        }
    }

    pub fn get_row(&self, handle: Handle) -> Option<u32> {
        if handle.slot_idx >= self.slots_capacity || self.header.count == 0 {
            return None;
        }
        unsafe {
            let slot = &*self.header.slots.add(handle.slot_idx as usize);
            if slot.generation == handle.generation && slot.dense_idx < self.header.count && *self.header.dense_to_slot.add(slot.dense_idx as usize) == handle.slot_idx {
                Some(slot.dense_idx)
            } else {
                None
            }
        }
    }

    pub fn column_ptr(&self, col_idx: usize) -> *mut u8 {
        unsafe { *self.header.columns.add(col_idx) }
    }

    pub fn as_header(&mut self) -> TableHeader {
        self.header
    }

    pub fn as_header_mut_ptr(&mut self) -> *mut TableHeader {
        &mut self.header as *mut TableHeader
    }
}

impl Drop for TableStorage {
    fn drop(&mut self) {
        if self.is_region || self.header.capacity == 0 {
            return;
        }
        unsafe {
            let slots_layout = Layout::array::<Slot>(self.slots_capacity as usize).unwrap();
            dealloc(self.header.slots as *mut u8, slots_layout);

            let dense_layout = Layout::array::<u32>(self.header.capacity as usize).unwrap();
            dealloc(self.header.dense_to_slot as *mut u8, dense_layout);

            let padded_rows = ((self.header.capacity + 15) & !15) as usize;
            for (c_idx, &col_ptr) in self.columns.iter().enumerate() {
                let elem_size = self.column_elem_sizes[c_idx];
                let col_bytes = ((padded_rows * elem_size + 63) & !63).max(64);
                let layout = Layout::from_size_align(col_bytes, 64).unwrap();
                dealloc(col_ptr, layout);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_table_empty_destroy_and_zero_size() {
        let mut table = TableStorage::new(&[0, 4], 0);
        assert!(!table.destroy(Handle { slot_idx: 0, generation: 1 }));
        assert_eq!(table.get_row(Handle { slot_idx: 0, generation: 1 }), None);

        let h1 = table.spawn();
        assert_eq!(table.get_row(h1), Some(0));
        assert!(table.destroy(h1));
        assert_eq!(table.get_row(h1), None);
        assert!(!table.destroy(h1));
    }
}
