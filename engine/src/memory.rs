//! The positions a search remembers: one entry of 16 bytes for each place, the newest position stays.

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct Entry {
    pub score: i16,
    pub act: i16,
    pub depth: i8,
    pub bound: i8, // 0 exact, 1 at least, 2 at most
}

#[cfg(target_arch = "wasm32")]
pub(crate) use alone::*;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use shared::*;

#[cfg(target_arch = "wasm32")]
mod alone {
    use super::Entry;

    const SIZE: usize = 1 << 20;
    static mut HOME: [(i64, Entry); SIZE] = [(0, Entry { score: 0, act: 0, depth: 0, bound: 0 }); SIZE];

    pub(crate) unsafe fn fetch(_key: i64) {}

    pub(crate) unsafe fn recall(key: i64) -> Option<Entry> {
        let known = &HOME[key as usize & (SIZE - 1)];
        (known.0 == key).then_some(known.1)
    }

    pub(crate) unsafe fn store(key: i64, e: Entry) {
        HOME[key as usize & (SIZE - 1)] = (key, e);
    }

    pub(crate) unsafe fn clear() {
        core::ptr::write_bytes(core::ptr::addr_of_mut!(HOME), 0, 1);
    }
}

/// For the native engine, which may share them between processes (cores.rs). Two can write the same entry at once, so the key is
/// kept mixed with the rest: half of one entry and half of another then look like no known position.
#[cfg(not(target_arch = "wasm32"))]
mod shared {
    use super::Entry;

    pub(crate) type Words = [i64; 2];
    static mut HOME: Vec<Words> = Vec::new();
    static mut AT: (*mut Words, usize) = (core::ptr::null_mut(), 0);
    /// In the highest 16 bits of every entry. To forget everything is to count on: 16 MB need not be written before each game.
    /// Processes that share have no common count, so they keep 0 and write
    static mut AGE: i64 = 0;
    const YEAR: i64 = 1 << 48;

    unsafe fn place(key: i64) -> *mut Words {
        AT.0.add(key as usize & (AT.1 - 1))
    }

    /// Before the first search: remember 2 to the power of `bits` positions, in memory of this process alone
    pub(crate) unsafe fn use_own(bits: u32) {
        HOME = vec![[0; 2]; 1 << bits];
        AT = (HOME.as_mut_ptr(), HOME.len());
        AGE = YEAR;
    }

    /// Remember positions here from now on; size: a power of 2
    pub(crate) unsafe fn use_shared(at: *mut Words, size: usize) {
        AT = (at, size);
        AGE = 0;
    }

    /// This position will be asked for soon: the processor may bring it from the slow memory meanwhile
    pub(crate) unsafe fn fetch(_key: i64) {
        #[cfg(target_arch = "x86_64")]
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(place(_key) as *const i8);
    }

    pub(crate) unsafe fn recall(key: i64) -> Option<Entry> {
        let [mixed, x] = place(key).read_volatile();
        (mixed ^ x == key && x & -YEAR == AGE).then_some(Entry { score: x as i16, act: (x >> 16) as i16, depth: (x >> 32) as i8, bound: (x >> 40) as i8 })
    }

    pub(crate) unsafe fn store(key: i64, e: Entry) {
        let x = e.score as u16 as i64 | (e.act as u16 as i64) << 16 | (e.depth as u8 as i64) << 32 | (e.bound as u8 as i64) << 40 | AGE;
        place(key).write_volatile([key ^ x, x]);
    }

    pub(crate) unsafe fn clear() {
        if AGE != 0 {
            AGE = AGE.wrapping_add(YEAR);
            if AGE != 0 {
                return;
            }
            AGE = YEAR; // after 65,535 times all ages were used
        }
        core::ptr::write_bytes(AT.0, 0, AT.1);
    }
}
