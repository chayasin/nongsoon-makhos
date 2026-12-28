//! Several cores for one search, only as a program: makhos ... --threads=4.
//! The program starts itself again as helpers. All search the same position, share what they remember (memory.rs) and so find
//! each other's work done ("lazy SMP"). The answer is that of the first process; the helpers stop when it is done.
//! Processes instead of threads, because the engine keeps its state in global variables: with one core nothing changes.
use crate::memory::{self, Words};
use crate::native::HEAD as REQUEST_HEAD;
use std::io::{self, Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering::*};

const LEAST: u32 = 22; // remembers at least 2 to this power positions, 64 MB
const HEAD: usize = 64; // bytes before them: the number of the last request that is answered

static mut DONE: *const AtomicU32 = std::ptr::null();
static mut REQUEST: u32 = 0; // of this helper
pub(crate) static mut HELPER: i32 = 0; // which one, from 1; 0: the first process

/// Asked now and then by a search: a helper stops when the first process has its answer
pub(crate) unsafe fn stop() -> bool {
    HELPER != 0 && (*DONE).load(Relaxed) >= REQUEST
}

unsafe fn share(name: &str, bits: u32, create: bool) -> io::Result<()> {
    let size = 1 << bits.max(LEAST);
    let at = system::shared(name, HEAD + size * 16, create)?;
    DONE = at as *const AtomicU32;
    memory::use_shared(at.add(HEAD) as *mut Words, size);
    Ok(())
}

pub(crate) struct Helpers {
    all: Vec<Child>,
    request: u32,
}

impl Helpers {
    /// The same program with the same files, `count` times. bits: --cache
    pub(crate) fn start(count: usize, bits: u32) -> io::Result<Helpers> {
        let mut helpers = Helpers { all: Vec::new(), request: 0 };
        if count == 0 {
            return Ok(helpers);
        }
        let name = format!("makhos-{}", std::process::id());
        unsafe { share(&name, bits, true)? };
        for i in 1..=count {
            let same = std::env::args().skip(1).filter(|a| !a.starts_with("--threads="));
            let mut command = Command::new(std::env::current_exe()?);
            command.args(same).arg(format!("--helper={i},{name}")).stdin(Stdio::piped()).stdout(Stdio::piped());
            helpers.all.push(command.spawn()?);
        }
        for h in &mut helpers.all {
            h.stdout.as_mut().ok_or(io::ErrorKind::BrokenPipe)?.read_exact(&mut [0; 4])?; // it has read the files
        }
        system::forget(&name);
        Ok(helpers)
    }

    pub(crate) fn ask(&mut self, request: &[u8]) -> io::Result<()> {
        self.request += 1;
        for h in &mut self.all {
            let to = h.stdin.as_mut().ok_or(io::ErrorKind::BrokenPipe)?;
            to.write_all(request)?;
            to.flush()?;
        }
        Ok(())
    }

    /// The answer is there. Nobody waits for the helpers: one that comes late to a request sees that it is answered.
    /// What it still writes into the memory of the next search is true there too
    pub(crate) fn finish(&self) {
        if !self.all.is_empty() {
            unsafe { (*DONE).store(self.request, Relaxed) }
        }
    }
}

/// Before a helper answers its first request. The end of its input ends it at once, even in the middle of a search
pub(crate) fn become_helper(which: &str, bits: u32) -> io::Result<std::sync::mpsc::Receiver<Vec<u8>>> {
    let (number, name) = which.split_once(',').ok_or(io::ErrorKind::InvalidInput)?;
    unsafe {
        HELPER = number.parse().map_err(|_| io::ErrorKind::InvalidInput)?;
        share(name, bits, false)?;
    }
    let (send, receive) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut input = io::stdin().lock();
        loop {
            let mut bytes = vec![0; REQUEST_HEAD];
            let whole = input.read_exact(&mut bytes).and_then(|_| {
                let boards = i32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize + 1;
                bytes.resize(REQUEST_HEAD + 32 * boards.min(crate::MAX_PREVIOUS + 1), 0);
                input.read_exact(&mut bytes[REQUEST_HEAD..])
            });
            if whole.is_err() || send.send(bytes).is_err() {
                std::process::exit(0);
            }
        }
    });
    Ok(receive)
}

pub(crate) fn next_request() {
    unsafe { REQUEST += 1 }
}

#[cfg(windows)]
mod system {
    use std::{ffi::c_void, io, ptr::null};

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileMappingW(file: *mut c_void, security: *const c_void, protect: u32, high: u32, low: u32, name: *const u16) -> *mut c_void;
        fn MapViewOfFile(mapping: *mut c_void, access: u32, high: u32, low: u32, bytes: usize) -> *mut u8;
    }

    /// Memory with a name, for as long as one of the processes lives
    pub unsafe fn shared(name: &str, bytes: usize, _create: bool) -> io::Result<*mut u8> {
        const PAGE_READWRITE: u32 = 4;
        const FILE_MAP_READ_AND_WRITE: u32 = 6;
        let name: Vec<u16> = format!("Local\\{name}").encode_utf16().chain([0]).collect();
        let mapping = CreateFileMappingW(-1isize as *mut c_void, null(), PAGE_READWRITE, (bytes as u64 >> 32) as u32, bytes as u32, name.as_ptr());
        let at = if mapping.is_null() { std::ptr::null_mut() } else { MapViewOfFile(mapping, FILE_MAP_READ_AND_WRITE, 0, 0, bytes) };
        if at.is_null() { Err(io::Error::last_os_error()) } else { Ok(at) }
    }

    pub fn forget(_name: &str) {}
}

#[cfg(unix)]
mod system {
    use std::os::fd::AsRawFd;
    use std::{ffi::c_void, fs::OpenOptions, io, ptr::null_mut};

    extern "C" {
        // the offset is an off_t, 64 bits wide on 64-bit systems, the only ones this is built for
        fn mmap(at: *mut c_void, length: usize, protect: i32, flags: i32, file: i32, offset: i64) -> *mut c_void;
    }

    pub unsafe fn shared(name: &str, bytes: usize, create: bool) -> io::Result<*mut u8> {
        const PROT_READ_AND_WRITE: i32 = 3;
        const MAP_SHARED: i32 = 1;
        let file = OpenOptions::new().read(true).write(true).create_new(create).open(std::env::temp_dir().join(name))?;
        if create {
            file.set_len(bytes as u64)?;
        }
        let at = mmap(null_mut(), bytes, PROT_READ_AND_WRITE, MAP_SHARED, file.as_raw_fd(), 0);
        if at as isize == -1 { Err(io::Error::last_os_error()) } else { Ok(at as *mut u8) }
    }

    /// All have it open: the name is no longer needed
    pub fn forget(name: &str) {
        let _ = std::fs::remove_file(std::env::temp_dir().join(name));
    }
}
