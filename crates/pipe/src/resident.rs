//! Keeping what a key needs in RAM while the machine is short of it.
//!
//! The IME in each app reads the lexicon and the mixed-input tables with
//! every key, on the app's own thread, from mapped files: a key touches a
//! thousand pages and more of them and of its heap. When other work takes
//! the memory, Windows drops those pages, and the next key reads them back
//! one by one from a disk busy with paging: a key took up to a second. A
//! mapped file's pages are the same RAM in every process, so the one shared
//! server locks them for all the apps; and it keeps a floor under its own
//! memory (the model's weights), so that a conversion waits for no paging
//! either.
//!
//! None of this needs a privilege. What cannot be had (the memory is not
//! there now, a file not made yet) is tried again.

use std::ffi::c_void;
use std::io;
use std::os::windows::io::AsRawHandle;
use std::path::{Path, PathBuf};
use std::time::Duration;

use windows_sys::Win32::Foundation::CloseHandle;
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MapViewOfFile, SetProcessWorkingSetSizeEx, UnmapViewOfFile, VirtualLock,
    FILE_MAP_READ, MEMORY_MAPPED_VIEW_ADDRESS, PAGE_READONLY, QUOTA_LIMITS_HARDWS_MAX_DISABLE,
    QUOTA_LIMITS_HARDWS_MIN_ENABLE,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX,
};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, ProcessPowerThrottling, SetPriorityClass, SetProcessInformation,
    ABOVE_NORMAL_PRIORITY_CLASS, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
    PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_STATE,
};

/// How often the floor is fitted to the process's memory again (the analyzer
/// and the translator come and go) and a file not locked yet tried again.
const EVERY: Duration = Duration::from_secs(5);
/// What the process needs past its private memory and the locked files: its
/// code, stacks and the pages of the system's DLLs.
const SLACK: usize = 16 << 20;
/// The most kept in RAM: this, or a sixteenth of the machine's if less.
const MOST: usize = 512 << 20;
/// A floor this near the one wanted is left as it is.
const STEP: usize = 8 << 20;

/// Run this process before the ordinary ones waiting for a processor, at
/// full speed (a process with no window may be put on slow cores to save
/// power): a conversion is a few ms of work that a user is waiting for.
pub fn prefer_this_process() -> io::Result<()> {
    let state = PROCESS_POWER_THROTTLING_STATE {
        Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        StateMask: 0,
    };
    unsafe {
        let process = GetCurrentProcess();
        // refused by a Windows that does not know it: as before, then
        SetProcessInformation(
            process,
            ProcessPowerThrottling,
            (&state as *const PROCESS_POWER_THROTTLING_STATE).cast(),
            std::mem::size_of_val(&state) as u32,
        );
        if SetPriorityClass(process, ABOVE_NORMAL_PRIORITY_CLASS) == 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

/// A file's pages locked in RAM until this is dropped.
struct Locked {
    view: MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
}

impl Locked {
    /// Lock the pages of `file`, `len` bytes long. The process's floor must
    /// have room for them ([`set_floor`]).
    fn new(file: &std::fs::File, len: usize) -> io::Result<Self> {
        unsafe {
            let mapping = CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null(),
                PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            );
            if mapping.is_null() {
                return Err(io::Error::last_os_error());
            }
            let view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len);
            let err = io::Error::last_os_error();
            // the view keeps the mapping
            CloseHandle(mapping);
            if view.Value.is_null() {
                return Err(err);
            }
            let locked = Self { view, len };
            if VirtualLock(view.Value as *const c_void, len) == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(locked)
        }
    }
}

impl Drop for Locked {
    fn drop(&mut self) {
        unsafe { UnmapViewOfFile(self.view) };
    }
}

/// The working set Windows leaves this process however short memory is.
fn set_floor(bytes: usize) -> io::Result<()> {
    let ok = unsafe {
        SetProcessWorkingSetSizeEx(
            GetCurrentProcess(),
            bytes,
            bytes + MOST,
            QUOTA_LIMITS_HARDWS_MIN_ENABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn private_bytes() -> usize {
    let mut c = PROCESS_MEMORY_COUNTERS_EX {
        cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32,
        ..Default::default()
    };
    let ok = unsafe {
        K32GetProcessMemoryInfo(
            GetCurrentProcess(),
            (&mut c as *mut PROCESS_MEMORY_COUNTERS_EX).cast(),
            c.cb,
        )
    };
    if ok == 0 {
        0
    } else {
        c.PrivateUsage
    }
}

/// The most this process keeps in RAM on this machine ([`MOST`]).
fn budget() -> usize {
    let mut m = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return MOST;
    }
    usize::try_from(m.ullTotalPhys / 16).map_or(MOST, |n| n.min(MOST))
}

/// The floor for `private` bytes of the process's own and `files` locked.
fn floor_of(private: usize, files: usize, budget: usize) -> usize {
    (private + files + SLACK).min(budget)
}

/// The files kept in RAM and the floor under this process.
struct Keeper {
    waiting: Vec<PathBuf>,
    locked: Vec<Locked>,
    floor: usize,
    budget: usize,
    /// The last thing that went wrong, said once.
    trouble: String,
    say: fn(String),
}

impl Keeper {
    fn new(files: Vec<PathBuf>, budget: usize, say: fn(String)) -> Self {
        Self {
            waiting: files,
            locked: Vec::new(),
            floor: 0,
            budget,
            trouble: String::new(),
            say,
        }
    }

    fn locked_bytes(&self) -> usize {
        self.locked.iter().map(|l| l.len).sum()
    }

    fn trouble(&mut self, what: String) {
        if self.trouble != what {
            (self.say)(what.clone());
            self.trouble = what;
        }
    }

    /// Fit the floor to the memory in use and `more` bytes to be locked.
    fn fit(&mut self, more: usize) -> io::Result<()> {
        let want = floor_of(private_bytes(), self.locked_bytes() + more, self.budget);
        if self.floor.abs_diff(want) < STEP && more == 0 {
            return Ok(());
        }
        set_floor(want)?;
        self.floor = want;
        Ok(())
    }

    fn lock(&mut self, path: &Path) -> io::Result<()> {
        let file = std::fs::File::open(path)?;
        let len = usize::try_from(file.metadata()?.len()).map_err(io::Error::other)?;
        // the floor holds the files and the slack at least
        if len == 0 || self.locked_bytes() + len + SLACK > self.budget {
            return Err(io::Error::other(format!("{len} bytes do not fit")));
        }
        self.fit(len)?;
        self.locked.push(Locked::new(&file, len)?);
        Ok(())
    }

    fn tick(&mut self) {
        for path in std::mem::take(&mut self.waiting) {
            match self.lock(&path) {
                Ok(()) => (self.say)(format!("{} kept in RAM", path.display())),
                Err(e) => {
                    self.trouble(format!("{} not kept in RAM yet: {e}", path.display()));
                    self.waiting.push(path);
                }
            }
        }
        if let Err(e) = self.fit(0) {
            self.trouble(format!("no floor under the engine's memory yet: {e}"));
        }
    }
}

/// Keep `files` and this process's own memory in RAM from now on, up to a
/// sixteenth of the machine's memory; `say` is told what came of it.
pub fn keep(files: Vec<PathBuf>, say: fn(String)) -> io::Result<()> {
    std::thread::Builder::new()
        .name("setsuna-resident".into())
        .spawn(move || {
            let mut keeper = Keeper::new(files, budget(), say);
            loop {
                keeper.tick();
                std::thread::sleep(EVERY);
            }
        })
        .map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::ProcessStatus::{
        K32EmptyWorkingSet, K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION,
    };

    /// How many of the pages of `at..at + len` are in this process's
    /// working set.
    fn resident(at: *const u8, len: usize) -> usize {
        let mut pages: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = (0..len.div_ceil(4096))
            .map(|i| PSAPI_WORKING_SET_EX_INFORMATION {
                VirtualAddress: at.wrapping_add(i * 4096) as *mut c_void,
                ..Default::default()
            })
            .collect();
        let ok = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                pages.as_mut_ptr().cast(),
                std::mem::size_of_val(&pages[..]) as u32,
            )
        };
        assert_ne!(ok, 0);
        pages
            .iter()
            .filter(|p| unsafe { p.VirtualAttributes.Flags } & 1 == 1)
            .count()
    }

    #[test]
    fn the_floor_holds_what_is_used_within_the_budget() {
        let mb = 1 << 20;
        assert_eq!(floor_of(200 * mb, 70 * mb, 512 * mb), 286 * mb);
        assert_eq!(floor_of(900 * mb, 70 * mb, 512 * mb), 512 * mb);
    }

    /// One test, as the floor is the process's.
    #[test]
    fn a_file_is_locked_once_it_is_there_and_stays_when_the_process_is_trimmed() {
        let dir = std::env::temp_dir().join(format!("setsuna-resident-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tables.bin");
        let mut k = Keeper::new(vec![path.clone()], 64 << 20, |_| {});
        k.tick();
        assert!(k.locked.is_empty(), "no file yet");
        assert_eq!(k.waiting, std::slice::from_ref(&path));

        let len = 4 << 20;
        std::fs::write(&path, vec![7u8; len]).unwrap();
        k.tick();
        assert_eq!((k.locked.len(), k.waiting.len()), (1, 0));
        unsafe { K32EmptyWorkingSet(GetCurrentProcess()) };
        assert_eq!(resident(k.locked[0].view.Value.cast(), len), len / 4096);

        // one past the budget waits, and the one locked stays
        let big = dir.join("big.bin");
        std::fs::File::create(&big)
            .unwrap()
            .set_len(64 << 20)
            .unwrap();
        k.waiting.push(big);
        k.tick();
        assert_eq!((k.locked.len(), k.waiting.len()), (1, 1));
        drop(k);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_process_may_always_prefer_itself() {
        prefer_this_process().unwrap();
    }
}
