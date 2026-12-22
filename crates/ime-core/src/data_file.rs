use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub(crate) fn open(path: &Path) -> io::Result<File> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 0x1;
        const FILE_SHARE_DELETE: u32 = 0x4;
        std::fs::OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_DELETE)
            .open(path)
    }
    #[cfg(not(windows))]
    File::open(path)
}

pub(crate) fn may_change(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let Ok(c) = std::ffi::CString::new(path.as_os_str().as_bytes()) else {
            return true;
        };
        unsafe { libc::access(c.as_ptr(), libc::W_OK) == 0 }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        false
    }
}

pub(crate) fn read_all(mut file: &File) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn read_at(file: &File, buf: &mut [u8], at: u64) -> io::Result<usize> {
    #[cfg(windows)]
    {
        std::os::windows::fs::FileExt::seek_read(file, buf, at)
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::read_at(file, buf, at)
    }
}

pub(crate) fn warm(file: &File) -> bool {
    const SAMPLES: u32 = 64;
    const IN_MEMORY: Duration = Duration::from_micros(15);
    let len = file.metadata().map_or(0, |m| m.len());
    let mut page = [0u8; 4096];
    let t = Instant::now();
    for k in 0..SAMPLES {
        let at = len / u64::from(SAMPLES) * u64::from(k);
        if read_at(file, &mut page, at).is_err() {
            return false;
        }
    }
    if t.elapsed() < IN_MEMORY * SAMPLES {
        return false;
    }
    let (mut part, mut at) = (vec![0u8; 1 << 20], 0);
    while let Ok(n @ 1..) = read_at(file, &mut part, at) {
        at += n as u64;
    }
    true
}

pub(crate) fn mark(
    cache: &Path,
    kind: &str,
    checks: u32,
    path: &Path,
    file: &File,
) -> Option<PathBuf> {
    let fnv = |h: u64, bytes: &[u8]| {
        bytes
            .iter()
            .fold(h, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
    };
    let m = file.metadata().ok()?;
    let at = m
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?;
    let of = fnv(0xcbf2_9ce4_8422_2325, path.to_string_lossy().as_bytes());
    let h = [
        checks.to_le_bytes().as_slice(),
        &m.len().to_le_bytes(),
        &at.as_nanos().to_le_bytes(),
    ]
    .into_iter()
    .fold(of, fnv);
    Some(cache.join(format!("{kind}-{:08x}-{h:016x}.ok", of as u32)))
}

pub(crate) fn leave(mark: &Path) {
    let (Some(dir), Some(name)) = (mark.parent(), mark.file_name().and_then(|n| n.to_str())) else {
        return;
    };
    if std::fs::create_dir_all(dir).is_err() || File::create(mark).is_err() {
        return;
    }
    let same = name.rfind('-').map_or(name, |n| &name[..=n]);
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let other = e.file_name();
        let old = other
            .to_str()
            .is_some_and(|o| o != name && o.starts_with(same) && o.ends_with(".ok"));
        if old {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("setsuna-data-file-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[cfg(windows)]
    #[test]
    fn an_open_data_file_is_not_written_but_may_be_renamed() {
        let dir = temp("windows");
        let path = dir.join("words.lexicon");
        std::fs::write(&path, b"LEXICON1").unwrap();
        let file = open(&path).unwrap();
        assert!(!may_change(&path));
        assert!(std::fs::OpenOptions::new().write(true).open(&path).is_err());
        assert!(std::fs::write(&path, b"other").is_err());
        let moved = dir.join("old.lexicon");
        std::fs::rename(&path, &moved).unwrap();
        std::fs::write(&path, b"LEXICON2").unwrap();
        assert_eq!(read_all(&file).unwrap(), b"LEXICON1");
        drop(file);
        assert_eq!(std::fs::read(&path).unwrap(), b"LEXICON2");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn a_writable_data_file_may_change_and_a_read_only_one_not() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp("unix");
        let path = dir.join("words.lexicon");
        std::fs::write(&path, b"LEXICON1").unwrap();
        assert!(may_change(&path));
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o444)).unwrap();
        let root = std::fs::OpenOptions::new().write(true).open(&path).is_ok();
        assert_eq!(may_change(&path), root);
        assert_eq!(read_all(&open(&path).unwrap()).unwrap(), b"LEXICON1");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
