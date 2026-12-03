use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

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
