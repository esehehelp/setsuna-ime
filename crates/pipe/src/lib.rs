//! The named pipe of the shared server: one `setsuna-engine serve` process
//! per login answers the IME in every app, instead of an engine child per
//! app (each holding its own copy of the model).
//!
//! A pipe's name is a hash of everything the clients must agree on to share
//! a server: the wire protocol ([`PROTOCOL`]), the user, the manifest, the
//! binary and the options that change its answers. The engine's client
//! computes it with [`engine_pipe_name`] and passes it to the server it starts. Not the
//! release: the IMEs of two builds that start the same binary (config.toml's,
//! read again when it changes), in an app opened before an update and one
//! opened after it, share its server.
//!
//!   - win: the Win32 calls of both ends (Windows only)
//!   - resident: what the server keeps in RAM for itself and the apps (Windows only)
//!   - server: the server's loop, a worker thread owning the model (Windows only)

use std::path::Path;

#[cfg(windows)]
pub mod resident;
#[cfg(windows)]
pub mod server;
#[cfg(windows)]
pub mod win;

/// The shared servers' wire protocol: the pipe's framing (`server`) and the
/// request and response lines of `setsuna-engine`.
/// Raise it when a client of one build and a server of another would
/// misread each other (a field renamed, dropped or changed in meaning, a
/// request an older server would answer wrongly); an optional field added is
/// read by both. Every pipe is named again by it.
pub const PROTOCOL: u32 = 1;

/// `\\.\pipe\setsuna-engine-<128-bit hex>` of the user, the conversion
/// model's manifest (canonical), the engine binary ([`exe_identity`]) and
/// the decode flags the server is started with (each as passed, in order).
pub fn engine_pipe_name(
    user: &str,
    key: &str,
    manifest: &Path,
    exe: &str,
    flags: &[String],
) -> String {
    name_of("setsuna-engine", user, key, manifest, exe, flags)
}

fn name_of(
    service: &str,
    user: &str,
    key: &str,
    manifest: &Path,
    exe: &str,
    options: &[String],
) -> String {
    let mut text = vec![
        format!("{service}-pipe"),
        format!("protocol {PROTOCOL}"),
        user.to_string(),
        key.to_string(),
        manifest.to_string_lossy().to_lowercase(),
        exe.to_string(),
    ];
    text.extend(options.iter().cloned());
    let text = text.join("\n");
    format!(
        r"\\.\pipe\{service}-{:016x}{:016x}",
        fnv1a(0xcbf2_9ce4_8422_2325, &text),
        fnv1a(0x6c62_272e_07bb_0142, &text)
    )
}

/// The binary as the pipe name sees it: its canonical path, size and
/// modification time, so a rebuilt or reinstalled binary gets a server of
/// its own while the old one runs out.
pub fn exe_identity(exe: &Path) -> std::io::Result<String> {
    let path = std::fs::canonicalize(exe)?;
    let meta = std::fs::metadata(&path)?;
    let modified = meta
        .modified()?
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    Ok(format!(
        "{}|{}|{modified}",
        path.to_string_lossy().to_lowercase(),
        meta.len()
    ))
}

/// FNV-1a, 64 bits, from `basis`: stable across builds and platforms.
fn fnv1a(basis: u64, text: &str) -> u64 {
    text.bytes().fold(basis, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_name_is_pinned_and_counts_every_field() {
        let (user, key, manifest) = (
            "S-1-5-21-1-2-3-1001",
            "00112233445566778899aabbccddeeff",
            Path::new(r"C:\models\converter\m.manifest.json"),
        );
        let exe = r"c:\setsuna-ime\setsuna-engine.exe|1460736|1760000000000000000";
        let flags = |f: &[&str]| f.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let base = engine_pipe_name(user, key, manifest, exe, &flags(&["--emit-alignment"]));
        // the server and every client build compute this, across releases: a
        // change here splits servers between builds, so with PROTOCOL raised only
        assert_eq!(
            base,
            r"\\.\pipe\setsuna-engine-bfabb2f502a3a715b91d56cd1d74f832"
        );
        for other in [
            engine_pipe_name(user, key, manifest, exe, &flags(&[])),
            engine_pipe_name(
                user,
                key,
                manifest,
                exe,
                &flags(&["--emit-alignment", "--beam-width=20"]),
            ),
            engine_pipe_name(
                "S-1-5-21-1-2-3-1002",
                key,
                manifest,
                exe,
                &flags(&["--emit-alignment"]),
            ),
            engine_pipe_name(
                user,
                "ffeeddccbbaa99887766554433221100",
                manifest,
                exe,
                &flags(&["--emit-alignment"]),
            ),
        ] {
            assert_ne!(other, base);
        }
        let upper = Path::new(r"C:\MODELS\converter\M.manifest.json");
        assert_eq!(
            engine_pipe_name(user, key, upper, exe, &flags(&["--emit-alignment"])),
            base
        );
    }

    #[test]
    fn exe_identity_reads_the_file() {
        let exe = std::env::current_exe().unwrap();
        let id = exe_identity(&exe).unwrap();
        assert_eq!(id, exe_identity(&exe).unwrap());
        assert!(id.contains(&std::fs::metadata(&exe).unwrap().len().to_string()));
        assert!(exe_identity(Path::new("no/such/setsuna-engine.exe")).is_err());
    }
}
