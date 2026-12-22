//! The credentials: ChatGPT sign-ins and API keys, in one file next to
//! `config.toml` that only this user can read (encrypted with DPAPI on
//! Windows, mode 0600 elsewhere). Every IME process runs its own rewriter,
//! and a refresh token is replaced on each refresh, so a change happens
//! under an exclusive lock on a sibling lock file, on the file as it is then.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[cfg(windows)]
const FILE_NAME: &str = "credentials.bin";
#[cfg(not(windows))]
const FILE_NAME: &str = "credentials.json";
const LOCK_NAME: &str = "credentials.lock";

/// What the credentials file holds. Its `Debug` names no key or token.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Credentials {
    /// This machine's `ext_agent_host_id` (`urn:uuid:...`), kept from the
    /// first sign-in on.
    pub host_id: Option<String>,
    /// One per ChatGPT registration (issued client ID and account). A
    /// sign-out clears the tokens and keeps the rest for the next sign-in.
    pub chatgpt: Vec<ChatGptAccount>,
    /// The issued client ID of the account requests use.
    pub active: Option<String>,
    /// API keys by [`api_key_slot`].
    pub api_keys: BTreeMap<String, String>,
    /// The first-sign-in notice about plan usage was acknowledged.
    pub plan_notice_shown: bool,
}

impl std::fmt::Debug for Credentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Credentials")
            .field("host_id", &self.host_id)
            .field("chatgpt", &self.chatgpt)
            .field("active", &self.active)
            .field(
                "api_keys",
                &self
                    .api_keys
                    .keys()
                    .map(|k| shown_slot(k))
                    .collect::<Vec<_>>(),
            )
            .field("plan_notice_shown", &self.plan_notice_shown)
            .finish()
    }
}

fn shown_slot(slot: &str) -> String {
    let (scheme, rest) = slot.split_once("://").unwrap_or(("", slot));
    let rest = rest.split(['?', '#']).next().unwrap_or_default();
    let (authority, path) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
    let host = authority.rsplit('@').next().unwrap_or_default();
    let scheme = if scheme.is_empty() {
        String::new()
    } else {
        format!("{scheme}://")
    };
    format!("{scheme}{host}{path}")
}

/// A ChatGPT registration: the client ID issued for this user and
/// workspace, the verified identity, and the tokens while signed in. Its
/// `Debug` says whether there are tokens, not what they are.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ChatGptAccount {
    pub client_id: String,
    pub sub: String,
    pub email: Option<String>,
    pub name: Option<String>,
    /// Sent back as `id_token_hint` when signing in again.
    pub id_token: Option<String>,
    pub access_token: Option<String>,
    pub refresh_token: Option<String>,
    /// Unix seconds.
    pub expires_at: i64,
    pub scope: String,
    pub saved_at: i64,
}

impl std::fmt::Debug for ChatGptAccount {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let has = |t: &Option<String>| t.as_ref().map(|_| "<set>");
        f.debug_struct("ChatGptAccount")
            .field("client_id", &self.client_id)
            .field("sub", &self.sub)
            .field("email", &self.email)
            .field("name", &self.name)
            .field("id_token", &has(&self.id_token))
            .field("access_token", &has(&self.access_token))
            .field("refresh_token", &has(&self.refresh_token))
            .field("expires_at", &self.expires_at)
            .field("scope", &self.scope)
            .field("saved_at", &self.saved_at)
            .finish()
    }
}

/// Overwrite `buf`, which held a secret, before it is freed: writes the
/// compiler may not leave out as dead.
fn wipe(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        // SAFETY: a valid, aligned, exclusive pointer to the byte
        unsafe { std::ptr::write_volatile(b, 0) };
    }
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

impl ChatGptAccount {
    pub fn signed_in(&self) -> bool {
        self.refresh_token.is_some() || self.access_token.is_some()
    }

    /// The grant lets requests use the ChatGPT plan.
    pub fn plan_usage(&self) -> bool {
        self.scope
            .split_whitespace()
            .any(|s| s == crate::oauth::PLAN_SCOPE)
    }

    /// A label for the account picker.
    pub fn label(&self) -> String {
        self.email
            .clone()
            .or_else(|| self.name.clone())
            .unwrap_or_else(|| self.sub.clone())
    }
}

impl Credentials {
    pub fn active_account(&self) -> Option<&ChatGptAccount> {
        let id = self.active.as_deref()?;
        self.chatgpt.iter().find(|a| a.client_id == id)
    }

    pub fn active_account_mut(&mut self) -> Option<&mut ChatGptAccount> {
        let id = self.active.clone()?;
        self.chatgpt.iter_mut().find(|a| a.client_id == id)
    }
}

/// Where an API key for `base_url` is kept: one slot per server.
pub fn api_key_slot(base_url: &str) -> String {
    base_url.trim_end_matches('/').to_string()
}

/// The credentials file in a directory (the config directory).
#[derive(Debug, Clone)]
pub struct Store {
    dir: PathBuf,
}

impl Store {
    pub fn at(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    pub fn path(&self) -> PathBuf {
        self.dir.join(FILE_NAME)
    }

    /// The credentials as saved; empty when there is no file yet.
    pub fn load(&self) -> Result<Credentials> {
        let path = self.path();
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Credentials::default()),
            Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
        };
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Ok(meta) = std::fs::metadata(&path) {
                if meta.permissions().mode() & 0o077 != 0 {
                    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))
                        .with_context(|| format!("chmod {}", path.display()))?;
                }
            }
        }
        let mut plain = unprotect(&bytes).with_context(|| format!("decrypt {}", path.display()))?;
        let creds =
            serde_json::from_slice(&plain).with_context(|| format!("parse {}", path.display()));
        wipe(&mut plain);
        creds
    }

    /// Run `f` on the credentials under the lock and save them when it
    /// changed them (whether it returns `Ok` or not).
    pub fn update<T>(&self, f: impl FnOnce(&mut Credentials) -> Result<T>) -> Result<T> {
        std::fs::create_dir_all(&self.dir)
            .with_context(|| format!("create {}", self.dir.display()))?;
        let lock = self.lock()?;
        let before = self.load()?;
        let mut creds = before.clone();
        let out = f(&mut creds);
        if creds != before {
            self.save(&creds)?;
        }
        drop(lock);
        out
    }

    fn lock(&self) -> Result<File> {
        let path = self.dir.join(LOCK_NAME);
        let mut opts = OpenOptions::new();
        opts.create(true).truncate(false).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let file = opts
            .open(&path)
            .with_context(|| format!("open {}", path.display()))?;
        file.lock()
            .with_context(|| format!("lock {}", path.display()))?;
        Ok(file)
    }

    fn save(&self, creds: &Credentials) -> Result<()> {
        let path = self.path();
        let mut plain = serde_json::to_vec(creds).context("serialize credentials")?;
        let bytes = protect(&plain).context("encrypt credentials");
        wipe(&mut plain);
        let bytes = bytes?;
        // write then rename, so a reader never sees half a file
        let tmp = write_private(&self.dir, &bytes)?;
        if let Err(e) = std::fs::rename(&tmp, &path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e).with_context(|| format!("replace {}", path.display()));
        }
        Ok(())
    }
}

fn write_private(dir: &Path, bytes: &[u8]) -> Result<PathBuf> {
    use std::io::Write;
    for _ in 0..16 {
        let mut r = [0u8; 8];
        getrandom::getrandom(&mut r).map_err(|e| anyhow::anyhow!("random: {e}"))?;
        let tmp = dir.join(format!("{FILE_NAME}.{:016x}.tmp", u64::from_le_bytes(r)));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = match opts.open(&tmp) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e).with_context(|| format!("open {}", tmp.display())),
        };
        let written = f.write_all(bytes).and_then(|()| f.sync_all());
        drop(f);
        if let Err(e) = written {
            let _ = std::fs::remove_file(&tmp);
            return Err(e).with_context(|| format!("write {}", tmp.display()));
        }
        return Ok(tmp);
    }
    anyhow::bail!("no free temporary name in {}", dir.display())
}

#[cfg(windows)]
fn protect(plain: &[u8]) -> Result<Vec<u8>> {
    dpapi::protect(plain)
}

#[cfg(windows)]
fn unprotect(bytes: &[u8]) -> Result<Vec<u8>> {
    dpapi::unprotect(bytes)
}

#[cfg(not(windows))]
fn protect(plain: &[u8]) -> Result<Vec<u8>> {
    Ok(plain.to_vec())
}

#[cfg(not(windows))]
fn unprotect(bytes: &[u8]) -> Result<Vec<u8>> {
    Ok(bytes.to_vec())
}

/// The current user's DPAPI: only this user on this machine decrypts.
#[cfg(windows)]
mod dpapi {
    use anyhow::Result;
    use windows::core::w;
    use windows::Win32::Foundation::{LocalFree, HLOCAL};
    use windows::Win32::Security::Cryptography::{
        CryptProtectData, CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
    };

    fn blob(data: &[u8]) -> CRYPT_INTEGER_BLOB {
        CRYPT_INTEGER_BLOB {
            cbData: data.len() as u32,
            pbData: data.as_ptr() as *mut u8,
        }
    }

    /// The bytes DPAPI gave, its buffer wiped (it held the plaintext, for
    /// an unprotect) and freed; none for a null buffer, which a slice may
    /// not be made of even empty.
    unsafe fn take(out: CRYPT_INTEGER_BLOB) -> Vec<u8> {
        if out.pbData.is_null() {
            return Vec::new();
        }
        let buf = unsafe { std::slice::from_raw_parts_mut(out.pbData, out.cbData as usize) };
        let v = buf.to_vec();
        super::wipe(buf);
        unsafe {
            let _ = LocalFree(HLOCAL(out.pbData as *mut core::ffi::c_void));
        }
        v
    }

    pub fn protect(plain: &[u8]) -> Result<Vec<u8>> {
        let input = blob(plain);
        let mut out = CRYPT_INTEGER_BLOB::default();
        unsafe {
            CryptProtectData(
                &input,
                w!("Setsuna IME credentials"),
                None,
                None,
                None,
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out,
            )?;
            Ok(take(out))
        }
    }

    pub fn unprotect(bytes: &[u8]) -> Result<Vec<u8>> {
        let input = blob(bytes);
        let mut out = CRYPT_INTEGER_BLOB::default();
        unsafe {
            CryptUnprotectData(
                &input,
                None,
                None,
                None,
                None,
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out,
            )?;
            Ok(take(out))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "setsuna-rewrite-store-{tag}-{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn credentials_round_trip_through_the_file() {
        let t = TempDir::new("round-trip");
        let store = Store::at(&t.0);
        assert_eq!(store.load().unwrap(), Credentials::default());
        store
            .update(|c| {
                c.host_id = Some("urn:uuid:x".into());
                c.api_keys
                    .insert(api_key_slot("https://api.openai.com/v1/"), "sk-1".into());
                c.chatgpt.push(ChatGptAccount {
                    client_id: "oaiapp_1".into(),
                    sub: "user-1".into(),
                    refresh_token: Some("r".into()),
                    scope: "openid chatgpt.tokens.use.direct".into(),
                    ..ChatGptAccount::default()
                });
                c.active = Some("oaiapp_1".into());
                Ok(())
            })
            .unwrap();
        let back = store.load().unwrap();
        assert_eq!(back.api_keys["https://api.openai.com/v1"], "sk-1");
        let account = back.active_account().unwrap();
        assert!(account.signed_in() && account.plan_usage());
        // the key is not stored in the clear
        let raw = std::fs::read(store.path()).unwrap();
        assert_eq!(
            cfg!(windows),
            !raw.windows(4).any(|w| w == b"sk-1"),
            "encrypted on Windows only"
        );
    }

    #[test]
    fn a_failed_update_still_saves_what_it_changed() {
        let t = TempDir::new("failed");
        let store = Store::at(&t.0);
        let r: Result<()> = store.update(|c| {
            c.plan_notice_shown = true;
            anyhow::bail!("refresh failed")
        });
        assert!(r.is_err());
        assert!(store.load().unwrap().plan_notice_shown);
    }

    fn account(id: &str) -> ChatGptAccount {
        ChatGptAccount {
            client_id: id.into(),
            sub: format!("sub-{id}"),
            id_token: Some("id-secret".into()),
            access_token: Some("access-secret".into()),
            refresh_token: Some("refresh-secret".into()),
            ..ChatGptAccount::default()
        }
    }

    #[test]
    fn debug_names_no_key_nor_token() {
        let mut c = Credentials {
            host_id: Some("urn:uuid:h".into()),
            active: Some("oaiapp_1".into()),
            ..Credentials::default()
        };
        c.api_keys
            .insert("https://api.example.com/v1".into(), "sk-key-secret".into());
        c.api_keys.insert(
            "https://user:pw-secret@local.example:8443/v1?key=q-secret#f-secret".into(),
            "sk-2".into(),
        );
        c.chatgpt.push(account("oaiapp_1"));
        let shown = format!("{c:?} {:?}", c.chatgpt[0]);
        assert!(shown.contains("https://local.example:8443/v1"), "{shown}");
        for secret in [
            "sk-key-secret",
            "sk-2",
            "pw-secret",
            "q-secret",
            "f-secret",
            "id-secret",
            "access-secret",
            "refresh-secret",
        ] {
            assert!(!shown.contains(secret), "{secret} in {shown}");
        }
        assert!(shown.contains("https://api.example.com/v1"), "{shown}");
        assert!(shown.contains("<set>"), "{shown}");
        assert!(shown.contains("sub-oaiapp_1"), "{shown}");
        let signed_out = ChatGptAccount::default();
        assert!(format!("{signed_out:?}").contains("access_token: None"));
    }

    #[test]
    fn an_account_is_signed_in_with_either_token_and_labelled_by_what_is_known() {
        let mut a = ChatGptAccount {
            sub: "u".into(),
            ..ChatGptAccount::default()
        };
        assert!(!a.signed_in());
        assert_eq!(a.label(), "u");
        a.name = Some("Name".into());
        assert_eq!(a.label(), "Name");
        a.email = Some("mail@example.com".into());
        assert_eq!(a.label(), "mail@example.com");
        a.access_token = Some("a".into());
        assert!(a.signed_in());
        a.access_token = None;
        a.refresh_token = Some("r".into());
        assert!(a.signed_in());
        for (scope, plan) in [
            ("", false),
            ("openid chatgpt.tokens.use", false),
            ("chatgpt.tokens.use.directly", false),
            ("openid  chatgpt.tokens.use.direct", true),
        ] {
            a.scope = scope.into();
            assert_eq!(a.plan_usage(), plan, "{scope}");
        }
    }

    #[test]
    fn the_active_account_is_the_one_named_active() {
        let mut c = Credentials::default();
        c.chatgpt.push(account("oaiapp_1"));
        c.chatgpt.push(account("oaiapp_2"));
        assert!(c.active_account().is_none());
        assert!(c.active_account_mut().is_none());
        c.active = Some("oaiapp_2".into());
        assert_eq!(c.active_account().unwrap().client_id, "oaiapp_2");
        c.active_account_mut().unwrap().scope = "changed".into();
        assert_eq!(c.chatgpt[1].scope, "changed");
        c.active = Some("oaiapp_9".into());
        assert!(c.active_account().is_none());
    }

    #[test]
    fn an_api_key_slot_is_the_url_without_trailing_slashes() {
        assert_eq!(
            api_key_slot("https://api.openai.com/v1/"),
            "https://api.openai.com/v1"
        );
        assert_eq!(api_key_slot("https://x/v1//"), "https://x/v1");
        assert_eq!(api_key_slot("https://x/v1"), "https://x/v1");
    }

    #[test]
    fn a_slot_is_shown_without_what_may_be_a_secret() {
        for (slot, shown) in [
            ("https://api.openai.com/v1", "https://api.openai.com/v1"),
            ("http://u:p@127.0.0.1:8080/v1", "http://127.0.0.1:8080/v1"),
            ("https://a@b@host/x?k=v", "https://host/x"),
            ("https://host#frag", "https://host"),
            ("host/v1?x", "host/v1"),
            ("", ""),
        ] {
            assert_eq!(shown_slot(slot), shown, "{slot}");
        }
    }

    #[test]
    fn a_save_writes_a_file_of_its_own_and_leaves_none_behind() {
        let t = TempDir::new("tmp");
        std::fs::create_dir_all(&t.0).unwrap();
        let stale = t.0.join("credentials.tmp");
        std::fs::write(&stale, b"left by someone").unwrap();
        let store = Store::at(&t.0);
        for key in ["sk-1", "sk-2"] {
            store
                .update(|c| {
                    c.api_keys.insert("https://x/v1".into(), key.into());
                    Ok(())
                })
                .unwrap();
        }
        assert_eq!(store.load().unwrap().api_keys["https://x/v1"], "sk-2");
        assert_eq!(std::fs::read(&stale).unwrap(), b"left by someone");
        let mut names: Vec<String> = std::fs::read_dir(&t.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        let mut want = vec![
            FILE_NAME.to_string(),
            LOCK_NAME.to_string(),
            "credentials.tmp".to_string(),
        ];
        want.sort();
        assert_eq!(names, want);
    }

    #[test]
    fn an_update_that_changes_nothing_writes_nothing() {
        let t = TempDir::new("unchanged");
        let store = Store::at(&t.0);
        assert_eq!(store.update(|_| Ok(7)).unwrap(), 7);
        assert!(!store.path().exists());
        assert!(t.0.join(LOCK_NAME).exists());
    }

    #[test]
    fn a_file_that_does_not_decrypt_or_parse_is_an_error() {
        let t = TempDir::new("corrupt");
        let store = Store::at(&t.0);
        std::fs::create_dir_all(&t.0).unwrap();
        std::fs::write(store.path(), b"not credentials").unwrap();
        let err = format!("{:#}", store.load().unwrap_err());
        assert!(err.contains(&store.path().display().to_string()), "{err}");
        assert!(store.update(|_| Ok(())).is_err());
        assert_eq!(std::fs::read(store.path()).unwrap(), b"not credentials");
        let plain = protect(b"{\"host_id\": 5}").unwrap();
        std::fs::write(store.path(), plain).unwrap();
        let err = format!("{:#}", store.load().unwrap_err());
        assert!(err.starts_with("parse "), "{err}");
    }

    #[test]
    fn protect_and_unprotect_round_trip() {
        for plain in [&b""[..], b"x", "秘密の鍵".as_bytes()] {
            let sealed = protect(plain).unwrap();
            assert_eq!(unprotect(&sealed).unwrap(), plain);
            if cfg!(windows) && !plain.is_empty() {
                assert_ne!(sealed, plain);
            }
        }
    }

    #[test]
    fn wipe_zeroes_the_buffer() {
        let mut b = *b"secret";
        wipe(&mut b);
        assert_eq!(b, [0; 6]);
    }

    #[cfg(unix)]
    #[test]
    fn credentials_tmp_permissions_are_narrowed_on_unix() {
        use std::os::unix::fs::PermissionsExt;
        let t = TempDir::new("perms");
        std::fs::create_dir_all(&t.0).unwrap();
        let store = Store::at(&t.0);
        let tmp = t.0.join("credentials.tmp");
        std::fs::write(&tmp, b"stale").unwrap();
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o644)).unwrap();

        store
            .update(|c| {
                c.api_keys.insert(
                    api_key_slot("https://api.openai.com/v1"),
                    "sk-secret".into(),
                );
                Ok(())
            })
            .unwrap();
        let mode = std::fs::metadata(store.path())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "got mode {mode:o}");
        assert_eq!(std::fs::read(&tmp).unwrap(), b"stale");
        let stale_mode = std::fs::metadata(&tmp).unwrap().permissions().mode() & 0o777;
        assert_eq!(stale_mode, 0o644);
    }
}
