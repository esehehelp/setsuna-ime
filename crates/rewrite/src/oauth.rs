//! Sign in with ChatGPT, with ChatGPT plan usage, as OpenAI documents it
//! for open-source apps that run locally
//! (<https://developers.openai.com/siwc/token-sharing-open-source>):
//!
//! 1. a loopback listener on `127.0.0.1`, fresh `state`, `nonce` and PKCE;
//! 2. the authorization page in the system browser, registering a client
//!    (`dynamic_agent_client`) the first time and with the issued client ID
//!    after that;
//! 3. the code and the issued client ID on the callback, `state` checked;
//! 4. the code exchanged with PKCE (no client secret);
//! 5. the ID token's signature, issuer, audience, expiry and nonce checked,
//!    and the plan-usage scope looked for;
//! 6. the tokens saved (`store`), refreshed near expiry, revoked on sign-out.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, Context, Result};
use base64::engine::general_purpose::URL_SAFE_NO_PAD as B64;
use base64::Engine;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::store::{ChatGptAccount, Store};
use crate::Coded;

pub const ISSUER: &str = "https://auth.openai.com";
const AUTHORIZE_URL: &str = "https://auth.openai.com/api/accounts/authorize";
const TOKEN_URL: &str = "https://auth.openai.com/api/accounts/oauth/token";
const REVOKE_URL: &str = "https://auth.openai.com/api/accounts/oauth/revoke";
const JWKS_URL: &str = "https://auth.openai.com/.well-known/jwks.json";
/// The API the tokens are for (`resource`).
pub const RESOURCE: &str = "https://api.openai.com/v1";
const DYNAMIC_CLIENT: &str = "dynamic_agent_client";
const SCOPES: &str =
    "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct";
/// The scope that lets requests use the ChatGPT plan.
pub const PLAN_SCOPE: &str = "chatgpt.tokens.use.direct";
const CALLBACK_PATH: &str = "/auth/callback";
/// The callback port tried first; another one when it is taken.
const PREFERRED_PORT: u16 = 1455;
/// The name the registration shows in ChatGPT's settings.
pub const APP_NAME: &str = "Setsuna IME";
/// A token this close to its expiry is refreshed first.
const REFRESH_MARGIN_S: i64 = 120;

pub fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn random_bytes<const N: usize>() -> Result<[u8; N]> {
    let mut b = [0u8; N];
    getrandom::getrandom(&mut b).map_err(|e| anyhow!("random: {e}"))?;
    Ok(b)
}

fn random_token() -> Result<String> {
    Ok(B64.encode(random_bytes::<32>()?))
}

/// A UUIDv4 host ID (`urn:uuid:...`).
fn new_host_id() -> Result<String> {
    let mut b = random_bytes::<16>()?;
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    let h: String = b.iter().map(|x| format!("{x:02x}")).collect();
    Ok(format!(
        "urn:uuid:{}-{}-{}-{}-{}",
        &h[0..8],
        &h[8..12],
        &h[12..16],
        &h[16..20],
        &h[20..32]
    ))
}

/// A sign-in waiting for the browser to come back to the loopback listener.
pub struct PendingSignIn {
    /// The authorization page to open in the system browser.
    pub url: String,
    listener: TcpListener,
    redirect_uri: String,
    state: String,
    nonce: String,
    verifier: String,
    /// Signing in again to this registration (`None`: a new one).
    client_id: Option<String>,
    expected_sub: Option<String>,
    store: Store,
    cancel: Arc<AtomicBool>,
}

/// The account a sign-in ended with.
#[derive(Debug, Clone)]
pub struct SignedIn {
    pub label: String,
    pub plan_usage: bool,
    /// The first sign-in with plan usage: show the plan notice once.
    pub show_plan_notice: bool,
}

/// Start signing in: to the registration `client_id` again, or (`None`) a
/// new one. The host ID is saved before the browser opens.
pub fn begin(
    store: &Store,
    client_id: Option<&str>,
    cancel: Arc<AtomicBool>,
) -> Result<PendingSignIn> {
    let (host_id, hints) = store.update(|c| {
        if c.host_id.is_none() {
            c.host_id = Some(new_host_id()?);
        }
        let hints = client_id.and_then(|id| {
            c.chatgpt
                .iter()
                .find(|a| a.client_id == id)
                .map(|a| (a.id_token.clone(), a.email.clone(), a.sub.clone()))
        });
        Ok((c.host_id.clone().unwrap_or_default(), hints))
    })?;
    if client_id.is_some() && hints.is_none() {
        bail!("no saved registration {}", client_id.unwrap_or_default());
    }
    let listener = TcpListener::bind(("127.0.0.1", PREFERRED_PORT))
        .or_else(|_| TcpListener::bind(("127.0.0.1", 0)))
        .context("open the sign-in callback listener")?;
    let port = listener.local_addr()?.port();
    let redirect_uri = format!("http://127.0.0.1:{port}{CALLBACK_PATH}");
    let state = random_token()?;
    let nonce = random_token()?;
    let verifier = random_token()?;
    let challenge = B64.encode(Sha256::digest(verifier.as_bytes()));

    let mut q = url::form_urlencoded::Serializer::new(String::new());
    q.append_pair("response_type", "code")
        .append_pair("client_id", client_id.unwrap_or(DYNAMIC_CLIENT))
        .append_pair("redirect_uri", &redirect_uri)
        .append_pair("scope", SCOPES)
        .append_pair("state", &state)
        .append_pair("nonce", &nonce)
        .append_pair("code_challenge", &challenge)
        .append_pair("code_challenge_method", "S256")
        .append_pair("resource", RESOURCE)
        .append_pair("ext_agent_host_id", &host_id);
    let mut expected_sub = None;
    match &hints {
        None => {
            q.append_pair("agent_name_hint", APP_NAME);
        }
        Some((id_token, email, sub)) => {
            if let Some(t) = id_token {
                q.append_pair("id_token_hint", t);
            }
            if let Some(e) = email {
                q.append_pair("login_hint", e);
            }
            expected_sub = Some(sub.clone());
        }
    }
    Ok(PendingSignIn {
        url: format!("{AUTHORIZE_URL}?{}", q.finish()),
        listener,
        redirect_uri,
        state,
        nonce,
        verifier,
        client_id: client_id.map(str::to_string),
        expected_sub,
        store: store.clone(),
        cancel,
    })
}

/// What came back on the callback.
struct Callback {
    code: String,
    client_id: Option<String>,
}

impl PendingSignIn {
    /// Wait for the browser (up to `timeout`), then exchange the code,
    /// check the tokens and save the account as the active one.
    pub fn finish(self, agent: &ureq::Agent, timeout: Duration) -> Result<SignedIn> {
        let cb = self.wait_callback(timeout)?;
        let client_id = match (&self.client_id, cb.client_id) {
            (Some(saved), Some(got)) if *saved != got => {
                bail!("the callback named another client ({got}, not {saved})")
            }
            (Some(saved), _) => saved.clone(),
            (None, Some(got)) if !got.is_empty() && got != DYNAMIC_CLIENT => got,
            (None, _) => bail!("the registration did not finish (no issued client ID)"),
        };
        let tokens = post_token(
            agent,
            &[
                ("grant_type", "authorization_code"),
                ("client_id", &client_id),
                ("code", &cb.code),
                ("code_verifier", &self.verifier),
                ("redirect_uri", &self.redirect_uri),
                ("resource", RESOURCE),
            ],
        )?;
        let id_token = tokens
            .id_token
            .clone()
            .ok_or_else(|| anyhow!("no ID token in the token response"))?;
        let claims = verify_id_token(agent, &id_token, &client_id, Some(&self.nonce))?;
        if let Some(sub) = &self.expected_sub {
            if *sub != claims.sub {
                bail!("signed in to another account than the one chosen");
            }
        }
        let plan_usage = tokens.scope.split_whitespace().any(|s| s == PLAN_SCOPE);
        let label = claims
            .email
            .clone()
            .or_else(|| claims.name.clone())
            .unwrap_or_else(|| claims.sub.clone());
        let show_plan_notice = self.store.update(|c| {
            if self.cancel.load(Ordering::SeqCst) {
                bail!("sign-in cancelled");
            }
            let account = ChatGptAccount {
                client_id: client_id.clone(),
                sub: claims.sub.clone(),
                email: claims.email.clone(),
                name: claims.name.clone(),
                id_token: Some(id_token.clone()),
                access_token: Some(tokens.access_token.clone()),
                refresh_token: tokens.refresh_token.clone(),
                expires_at: expiry(tokens.expires_in),
                scope: tokens.scope.clone(),
                saved_at: now(),
            };
            match c.chatgpt.iter_mut().find(|a| a.client_id == client_id) {
                Some(a) => *a = account,
                None => c.chatgpt.push(account),
            }
            c.active = Some(client_id.clone());
            Ok(plan_usage && !c.plan_notice_shown)
        })?;
        Ok(SignedIn {
            label,
            plan_usage,
            show_plan_notice,
        })
    }

    fn wait_callback(&self, timeout: Duration) -> Result<Callback> {
        self.listener.set_nonblocking(true)?;
        let deadline = Instant::now() + timeout;
        loop {
            if self.cancel.load(Ordering::SeqCst) {
                bail!("sign-in cancelled");
            }
            if Instant::now() >= deadline {
                bail!("sign-in timed out");
            }
            match self.listener.accept() {
                Ok((stream, _)) => {
                    if let Some(cb) = self.handle_connection(stream)? {
                        return Ok(cb);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(100));
                }
                Err(e) => return Err(e).context("sign-in callback"),
            }
        }
    }

    /// One request to the listener: `Some` for the callback, `None` for
    /// anything else (the browser asking for a favicon, a request with
    /// another state: any local process or page can reach the port, and
    /// ending the sign-in at its say would let it stop every one). A
    /// request has a few seconds in all to come and its answer to go, so
    /// that one sent a byte at a time holds the listener no longer.
    fn handle_connection(&self, mut stream: TcpStream) -> Result<Option<Callback>> {
        stream.set_nonblocking(false)?;
        stream.set_write_timeout(Some(Duration::from_secs(2)))?;
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut buf = Vec::new();
        let mut chunk = [0u8; 2048];
        while !buf.windows(4).any(|w| w == b"\r\n\r\n") && buf.len() < 16384 {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            stream.set_read_timeout(Some(left))?;
            match stream.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
            }
        }
        let head = String::from_utf8_lossy(&buf);
        let target = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .unwrap_or("");
        let (path, query) = target.split_once('?').unwrap_or((target, ""));
        if path != CALLBACK_PATH {
            let _ = respond(&mut stream, 404, "Not found");
            return Ok(None);
        }
        let params: std::collections::HashMap<String, String> =
            url::form_urlencoded::parse(query.as_bytes())
                .into_owned()
                .collect();
        if params.get("state").map(String::as_str) != Some(self.state.as_str()) {
            // not this sign-in's: it goes on waiting for its own
            let _ = respond(&mut stream, 400, PAGE_FAILED);
            return Ok(None);
        }
        if let Some(err) = params.get("error") {
            let _ = respond(&mut stream, 200, PAGE_FAILED);
            if err == "access_denied" {
                return Err(Coded::new("declined", "sign-in was declined").into());
            }
            let desc = params.get("error_description").cloned().unwrap_or_default();
            bail!("sign-in failed: {err} {desc}");
        }
        let Some(code) = params.get("code").cloned() else {
            let _ = respond(&mut stream, 400, PAGE_FAILED);
            bail!("the sign-in callback had no code");
        };
        let _ = respond(&mut stream, 200, PAGE_DONE);
        Ok(Some(Callback {
            code,
            client_id: params.get("client_id").cloned(),
        }))
    }
}

const PAGE_DONE: &str = "<!doctype html><meta charset=utf-8><title>Setsuna IME</title>\
<body style=\"font-family:system-ui,sans-serif;margin:3em\"><h1>サインインが完了しました</h1>\
<p>このタブを閉じて、Setsuna IME の設定画面に戻ってください。</p>";
const PAGE_FAILED: &str = "<!doctype html><meta charset=utf-8><title>Setsuna IME</title>\
<body style=\"font-family:system-ui,sans-serif;margin:3em\"><h1>サインインに失敗しました</h1>\
<p>このタブを閉じて、Setsuna IME の設定画面からもう一度お試しください。</p>";

fn respond(stream: &mut TcpStream, status: u16, body: &str) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        _ => "Not Found",
    };
    write!(
        stream,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: text/html; charset=utf-8\r\n\
         Content-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    stream.flush()
}

#[derive(Deserialize)]
struct TokenResponse {
    access_token: String,
    #[serde(default)]
    refresh_token: Option<String>,
    #[serde(default)]
    id_token: Option<String>,
    #[serde(default)]
    expires_in: Option<i64>,
    #[serde(default)]
    scope: String,
}

#[derive(Deserialize, Default)]
struct TokenError {
    #[serde(default)]
    error: String,
    #[serde(default)]
    error_description: String,
}

/// Refresh errors after which the refresh token is no use.
const TERMINAL_REFRESH_ERRORS: &[&str] = &[
    "invalid_grant",
    "invalid_refresh_token",
    "token_expired",
    "refresh_token_expired",
    "refresh_token_invalidated",
    "refresh_token_reused",
];

fn post_token(agent: &ureq::Agent, form: &[(&str, &str)]) -> Result<TokenResponse> {
    let resp = agent
        .post(TOKEN_URL)
        .send_form(form.iter().copied())
        .map_err(|e| Coded::new("network", format!("token request: {e}")))?;
    let status = resp.status().as_u16();
    let body = resp
        .into_body()
        .read_to_string()
        .context("read the token response")?;
    if status != 200 {
        let err: TokenError = serde_json::from_str(&body).unwrap_or_default();
        let code = if TERMINAL_REFRESH_ERRORS.contains(&err.error.as_str()) {
            "signed_out"
        } else {
            "auth"
        };
        return Err(Coded::new(
            code,
            format!(
                "token endpoint {status}: {} {}",
                err.error, err.error_description
            ),
        )
        .into());
    }
    serde_json::from_str(&body).context("parse the token response")
}

/// A valid access token of the active account, refreshed first when it is
/// about to expire (under the store's lock, so processes do not race the
/// rotating refresh token). A refresh token that no longer works signs the
/// account out.
pub fn access_token(store: &Store, agent: &ureq::Agent) -> Result<String> {
    token_for(store, agent, false)
}

pub fn plan_access_token(store: &Store, agent: &ureq::Agent) -> Result<String> {
    token_for(store, agent, true)
}

fn no_plan_usage() -> anyhow::Error {
    Coded::new(
        "no_plan_usage",
        "the sign-in did not allow ChatGPT plan usage",
    )
    .into()
}

fn expiry(expires_in: Option<i64>) -> i64 {
    now().saturating_add(expires_in.unwrap_or(3600).max(0))
}

fn token_for(store: &Store, agent: &ureq::Agent, plan: bool) -> Result<String> {
    store.update(|c| {
        let account = c
            .active_account_mut()
            .ok_or_else(|| Coded::new("not_signed_in", "not signed in to ChatGPT"))?;
        if plan && account.signed_in() && !account.plan_usage() {
            return Err(no_plan_usage());
        }
        let at = now();
        if let Some(token) = &account.access_token {
            if account.expires_at.saturating_sub(REFRESH_MARGIN_S) > at {
                return Ok(token.clone());
            }
        }
        let Some(refresh) = account.refresh_token.clone() else {
            return match &account.access_token {
                Some(token) if account.expires_at > at => Ok(token.clone()),
                _ => Err(Coded::new("not_signed_in", "not signed in to ChatGPT").into()),
            };
        };
        let client_id = account.client_id.clone();
        match post_token(
            agent,
            &[
                ("grant_type", "refresh_token"),
                ("client_id", &client_id),
                ("refresh_token", &refresh),
                ("resource", RESOURCE),
            ],
        ) {
            Ok(t) => {
                account.access_token = Some(t.access_token.clone());
                if t.refresh_token.is_some() {
                    account.refresh_token = t.refresh_token;
                }
                if let Some(id) = t.id_token {
                    let same = fetch_jwks(agent).is_ok_and(|jwks| {
                        same_subject(&jwks, &id, &client_id, &account.sub, now())
                    });
                    if same {
                        account.id_token = Some(id);
                    }
                }
                account.expires_at = expiry(t.expires_in);
                if !t.scope.is_empty() {
                    account.scope = t.scope;
                }
                account.saved_at = now();
                if plan && !account.plan_usage() {
                    return Err(no_plan_usage());
                }
                Ok(t.access_token)
            }
            Err(e) => {
                if Coded::code_of(&e) == Some("signed_out") {
                    account.access_token = None;
                    account.refresh_token = None;
                }
                Err(e)
            }
        }
    })
}

/// Sign the active account out: forget the tokens (keeping the registration
/// for the next sign-in), then revoke the refresh token. `Ok(false)`:
/// the revocation was not confirmed (the user can disconnect the app in
/// ChatGPT's settings).
pub fn sign_out(store: &Store, agent: &ureq::Agent) -> Result<bool> {
    let forgotten = store.update(|c| {
        Ok(c.active_account_mut().map(|a| {
            a.access_token = None;
            a.id_token = None;
            (a.client_id.clone(), a.refresh_token.take())
        }))
    })?;
    let Some((client_id, refresh)) = forgotten else {
        return Ok(true);
    };
    let mut confirmed = refresh.is_none();
    if let Some(token) = refresh {
        for attempt in 0..3 {
            let r = agent.post(REVOKE_URL).send_form([
                ("token", token.as_str()),
                ("token_type_hint", "refresh_token"),
                ("client_id", client_id.as_str()),
            ]);
            match r {
                Ok(resp) if resp.status().as_u16() == 200 => {
                    confirmed = true;
                    break;
                }
                Ok(resp) if resp.status().as_u16() < 500 => break,
                _ => std::thread::sleep(Duration::from_millis(500 << attempt)),
            }
        }
    }
    Ok(confirmed)
}

/// The claims of a checked ID token this module uses.
#[derive(Debug, Deserialize)]
pub struct IdClaims {
    pub sub: String,
    #[serde(default)]
    pub email: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Deserialize)]
struct Header {
    alg: String,
    #[serde(default)]
    kid: Option<String>,
}

#[derive(Deserialize)]
struct Jwks {
    keys: Vec<Jwk>,
}

#[derive(Deserialize)]
struct Jwk {
    #[serde(default)]
    kid: Option<String>,
    kty: String,
    #[serde(default)]
    n: String,
    #[serde(default)]
    e: String,
}

/// Check an ID token: RS256 signature by a key of OpenAI's JWKS, issuer,
/// audience (the issued client ID), expiry and nonce.
fn verify_id_token(
    agent: &ureq::Agent,
    token: &str,
    client_id: &str,
    nonce: Option<&str>,
) -> Result<IdClaims> {
    verify_with(&fetch_jwks(agent)?, token, client_id, nonce, now())
}

fn fetch_jwks(agent: &ureq::Agent) -> Result<Jwks> {
    let resp = agent
        .get(JWKS_URL)
        .call()
        .map_err(|e| Coded::new("network", format!("JWKS: {e}")))?;
    serde_json::from_str(&resp.into_body().read_to_string()?).context("parse the JWKS")
}

fn same_subject(jwks: &Jwks, token: &str, client_id: &str, sub: &str, now: i64) -> bool {
    verify_with(jwks, token, client_id, None, now).is_ok_and(|c| c.sub == sub)
}

fn verify_with(
    jwks: &Jwks,
    token: &str,
    client_id: &str,
    nonce: Option<&str>,
    now: i64,
) -> Result<IdClaims> {
    use rsa::pkcs1v15::{Signature, VerifyingKey};
    use rsa::signature::Verifier;
    use rsa::{BigUint, RsaPublicKey};

    let mut parts = token.split('.');
    let (Some(h), Some(p), Some(s), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        bail!("the ID token is not a JWS");
    };
    let header: Header = serde_json::from_slice(&B64.decode(h)?).context("ID token header")?;
    if header.alg != "RS256" {
        bail!("ID token algorithm {} is not RS256", header.alg);
    }
    let keys: Vec<&Jwk> = jwks
        .keys
        .iter()
        .filter(|k| k.kty == "RSA" && (header.kid.is_none() || k.kid == header.kid))
        .collect();
    if keys.is_empty() {
        bail!("no JWKS key for the ID token");
    }
    let signature = Signature::try_from(B64.decode(s)?.as_slice())?;
    let signed = format!("{h}.{p}");
    let verifies = |jwk: &Jwk| -> Result<bool> {
        let key = RsaPublicKey::new(
            BigUint::from_bytes_be(&B64.decode(&jwk.n)?),
            BigUint::from_bytes_be(&B64.decode(&jwk.e)?),
        )?;
        Ok(VerifyingKey::<Sha256>::new(key)
            .verify(signed.as_bytes(), &signature)
            .is_ok())
    };
    let mut verified = false;
    for jwk in keys {
        if verifies(jwk)? {
            verified = true;
            break;
        }
    }
    if !verified {
        bail!("the ID token's signature does not verify");
    }

    let claims: serde_json::Value =
        serde_json::from_slice(&B64.decode(p)?).context("ID token claims")?;
    check_claims(claims, client_id, nonce, now)
}

fn check_claims(
    claims: serde_json::Value,
    client_id: &str,
    nonce: Option<&str>,
    now: i64,
) -> Result<IdClaims> {
    if claims["iss"].as_str() != Some(ISSUER) {
        bail!("ID token issuer {:?}", claims["iss"]);
    }
    let aud_ok = match &claims["aud"] {
        serde_json::Value::String(a) => a == client_id,
        serde_json::Value::Array(a) => a.iter().any(|x| x.as_str() == Some(client_id)),
        _ => false,
    };
    if !aud_ok {
        bail!("ID token audience {:?} is not {client_id}", claims["aud"]);
    }
    let audiences = match &claims["aud"] {
        serde_json::Value::Array(a) => a.len(),
        _ => 1,
    };
    match claims["azp"].as_str() {
        Some(azp) if azp != client_id => {
            bail!("ID token authorized party {azp:?} is not {client_id}")
        }
        None if !claims["azp"].is_null() => bail!("ID token authorized party is not a string"),
        None if audiences > 1 => bail!("ID token for several audiences names no authorized party"),
        _ => {}
    }
    let Some(exp) = claims["exp"].as_i64() else {
        bail!("the ID token has no expiry");
    };
    if exp.saturating_add(60) < now {
        bail!("the ID token expired");
    }
    let Some(iat) = claims["iat"].as_i64() else {
        bail!("the ID token has no issue time");
    };
    if iat.saturating_sub(60) > now {
        bail!("the ID token was issued in the future");
    }
    if !claims["nbf"].is_null() {
        match claims["nbf"].as_i64() {
            Some(nbf) if nbf.saturating_sub(60) <= now => {}
            _ => bail!("the ID token is not valid yet"),
        }
    }
    if let Some(n) = nonce {
        if claims["nonce"].as_str() != Some(n) {
            bail!("the ID token's nonce does not match");
        }
    }
    Ok(serde_json::from_value(claims)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "setsuna-oauth-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    struct Rng(u64);

    impl rsa::rand_core::RngCore for Rng {
        fn next_u32(&mut self) -> u32 {
            self.next_u64() as u32
        }
        fn next_u64(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn fill_bytes(&mut self, dest: &mut [u8]) {
            for b in dest {
                *b = self.next_u64() as u8;
            }
        }
        fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), rsa::rand_core::Error> {
            self.fill_bytes(dest);
            Ok(())
        }
    }

    impl rsa::rand_core::CryptoRng for Rng {}

    fn key(seed: u64) -> rsa::RsaPrivateKey {
        rsa::RsaPrivateKey::new(&mut Rng(seed), 1024).unwrap()
    }

    fn jwk_of(key: &rsa::RsaPrivateKey, kid: Option<&str>) -> Jwk {
        use rsa::traits::PublicKeyParts;
        Jwk {
            kid: kid.map(str::to_string),
            kty: "RSA".into(),
            n: B64.encode(key.n().to_bytes_be()),
            e: B64.encode(key.e().to_bytes_be()),
        }
    }

    fn signed(
        key: &rsa::RsaPrivateKey,
        header: serde_json::Value,
        claims: serde_json::Value,
    ) -> String {
        use rsa::signature::{SignatureEncoding, Signer};
        let h = B64.encode(header.to_string());
        let p = B64.encode(claims.to_string());
        let signer = rsa::pkcs1v15::SigningKey::<Sha256>::new(key.clone());
        let sig = signer.sign(format!("{h}.{p}").as_bytes());
        format!("{h}.{p}.{}", B64.encode(sig.to_bytes()))
    }

    fn good_claims() -> serde_json::Value {
        serde_json::json!({
            "iss": ISSUER, "aud": "oaiapp_1", "exp": 2_000_000_000i64, "iat": 0, "sub": "user-1",
            "email": "u@example.com", "nonce": "n-1",
        })
    }

    #[test]
    fn a_token_signed_by_a_key_of_the_jwks_is_accepted_and_nothing_else() {
        let (k1, k2) = (key(1), key(2));
        let jwks = Jwks {
            keys: vec![jwk_of(&k1, Some("k1")), jwk_of(&k2, Some("k2"))],
        };
        let with_kid = |kid: &str| serde_json::json!({"alg": "RS256", "kid": kid});
        let token = signed(&k2, with_kid("k2"), good_claims());
        let claims = verify_with(&jwks, &token, "oaiapp_1", Some("n-1"), 1_000).unwrap();
        assert_eq!(claims.sub, "user-1");
        assert_eq!(claims.email.as_deref(), Some("u@example.com"));
        assert_eq!(claims.name, None);

        let no_kid = serde_json::json!({"alg": "RS256"});
        assert!(verify_with(
            &jwks,
            &signed(&k1, no_kid.clone(), good_claims()),
            "oaiapp_1",
            None,
            1_000
        )
        .is_ok());
        assert!(verify_with(
            &jwks,
            &signed(&k2, no_kid.clone(), good_claims()),
            "oaiapp_1",
            None,
            1_000,
        )
        .is_ok());
        let reversed = Jwks {
            keys: vec![jwk_of(&k2, Some("k2")), jwk_of(&k1, Some("k1"))],
        };
        assert!(verify_with(
            &reversed,
            &signed(&k1, no_kid.clone(), good_claims()),
            "oaiapp_1",
            None,
            1_000,
        )
        .is_ok());
        let err = verify_with(
            &jwks,
            &signed(&key(3), no_kid, good_claims()),
            "oaiapp_1",
            None,
            1_000,
        )
        .unwrap_err();
        assert_eq!(err.to_string(), "the ID token's signature does not verify");

        let err = verify_with(
            &jwks,
            &signed(&k1, with_kid("k3"), good_claims()),
            "oaiapp_1",
            None,
            1_000,
        )
        .unwrap_err();
        assert_eq!(err.to_string(), "no JWKS key for the ID token");
        let not_rsa = Jwks {
            keys: vec![Jwk {
                kty: "EC".into(),
                ..jwk_of(&k1, Some("k1"))
            }],
        };
        assert!(verify_with(
            &not_rsa,
            &signed(&k1, with_kid("k1"), good_claims()),
            "oaiapp_1",
            None,
            1_000
        )
        .is_err());

        let (h, _, sig) = {
            let mut it = token.split('.');
            (it.next().unwrap(), it.next().unwrap(), it.next().unwrap())
        };
        let mut other = good_claims();
        other["sub"] = "user-2".into();
        let forged = format!("{h}.{}.{sig}", B64.encode(other.to_string()));
        let err = verify_with(&jwks, &forged, "oaiapp_1", None, 1_000).unwrap_err();
        assert!(err.to_string().contains("signature"), "{err}");

        let err = verify_with(
            &jwks,
            &signed(&k2, with_kid("k2"), good_claims()),
            "oaiapp_2",
            None,
            1_000,
        )
        .unwrap_err();
        assert!(err.to_string().contains("audience"), "{err}");

        for bad in [
            format!("{h}.{sig}"),
            format!("{token}.x"),
            String::new(),
            format!("!!.{token}"),
        ] {
            assert!(
                verify_with(&jwks, &bad, "oaiapp_1", None, 1_000).is_err(),
                "{bad}"
            );
        }
        let err = verify_with(&jwks, "a.b", "oaiapp_1", None, 0).unwrap_err();
        assert_eq!(err.to_string(), "the ID token is not a JWS");
    }

    #[test]
    fn claims_need_the_issuer_audience_an_unexpired_token_and_the_nonce() {
        let check = |c: serde_json::Value, nonce: Option<&str>, now: i64| {
            check_claims(c, "oaiapp_1", nonce, now).map_err(|e| e.to_string())
        };
        assert!(check(good_claims(), Some("n-1"), 0).is_ok());
        assert!(check(good_claims(), None, 0).is_ok());
        let with = |k: &str, v: serde_json::Value| {
            let mut c = good_claims();
            c[k] = v;
            c
        };
        let err = check(with("iss", "https://evil.example".into()), None, 0).unwrap_err();
        assert!(err.starts_with("ID token issuer"), "{err}");
        let err = check(with("iss", serde_json::Value::Null), None, 0).unwrap_err();
        assert!(err.starts_with("ID token issuer"), "{err}");
        let err = check(with("aud", "oaiapp_2".into()), None, 0).unwrap_err();
        assert!(err.contains("audience"), "{err}");
        let err = check(with("aud", serde_json::json!(["a", "b"])), None, 0).unwrap_err();
        assert!(err.contains("audience"), "{err}");
        let err = check(with("aud", serde_json::json!(1)), None, 0).unwrap_err();
        assert!(err.contains("audience"), "{err}");
        let exp = 2_000_000_000i64;
        assert!(check(good_claims(), None, exp + 60).is_ok());
        assert_eq!(
            check(good_claims(), None, exp + 61).unwrap_err(),
            "the ID token expired"
        );
        let err = check(with("exp", "soon".into()), None, 1_000).unwrap_err();
        assert_eq!(err, "the ID token has no expiry");
        let mut no_exp = good_claims();
        no_exp.as_object_mut().unwrap().remove("exp");
        assert_eq!(
            check(no_exp, None, 1_000).unwrap_err(),
            "the ID token has no expiry"
        );
        assert!(check(with("exp", i64::MAX.into()), None, 1_000).is_ok());
        assert_eq!(
            check(with("exp", i64::MIN.into()), None, 1_000).unwrap_err(),
            "the ID token expired"
        );
        let mut no_iat = good_claims();
        no_iat.as_object_mut().unwrap().remove("iat");
        assert_eq!(
            check(no_iat, None, 0).unwrap_err(),
            "the ID token has no issue time"
        );
        assert!(check(with("iat", 1_060.into()), None, 1_000).is_ok());
        assert_eq!(
            check(with("iat", 1_061.into()), None, 1_000).unwrap_err(),
            "the ID token was issued in the future"
        );
        assert!(check(with("iat", i64::MIN.into()), None, 1_000).is_ok());
        assert!(check(with("nbf", 1_060.into()), None, 1_000).is_ok());
        for nbf in [serde_json::json!(1_061), serde_json::json!("now")] {
            assert_eq!(
                check(with("nbf", nbf), None, 1_000).unwrap_err(),
                "the ID token is not valid yet"
            );
        }
        let err = check(good_claims(), Some("n-2"), 0).unwrap_err();
        assert_eq!(err, "the ID token's nonce does not match");
        let mut no_nonce = good_claims();
        no_nonce.as_object_mut().unwrap().remove("nonce");
        assert!(check(no_nonce.clone(), Some("n-1"), 0).is_err());
        assert!(check(no_nonce, None, 0).is_ok());
        let mut no_sub = good_claims();
        no_sub.as_object_mut().unwrap().remove("sub");
        assert!(check(no_sub, None, 0).is_err());
    }

    fn offline() -> ureq::Agent {
        ureq::Agent::config_builder()
            .proxy(Some(ureq::Proxy::new("http://127.0.0.1:9").unwrap()))
            .timeout_global(Some(Duration::from_secs(5)))
            .build()
            .into()
    }

    #[test]
    fn a_refreshed_id_token_is_kept_only_for_the_same_account_and_client() {
        let k = key(4);
        let jwks = Jwks {
            keys: vec![jwk_of(&k, Some("k"))],
        };
        let header = serde_json::json!({"alg": "RS256", "kid": "k"});
        let mut claims = good_claims();
        claims.as_object_mut().unwrap().remove("nonce");
        let token = signed(&k, header.clone(), claims.clone());
        assert!(same_subject(&jwks, &token, "oaiapp_1", "user-1", 1_000));
        assert!(!same_subject(&jwks, &token, "oaiapp_1", "user-2", 1_000));
        assert!(!same_subject(&jwks, &token, "oaiapp_2", "user-1", 1_000));
        assert!(!same_subject(
            &jwks,
            &token,
            "oaiapp_1",
            "user-1",
            2_000_000_061
        ));
        let forged = signed(&key(5), header, claims);
        assert!(!same_subject(&jwks, &forged, "oaiapp_1", "user-1", 1_000));
    }

    #[test]
    fn an_expiry_never_overflows_nor_goes_back() {
        let t = now();
        assert!((t + 3600..=t + 3700).contains(&expiry(None)));
        assert!((t..=t + 100).contains(&expiry(Some(-5))));
        assert!((t + 60..=t + 160).contains(&expiry(Some(60))));
        assert_eq!(expiry(Some(i64::MAX)), i64::MAX);
    }

    fn get(addr: std::net::SocketAddr, target: &str) -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        write!(s, "GET {target} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").unwrap();
        let mut out = String::new();
        let _ = s.read_to_string(&mut out);
        out.lines().next().unwrap_or("").to_string()
    }

    fn callback(state: &str, rest: &str) -> String {
        let q: String = url::form_urlencoded::Serializer::new(String::new())
            .append_pair("state", state)
            .finish();
        format!("{CALLBACK_PATH}?{q}{rest}")
    }

    #[test]
    fn the_callback_listener_waits_through_other_requests_for_its_own() {
        let dir = scratch("callback");
        let store = Store::at(&dir);
        let pending = begin(&store, None, Arc::new(AtomicBool::new(false))).unwrap();
        let addr = pending.listener.local_addr().unwrap();
        let state = pending.state.clone();
        let browser = std::thread::spawn(move || {
            vec![
                get(addr, "/favicon.ico"),
                get(addr, &callback("not-this-sign-in", "&code=evil")),
                get(addr, &format!("{CALLBACK_PATH}?code=nostate")),
                get(addr, &callback(&state, "&code=c-1&client_id=oaiapp_9")),
            ]
        });
        let cb = pending.wait_callback(Duration::from_secs(20)).unwrap();
        let statuses = browser.join().unwrap();
        assert_eq!(cb.code, "c-1");
        assert_eq!(cb.client_id.as_deref(), Some("oaiapp_9"));
        assert_eq!(
            statuses,
            [
                "HTTP/1.1 404 Not Found",
                "HTTP/1.1 400 Bad Request",
                "HTTP/1.1 400 Bad Request",
                "HTTP/1.1 200 OK",
            ]
        );
        drop(pending);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_callback_with_an_error_or_without_a_code_ends_the_sign_in() {
        let dir = scratch("callback-err");
        let store = Store::at(&dir);
        for (rest, want) in [
            ("&error=access_denied", "sign-in was declined"),
            (
                "&error=server_error&error_description=boom",
                "sign-in failed: server_error boom",
            ),
            ("", "the sign-in callback had no code"),
        ] {
            let pending = begin(&store, None, Arc::new(AtomicBool::new(false))).unwrap();
            let addr = pending.listener.local_addr().unwrap();
            let target = callback(&pending.state, rest);
            let browser = std::thread::spawn(move || get(addr, &target));
            let err = pending
                .wait_callback(Duration::from_secs(20))
                .err()
                .unwrap();
            let status = browser.join().unwrap();
            assert_eq!(err.to_string(), want);
            assert_eq!(
                Coded::code_of(&err),
                (rest == "&error=access_denied").then_some("declined")
            );
            assert_eq!(
                status.starts_with("HTTP/1.1 200"),
                !rest.is_empty(),
                "{status}"
            );
        }
        let pending = begin(&store, None, Arc::new(AtomicBool::new(false))).unwrap();
        let err = pending
            .wait_callback(Duration::from_millis(10))
            .err()
            .unwrap();
        assert_eq!(err.to_string(), "sign-in timed out");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_new_registration_needs_a_client_id_issued_on_the_callback() {
        let dir = scratch("issued");
        let store = Store::at(&dir);
        let agent = offline();
        for rest in [
            "&code=c",
            "&code=c&client_id=",
            "&code=c&client_id=dynamic_agent_client",
        ] {
            let pending = begin(&store, None, Arc::new(AtomicBool::new(false))).unwrap();
            let addr = pending.listener.local_addr().unwrap();
            let target = callback(&pending.state, rest);
            let browser = std::thread::spawn(move || get(addr, &target));
            let err = pending.finish(&agent, Duration::from_secs(20)).unwrap_err();
            browser.join().unwrap();
            assert_eq!(
                err.to_string(),
                "the registration did not finish (no issued client ID)",
                "{rest}"
            );
        }
        assert!(store.load().unwrap().chatgpt.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn signing_in_again_hints_the_account_and_keeps_to_its_client() {
        let dir = scratch("again");
        let store = Store::at(&dir);
        let cancel = || Arc::new(AtomicBool::new(false));
        let err = begin(&store, Some("oaiapp_1"), cancel()).err().unwrap();
        assert_eq!(err.to_string(), "no saved registration oaiapp_1");
        store
            .update(|c| {
                c.chatgpt.push(ChatGptAccount {
                    client_id: "oaiapp_1".into(),
                    sub: "user-1".into(),
                    email: Some("u@example.com".into()),
                    id_token: Some("old.id.token".into()),
                    ..Default::default()
                });
                Ok(())
            })
            .unwrap();
        let pending = begin(&store, Some("oaiapp_1"), cancel()).unwrap();
        let query = pending.url.split_once('?').unwrap().1;
        let q: std::collections::HashMap<String, String> =
            url::form_urlencoded::parse(query.as_bytes())
                .into_owned()
                .collect();
        assert_eq!(q["client_id"], "oaiapp_1");
        assert_eq!(q["id_token_hint"], "old.id.token");
        assert_eq!(q["login_hint"], "u@example.com");
        assert!(!q.contains_key("agent_name_hint"));
        assert_eq!(pending.expected_sub.as_deref(), Some("user-1"));
        let host = store.load().unwrap().host_id.unwrap();
        assert_eq!(q["ext_agent_host_id"], host);
        let addr = pending.listener.local_addr().unwrap();
        let target = callback(&pending.state, "&code=c&client_id=oaiapp_2");
        let browser = std::thread::spawn(move || get(addr, &target));
        let agent = offline();
        let err = pending.finish(&agent, Duration::from_secs(20)).unwrap_err();
        browser.join().unwrap();
        assert_eq!(
            err.to_string(),
            "the callback named another client (oaiapp_2, not oaiapp_1)"
        );
        let again = begin(&store, None, cancel()).unwrap();
        assert_eq!(store.load().unwrap().host_id.unwrap(), host);
        drop(again);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_access_token_far_from_expiry_is_used_as_saved() {
        let dir = scratch("access");
        let store = Store::at(&dir);
        let agent = offline();
        let err = access_token(&store, &agent).unwrap_err();
        assert_eq!(Coded::code_of(&err), Some("not_signed_in"));
        let save = |expires_at: i64, refresh: Option<&str>| {
            store
                .update(|c| {
                    c.chatgpt = vec![ChatGptAccount {
                        client_id: "oaiapp_1".into(),
                        sub: "u".into(),
                        access_token: Some("at-1".into()),
                        refresh_token: refresh.map(str::to_string),
                        expires_at,
                        ..Default::default()
                    }];
                    c.active = Some("oaiapp_1".into());
                    Ok(())
                })
                .unwrap()
        };
        save(now() + 3600, Some("rt-1"));
        assert_eq!(access_token(&store, &agent).unwrap(), "at-1");
        save(now() + REFRESH_MARGIN_S - 5, None);
        assert_eq!(access_token(&store, &agent).unwrap(), "at-1");
        save(i64::MAX, None);
        assert_eq!(access_token(&store, &agent).unwrap(), "at-1");
        for expired in [now() - 1, i64::MIN] {
            save(expired, None);
            let err = access_token(&store, &agent).unwrap_err();
            assert_eq!(Coded::code_of(&err), Some("not_signed_in"));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_plan_request_wants_a_sign_in_that_allows_plan_usage() {
        let dir = scratch("plan");
        let store = Store::at(&dir);
        let agent = offline();
        let err = plan_access_token(&store, &agent).unwrap_err();
        assert_eq!(Coded::code_of(&err), Some("not_signed_in"));
        let save = |scope: &str, active: &str| {
            store
                .update(|c| {
                    c.chatgpt = ["oaiapp_1", "oaiapp_2"]
                        .iter()
                        .map(|id| ChatGptAccount {
                            client_id: id.to_string(),
                            sub: "u".into(),
                            access_token: Some(format!("at-{id}")),
                            expires_at: now() + 3600,
                            scope: if *id == "oaiapp_1" {
                                scope.to_string()
                            } else {
                                "openid".to_string()
                            },
                            ..Default::default()
                        })
                        .collect();
                    c.active = Some(active.into());
                    Ok(())
                })
                .unwrap()
        };
        save("openid", "oaiapp_1");
        let err = plan_access_token(&store, &agent).unwrap_err();
        assert_eq!(Coded::code_of(&err), Some("no_plan_usage"));
        assert_eq!(access_token(&store, &agent).unwrap(), "at-oaiapp_1");
        save(&format!("openid {PLAN_SCOPE}"), "oaiapp_1");
        assert_eq!(plan_access_token(&store, &agent).unwrap(), "at-oaiapp_1");
        save(&format!("openid {PLAN_SCOPE}"), "oaiapp_2");
        let err = plan_access_token(&store, &agent).unwrap_err();
        assert_eq!(Coded::code_of(&err), Some("no_plan_usage"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn signing_out_with_no_account_or_no_refresh_token_needs_no_revocation() {
        let dir = scratch("out-none");
        let store = Store::at(&dir);
        let agent = offline();
        assert!(sign_out(&store, &agent).unwrap());
        assert!(!store.path().exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn random_tokens_are_fresh_url_safe_32_bytes() {
        let a = random_token().unwrap();
        assert_eq!(B64.decode(&a).unwrap().len(), 32);
        assert!(a
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'));
        assert_ne!(a, random_token().unwrap());
        assert!(now() > 1_700_000_000);
    }

    #[test]
    fn host_ids_are_uuid_v4_urns() {
        let id = new_host_id().unwrap();
        assert!(id.starts_with("urn:uuid:"), "{id}");
        let uuid = &id["urn:uuid:".len()..];
        assert_eq!(uuid.len(), 36);
        assert_eq!(&uuid[14..15], "4");
        assert!(matches!(&uuid[19..20], "8" | "9" | "a" | "b"));
        assert_ne!(id, new_host_id().unwrap());
    }

    #[test]
    fn the_authorization_url_registers_a_new_client_with_pkce() {
        let dir = std::env::temp_dir().join(format!("setsuna-oauth-begin-{}", std::process::id()));
        let store = Store::at(&dir);
        let pending = begin(&store, None, Arc::new(AtomicBool::new(false))).unwrap();
        let (base, query) = pending.url.split_once('?').unwrap();
        assert_eq!(base, AUTHORIZE_URL);
        let q: std::collections::HashMap<String, String> =
            url::form_urlencoded::parse(query.as_bytes())
                .into_owned()
                .collect();
        assert_eq!(q["client_id"], DYNAMIC_CLIENT);
        assert_eq!(q["agent_name_hint"], APP_NAME);
        assert_eq!(q["code_challenge_method"], "S256");
        assert_eq!(
            q["code_challenge"],
            B64.encode(Sha256::digest(pending.verifier.as_bytes()))
        );
        assert_eq!(q["resource"], RESOURCE);
        assert!(q["scope"].split(' ').any(|s| s == PLAN_SCOPE));
        assert!(q["redirect_uri"].starts_with("http://127.0.0.1:"));
        assert!(q["redirect_uri"].ends_with(CALLBACK_PATH));
        // the host ID is saved before the browser opens
        assert_eq!(
            Some(q["ext_agent_host_id"].clone()),
            store.load().unwrap().host_id
        );
        drop(pending);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_token_that_is_not_signed_by_the_jwks_is_refused() {
        let header = B64.encode(br#"{"alg":"RS256","kid":"k"}"#);
        let claims = B64.encode(
            br#"{"iss":"https://auth.openai.com","aud":"oaiapp_1","exp":9999999999,"sub":"u","nonce":"n"}"#,
        );
        let token = format!("{header}.{claims}.{}", B64.encode([0u8; 256]));
        let jwks = Jwks {
            keys: vec![Jwk {
                kid: Some("k".into()),
                kty: "RSA".into(),
                // 2048-bit modulus of all 0xff bytes is not a real key, but
                // it parses: the signature check is what refuses the token
                n: B64.encode([0xffu8; 256]),
                e: B64.encode([1u8, 0, 1]),
            }],
        };
        let err = verify_with(&jwks, &token, "oaiapp_1", Some("n"), 0).unwrap_err();
        assert!(err.to_string().contains("signature"), "{err}");
        let none = B64.encode(br#"{"alg":"none"}"#);
        let err =
            verify_with(&jwks, &format!("{none}.{claims}."), "oaiapp_1", None, 0).unwrap_err();
        assert!(err.to_string().contains("RS256"), "{err}");
    }

    #[test]
    fn the_authorized_party_is_this_client() {
        let claims = |aud: serde_json::Value, azp: Option<&str>| {
            let mut c = serde_json::json!({
                "iss": ISSUER, "aud": aud, "exp": 9_999_999_999i64, "iat": 0, "sub": "u", "nonce": "n",
            });
            if let Some(azp) = azp {
                c["azp"] = azp.into();
            }
            c
        };
        let check = |c| check_claims(c, "oaiapp_1", Some("n"), 0);
        assert!(check(claims("oaiapp_1".into(), None)).is_ok());
        assert!(check(claims("oaiapp_1".into(), Some("oaiapp_1"))).is_ok());
        assert!(check(claims(serde_json::json!(["oaiapp_1"]), None)).is_ok());
        assert!(check(claims(
            serde_json::json!(["oaiapp_1", "other"]),
            Some("oaiapp_1")
        ))
        .is_ok());
        let err = check(claims(serde_json::json!(["oaiapp_1", "other"]), None)).unwrap_err();
        assert!(err.to_string().contains("authorized party"), "{err}");
        let err = check(claims("oaiapp_1".into(), Some("other"))).unwrap_err();
        assert!(err.to_string().contains("authorized party"), "{err}");
        let mut odd = claims("oaiapp_1".into(), None);
        odd["azp"] = serde_json::json!(1);
        assert!(check(odd).is_err());
    }

    #[test]
    fn signing_out_forgets_the_tokens_before_it_revokes_them() {
        let dir = std::env::temp_dir().join(format!("setsuna-oauth-out-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = Store::at(&dir);
        store
            .update(|c| {
                c.chatgpt.push(ChatGptAccount {
                    client_id: "oaiapp_1".into(),
                    sub: "u".into(),
                    id_token: Some("i".into()),
                    access_token: Some("a".into()),
                    ..Default::default()
                });
                c.active = Some("oaiapp_1".into());
                Ok(())
            })
            .unwrap();
        let agent = offline();
        assert!(sign_out(&store, &agent).unwrap());
        let c = store.load().unwrap();
        let a = c.active_account().unwrap();
        assert!(!a.signed_in());
        assert_eq!(a.id_token, None);
        assert_eq!(a.sub, "u");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_cancelled_sign_in_saves_nothing() {
        let dir = std::env::temp_dir().join(format!("setsuna-oauth-cancel-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = Store::at(&dir);
        let cancel = Arc::new(AtomicBool::new(true));
        let pending = begin(&store, None, cancel).unwrap();
        let agent = offline();
        let err = pending.finish(&agent, Duration::from_secs(5)).unwrap_err();
        assert!(err.to_string().contains("cancelled"), "{err}");
        assert!(store.load().unwrap().chatgpt.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
