//! The model server: OpenAI with a ChatGPT sign-in or an API key, or an
//! OpenAI-compatible server. Models come from `GET {base}/models`; a
//! request goes to the Responses API (`POST {base}/responses`, streamed,
//! nothing stored, as plan usage requires) or to Chat Completions
//! (`POST {base}/chat/completions`), which most compatible servers speak.

use std::io::{BufRead, BufReader};
use std::time::Duration;

use anyhow::{Context, Result};
use serde::Serialize;
use serde_json::{json, Value};

use crate::store::{api_key_slot, Store};
use crate::Coded;

pub const OPENAI_BASE_URL: &str = "https://api.openai.com/v1";

/// Who pays for the requests and how they authenticate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provider {
    /// The ChatGPT plan, through Sign in with ChatGPT.
    ChatGpt,
    /// OpenAI with an API key.
    OpenAi,
    /// An OpenAI-compatible server; the API key is optional.
    Compatible,
}

impl Provider {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "chatgpt" => Some(Self::ChatGpt),
            "openai" => Some(Self::OpenAi),
            "compatible" => Some(Self::Compatible),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Api {
    Responses,
    ChatCompletions,
}

impl Api {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "responses" => Some(Self::Responses),
            "chat_completions" => Some(Self::ChatCompletions),
            _ => None,
        }
    }
}

/// Where requests go and how.
#[derive(Debug, Clone)]
pub struct Endpoint {
    pub provider: Provider,
    pub base_url: String,
    pub api: Api,
}

impl Endpoint {
    /// `api` defaults by provider: OpenAI's Responses API, Chat Completions
    /// for a compatible server. Plan usage is only for OpenAI's Responses
    /// API. OpenAI (a ChatGPT sign-in or an API key) is OpenAI's URL
    /// whatever `base_url` a config kept from a compatible server, which
    /// would have had the key and the text; a compatible server is the URL
    /// given, none without one (not OpenAI's, whose key its key replaced).
    pub fn new(provider: Provider, base_url: Option<&str>, api: Option<Api>) -> Self {
        let base_url = match provider {
            Provider::ChatGpt | Provider::OpenAi => OPENAI_BASE_URL.to_string(),
            Provider::Compatible => base_url
                .map(|u| u.trim().trim_end_matches('/').to_string())
                .unwrap_or_default(),
        };
        let api = match (provider, api) {
            (Provider::ChatGpt, _) => Api::Responses,
            (_, Some(a)) => a,
            (Provider::OpenAi, None) => Api::Responses,
            (Provider::Compatible, None) => Api::ChatCompletions,
        };
        Self {
            provider,
            base_url,
            api,
        }
    }

    /// The bearer token for a request: a fresh ChatGPT access token, the
    /// saved API key, or none (a compatible server without one).
    pub fn bearer(&self, store: &Store, agent: &ureq::Agent) -> Result<Option<String>> {
        match self.provider {
            Provider::ChatGpt => crate::oauth::plan_access_token(store, agent).map(Some),
            Provider::OpenAi | Provider::Compatible => {
                let key = store
                    .load()?
                    .api_keys
                    .get(&api_key_slot(&self.base_url))
                    .cloned()
                    .filter(|k| !k.is_empty());
                if key.is_none() && self.provider == Provider::OpenAi {
                    return Err(Coded::new("no_api_key", "no OpenAI API key is saved").into());
                }
                Ok(key)
            }
        }
    }
}

/// An HTTP agent: no error for an error status (its body says why), the
/// whole request bounded by `timeout`.
pub fn agent(timeout: Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .http_status_as_error(false)
        .user_agent(concat!("setsuna-ime/", env!("CARGO_PKG_VERSION")))
        .build()
        .into()
}

/// A model to choose from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Model {
    /// What requests send as `model`.
    pub id: String,
    /// What the picker shows.
    pub label: String,
}

impl Endpoint {
    /// `path` under the base URL, which must be HTTPS, or HTTP to this
    /// machine only: a key sent in the clear to another host is anyone's
    /// on the way.
    pub fn url(&self, path: &str) -> Result<String> {
        check_base_url(&self.base_url)?;
        Ok(format!("{}/{path}", self.base_url))
    }
}

/// Whether `url` is one a key and text may go to (`Endpoint::url`).
pub fn check_base_url(url: &str) -> Result<()> {
    let refuse =
        |why: &str| -> Result<()> { Err(Coded::new("bad_base_url", why.to_string()).into()) };
    if url.is_empty() {
        return refuse("no server URL is set");
    }
    let lower = url.to_ascii_lowercase();
    let (secure, rest) = match (
        lower.strip_prefix("https://"),
        lower.strip_prefix("http://"),
    ) {
        (Some(r), _) => (true, r),
        (None, Some(r)) => (false, r),
        _ => return refuse("the server URL is neither https:// nor http://"),
    };
    let Some(host) = host_of(rest) else {
        return refuse("the server URL names no host");
    };
    if !secure && !is_loopback(host) {
        return refuse("plain http:// only to this machine (localhost, 127.0.0.1, ::1)");
    }
    Ok(())
}

/// The host of a URL's part after its scheme (lowercase), none when empty.
fn host_of(rest: &str) -> Option<&str> {
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    let host = authority.rsplit('@').next().unwrap_or_default();
    let host = match host.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or_default(),
        None => host.split(':').next().unwrap_or_default(),
    };
    (!host.is_empty()).then_some(host)
}

fn is_loopback(host: &str) -> bool {
    host == "localhost"
        || host == "::1"
        || host
            .parse::<std::net::Ipv4Addr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// Whether `url` is of this machine: a request to it goes straight there,
/// through no proxy the environment names (an http:// one would read the
/// key and the text on the way).
fn is_local_url(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    let rest = lower
        .strip_prefix("https://")
        .or_else(|| lower.strip_prefix("http://"));
    rest.and_then(host_of).is_some_and(is_loopback)
}

/// The models the endpoint offers this account or key.
pub fn list_models(endpoint: &Endpoint, store: &Store, agent: &ureq::Agent) -> Result<Vec<Model>> {
    let url = endpoint.url("models")?;
    let bearer = endpoint.bearer(store, agent)?;
    let local = is_local_url(&url);
    let mut req = agent.get(url);
    if local {
        req = req.config().proxy(None).build();
    }
    if let Some(b) = &bearer {
        req = req.header("Authorization", format!("Bearer {b}"));
    }
    let resp = req
        .call()
        .map_err(|e| Coded::new("network", format!("models: {e}")))?;
    let status = resp.status().as_u16();
    let body = resp.into_body().read_to_string()?;
    if status != 200 {
        return Err(http_error(status, &body));
    }
    let v: Value = serde_json::from_str(&body).context("parse the model list")?;
    Ok(parse_models(&v))
}

/// The model list: OpenAI's `data` of `{id}`, or the account's catalog of
/// `{slug, display_name, visibility}` of which only `"list"` ones are shown.
fn parse_models(v: &Value) -> Vec<Model> {
    let items = v["data"]
        .as_array()
        .or_else(|| v["models"].as_array())
        .cloned()
        .unwrap_or_default();
    let mut models: Vec<Model> = items
        .iter()
        .filter(|m| m["visibility"].as_str().is_none_or(|vis| vis == "list"))
        .filter_map(|m| {
            let id = m["slug"].as_str().or_else(|| m["id"].as_str())?.to_string();
            let label = m["display_name"].as_str().unwrap_or(&id).to_string();
            Some(Model { id, label })
        })
        .collect();
    if v["models"].is_null() {
        // an API's list is in no order
        models.sort_by(|a, b| a.id.cmp(&b.id));
    }
    let mut seen = std::collections::HashSet::new();
    models.retain(|m| seen.insert(m.id.clone()));
    models
}

/// One request: `instructions` as the system / developer text, `input` as
/// the user's message. Returns the model's text.
pub struct Request<'a> {
    pub model: &'a str,
    pub instructions: &'a str,
    pub input: &'a str,
    /// `reasoning.effort` for the Responses API, when set.
    pub reasoning_effort: Option<&'a str>,
}

pub fn complete(
    endpoint: &Endpoint,
    store: &Store,
    agent: &ureq::Agent,
    req: &Request,
) -> Result<String> {
    if req.model.is_empty() {
        return Err(Coded::new("no_model", "no model is chosen").into());
    }
    let bearer = endpoint.bearer(store, agent)?;
    match endpoint.api {
        Api::Responses => responses(endpoint, bearer.as_deref(), agent, req),
        Api::ChatCompletions => chat_completions(endpoint, bearer.as_deref(), agent, req),
    }
}

fn post_json(
    agent: &ureq::Agent,
    url: &str,
    bearer: Option<&str>,
    body: &Value,
) -> Result<ureq::http::Response<ureq::Body>> {
    let mut r = agent.post(url).header("Content-Type", "application/json");
    if is_local_url(url) {
        r = r.config().proxy(None).build();
    }
    if let Some(b) = bearer {
        r = r.header("Authorization", format!("Bearer {b}"));
    }
    r.send(body.to_string())
        .map_err(|e| Coded::new("network", format!("{url}: {e}")).into())
}

fn responses(
    endpoint: &Endpoint,
    bearer: Option<&str>,
    agent: &ureq::Agent,
    req: &Request,
) -> Result<String> {
    let mut body = json!({
        "model": req.model,
        "instructions": req.instructions,
        "input": [{"role": "user", "content": req.input}],
        "store": false,
        "stream": true,
    });
    if let Some(effort) = req.reasoning_effort {
        body["reasoning"] = json!({ "effort": effort });
    }
    let resp = post_json(agent, &endpoint.url("responses")?, bearer, &body)?;
    let status = resp.status().as_u16();
    if status != 200 {
        let body = resp.into_body().read_to_string().unwrap_or_default();
        return Err(http_error(status, &body));
    }
    // a stream no rewrite takes more than this of: a server that goes on
    // and on is cut off there, not held in memory
    use std::io::Read;
    read_response_stream(BufReader::new(
        resp.into_body().into_reader().take(MAX_STREAM_BYTES),
    ))
}

/// The most of a response stream read.
const MAX_STREAM_BYTES: u64 = 8 << 20;

/// The text of a Responses stream, which counts only once it ends in
/// `response.completed`.
fn read_response_stream(reader: impl BufRead) -> Result<String> {
    let mut text = String::new();
    let mut broken = false;
    for line in reader.lines() {
        let line = line.map_err(|e| Coded::new("network", format!("stream: {e}")))?;
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data.is_empty() || data == "[DONE]" {
            continue;
        }
        let Ok(ev) = serde_json::from_str::<Value>(data) else {
            broken = true;
            continue;
        };
        match ev["type"].as_str().unwrap_or_default() {
            "response.output_text.delta" => text.push_str(ev["delta"].as_str().unwrap_or_default()),
            "response.completed" => {
                let whole = output_text(&ev["response"]);
                if !whole.is_empty() {
                    return Ok(whole);
                }
                if broken {
                    return Err(
                        Coded::new("incomplete", "a line of the stream could not be read").into(),
                    );
                }
                return Ok(text);
            }
            "response.failed" => return Err(stream_error(&ev["response"]["error"])),
            "response.incomplete" => {
                let why = ev["response"]["incomplete_details"]["reason"]
                    .as_str()
                    .unwrap_or("unknown");
                return Err(
                    Coded::new("incomplete", format!("the response was cut off ({why})")).into(),
                );
            }
            // the code is under `error` or, with some servers, on the event
            "error" => {
                return Err(coded_error(&ev["error"])
                    .or_else(|| coded_error(&ev))
                    .unwrap_or_else(|| stream_error(&ev)))
            }
            _ => {}
        }
    }
    Err(Coded::new(
        "incomplete",
        "the stream ended before the response completed",
    )
    .into())
}

/// The output text of a whole response object.
fn output_text(response: &Value) -> String {
    response["output"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|item| item["content"].as_array().into_iter().flatten())
        .filter(|c| c["type"] == "output_text")
        .filter_map(|c| c["text"].as_str())
        .collect()
}

fn chat_completions(
    endpoint: &Endpoint,
    bearer: Option<&str>,
    agent: &ureq::Agent,
    req: &Request,
) -> Result<String> {
    let body = json!({
        "model": req.model,
        "messages": [
            {"role": "system", "content": req.instructions},
            {"role": "user", "content": req.input},
        ],
        "stream": false,
    });
    let resp = post_json(agent, &endpoint.url("chat/completions")?, bearer, &body)?;
    let status = resp.status().as_u16();
    let text = resp.into_body().read_to_string();
    if status != 200 {
        return Err(http_error(status, &text.unwrap_or_default()));
    }
    let text = text.map_err(|e| Coded::new("network", format!("completion: {e}")))?;
    let v: Value = serde_json::from_str(&text).context("parse the completion")?;
    v["choices"][0]["message"]["content"]
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| Coded::new("bad_response", "the completion has no text").into())
}

/// An error status before any stream: the body's `error.code` when it has
/// one, else the status.
fn http_error(status: u16, body: &str) -> anyhow::Error {
    let v: Value = serde_json::from_str(body).unwrap_or(Value::Null);
    let err = &v["error"];
    if err.is_object() {
        if let Some(e) = coded_error(err) {
            return e;
        }
    }
    let detail = err["message"]
        .as_str()
        .or_else(|| v["detail"].as_str())
        .unwrap_or_default();
    let code = match status {
        401 => "auth",
        403 => "forbidden",
        404 => "not_found",
        429 => "usage_limit",
        500..=599 => "unavailable",
        _ => "http",
    };
    Coded::new(code, format!("HTTP {status} {detail}")).into()
}

/// The plan-usage error codes OpenAI documents, as this crate's codes.
fn coded_error(err: &Value) -> Option<anyhow::Error> {
    let code = err["code"].as_str()?;
    let message = err["message"].as_str().unwrap_or(code);
    let ours = match code {
        "subscription_sharing_usage_limit_exceeded"
        | "rate_limit_exceeded"
        | "insufficient_quota" => "usage_limit",
        "subscription_sharing_user_not_eligible" => "not_eligible",
        "subscription_sharing_usage_unavailable" | "subscription_sharing_user_unavailable" => {
            "unavailable"
        }
        "subscription_sharing_unsupported_capability" => "unsupported",
        "subscription_sharing_invalid_user" | "invalid_api_key" => "auth",
        "model_not_found" => "not_found",
        _ => "http",
    };
    let param = err["param"]
        .as_str()
        .map(|p| format!(" ({p})"))
        .unwrap_or_default();
    Some(Coded::new(ours, format!("{code}: {message}{param}")).into())
}

fn stream_error(err: &Value) -> anyhow::Error {
    coded_error(err)
        .unwrap_or_else(|| Coded::new("http", format!("the response failed: {err}")).into())
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::store::ChatGptAccount;
    use std::io::{Read, Write};

    fn scratch(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "setsuna-api-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    struct Seen {
        head: String,
        body: String,
    }

    fn accept(listener: &std::net::TcpListener) -> (std::net::TcpStream, std::net::SocketAddr) {
        listener.set_nonblocking(true).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        loop {
            match listener.accept() {
                Ok((s, a)) => {
                    s.set_nonblocking(false).unwrap();
                    return (s, a);
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    assert!(std::time::Instant::now() < deadline, "no request came");
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => panic!("{e}"),
            }
        }
    }

    fn serve(
        replies: Vec<(u16, &'static str, String)>,
    ) -> (String, std::thread::JoinHandle<Vec<Seen>>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!(
            "http://127.0.0.1:{}/v1",
            listener.local_addr().unwrap().port()
        );
        let server = std::thread::spawn(move || {
            let mut seen = Vec::new();
            for (status, content_type, body) in replies {
                let (mut s, _) = accept(&listener);
                s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                let head_end = loop {
                    if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break i + 4;
                    }
                    let n = s.read(&mut chunk).unwrap();
                    assert!(n > 0, "the request ended early");
                    buf.extend_from_slice(&chunk[..n]);
                };
                let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
                let len = head
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.eq_ignore_ascii_case("content-length")
                            .then(|| v.trim().parse::<usize>().ok())?
                    })
                    .unwrap_or(0);
                while buf.len() < head_end + len {
                    let n = s.read(&mut chunk).unwrap();
                    assert!(n > 0, "the body ended early");
                    buf.extend_from_slice(&chunk[..n]);
                }
                let body_in = String::from_utf8_lossy(&buf[head_end..head_end + len]).to_string();
                write!(
                    s,
                    "HTTP/1.1 {status} X\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
                s.flush().unwrap();
                seen.push(Seen {
                    head,
                    body: body_in,
                });
            }
            seen
        });
        (base, server)
    }

    fn header<'a>(seen: &'a Seen, name: &str) -> Option<&'a str> {
        seen.head.lines().find_map(|l| {
            let (k, v) = l.split_once(':')?;
            k.eq_ignore_ascii_case(name).then(|| v.trim())
        })
    }

    fn with_key(tag: &str, base: &str, key: &str) -> (Store, std::path::PathBuf) {
        let dir = scratch(tag);
        let store = Store::at(&dir);
        store
            .update(|c| {
                c.api_keys.insert(api_key_slot(base), key.to_string());
                Ok(())
            })
            .unwrap();
        (store, dir)
    }

    fn request<'a>(model: &'a str) -> Request<'a> {
        Request {
            model,
            instructions: "rewrite",
            input: "<reading>きょう</reading>",
            reasoning_effort: None,
        }
    }

    #[test]
    fn providers_and_apis_parse_from_the_config() {
        assert_eq!(Provider::parse("chatgpt"), Some(Provider::ChatGpt));
        assert_eq!(Provider::parse("openai"), Some(Provider::OpenAi));
        assert_eq!(Provider::parse("compatible"), Some(Provider::Compatible));
        assert_eq!(Provider::parse("ChatGPT"), None);
        assert_eq!(Api::parse("responses"), Some(Api::Responses));
        assert_eq!(Api::parse("chat_completions"), Some(Api::ChatCompletions));
        assert_eq!(Api::parse("chat"), None);
        let e = Endpoint::new(Provider::OpenAi, None, Some(Api::ChatCompletions));
        assert_eq!(e.api, Api::ChatCompletions);
        let e = Endpoint::new(
            Provider::Compatible,
            Some("https://x/v1"),
            Some(Api::Responses),
        );
        assert_eq!(e.url("responses").unwrap(), "https://x/v1/responses");
    }

    #[test]
    fn only_loopback_hosts_are_local() {
        for local in [
            "http://127.0.0.1:8080/v1",
            "https://localhost/v1",
            "http://127.9.9.9/x",
            "http://[::1]:1/",
            "HTTP://LOCALHOST:1",
        ] {
            assert!(is_local_url(local), "{local}");
        }
        for remote in [
            "http://example.com",
            "http://localhost.example.com/",
            "http://user@127.0.0.1@evil.example/",
            "ftp://127.0.0.1/",
            "127.0.0.1",
            "http://",
        ] {
            assert!(!is_local_url(remote), "{remote}");
        }
        assert_eq!(host_of("user:pw@host:8080/x?y#z"), Some("host"));
        assert_eq!(host_of("[::1]:8080/v1"), Some("::1"));
        assert_eq!(host_of("/v1"), None);
        assert_eq!(host_of(":80"), None);
        let err = check_base_url("https:///v1").unwrap_err();
        assert_eq!(Coded::code_of(&err), Some("bad_base_url"));
    }

    #[test]
    fn the_bearer_is_the_key_saved_for_the_server_or_the_chatgpt_token() {
        let agent = agent(Duration::from_secs(1));
        let dir = scratch("bearer");
        let store = Store::at(&dir);
        let openai = Endpoint::new(Provider::OpenAi, None, None);
        let err = openai.bearer(&store, &agent).unwrap_err();
        assert_eq!(Coded::code_of(&err), Some("no_api_key"));
        let compatible = Endpoint::new(Provider::Compatible, Some("http://127.0.0.1:1/v1/"), None);
        assert_eq!(compatible.bearer(&store, &agent).unwrap(), None);
        store
            .update(|c| {
                c.api_keys
                    .insert(api_key_slot(OPENAI_BASE_URL), String::new());
                c.api_keys
                    .insert(api_key_slot("http://127.0.0.1:1/v1"), "sk-local".into());
                Ok(())
            })
            .unwrap();
        let err = openai.bearer(&store, &agent).unwrap_err();
        assert_eq!(Coded::code_of(&err), Some("no_api_key"));
        assert_eq!(
            compatible.bearer(&store, &agent).unwrap().as_deref(),
            Some("sk-local")
        );
        let chatgpt = Endpoint::new(Provider::ChatGpt, None, None);
        let err = chatgpt.bearer(&store, &agent).unwrap_err();
        assert_eq!(Coded::code_of(&err), Some("not_signed_in"));
        store
            .update(|c| {
                c.chatgpt.push(ChatGptAccount {
                    client_id: "oaiapp_1".into(),
                    access_token: Some("at".into()),
                    expires_at: crate::oauth::now() + 3600,
                    scope: "openid".into(),
                    ..Default::default()
                });
                c.active = Some("oaiapp_1".into());
                Ok(())
            })
            .unwrap();
        let err = chatgpt.bearer(&store, &agent).unwrap_err();
        assert_eq!(Coded::code_of(&err), Some("no_plan_usage"));
        store
            .update(|c| {
                c.chatgpt[0].scope = format!("openid {}", crate::oauth::PLAN_SCOPE);
                Ok(())
            })
            .unwrap();
        assert_eq!(
            chatgpt.bearer(&store, &agent).unwrap().as_deref(),
            Some("at")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn models_are_listed_from_the_server_with_its_key() {
        let (base, server) = serve(vec![
            (
                200,
                "application/json",
                r#"{"data":[{"id":"m-b"},{"id":"m-a"},{"id":"m-b"},{"x":1}]}"#.into(),
            ),
            (
                401,
                "application/json",
                r#"{"error":{"message":"bad key"}}"#.into(),
            ),
            (200, "application/json", "not json".into()),
        ]);
        let (store, dir) = with_key("models", &base, "sk-test");
        let endpoint = Endpoint::new(Provider::Compatible, Some(&base), None);
        let agent = agent(Duration::from_secs(10));
        let models = list_models(&endpoint, &store, &agent).unwrap();
        assert_eq!(
            models,
            [
                Model {
                    id: "m-a".into(),
                    label: "m-a".into()
                },
                Model {
                    id: "m-b".into(),
                    label: "m-b".into()
                },
            ]
        );
        let err = list_models(&endpoint, &store, &agent).unwrap_err();
        assert_eq!(Coded::code_of(&err), Some("auth"));
        assert_eq!(err.to_string(), "HTTP 401 bad key");
        assert!(list_models(&endpoint, &store, &agent).is_err());
        let seen = server.join().unwrap();
        assert!(
            seen[0].head.starts_with("GET /v1/models HTTP/1.1"),
            "{}",
            seen[0].head
        );
        assert_eq!(header(&seen[0], "authorization"), Some("Bearer sk-test"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_chat_completion_sends_the_instructions_and_returns_the_reply() {
        let reply = r#"{"choices":[{"message":{"role":"assistant","content":"今日"}}]}"#;
        let (base, server) = serve(vec![
            (200, "application/json", reply.into()),
            (
                429,
                "application/json",
                r#"{"error":{"code":"rate_limit_exceeded","message":"slow down"}}"#.into(),
            ),
            (200, "application/json", r#"{"choices":[]}"#.into()),
        ]);
        let dir = scratch("chat");
        let store = Store::at(&dir);
        let endpoint = Endpoint::new(Provider::Compatible, Some(&base), None);
        let agent = agent(Duration::from_secs(10));
        assert_eq!(
            complete(&endpoint, &store, &agent, &request("local-model")).unwrap(),
            "今日"
        );
        let err = complete(&endpoint, &store, &agent, &request("local-model")).unwrap_err();
        assert_eq!(Coded::code_of(&err), Some("usage_limit"));
        let err = complete(&endpoint, &store, &agent, &request("local-model")).unwrap_err();
        assert_eq!(Coded::code_of(&err), Some("bad_response"));
        let err = complete(&endpoint, &store, &agent, &request("")).unwrap_err();
        assert_eq!(Coded::code_of(&err), Some("no_model"));
        let seen = server.join().unwrap();
        assert!(seen[0]
            .head
            .starts_with("POST /v1/chat/completions HTTP/1.1"));
        assert_eq!(header(&seen[0], "authorization"), None);
        let body: Value = serde_json::from_str(&seen[0].body).unwrap();
        assert_eq!(
            body,
            json!({
                "model": "local-model",
                "messages": [
                    {"role": "system", "content": "rewrite"},
                    {"role": "user", "content": "<reading>きょう</reading>"},
                ],
                "stream": false,
            })
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_responses_request_is_streamed_and_stores_nothing() {
        let stream = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"明日\"}\n\n\
                      data: {\"type\":\"response.completed\",\"response\":{}}\n\n"
            .to_string();
        let (base, server) = serve(vec![
            (200, "text/event-stream", stream),
            (500, "text/plain", "down".into()),
        ]);
        let (store, dir) = with_key("responses", &base, "sk-r");
        let endpoint = Endpoint::new(Provider::Compatible, Some(&base), Some(Api::Responses));
        let agent = agent(Duration::from_secs(10));
        let req = Request {
            reasoning_effort: Some("low"),
            ..request("gpt-x")
        };
        assert_eq!(complete(&endpoint, &store, &agent, &req).unwrap(), "明日");
        let err = complete(&endpoint, &store, &agent, &request("gpt-x")).unwrap_err();
        assert_eq!(Coded::code_of(&err), Some("unavailable"));
        let seen = server.join().unwrap();
        assert!(seen[0].head.starts_with("POST /v1/responses HTTP/1.1"));
        assert_eq!(header(&seen[0], "authorization"), Some("Bearer sk-r"));
        let body: Value = serde_json::from_str(&seen[0].body).unwrap();
        assert_eq!(body["store"], false);
        assert_eq!(body["stream"], true);
        assert_eq!(body["model"], "gpt-x");
        assert_eq!(body["instructions"], "rewrite");
        assert_eq!(body["input"][0]["role"], "user");
        assert_eq!(body["input"][0]["content"], "<reading>きょう</reading>");
        assert_eq!(body["reasoning"]["effort"], "low");
        let second: Value = serde_json::from_str(&seen[1].body).unwrap();
        assert!(second.get("reasoning").is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_key_is_never_sent_to_a_server_in_the_clear() {
        let dir = scratch("clear");
        let store = Store::at(&dir);
        let agent = agent(Duration::from_secs(1));
        let base = "http://setsuna-test.invalid/v1";
        store
            .update(|c| {
                c.api_keys.insert(api_key_slot(base), "sk-secret".into());
                Ok(())
            })
            .unwrap();
        let endpoint = Endpoint::new(Provider::Compatible, Some(base), None);
        let err = list_models(&endpoint, &store, &agent).unwrap_err();
        assert_eq!(Coded::code_of(&err), Some("bad_base_url"));
        let err = complete(&endpoint, &store, &agent, &request("m")).unwrap_err();
        assert_eq!(Coded::code_of(&err), Some("bad_base_url"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_stream_says_why_it_failed() {
        let code = |text: &str| {
            let err = read_response_stream(text.as_bytes()).unwrap_err();
            (Coded::code_of(&err).map(str::to_string), err.to_string())
        };
        let (c, m) = code("data: {\"type\":\"response.incomplete\",\"response\":{\"incomplete_details\":{\"reason\":\"max_output_tokens\"}}}\n");
        assert_eq!(
            (c.as_deref(), m.as_str()),
            (
                Some("incomplete"),
                "the response was cut off (max_output_tokens)"
            )
        );
        let (c, m) = code("data: {\"type\":\"response.incomplete\",\"response\":{}}\n");
        assert_eq!(
            (c.as_deref(), m.as_str()),
            (Some("incomplete"), "the response was cut off (unknown)")
        );
        let (c, _) = code("data: {\"type\":\"error\",\"error\":{\"code\":\"invalid_api_key\",\"message\":\"no\"}}\n");
        assert_eq!(c.as_deref(), Some("auth"));
        let (c, _) =
            code("data: {\"type\":\"error\",\"code\":\"model_not_found\",\"message\":\"no\"}\n");
        assert_eq!(c.as_deref(), Some("not_found"));
        let (c, m) = code("data: {\"type\":\"error\",\"message\":\"odd\"}\n");
        assert_eq!(c.as_deref(), Some("http"));
        assert!(m.starts_with("the response failed: "), "{m}");
        let (c, _) = code(
            "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"message\":\"x\"}}}\n",
        );
        assert_eq!(c.as_deref(), Some("http"));
        let (c, _) = code("");
        assert_eq!(c.as_deref(), Some("incomplete"));
        let noisy = ": comment\nevent: x\ndata:\ndata: [DONE]\ndata: {not json\n\
                     data: {\"type\":\"response.created\"}\n\
                     data: {\"type\":\"response.output_text.delta\",\"delta\":\"ok\"}\n\
                     data: {\"type\":\"response.completed\",\"response\":{\"output\":[{\"content\":[{\"type\":\"output_text\",\"text\":\"ignored\"}]}]}}\n";
        assert_eq!(read_response_stream(noisy.as_bytes()).unwrap(), "ignored");
        let without_body = noisy.replace(
            "{\"output\":[{\"content\":[{\"type\":\"output_text\",\"text\":\"ignored\"}]}]}",
            "{}",
        );
        let (c, m) = code(&without_body);
        assert_eq!(
            (c.as_deref(), m.as_str()),
            (Some("incomplete"), "a line of the stream could not be read")
        );
        let clean = without_body.replace("data: {not json\n", "");
        assert_eq!(read_response_stream(clean.as_bytes()).unwrap(), "ok");
    }

    #[test]
    fn documented_error_codes_map_to_this_crates_codes() {
        for (theirs, ours) in [
            ("subscription_sharing_usage_limit_exceeded", "usage_limit"),
            ("rate_limit_exceeded", "usage_limit"),
            ("insufficient_quota", "usage_limit"),
            ("subscription_sharing_user_not_eligible", "not_eligible"),
            ("subscription_sharing_usage_unavailable", "unavailable"),
            ("subscription_sharing_user_unavailable", "unavailable"),
            ("subscription_sharing_unsupported_capability", "unsupported"),
            ("subscription_sharing_invalid_user", "auth"),
            ("invalid_api_key", "auth"),
            ("model_not_found", "not_found"),
            ("something_new", "http"),
        ] {
            let err = coded_error(&json!({"code": theirs})).unwrap();
            assert_eq!(Coded::code_of(&err), Some(ours), "{theirs}");
            assert_eq!(err.to_string(), format!("{theirs}: {theirs}"));
        }
        assert!(coded_error(&json!({"message": "no code"})).is_none());
        for (status, ours) in [
            (403, "forbidden"),
            (404, "not_found"),
            (429, "usage_limit"),
            (502, "unavailable"),
            (418, "http"),
        ] {
            assert_eq!(
                Coded::code_of(&http_error(status, "")),
                Some(ours),
                "{status}"
            );
        }
        let err = http_error(400, r#"{"error":{"message":"bad input"}}"#);
        assert_eq!(
            (Coded::code_of(&err), err.to_string().as_str()),
            (Some("http"), "HTTP 400 bad input")
        );
    }

    #[test]
    fn a_catalog_entry_without_a_name_is_labelled_by_its_id() {
        let v = json!({"models": [
            {"slug": "z-model"},
            {"slug": "z-model", "display_name": "again"},
            {"id": "a-model", "display_name": "A"},
            {"display_name": "nameless"},
            {"slug": "z-model", "display_name": "later"},
        ]});
        let got: Vec<(String, String)> = parse_models(&v)
            .into_iter()
            .map(|m| (m.id, m.label))
            .collect();
        assert_eq!(
            got,
            [
                ("z-model".to_string(), "z-model".to_string()),
                ("a-model".to_string(), "A".to_string())
            ]
        );
        assert!(parse_models(&json!({})).is_empty());
    }

    #[test]
    fn endpoints_default_by_provider() {
        let e = Endpoint::new(
            Provider::ChatGpt,
            Some("http://x"),
            Some(Api::ChatCompletions),
        );
        assert_eq!(
            (e.base_url.as_str(), e.api),
            (OPENAI_BASE_URL, Api::Responses)
        );
        let e = Endpoint::new(Provider::OpenAi, None, None);
        assert_eq!(
            (e.base_url.as_str(), e.api),
            (OPENAI_BASE_URL, Api::Responses)
        );
        let e = Endpoint::new(
            Provider::Compatible,
            Some(" http://127.0.0.1:8080/v1/ "),
            None,
        );
        assert_eq!(
            (e.base_url.as_str(), e.api),
            ("http://127.0.0.1:8080/v1", Api::ChatCompletions)
        );
        // OpenAI's key goes to OpenAI whatever URL a config kept
        let e = Endpoint::new(Provider::OpenAi, Some("https://elsewhere.example/v1"), None);
        assert_eq!(e.base_url, OPENAI_BASE_URL);
        // a compatible server without a URL is none, not OpenAI
        let e = Endpoint::new(Provider::Compatible, None, None);
        assert!(e.base_url.is_empty() && e.url("models").is_err());
    }

    #[test]
    fn keys_go_over_https_or_to_this_machine() {
        for ok in [
            "https://api.openai.com/v1",
            "https://example.com:8443/v1",
            "http://127.0.0.1:8080/v1",
            "http://localhost:11434/v1",
            "http://[::1]:8080/v1",
        ] {
            assert!(check_base_url(ok).is_ok(), "{ok}");
        }
        for bad in [
            "",
            "http://example.com/v1",
            "http://10.0.0.5:8080/v1",
            "http://127.0.0.1.example.com/v1",
            "http://localhost@example.com/v1",
            "ftp://example.com",
            "file:///C:/x",
        ] {
            assert!(check_base_url(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_account_catalog_shows_only_listed_models() {
        let v = json!({"models": [
            {"slug": "gpt-a", "display_name": "GPT A", "visibility": "list"},
            {"slug": "gpt-hidden", "display_name": "Hidden", "visibility": "hide"},
            {"slug": "gpt-b", "display_name": "GPT B", "visibility": "list"},
        ]});
        assert_eq!(
            parse_models(&v),
            [
                Model {
                    id: "gpt-a".into(),
                    label: "GPT A".into()
                },
                Model {
                    id: "gpt-b".into(),
                    label: "GPT B".into()
                },
            ]
        );
        let v = json!({"object": "list", "data": [{"id": "z"}, {"id": "a"}]});
        let ids: Vec<_> = parse_models(&v).into_iter().map(|m| m.id).collect();
        assert_eq!(ids, ["a", "z"]);
    }

    #[test]
    fn a_stream_counts_once_it_completes() {
        let ok = "event: response.output_text.delta\n\
                  data: {\"type\":\"response.output_text.delta\",\"delta\":\"明日\"}\n\n\
                  data: {\"type\":\"response.output_text.delta\",\"delta\":\"行きます\"}\n\n\
                  data: {\"type\":\"response.completed\",\"response\":{}}\n\n";
        assert_eq!(read_response_stream(ok.as_bytes()).unwrap(), "明日行きます");
        let whole = "data: {\"type\":\"response.completed\",\"response\":{\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"全部\"}]}]}}\n";
        assert_eq!(read_response_stream(whole.as_bytes()).unwrap(), "全部");
        let cut = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"途中\"}\n";
        let err = read_response_stream(cut.as_bytes()).unwrap_err();
        assert_eq!(Coded::code_of(&err), Some("incomplete"));
        let limit = "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"subscription_sharing_usage_limit_exceeded\",\"message\":\"limit\"}}}\n";
        let err = read_response_stream(limit.as_bytes()).unwrap_err();
        assert_eq!(Coded::code_of(&err), Some("usage_limit"));
    }

    #[test]
    fn error_statuses_keep_the_documented_codes() {
        let err = http_error(
            400,
            r#"{"error":{"code":"subscription_sharing_unsupported_capability","message":"no","param":"reasoning"}}"#,
        );
        assert_eq!(Coded::code_of(&err), Some("unsupported"));
        assert!(err.to_string().contains("reasoning"));
        assert_eq!(
            Coded::code_of(&http_error(401, r#"{"detail":"x"}"#)),
            Some("auth")
        );
        assert_eq!(Coded::code_of(&http_error(503, "")), Some("unavailable"));
    }
}
