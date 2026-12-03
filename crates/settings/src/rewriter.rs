//! The rewriter's half of the settings page: signing in with ChatGPT,
//! keeping API keys and listing models, through `setsuna_rewrite`. What
//! needs the network runs on a thread and answers through the event loop.
//!
//! Page -> here: `rewriter_state`, `sign_in` (`new_account`: a new
//! registration), `cancel_sign_in`, `sign_out`, `set_api_key`,
//! `list_models`, `ack_plan_notice`, `open_url`; the endpoint ones carry
//! the page's `provider`, `base_url` and `api`.
//! Here -> page: `{"type": "rewriter", ...}` and `{"type": "models", ...}`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};
use setsuna_rewrite::api::{self, Api, Endpoint, Provider};
use setsuna_rewrite::oauth;
use setsuna_rewrite::store::{api_key_slot, Store};
use tao::event_loop::EventLoopProxy;

use crate::UserEvent;

/// How long a sign-in waits for the browser.
const SIGN_IN_TIMEOUT: Duration = Duration::from_secs(300);
/// Pages the page may open in the system browser.
const OPEN_URLS: &[&str] = &[
    "https://chatgpt.com/settings",
    "https://help.openai.com/",
    "https://platform.openai.com/",
];

pub struct Rewriter {
    store: Option<Store>,
    proxy: EventLoopProxy<UserEvent>,
    /// Set to give up the sign-in waiting for the browser.
    signing_in: Option<Arc<AtomicBool>>,
    op: u64,
    /// The endpoint the page last named.
    last: Endpoint,
}

impl Rewriter {
    pub fn new(proxy: EventLoopProxy<UserEvent>) -> Self {
        Self {
            store: setsuna_core::config::config_dir().map(Store::at),
            proxy,
            signing_in: None,
            op: 0,
            last: endpoint_of(&Value::Null),
        }
    }

    /// The reply to `action` from the page, if it has one now.
    pub fn handle(&mut self, action: &str, msg: &Value) -> Option<Value> {
        let Some(store) = self.store.clone() else {
            return Some(
                json!({"type": "rewriter", "status": "設定ディレクトリが見つかりません。"}),
            );
        };
        let endpoint = if msg.get("provider").is_some() {
            self.last = endpoint_of(msg);
            self.last.clone()
        } else {
            self.last.clone()
        };
        let status = match action {
            "rewriter_state" => None,
            "sign_in" => Some(self.sign_in(&store, msg["new_account"].as_bool() == Some(true))),
            "cancel_sign_in" => {
                self.next_op();
                Some("サインインをキャンセルしました。".to_string())
            }
            "sign_out" => {
                let op = self.next_op();
                let proxy = self.proxy.clone();
                std::thread::spawn(move || {
                    let agent = api::agent(Duration::from_secs(15));
                    let status = match oauth::sign_out(&store, &agent) {
                        Ok(true) => "サインアウトしました。".to_string(),
                        Ok(false) => "サインアウトしました（トークンの取り消しを確認できなかったため、必要に応じて ChatGPT の設定からアプリの連携を解除してください）。".to_string(),
                        Err(e) => format!("サインアウトに失敗しました: {e:#}"),
                    };
                    let _ = proxy.send_event(UserEvent::Reply(json!({
                        "type": "rewriter_refresh", "op": op, "status": status,
                    })));
                });
                return None;
            }
            "set_api_key" => {
                let key = msg["key"].as_str().unwrap_or_default().trim().to_string();
                // a key is the server's it is for: none for a compatible
                // server with no URL yet (it took OpenAI's slot), nor one
                // reached in the clear
                let refused = (!key.is_empty())
                    .then(|| api::check_base_url(&endpoint.base_url).err())
                    .flatten();
                if let Some(e) = refused {
                    Some(format!("API キーを保存できません: {e:#}"))
                } else {
                    let slot = api_key_slot(&endpoint.base_url);
                    let proxy = self.proxy.clone();
                    std::thread::spawn(move || {
                        let r = store.update(|c| {
                            if key.is_empty() {
                                c.api_keys.remove(&slot);
                            } else {
                                c.api_keys.insert(slot.clone(), key.clone());
                            }
                            Ok(())
                        });
                        let status = match r {
                            Ok(()) if key.is_empty() => "API キーを削除しました。".to_string(),
                            Ok(()) => "API キーを保存しました。".to_string(),
                            Err(e) => format!("API キーの保存に失敗しました: {e:#}"),
                        };
                        let _ = proxy.send_event(UserEvent::Reply(json!({
                            "type": "rewriter_refresh", "status": status,
                        })));
                    });
                    return None;
                }
            }
            "ack_plan_notice" => {
                std::thread::spawn(move || {
                    let _ = store.update(|c| {
                        c.plan_notice_shown = true;
                        Ok(())
                    });
                });
                return None;
            }
            "list_models" => {
                let proxy = self.proxy.clone();
                std::thread::spawn(move || {
                    let agent = api::agent(Duration::from_secs(15));
                    let reply = match api::list_models(&endpoint, &store, &agent) {
                        Ok(models) => json!({"type": "models", "models": models}),
                        Err(e) => json!({
                            "type": "models",
                            "error": format!("モデル一覧の取得に失敗しました: {e:#}"),
                        }),
                    };
                    let _ = proxy.send_event(UserEvent::Reply(reply));
                });
                return None;
            }
            "open_url" => {
                let url = msg["url"].as_str().unwrap_or_default();
                if OPEN_URLS.iter().any(|p| url.starts_with(p)) {
                    let _ = setsuna_rewrite::open_browser(url);
                }
                return None;
            }
            _ => return None,
        };
        Some(self.state(&store, &endpoint, status))
    }

    /// The account and key state for the page's endpoint.
    pub fn state(&self, store: &Store, endpoint: &Endpoint, status: Option<String>) -> Value {
        let creds = store.load().unwrap_or_default();
        let account = creds.active_account().map(|a| {
            json!({
                "label": a.label(),
                "signed_in": a.signed_in(),
                "plan_usage": a.plan_usage(),
            })
        });
        json!({
            "type": "rewriter",
            "account": account,
            "api_key_set": creds.api_keys.contains_key(&api_key_slot(&endpoint.base_url)),
            "signing_in": self.signing_in.is_some(),
            "status": status,
        })
    }

    /// A thread's `rewriter_refresh`: the state as it is now, with the
    /// thread's status (and, after a sign-in, whether to show the notice).
    pub fn refreshed(&mut self, done: &Value) -> Value {
        let current = done.get("op").is_none_or(|op| op.as_u64() == Some(self.op));
        if current && done.get("signed_in").is_some() {
            self.signing_in = None;
        }
        let status = done["status"]
            .as_str()
            .filter(|_| current)
            .map(str::to_string);
        let Some(store) = self.store.clone() else {
            return json!({"type": "rewriter", "status": status});
        };
        let mut state = self.state(&store, &self.last.clone(), status);
        if current {
            state["show_plan_notice"] = done["show_plan_notice"].clone();
        }
        state
    }

    fn next_op(&mut self) -> u64 {
        if let Some(flag) = self.signing_in.take() {
            flag.store(true, Ordering::SeqCst);
        }
        self.op += 1;
        self.op
    }

    /// Open the authorization page and wait for the browser on a thread.
    fn sign_in(&mut self, store: &Store, new_account: bool) -> String {
        let op = self.next_op();
        let cancel = Arc::new(AtomicBool::new(false));
        self.signing_in = Some(cancel.clone());
        let proxy = self.proxy.clone();
        let store = store.clone();
        std::thread::spawn(move || {
            let failed = |status: String| {
                json!({
                    "type": "rewriter_refresh", "op": op, "signed_in": false, "status": status,
                })
            };
            let client_id = if new_account {
                None
            } else {
                store
                    .load()
                    .ok()
                    .and_then(|c| c.active_account().map(|a| a.client_id.clone()))
            };
            let reply = match oauth::begin(&store, client_id.as_deref(), cancel) {
                Err(e) => failed(format!("サインインを開始できませんでした: {e:#}")),
                Ok(pending) => match setsuna_rewrite::open_browser(&pending.url) {
                    Err(e) => failed(format!("ブラウザを開けませんでした: {e}")),
                    Ok(()) => {
                        let agent = api::agent(Duration::from_secs(30));
                        match pending.finish(&agent, SIGN_IN_TIMEOUT) {
                            Ok(s) => json!({
                                "type": "rewriter_refresh",
                                "op": op,
                                "signed_in": true,
                                "show_plan_notice": s.show_plan_notice,
                                "status": if s.plan_usage {
                                    format!("{} としてサインインしました。", s.label)
                                } else {
                                    format!("{} としてサインインしましたが、ChatGPT プランの利用が許可されていません。", s.label)
                                },
                            }),
                            Err(e) => failed(match setsuna_rewrite::Coded::code_of(&e) {
                                Some("declined") => "サインインが拒否されました。".to_string(),
                                _ => format!("サインインに失敗しました: {e:#}"),
                            }),
                        }
                    }
                },
            };
            let _ = proxy.send_event(UserEvent::Reply(reply));
        });
        "ブラウザでサインインを完了してください。".to_string()
    }
}

/// The endpoint the page has chosen (saved or not).
pub fn endpoint_of(msg: &Value) -> Endpoint {
    let provider = msg["provider"]
        .as_str()
        .and_then(Provider::parse)
        .unwrap_or(Provider::ChatGpt);
    let base_url = msg["base_url"].as_str().filter(|s| !s.trim().is_empty());
    let api = msg["api"].as_str().and_then(Api::parse);
    Endpoint::new(provider, base_url, api)
}
