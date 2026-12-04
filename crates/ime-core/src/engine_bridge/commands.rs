use super::state::Phase;
use super::{Action, EngineBridge};
use crate::config::Config;

pub(super) const READING: &str = "こまんど";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Switch {
    Live,
    Underline,
    Prediction,
}

const SWITCHES: [Switch; 3] = [Switch::Live, Switch::Underline, Switch::Prediction];

impl Switch {
    fn name(self) -> &'static str {
        match self {
            Switch::Live => "ライブ変換",
            Switch::Underline => "紛らわしい箇所の下線",
            Switch::Prediction => "予測変換",
        }
    }

    fn label(self, on: bool) -> String {
        format!("【{}を{}】", self.name(), if on { "オン" } else { "オフ" })
    }

    fn save(self, on: bool) -> anyhow::Result<()> {
        let path =
            Config::appdata_config_path().ok_or_else(|| anyhow::anyhow!("no config directory"))?;
        let mut cfg = if path.exists() {
            Config::load_from_path(&path)?
        } else {
            Config::default()
        };
        match self {
            Switch::Live => cfg.frontend.live_conversion = Some(on),
            Switch::Underline => cfg.frontend.mark_uncertain = on,
            Switch::Prediction => cfg.frontend.prediction = on,
        }
        cfg.save_to_path_then(&path, crate::config::grant_app_containers)
    }
}

impl EngineBridge {
    fn switch_on(&self, s: Switch) -> bool {
        match s {
            Switch::Live => self.cfg.live_conversion,
            Switch::Underline => self.cfg.mark_uncertain,
            Switch::Prediction => self.predictor.is_some(),
        }
    }

    pub(super) fn command_candidates(&self, reading: &str) -> Vec<String> {
        if reading != READING
            || self.composing.full_reading() != READING
            || matches!(self.phase, Phase::Converting { seg: Some(_), .. })
        {
            return Vec::new();
        }
        SWITCHES
            .iter()
            .filter(|&&s| s != Switch::Prediction || self.saves_settings)
            .map(|&s| s.label(!self.switch_on(s)))
            .collect()
    }

    pub fn set_saves_settings(&mut self, saves: bool) {
        self.saves_settings = saves;
    }

    pub(super) fn run_command(&mut self) -> Option<Vec<Action>> {
        let Phase::Converting {
            candidates,
            selected,
            seg: None,
        } = &self.phase
        else {
            return None;
        };
        if self.comp.list_reading != READING || self.comp.prediction.is_some() {
            return None;
        }
        let text = candidates.get(*selected)?;
        let (switch, on) = SWITCHES.iter().find_map(|&s| {
            [true, false]
                .into_iter()
                .find(|&on| s.label(on) == *text)
                .map(|on| (s, on))
        })?;
        if switch == Switch::Prediction && !self.saves_settings {
            return None;
        }
        match switch {
            Switch::Live => self.cfg.live_conversion = on,
            Switch::Underline => self.cfg.mark_uncertain = on,
            Switch::Prediction => self.set_predictor(if on {
                crate::predict::Predictor::open()
            } else {
                None
            }),
        }
        let state = if on { "オン" } else { "オフ" };
        let message = if !self.saves_settings {
            format!(
                "{}を{state}にしました（設定ファイルには保存していません）",
                switch.name()
            )
        } else if let Err(e) = switch.save(on) {
            tracing::warn!("command save failed: {e:#}");
            format!(
                "{}を{state}にしました（設定は保存できませんでした）",
                switch.name()
            )
        } else {
            format!("{}を{state}にしました", switch.name())
        };
        self.invalidate_engine_results();
        self.composing.reset();
        self.clear_composition();
        Some(vec![
            Action::EndComposition,
            Action::Status { text: message },
        ])
    }
}
