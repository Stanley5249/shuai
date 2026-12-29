//! What the command line says about a bot, as `policy[options]:weights`.

use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use miette::{IntoDiagnostic, Result, WrapErr, miette};
use shuai_net::Style;
use shuai_search::Settings;

use crate::device::Device;

/// How a bot decides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    /// The planned opening, exact tactics and the hand-written strategy with the network.
    Standard,
    /// The network's favorite move after the planned opening and exact tactics.
    Planned,
    /// The network's favorite move.
    Raw,
    /// Short games for each decision, after the planned opening and exact tactics.
    Rollout,
    /// A `shuai-train serve` that already runs at an address.
    Served,
}

impl Policy {
    const ALL: [Self; 5] = [
        Self::Standard,
        Self::Planned,
        Self::Raw,
        Self::Rollout,
        Self::Served,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Planned => "planned",
            Self::Raw => "raw",
            Self::Rollout => "rollout",
            Self::Served => "served",
        }
    }
}

/// What the command line says about a bot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Spec {
    pub policy: Policy,
    /// `key=value`, separated by commas.
    options: String,
    /// The file or the name of the weights, or the address of a server.
    source: String,
}

impl FromStr for Spec {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let spec = |policy, options: &str, source: &str| {
            if source.is_empty() {
                return Err("name the weights after the colon".to_owned());
            }
            Ok(Self {
                policy,
                options: options.to_owned(),
                source: source.to_owned(),
            })
        };
        for policy in Policy::ALL {
            let Some(rest) = text.strip_prefix(policy.name()) else {
                continue;
            };
            if let Some(source) = rest.strip_prefix(':') {
                return spec(policy, "", source);
            }
            if let Some(rest) = rest.strip_prefix('[') {
                let (options, source) =
                    (rest.split_once("]:")).ok_or("write the options as policy[key=value]:file")?;
                return spec(policy, options, source);
            }
        }
        if text.contains('[')
            || text
                .split_once(':')
                .is_some_and(|(prefix, _)| prefix.len() > 1 && !prefix.contains(['/', '\\']))
        {
            let names = Policy::ALL.map(Policy::name).join(", ");
            return Err(format!("the policies are {names}"));
        }
        spec(Policy::Raw, "", text)
    }
}

impl fmt::Display for Spec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.policy.name())?;
        if !self.options.is_empty() {
            write!(f, "[{}]", self.options)?;
        }
        write!(f, ":{}", self.source)
    }
}

impl Spec {
    /// Returns the name of the weights, or the address of a server.
    pub fn source(&self) -> &str {
        &self.source
    }

    pub fn freeze(&mut self) -> Result<()> {
        if let Some(path) = self.weights()? {
            self.source = shuai_store::models::freeze(&shuai_store::directory()?, &path)?
                .display()
                .to_string();
        }
        Ok(())
    }

    pub fn weights(&self) -> Result<Option<PathBuf>> {
        if self.policy == Policy::Served {
            return Ok(None);
        }
        let path = Path::new(&self.source);
        if path.extension().is_some() || path.is_absolute() || self.source.starts_with('.') {
            return Ok(Some(path.to_owned()));
        }
        shuai_store::models::resolve(&shuai_store::directory()?, &self.source).map(Some)
    }

    /// Returns every file that decides how this bot plays, besides this program.
    pub fn files(&self, device: Device) -> Result<Vec<PathBuf>> {
        let uses_trainer = self.policy == Policy::Rollout && device.searches_elsewhere();
        let trainer = uses_trainer.then(trainer).transpose()?;
        Ok(self.weights()?.into_iter().chain(trainer).collect())
    }

    /// Returns a short name for the other players.
    pub fn username(&self) -> String {
        let name = (Path::new(&self.source).file_stem())
            .filter(|_| self.policy != Policy::Served)
            .map_or("shuai".into(), |stem| stem.to_string_lossy());
        let name = if name.len() == 64 && name.bytes().all(|b| b.is_ascii_hexdigit()) {
            &name[..12]
        } else {
            name.as_ref()
        };
        match self.policy {
            Policy::Raw => name.to_owned(),
            Policy::Served => format!("{name} rollout"),
            policy => format!("{name} {}", policy.name()),
        }
    }

    /// Returns how a rollout bot searches. Live games have a clock.
    pub fn search(&self, has_clock: bool) -> Result<Settings> {
        let base = if has_clock {
            Settings::live()
        } else {
            Settings::default()
        };
        (base.with(&self.options)).map_err(|error| miette!("cannot read `{self}`: {error}"))
    }

    /// Validates the options for this policy.
    pub fn validate_options(&self) -> Result<()> {
        match self.policy {
            Policy::Rollout => {
                self.search(true)?;
                Ok(())
            }
            Policy::Served => {
                if !self.options.is_empty() {
                    return Err(miette!("`served:` takes no options"));
                }
                Ok(())
            }
            Policy::Raw | Policy::Planned | Policy::Standard => {
                self.style()?;
                Ok(())
            }
        }
    }

    /// Returns the style of the strategy, how many views of the board to average, and how
    /// sharply to draw moves, if at all.
    pub fn style(&self) -> Result<(Style, usize, Option<f32>)> {
        let mut style = Style::default();
        let mut views = 1;
        let mut sharpness = None;
        for option in self.options.split(',').filter(|option| !option.is_empty()) {
            let (key, value) = (option.split_once('='))
                .ok_or_else(|| miette!("`{option}` should be key=value"))?;
            let number = || -> Result<f32> {
                let number: f32 = value
                    .parse()
                    .into_diagnostic()
                    .wrap_err_with(|| format!("`{option}` needs a number"))?;
                if !number.is_finite() || number < 0.0 {
                    return Err(miette!("`{option}` must be a finite non-negative number"));
                }
                Ok(number)
            };
            let require_standard = || -> Result<()> {
                if self.policy != Policy::Standard {
                    return Err(miette!(
                        "`{key}` only applies to the `standard` policy, not `{}`",
                        self.policy.name()
                    ));
                }
                Ok(())
            };
            match key {
                "patience" => {
                    require_standard()?;
                    style.patience = number()?;
                }
                "caution" => {
                    require_standard()?;
                    style.caution = number()?;
                }
                "growth" => {
                    require_standard()?;
                    style.growth = number()?;
                }
                "reach" => {
                    require_standard()?;
                    style.reach = number()?;
                }
                "cities" => {
                    require_standard()?;
                    style.cities = number()?;
                }
                "strike" => {
                    require_standard()?;
                    style.strike = number()?;
                }
                "watch" => {
                    require_standard()?;
                    style.watch = number()?;
                }
                "views" => {
                    let number: usize = value
                        .parse()
                        .into_diagnostic()
                        .wrap_err("`views` needs a whole number")?;
                    if number == 0 {
                        return Err(miette!("`views` must be at least 1"));
                    }
                    views = number;
                }
                "sharpness" => {
                    if self.policy == Policy::Standard {
                        return Err(miette!("the `standard` policy does not draw its moves"));
                    }
                    sharpness = Some(number()?);
                }
                _ => {
                    return Err(miette!(
                        "`{key}` is not an option of this policy, which takes patience, caution, \
                         growth, reach, cities, strike, watch, views and sharpness"
                    ));
                }
            }
        }
        Ok((style, views, sharpness))
    }
}

/// Returns the program that searches on the card, which is beside this one.
pub fn trainer() -> Result<PathBuf> {
    let name = format!("shuai-train{}", std::env::consts::EXE_SUFFIX);
    let program = std::env::current_exe().into_diagnostic()?;
    Ok(program.with_file_name(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_spec_names_the_policy_its_options_and_the_weights() {
        for (text, policy, options, source, username) in [
            (
                "a/v1.safetensors",
                Policy::Raw,
                "",
                "a/v1.safetensors",
                "v1",
            ),
            (
                r"S:\v1.safetensors",
                Policy::Raw,
                "",
                r"S:\v1.safetensors",
                "",
            ),
            (
                "standard:v1.safetensors",
                Policy::Standard,
                "",
                "v1.safetensors",
                "v1 standard",
            ),
            (
                "rollout[games=64,depth=16]:v1",
                Policy::Rollout,
                "games=64,depth=16",
                "v1",
                "v1 rollout",
            ),
            (
                "served:127.0.0.1:80",
                Policy::Served,
                "",
                "127.0.0.1:80",
                "shuai rollout",
            ),
        ] {
            let spec: Spec = text.parse().unwrap();
            assert_eq!(spec.policy, policy, "{text}");
            assert_eq!((&*spec.options, &*spec.source), (options, source));
            assert_eq!(spec.to_string().parse(), Ok(spec.clone()));
            assert!(username.is_empty() || spec.username() == username, "{text}");
        }
        for text in [
            "",
            "raw:",
            "raw[watch=1",
            "hybrid[sims=1]:v1",
            "search:v1",
            "planed:v1",
        ] {
            text.parse::<Spec>().unwrap_err();
        }
        let unknown: Spec = "standard[sims=1]:v1".parse().unwrap();
        unknown.style().unwrap_err();
        let unknown: Spec = "rollout[watching=1]:v1".parse().unwrap();
        unknown.search(true).unwrap_err();
        // Reject out-of-range views, negative/NaN floats, and strategy options on raw/planned.
        for bad in [
            "raw[views=0]:v1",
            "raw[patience=1]:v1",
            "standard[sharpness=4]:v1",
            "planned[caution=1]:v1",
            "standard[patience=-1]:v1",
            "standard[growth=NaN]:v1",
        ] {
            bad.parse::<Spec>().unwrap().validate_options().unwrap_err();
        }
        "planned[views=24]:v1"
            .parse::<Spec>()
            .unwrap()
            .validate_options()
            .unwrap();
        "raw[views=4]:v1"
            .parse::<Spec>()
            .unwrap()
            .validate_options()
            .unwrap();
        "standard[patience=1.2,views=4]:v1"
            .parse::<Spec>()
            .unwrap()
            .validate_options()
            .unwrap();
    }
}
