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
        if text.contains('[') {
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

    /// Returns the file of the weights, unless another process holds them. A bare name such as
    /// `V4800` is a file in the `networks` folder that every checkout shares.
    pub fn weights(&self) -> Result<Option<PathBuf>> {
        let path = Path::new(&self.source);
        if self.policy == Policy::Served {
            return Ok(None);
        }
        if path.components().count() > 1 || path.extension().is_some() {
            return Ok(Some(path.to_owned()));
        }
        let networks = shuai_store::directory()?.join("networks");
        Ok(Some(networks.join(path).with_extension("safetensors")))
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
        match self.policy {
            Policy::Raw => name.into_owned(),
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

    /// Returns the style of the strategy, and how many views of the board to average.
    pub fn style(&self) -> Result<(Style, usize)> {
        let mut style = Style::default();
        let mut views = 1;
        for option in self.options.split(',').filter(|option| !option.is_empty()) {
            let (key, value) = (option.split_once('='))
                .ok_or_else(|| miette!("`{option}` should be key=value"))?;
            let number = || -> Result<f32> {
                let number = value.parse().into_diagnostic();
                number.wrap_err_with(|| format!("`{option}` needs a number"))
            };
            match key {
                "patience" => style.patience = number()?,
                "caution" => style.caution = number()?,
                "growth" => style.growth = number()?,
                "reach" => style.reach = number()?,
                "cities" => style.cities = number()?,
                "strike" => style.strike = number()?,
                "watch" => style.watch = number()?,
                "views" => {
                    let number = value.parse().into_diagnostic();
                    views = number.wrap_err("`views` needs a whole number")?;
                }
                _ => {
                    return Err(miette!(
                        "`{key}` is not an option of this policy, which takes patience, caution, \
                         growth, reach, cities, strike, watch and views"
                    ));
                }
            }
        }
        Ok((style, views))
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
        for text in ["", "raw:", "raw[watch=1", "hybrid[sims=1]:v1"] {
            text.parse::<Spec>().unwrap_err();
        }
        let unknown: Spec = "standard[sims=1]:v1".parse().unwrap();
        unknown.style().unwrap_err();
        let unknown: Spec = "rollout[watching=1]:v1".parse().unwrap();
        unknown.search(true).unwrap_err();
    }
}
