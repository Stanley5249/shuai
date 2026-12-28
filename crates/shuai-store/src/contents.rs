//! What the store holds, and how two copies of it become one.

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

use miette::{Result, miette};
use serde::{Deserialize, Serialize};

/// An account, or a name that can still be registered.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Account {
    pub username: String,
    /// The credential of a registered account.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_id: Option<String>,
    /// An ID saved before registering, so that a lost answer cannot lose the account.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_user_id: Option<String>,
}

/// Hides the IDs, because logs and test failures print this.
impl fmt::Debug for Account {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Account")
            .field("username", &self.username)
            .field("is_registered", &self.user_id.is_some())
            .field("is_pending", &self.pending_user_id.is_some())
            .finish()
    }
}

impl Account {
    fn any_id(&self) -> Option<&String> {
        self.user_id.as_ref().or(self.pending_user_id.as_ref())
    }
}

/// A default that commands use when an argument is missing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Setting {
    /// The account that plays at generals.io.
    Account,
    /// The bot that plays.
    Bot,
    /// Where the networks run.
    Device,
    /// The room on this computer.
    Room,
}

impl Setting {
    pub const ALL: [Self; 4] = [Self::Account, Self::Bot, Self::Device, Self::Room];

    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Account => "account",
            Self::Bot => "bot",
            Self::Device => "device",
            Self::Room => "room",
        }
    }
}

impl FromStr for Setting {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        (Self::ALL.into_iter())
            .find(|setting| setting.name() == text)
            .ok_or_else(|| format!("the settings are {}", Self::ALL.map(Self::name).join(", ")))
    }
}

/// Everything in a store, as in an export or a snapshot.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Contents {
    pub accounts: Vec<Account>,
    #[serde(default)]
    pub settings: BTreeMap<Setting, String>,
}

impl Contents {
    /// Reads an export.
    ///
    /// # Errors
    /// Returns an error if the text is invalid. It gives only the position, because the message
    /// of Serde quotes the values it rejects, which can be credentials here.
    pub fn parse(text: &str) -> Result<Self> {
        serde_json::from_str(text).map_err(|error| {
            let (line, column) = (error.line(), error.column());
            miette!("the export is invalid at line {line}, column {column}")
        })
    }

    /// Adds what `other` knows. No ID is lost, and the settings already here stay.
    ///
    /// # Errors
    /// Returns an error if an account is malformed, if both know a different ID for one name,
    /// or if two names share an ID.
    pub fn merge(mut self, other: Self) -> Result<Self> {
        for account in self.accounts.iter().chain(&other.accounts) {
            if account.username.trim().is_empty() {
                return Err(miette!("account username cannot be empty"));
            }
            if account.user_id.is_some() && account.pending_user_id.is_some() {
                let name = &account.username;
                return Err(miette!(
                    "{name:?} cannot have both a registered and pending ID"
                ));
            }
            if account.any_id().is_some_and(|id| id.trim().is_empty()) {
                let name = &account.username;
                return Err(miette!("{name:?} has an empty user ID"));
            }
        }
        for new in other.accounts {
            let Some(known) = (self.accounts.iter_mut()).find(|old| old.username == new.username)
            else {
                self.accounts.push(new);
                continue;
            };
            match (known.any_id(), new.any_id()) {
                (Some(old_id), Some(new_id)) if old_id != new_id => {
                    let name = &new.username;
                    return Err(miette!("the two stores have different IDs for {name:?}"));
                }
                // Registered here, or nothing new.
                _ if known.user_id.is_some() || new.any_id().is_none() => {}
                _ => *known = new,
            }
        }
        let mut seen_ids = std::collections::HashSet::new();
        for account in &self.accounts {
            if let Some(id) = account.any_id()
                && !seen_ids.insert(id.as_str())
            {
                let name = &account.username;
                return Err(miette!("{name:?} shares a user ID with another account"));
            }
        }
        for (setting, value) in other.settings {
            self.settings.entry(setting).or_insert(value);
        }
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn account(username: &str, user_id: Option<&str>, pending: Option<&str>) -> Contents {
        Contents {
            accounts: vec![Account {
                username: username.to_owned(),
                user_id: user_id.map(str::to_owned),
                pending_user_id: pending.map(str::to_owned),
            }],
            settings: BTreeMap::new(),
        }
    }

    #[test]
    fn a_merge_keeps_the_most_that_either_side_knows_about_a_name() {
        let name = account("a", None, None);
        let pending = account("a", None, Some("1"));
        let registered = account("a", Some("1"), None);
        for (one, other, expected) in [
            (&name, &name, &name),
            (&name, &pending, &pending),
            (&name, &registered, &registered),
            (&pending, &registered, &registered),
        ] {
            assert_eq!(&one.clone().merge(other.clone()).unwrap(), expected);
            assert_eq!(&other.clone().merge(one.clone()).unwrap(), expected);
        }
    }

    #[test]
    fn a_merge_refuses_a_second_id_for_a_name() {
        let registered = account("a", Some("1"), None);
        for other in [account("a", Some("2"), None), account("a", None, Some("2"))] {
            registered.clone().merge(other).unwrap_err();
        }
    }

    #[test]
    fn a_merge_adds_names_and_only_missing_settings() {
        let settings = |pairs: &[(Setting, &str)]| Contents {
            accounts: Vec::new(),
            settings: (pairs.iter())
                .map(|&(setting, value)| (setting, value.to_owned()))
                .collect(),
        };
        let here = settings(&[(Setting::Bot, "here")]);
        let there = settings(&[(Setting::Bot, "there"), (Setting::Room, "there")]);
        let expected = settings(&[(Setting::Bot, "here"), (Setting::Room, "there")]);
        assert_eq!(here.merge(there).unwrap(), expected);

        let both = account("a", None, None).merge(account("b", None, None));
        assert_eq!(both.unwrap().accounts.len(), 2);
    }

    #[test]
    fn nothing_prints_an_id() {
        let error = Contents::parse(r#"{"accounts": ["a-secret"]}"#).unwrap_err();
        assert!(!format!("{error:?}").contains("a-secret"));
        let debug = format!("{:?}", account("a", Some("a-secret"), Some("a-secret")));
        assert!(!debug.contains("a-secret"));
    }

    #[test]
    fn a_merge_rejects_malformed_or_shared_accounts_without_printing_ids() {
        account(" ", None, None)
            .merge(Contents::default())
            .unwrap_err();
        let both = account("a", Some("secret-1"), Some("secret-2"))
            .merge(Contents::default())
            .unwrap_err();
        assert!(!format!("{both:?}").contains("secret-"));
        account("a", Some(""), None)
            .merge(Contents::default())
            .unwrap_err();
        let dup = account("a", Some("shared-secret"), None)
            .merge(account("b", Some("shared-secret"), None))
            .unwrap_err();
        assert!(!format!("{dup:?}").contains("shared-secret"));
    }
}
