//! The defaults that commands use when an argument is missing.

use miette::{Result, miette};
use shuai_store::{Setting, Store};

use crate::device::Device;
use crate::runs;
use crate::spec::Spec;

pub async fn get(setting: Setting) -> Result<Option<String>> {
    Store::open().await?.setting(setting).await
}

/// Returns the device of the settings, or the processor.
pub async fn device() -> Result<Device> {
    let name = get(Setting::Device).await?;
    name.map_or(Ok(Device::DEFAULT), |name| Device::parse(&name))
}

/// Prints one setting, or all of them.
pub async fn show(setting: Option<Setting>) -> Result<()> {
    let settings = Store::open().await?.contents().await?.settings;
    for known in Setting::ALL {
        if setting.is_none_or(|setting| setting == known) {
            let value = settings.get(&known).map_or("(not set)", String::as_str);
            println!("{}: {value}", known.name());
        }
    }
    Ok(())
}

/// Saves a setting that the commands can use.
pub async fn change(setting: Setting, value: &str) -> Result<()> {
    if setting == Setting::Bot {
        let bot: Spec = value.parse().map_err(|error| miette!("{error}"))?;
        bot.validate_options()?;
        runs::inputs(&[bot], Device::DEFAULT)?;
    }
    if setting == Setting::Device {
        Device::parse(value)?;
    }
    Store::open().await?.set(setting, value).await
}
