//! Offers the archived models to the page, which seats them as bots.

use miette::{IntoDiagnostic, Result, miette};
use shuai::prelude::*;
use shuai_server::{Bots, Seat};
use shuai_store::Setting;
use tokio::runtime::Handle;
use tokio::task::spawn_blocking;
use tokio_util::sync::CancellationToken;

use crate::bot::Player;
use crate::device::{Compute, ComputeArgs};
use crate::play;
use crate::spec::Spec;

/// Lists the bots that a person can choose, from the first one. Without it, the default bot leads,
/// and there is nothing to choose if nobody set one.
pub async fn offer(first: Option<Spec>, compute: ComputeArgs) -> Result<Option<Bots>> {
    let first = match (first, play::setting(Setting::Bot).await?) {
        (Some(spec), _) => spec,
        (None, Some(text)) => text.parse().map_err(|error| miette!("{error}"))?,
        (None, None) => return Ok(None),
    };
    first.validate_options()?;
    first.model()?;
    let models = shuai_store::research::names(&shuai_store::directory()?)?;
    let mut specs = vec![first.clone()];
    // The names with a slash are snapshots of a training run.
    for (model, _) in models.iter().filter(|(name, _)| !name.contains('/')) {
        let spec = first.with_model(model);
        if specs.iter().all(|it| it.username() != spec.username()) {
            specs.push(spec);
        }
    }
    let compute = play::compute(compute).await?;
    Ok(Some(Bots {
        names: specs.iter().map(Spec::username).collect(),
        play: Box::new(move |seat| {
            let spec = specs.iter().find(|spec| spec.username() == seat.bot);
            let spec = spec.cloned();
            Box::pin(async move {
                let spec = spec.ok_or("the bot is not on the list")?;
                let shutdown = CancellationToken::new();
                // The server drops this work to free the seat, which lets the bot leave properly.
                let _guard = shutdown.clone().drop_guard();
                let runtime = Handle::current();
                let sitting =
                    spawn_blocking(move || runtime.block_on(sit(spec, compute, seat, shutdown)));
                let ending = sitting.await.map_err(|error| error.to_string())?;
                ending.map_err(|error| error.to_string())
            })
        }),
    }))
}

/// Plays in one seat until shutdown.
async fn sit(spec: Spec, compute: Compute, seat: Seat, shutdown: CancellationToken) -> Result<()> {
    let players = Player::load(&[spec], compute, 1, true)?;
    let [player] = &players[..] else {
        return Err(miette!("one bot was loaded for one seat"));
    };
    let session = Session::connect(
        seat.url.parse().into_diagnostic()?,
        seat.user,
        QueueMode::Custom(seat.room),
        shutdown,
    );
    play::enter(player, session, None).await
}
