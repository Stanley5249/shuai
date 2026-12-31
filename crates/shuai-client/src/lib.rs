//! Generals.io Socket.IO client schema.
//!
//! Models client-visible application events with `sioc` payload derives.
//! Payload fields are positional arguments, or the keys of one object argument
//! in a type marked `#[sioc(object)]`. Source evidence and unresolved variants are maintained in
//! the repository under `docs/protocol/`.

pub mod client;
pub mod constants;
pub mod prelude;
pub mod server;

#[cfg(test)]
mod protocol_tests;
