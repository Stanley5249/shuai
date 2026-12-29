//! What a player of a running game sees.

use std::cell::RefCell;
use std::sync::Arc;

use fastrand::Rng;
use shuai_net::{Frame, ObservationSchema, Observer, PASS};
use shuai_sim::prelude::*;

/// One player of a running game, as the network sees it.
#[derive(Clone)]
pub struct Seat {
    pub player: usize,
    valid_slots: Arc<[u16]>,
    pub observer: Observer,
    pub first_contact: Option<u32>,
    pub first_sighting: Option<u32>,
}

impl Seat {
    /// Takes a seat in a game for two, on a board that is turned at random.
    ///
    /// # Panics
    /// Panics if the board is larger than 24x24.
    pub fn new(game: &Game, player: usize, rng: &mut Rng) -> Self {
        Self::from_view(&game.view(player, false), rng).expect("a player sees the own general")
    }

    /// Takes a seat from its first view.
    ///
    /// Returns `None` if the game is not for two on a board of at most 24x24 tiles.
    ///
    /// # Panics
    /// Panics if a slot does not fit its type, which no 24x24 board has.
    pub fn from_view(view: &View, rng: &mut Rng) -> Option<Self> {
        let frame = Frame::new(view.grid)?;
        if !frame.is_fast_board() {
            return None;
        }
        let frame = Frame::random(frame.grid(), rng);
        let observer = Observer::new(view, frame)?;
        let valid_slots = (0..view.grid.size())
            .map(|tile| u16::try_from(observer.frame().slot(tile)).expect("slots are few"))
            .collect();
        let mut seat = Self {
            valid_slots,
            player: view.player,
            observer,
            first_contact: None,
            first_sighting: None,
        };
        seat.observe(view);
        Some(seat)
    }

    /// Sets the [`ObservationSchema`] used when encoding this seat's observer.
    #[must_use]
    pub fn with_schema(mut self, schema: ObservationSchema) -> Self {
        self.observer = self.observer.with_schema(schema);
        self
    }

    /// Overrides the minimum assumed distance between generals for fog priors.
    #[must_use]
    pub fn with_min_general_distance(mut self, min_dist: Option<usize>) -> Self {
        self.observer = self.observer.with_min_general_distance(min_dist);
        self
    }

    /// Clones this seat with a different coordinate [`Frame`] for multi-view evaluation.
    ///
    /// # Panics
    /// Panics if `frame.grid()` differs from the observer's grid or has slots exceeding `u16::MAX`.
    #[must_use]
    pub fn reframed(&self, frame: Frame) -> Self {
        let valid_slots = (0..frame.grid().size())
            .map(|tile| u16::try_from(frame.slot(tile)).expect("slots are few"))
            .collect();
        Self {
            player: self.player,
            valid_slots,
            observer: self.observer.with_frame(frame),
            first_contact: self.first_contact,
            first_sighting: self.first_sighting,
        }
    }

    /// Takes the other seat with a guess of what its player knows.
    #[must_use]
    pub fn opposite(&self, observer: Observer) -> Self {
        Self {
            player: 1 - self.player,
            valid_slots: Arc::clone(&self.valid_slots),
            observer,
            first_contact: None,
            first_sighting: None,
        }
    }

    /// Takes in the current turn of a simulated game.
    pub fn update(&mut self, game: &Game) {
        thread_local! {
            static VIEW: RefCell<View> = const {
                RefCell::new(View {
                    player: 0,
                    grid: Grid { width: 0, height: 0 },
                    turn: 0,
                    armies: Vec::new(),
                    terrain: Vec::new(),
                    cities: Vec::new(),
                    generals: Vec::new(),
                    scores: Vec::new(),
                    attack_index: 0,
                })
            };
        }
        VIEW.with_borrow_mut(|view| {
            game.view_into(self.player, false, view);
            self.watch(view);
        });
    }

    /// Takes in the view of a later turn.
    pub fn watch(&mut self, view: &View) {
        self.observer.update(view);
        self.observe(view);
    }

    fn observe(&mut self, view: &View) {
        if self.first_contact.is_none()
            && view
                .terrain
                .contains(&Terrain::Player(u8::from(self.player == 0)))
        {
            self.first_contact = Some(view.turn);
        }
        if self.first_sighting.is_none() && self.observer.enemy_home().is_some() {
            self.first_sighting = Some(view.turn);
        }
    }

    /// Returns the actions that the rules allow, with the pass at the end.
    #[must_use]
    pub fn actions(&self) -> Vec<u16> {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "24x24x8 actions fit 16 bits"
        )]
        const LAST: u16 = PASS as u16;
        let mut actions = self.observer.actions();
        actions.push(LAST);
        actions
    }

    /// Returns the slot in the network's answer of each tile.
    #[must_use]
    pub fn valid_slots(&self) -> &Arc<[u16]> {
        &self.valid_slots
    }
}
