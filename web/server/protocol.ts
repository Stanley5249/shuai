// The part of the generals.io protocol that a bot needs to play in a private room.
// Names on the wire stay as the real server sends them.

import type { GameUpdate } from "../src/sim.ts";

export type QueueUpdate = {
  isForcing: boolean;
  lobbyIndex: number;
  numForce: number[];
  numPlayers: number;
  options: object;
  owner: number;
  playerColors: number[];
  playerIndices: number[];
  teams: number[];
  usernames: string[];
};

export type GameStart = {
  playerIndex: number;
  playerColors: number[];
  replay_id: string;
  chat_room: string;
  usernames: string[];
  teams: number[];
  game_type: string;
  options: object;
};

export type ServerEvents = {
  error_set_username: (error: string) => void;
  game_lost: (reason: { surrender: true } | { killer?: number }) => void;
  game_over: () => void;
  game_start: (start: GameStart) => void;
  game_update: (update: GameUpdate) => void;
  game_won: (stars: null, rank: null) => void;
  pre_game_start: () => void;
  queue_update: (update: QueueUpdate) => void;
};

export type ClientEvents = {
  attack: (start: number, end: number, half: boolean, index: number) => void;
  clear_moves: () => void;
  get_username: (userId: string, reply: (username: string) => void) => void;
  join_private: (room: string, userId: string) => void;
  leave_game: () => void;
  set_force_start: (room: string, wanted: boolean) => void;
  set_username: (userId: string, username: string) => void;
  surrender: () => void;
  undo_move: () => void;
};
