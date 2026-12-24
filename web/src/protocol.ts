// The part of the generals.io protocol that the local server and this client use.
// Names on the wire stay as the real server sends them.

export const SPECTATOR_TEAM = 17;
export const SPECTATOR_INDEX = -100;

export type Options = { game_speed?: number | null };

export type QueueUpdate = {
  isForcing: boolean;
  lobbyIndex: number;
  numForce: number[];
  numPlayers: number;
  options: Options;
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
  teams: number[] | null;
  game_type: string;
  options: Options;
};

export type Score = {
  i: number;
  color: number;
  total: number;
  tiles: number;
  dead: boolean;
  has_kill: boolean;
  neutralize_in?: number;
};

export type GameUpdate = {
  turn: number;
  attackIndex: number;
  generals: number[];
  map_diff: number[];
  cities_diff: number[];
  deserts_diff: number[];
  scores: Score[];
  rawVisible?: number[];
};

export type ChatMessage = {
  text: string;
  username?: string;
  playerColor?: number;
  turn?: number;
};

export type GameLost = { surrender: true } | { killer?: number };

export type ServerEvents = {
  chat_message: (room: string, message: ChatMessage) => void;
  disable_rematch: () => void;
  error_set_username: (error: string) => void;
  game_lost: (reason: GameLost) => void;
  game_over: () => void;
  game_start: (start: GameStart) => void;
  game_update: (update: GameUpdate) => void;
  game_won: () => void;
  gio_error: (message: string) => void;
  pre_game_start: () => void;
  queue_update: (update: QueueUpdate) => void;
  rematch_update: (votes: number, voted: boolean) => void;
};

export type ClientEvents = {
  attack: (start: number, end: number, half: boolean, index: number) => void;
  cancel: () => void;
  chat_message: (room: string, text: string, prefix?: string) => void;
  clear_moves: () => void;
  get_username: (userId: string, reply: (username: string | null) => void) => void;
  join_1v1: (userId: string) => void;
  join_private: (room: string, userId: string) => void;
  leave_game: () => void;
  rematch: (wanted: boolean) => void;
  set_custom_options: (room: string, options: Options, reply?: () => void) => void;
  set_custom_team: (room: string, team: number) => void;
  set_force_start: (room: string, wanted: boolean) => void;
  set_username: (userId: string, username: string) => void;
  surrender: () => void;
  undo_move: () => void;
  // The real server has no bots to invite, so these names are ours.
  shuai_add_bot: (room: string, bot: string) => void;
  shuai_remove_bot: (room: string) => void;
};

/** A replay as the local server unpacks it. */
export type ReplayGame = {
  id: string;
  usernames: string[];
  teams: number[];
  speed: number;
  updates: GameUpdate[];
};

export type ReplaySummary = { file: string; turns: number; ranking: string[]; saved: number };
