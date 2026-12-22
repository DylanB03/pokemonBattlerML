export interface RosterMon {
  slot: number;
  species: string;
  hp: number;
  fainted: boolean;
  active: boolean;
  status: string;
  terastallized: boolean;
  tera_type: string;
  item: string;
  ability: string;
  known_moves: string[];
  item_revealed?: boolean;
  ability_revealed?: boolean;
  tera_revealed?: boolean;
}

export interface PolicyCard {
  action_id: number;
  label: string;
  family: "move" | "switch" | "tera";
  prob: number;
  q_win_prob: number;
  chosen: boolean;
}

export interface BeliefField {
  predicted: string;
  prob: number;
  confirmed: boolean;
}

export interface OpponentBelief {
  slot: number;
  species: string;
  active: boolean;
  fainted: boolean;
  hp: number;
  ability: BeliefField;
  item: BeliefField;
  tera: BeliefField;
  moves: { name: string; prob: number }[];
  known_moves: string[];
}

export interface Callout {
  badge: string;
  text: string;
  tone: "purple" | "rose" | "cyan";
}

export interface TelemetryStep {
  step_index: number;
  showdown_turn: number;
  forced_switch: boolean;
  order: string;
  chosen_action_id: number;
  chosen_label: string;
  chosen_family: "move" | "switch" | "tera";
  latency_ms: number;
  entropy: number;
  player_active: string;
  opponent_active: string;
  player_alive: number;
  opponent_alive: number;
  player_roster: RosterMon[];
  opponent_roster: RosterMon[];
  policy_cards: PolicyCard[];
  family_probs: [number, number, number];
  v_win_prob: number;
  v_gammas: number[];
  v_bins_short: number[];
  v_bins_long: number[];
  spatial_attn_matrix: number[][];
  spatial_entity_attn_norm: number[];
  spatial_entity_attn_raw: number[];
  temporal_attn_mean: number[];
  temporal_attn_peak: number[];
  temporal_top_heads: { head: number; step: number; weight: number }[];
  layer_activations: number[][];
  layer_energies: number[];
  opponent_beliefs: OpponentBelief[];
  callout?: Callout;
}

export interface TelemetryData {
  schema: string;
  battle_id: string;
  checkpoint: string;
  model_params: number;
  spatial_layers: number;
  temporal_layers: number;
  gammas: number[];
  num_value_bins: number;
  num_steps: number;
  max_turn: number;
  parity: {
    action_mismatches: number;
    max_v_diff: number;
    max_p_diff: number;
  };
  turn_0_preview: {
    chosen_slot: number;
    slots: { slot: number; species: string; prob: number }[];
  };
  win_prob_curve: { step: number; turn: number; v: number }[];
  steps: TelemetryStep[];
}

export interface SyncStep {
  step_index: number;
  showdown_turn: number;
  forced_switch: boolean;
  raw_ms: number;
  video_ms: number;
}

export interface SyncManifest {
  schema: string;
  battle_id: string;
  player_side: string;
  video_file: string;
  raw_battle_ms: number;
  speed_factor: number;
  sped_duration_ms: number;
  mp4_duration_ms?: number;
  fps: number;
  steps: SyncStep[];
}

export interface StatsData {
  schema: string;
  model_name: string;
  architecture: string;
  checkpoint: string;
  benchmark_label: string;
  games_played: number;
  wins: number;
  losses: number;
  win_rate: number;
  wilson_95: [number, number];
  median_latency_ms: number;
  p95_latency_ms: number;
  non_forced_switch_rate: number;
  tera_battle_rate: number;
  fallbacks: number;
  training_turns: number;
  training_trajectories: number;
  val_action_accuracy: number;
  val_value_accuracy: number;
  val_value_brier: number;
  val_preview_top1: number;
  belief_ability_top1: number;
  belief_item_top1: number;
  belief_move_top4_recall: number;
  belief_tera_top1: number;
  parameter_count: number;
  zero_llm: boolean;
  match_subtitle?: string;
  games_caption?: string;
  header_detail?: string;
  footer_left?: string;
  footer_right?: string;
  elo_summary?: {
    start: number;
    end: number;
    peak: number;
    mean: number;
    peak_opponent: number;
  };
}
