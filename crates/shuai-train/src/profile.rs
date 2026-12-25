//! Opt-in direct wall-clock and per-table phase profiling for `shuai-train`.
//!
//! Enabled only when `SHUAI_PROFILE=1` is set in the environment.

use std::time::Instant;

#[derive(Default, Clone, Copy)]
pub struct TableTiming {
    pub total_ns: u64,
    pub opening_ns: u64,
    pub thoughts_ns: u64,
    pub rank_ns: u64,
    pub tick_update_ns: u64,
    pub table_new_ns: u64,
    pub opening_calls: u32,
    pub search_calls: u32,
    pub table_new_calls: u32,
}

#[derive(Default)]
struct Series {
    samples: Vec<u64>,
}

impl Series {
    fn push(&mut self, ns: u64) {
        self.samples.push(ns);
    }

    fn sum_ms(&self) -> f64 {
        self.samples.iter().copied().sum::<u64>() as f64 / 1e6
    }

    fn summary(&self) -> (f64, f64, f64, f64, f64) {
        if self.samples.is_empty() {
            return (0.0, 0.0, 0.0, 0.0, 0.0);
        }
        let mut sorted = self.samples.clone();
        sorted.sort_unstable();
        let sum = self.sum_ms();
        let n = sorted.len();
        let mean = sum / n as f64;
        let p50 = sorted[n / 2] as f64 / 1e6;
        let p95 = sorted[(n - 1) * 95 / 100] as f64 / 1e6;
        let max = sorted[n - 1] as f64 / 1e6;
        (sum, mean, p50, p95, max)
    }
}

pub struct RoundProfile {
    pub enabled: bool,
    turn_total: Series,
    turn_encode: Series,
    turn_ipc_answer: Series,
    turn_decide_step: Series,
    turn_bookkeeping: Series,
    turn_max_table: Series,
    turn_max_rank: Series,
    turn_max_table_new: Series,
    cpu_decide_total_ns: u128,
    cpu_opening_ns: u128,
    cpu_thoughts_ns: u128,
    cpu_rank_ns: u128,
    cpu_tick_update_ns: u128,
    cpu_table_new_ns: u128,
    opening_calls: u64,
    search_calls: u64,
    table_new_calls: u64,
    learn_total: Series,
    learn_read_advance: Series,
    learn_ipc_learn: Series,
    learn_grade: Series,
    learn_ipc_step: Series,
}

impl RoundProfile {
    pub fn from_env() -> Self {
        let enabled = matches!(
            std::env::var("SHUAI_PROFILE").as_deref(),
            Ok("1" | "true" | "TRUE")
        );
        Self {
            enabled,
            turn_total: Series::default(),
            turn_encode: Series::default(),
            turn_ipc_answer: Series::default(),
            turn_decide_step: Series::default(),
            turn_bookkeeping: Series::default(),
            turn_max_table: Series::default(),
            turn_max_rank: Series::default(),
            turn_max_table_new: Series::default(),
            cpu_decide_total_ns: 0,
            cpu_opening_ns: 0,
            cpu_thoughts_ns: 0,
            cpu_rank_ns: 0,
            cpu_tick_update_ns: 0,
            cpu_table_new_ns: 0,
            opening_calls: 0,
            search_calls: 0,
            table_new_calls: 0,
            learn_total: Series::default(),
            learn_read_advance: Series::default(),
            learn_ipc_learn: Series::default(),
            learn_grade: Series::default(),
            learn_ipc_step: Series::default(),
        }
    }

    pub fn now(&self) -> Option<Instant> {
        self.enabled.then(Instant::now)
    }

    pub fn elapsed_ns(start: Option<Instant>) -> u64 {
        start.map_or(0, |t| {
            u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX)
        })
    }

    pub fn record_turn(
        &mut self,
        total_ns: u64,
        encode_ns: u64,
        ipc_answer_ns: u64,
        decide_step_ns: u64,
        bookkeeping_ns: u64,
        tables: &[TableTiming],
    ) {
        if !self.enabled {
            return;
        }
        self.turn_total.push(total_ns);
        self.turn_encode.push(encode_ns);
        self.turn_ipc_answer.push(ipc_answer_ns);
        self.turn_decide_step.push(decide_step_ns);
        self.turn_bookkeeping.push(bookkeeping_ns);

        let mut max_table = 0_u64;
        let mut max_rank = 0_u64;
        let mut max_new = 0_u64;
        for t in tables {
            max_table = max_table.max(t.total_ns);
            max_rank = max_rank.max(t.rank_ns);
            max_new = max_new.max(t.table_new_ns);
            self.cpu_decide_total_ns += u128::from(t.total_ns);
            self.cpu_opening_ns += u128::from(t.opening_ns);
            self.cpu_thoughts_ns += u128::from(t.thoughts_ns);
            self.cpu_rank_ns += u128::from(t.rank_ns);
            self.cpu_tick_update_ns += u128::from(t.tick_update_ns);
            self.cpu_table_new_ns += u128::from(t.table_new_ns);
            self.opening_calls += u64::from(t.opening_calls);
            self.search_calls += u64::from(t.search_calls);
            self.table_new_calls += u64::from(t.table_new_calls);
        }
        self.turn_max_table.push(max_table);
        self.turn_max_rank.push(max_rank);
        self.turn_max_table_new.push(max_new);
    }

    pub fn record_batch(
        &mut self,
        total_ns: u64,
        read_advance_ns: u64,
        ipc_learn_ns: u64,
        grade_ns: u64,
        ipc_step_ns: u64,
    ) {
        if !self.enabled {
            return;
        }
        self.learn_total.push(total_ns);
        self.learn_read_advance.push(read_advance_ns);
        self.learn_ipc_learn.push(ipc_learn_ns);
        self.learn_grade.push(grade_ns);
        self.learn_ipc_step.push(ipc_step_ns);
    }

    pub fn print(&self, round: usize) {
        if !self.enabled {
            return;
        }
        let print_row = |label: &str, series: &Series| {
            let (sum, mean, p50, p95, max) = series.summary();
            eprintln!(
                "  {label:<20} sum={sum:7.1}ms  mean={mean:6.2}ms  p50={p50:6.2}ms  p95={p95:6.2}ms  max={max:6.2}ms"
            );
        };
        let play_sum = self.turn_total.sum_ms();
        let play_parts = self.turn_encode.sum_ms()
            + self.turn_ipc_answer.sum_ms()
            + self.turn_decide_step.sum_ms()
            + self.turn_bookkeeping.sum_ms();
        eprintln!(
            "[profile round {round}] played ({} turns, residual={:.2}ms):",
            self.turn_total.samples.len(),
            play_sum - play_parts
        );
        print_row("play_total", &self.turn_total);
        print_row("encode", &self.turn_encode);
        print_row("ipc_answer", &self.turn_ipc_answer);
        print_row("decide_step", &self.turn_decide_step);
        print_row("bookkeeping", &self.turn_bookkeeping);
        print_row("max_table_wall", &self.turn_max_table);
        print_row("max_table_rank", &self.turn_max_rank);
        print_row("max_table_new", &self.turn_max_table_new);

        let cpu_tot = self.cpu_decide_total_ns as f64 / 1e6;
        let pct = |ns: u128| {
            if self.cpu_decide_total_ns == 0 {
                0.0
            } else {
                100.0 * ns as f64 / self.cpu_decide_total_ns as f64
            }
        };
        eprintln!(
            "  decide_cpu_sum={cpu_tot:.1}ms: opening={:.1}ms({:.1}%) thoughts={:.1}ms({:.1}%) rank={:.1}ms({:.1}%) tick_upd={:.1}ms({:.1}%) table_new={:.1}ms({:.1}%) | calls: opening={} search={} new={}",
            self.cpu_opening_ns as f64 / 1e6,
            pct(self.cpu_opening_ns),
            self.cpu_thoughts_ns as f64 / 1e6,
            pct(self.cpu_thoughts_ns),
            self.cpu_rank_ns as f64 / 1e6,
            pct(self.cpu_rank_ns),
            self.cpu_tick_update_ns as f64 / 1e6,
            pct(self.cpu_tick_update_ns),
            self.cpu_table_new_ns as f64 / 1e6,
            pct(self.cpu_table_new_ns),
            self.opening_calls,
            self.search_calls,
            self.table_new_calls,
        );

        if !self.learn_total.samples.is_empty() {
            let learn_sum = self.learn_total.sum_ms();
            let learn_parts = self.learn_read_advance.sum_ms()
                + self.learn_ipc_learn.sum_ms()
                + self.learn_grade.sum_ms()
                + self.learn_ipc_step.sum_ms();
            eprintln!(
                "[profile round {round}] learned ({} batches, residual={:.2}ms):",
                self.learn_total.samples.len(),
                learn_sum - learn_parts
            );
            print_row("learn_total", &self.learn_total);
            print_row("read_advance", &self.learn_read_advance);
            print_row("ipc_learn", &self.learn_ipc_learn);
            print_row("grade", &self.learn_grade);
            print_row("ipc_step", &self.learn_ipc_step);
        }
    }
}
