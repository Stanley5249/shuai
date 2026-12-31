//! Writes the records of a run on another thread.

use std::fs;
use std::sync::mpsc::{SyncSender, sync_channel};
use std::thread::JoinHandle;

use parquet_derive::ParquetRecordWriter;

use super::batches::Coverage;
use crate::recording::{GameRecord, Recorder, Round};

#[derive(ParquetRecordWriter)]
pub(super) struct PpoUpdate {
    pub(super) run_id: String,
    pub(super) attempt_id: usize,
    pub(super) round_id: usize,
    pub(super) optimizer_step: usize,
    pub(super) epoch: usize,
    pub(super) learning_rate: f32,
    pub(super) gradient_norm: f32,
    pub(super) grad_clip: f32,
    pub(super) samples: f32,
    pub(super) policy_loss: f32,
    pub(super) entropy: f32,
    pub(super) uniform_entropy: f32,
    pub(super) kl: f32,
    pub(super) ratio_outside_clip: f32,
    pub(super) value_mse: f32,
    pub(super) win_mse: f32,
    pub(super) hidden_samples: usize,
    pub(super) policy_logit_span: f32,
    pub(super) policy_grad_rms: f32,
    pub(super) hidden_nll_sum: f32,
    pub(super) critic_only: bool,
    pub(super) learn_ms: f32,
    pub(super) grade_ms: f32,
    pub(super) step_ms: f32,
}

pub(super) enum RecordJob {
    Metrics(serde_json::Value),
    Gradients {
        round: usize,
        step: usize,
        rows: Vec<crate::device::MatrixGradient>,
        line: serde_json::Value,
    },
    Publish {
        round: Round,
        batches: Vec<PpoUpdate>,
        coverage: Vec<Coverage>,
        games: Vec<GameRecord>,
        line: serde_json::Value,
    },
    Flush(SyncSender<()>),
}

pub(super) struct BackgroundRecorder {
    pub(super) run_id: String,
    pub(super) attempt_id: usize,
    sender: Option<SyncSender<RecordJob>>,
    handle: Option<JoinHandle<()>>,
}

impl BackgroundRecorder {
    pub(super) fn start(mut recorder: Recorder) -> Self {
        let run_id = recorder.run_id.clone();
        let attempt_id = recorder.attempt_id;
        let (sender, receiver) = sync_channel::<RecordJob>(8);
        let handle = std::thread::spawn(move || {
            let mut active = true;
            let pending = recorder.pending_metrics();
            let mut events = Vec::new();
            let append = |events: &mut Vec<String>, line: &serde_json::Value| {
                use std::io::Write;
                let text = line.to_string();
                if let Err(error) = fs::File::options()
                    .append(true)
                    .create(true)
                    .open(&pending)
                    .and_then(|mut file| writeln!(file, "{text}"))
                {
                    eprintln!("could not journal metrics: {error}");
                }
                events.push(text);
            };
            for job in receiver {
                match job {
                    RecordJob::Metrics(line) => {
                        if active {
                            append(&mut events, &line);
                        }
                    }
                    RecordJob::Gradients {
                        round,
                        step,
                        rows,
                        line,
                    } => {
                        if active {
                            append(&mut events, &line);
                            recorder.record_gradients(round, step, rows);
                        }
                    }
                    RecordJob::Publish {
                        round,
                        batches,
                        coverage,
                        games,
                        line,
                    } => {
                        if active {
                            append(&mut events, &line);
                            if let Err(error) = recorder.publish_round(
                                &round,
                                &batches,
                                &coverage,
                                games,
                                std::mem::take(&mut events),
                            ) {
                                eprintln!("recording stopped at round {}: {error}", round.id);
                                active = false;
                            } else if let Err(error) = fs::remove_file(&pending) {
                                eprintln!("could not clear published metrics: {error}");
                            }
                        }
                    }
                    RecordJob::Flush(done) => {
                        let _ = done.send(());
                    }
                }
            }
        });
        Self {
            run_id,
            attempt_id,
            sender: Some(sender),
            handle: Some(handle),
        }
    }

    pub(super) fn send(&self, job: RecordJob) {
        if let Some(sender) = &self.sender {
            let _ = sender.send(job);
        }
    }

    pub(super) fn flush(&self) {
        if let Some(sender) = &self.sender {
            let (tx, rx) = sync_channel(1);
            if sender.send(RecordJob::Flush(tx)).is_ok() {
                let _ = rx.recv();
            }
        }
    }
}

impl Drop for BackgroundRecorder {
    fn drop(&mut self) {
        self.sender = None;
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}
