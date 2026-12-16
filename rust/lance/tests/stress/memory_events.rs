// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Lance's memory events: a log of them in each process of a seed, and a check
//! of each observed operation against what happened, in the scenarios that add it.
//! Taking it out of the harness takes this module, its line in `main.rs`, and
//! what names it in the scenarios: their `use` of it, its entries in `checks()`
//! and the line of its self-test.

use std::fmt::{self, Write as _};
use std::fs::{self, File};
use std::io::Write as _;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use lance_core::utils::tracing::TRACE_MEMORY;
use tracing::field::{Field, Visit};
use tracing::{Event, Subscriber};
use tracing_subscriber::Registry;
use tracing_subscriber::filter::filter_fn;
use tracing_subscriber::layer::{Context, Layer, SubscriberExt};

use crate::engine::ops::{IndexKind, Op, Outcome};
use crate::engine::run::Run;
use crate::engine::steps::{Step, StepCheck};
use crate::engine::{Failure, fail};
use crate::harness::{CALLS_LOG, STEPS_LOG, field};
use crate::incidents::{Area, CancelWhen, Incident, IncidentState, Method};
use crate::scenario::{SelfTest, nothing_more};

const MEMORY_LOG: &str = "memory.log";
/// Read once, when a process first needs it, so a child gets it from the start.
const OBSERVE_VARIABLE: &str = "LANCE_MEMORY_OBSERVE";

/// An index build reports no memory events, though it must.
pub const SELF_TEST: SelfTest = SelfTest {
    name: "memory_events",
    expected: &["memory_events"],
    reason: None,
    verify: nothing_more,
};

/// After a kill, the successful retry lost its commit-stage completion.
pub const MISSING_COMMIT: SelfTest = SelfTest {
    name: "memory_commit",
    expected: &["memory_events"],
    reason: Some("1.retry: delete did not report a completed commit stage"),
    verify: |report| assert!(report.journal.contains("outcome=killed")),
};

pub const CHECK: &dyn StepCheck = &MemoryEvents;

struct MemoryEvents;

impl StepCheck for MemoryEvents {
    fn child_env(&self, self_test: Option<&SelfTest>) -> Vec<(&'static str, Option<String>)> {
        // Its own self-test turns the events off, whatever the environment says.
        let observe = (self_test != Some(&SELF_TEST)).then(|| "1".to_string());
        vec![(OBSERVE_VARIABLE, observe)]
    }

    fn prepare(&self, steps: &mut [Step], self_test: Option<&SelfTest>) {
        // The ids of later steps stay free, so this cannot clash with them.
        if self_test == Some(&SELF_TEST) {
            steps[0].op = Op::CreateIndex(IndexKind::BTree);
        } else if self_test == Some(&MISSING_COMMIT) {
            steps[0].op = Op::Delete { lo: 0, hi: 1 };
            steps[0].incident = Some(Incident::CancelCall {
                method: Method::Put,
                area: Area::Manifests,
                nth: 1,
                when: CancelWhen::Before,
            });
        }
    }

    fn logs(&self) -> &'static [&'static str] {
        &[MEMORY_LOG]
    }

    fn start(
        &self,
        dir: &Path,
        started: Instant,
        generation: u64,
        state: Arc<IncidentState>,
    ) -> Result<(), String> {
        log_memory_events(&dir.join(MEMORY_LOG), started, generation, state)
    }

    fn after_attempt(
        &self,
        run: &Run,
        n: usize,
        step: &Step,
        outcome: &Outcome,
        versions_added: u64,
    ) -> Result<(), Failure> {
        check_memory_events(run, n, step, outcome, versions_added)
    }
}

/// One line of `memory.log`: the fields of an event as `name=value`.
struct EventLine(String);

impl Visit for EventLine {
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        write!(self.0, " {}={value:?}", field.name()).unwrap();
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        write!(self.0, " {}={value}", field.name()).unwrap();
    }
}

/// Lance's memory events, with what this process was doing. Each goes out in a
/// single write and stays in the page cache, so a SIGKILL cannot take it back:
/// the last line of a dead process says where it stood.
struct MemoryLog {
    file: Mutex<File>,
    started: Instant,
    generation: u64,
    state: Arc<IncidentState>,
}

impl<S: Subscriber> Layer<S> for MemoryLog {
    fn on_event(&self, event: &Event<'_>, _context: Context<'_, S>) {
        let mut line = EventLine(format!(
            "t={} generation={} phase={}",
            self.started.elapsed().as_millis(),
            self.generation,
            self.state.phase()
        ));
        event.record(&mut line);
        // A SIGKILL can tear a write at a page boundary; `end=1` tells a whole line.
        line.0.push_str(" end=1\n");
        self.file
            .lock()
            .unwrap()
            .write_all(line.0.as_bytes())
            .expect("write the memory log");
    }
}

fn log_memory_events(
    path: &Path,
    started: Instant,
    generation: u64,
    state: Arc<IncidentState>,
) -> Result<(), String> {
    let mut file = File::options()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|error| format!("cannot open {path:?}: {error}"))?;
    // A kill may have torn the last line. Never let it absorb the first
    // complete event of this generation, including its phase and id.
    if generation > 1 {
        writeln!(file)
            .map_err(|error| format!("cannot separate generations in {path:?}: {error}"))?;
    }
    let layer = MemoryLog {
        file: Mutex::new(file),
        started,
        generation,
        state,
    }
    .with_filter(filter_fn(|metadata| metadata.target() == TRACE_MEMORY));
    tracing::subscriber::set_global_default(Registry::default().with(layer))
        .map_err(|error| format!("cannot install the memory log: {error}"))
}

/// A step runs one observed operation. Maintenance can nest index builders
/// and writes, but all their stages belong to the outer operation.
fn check_memory_events(
    run: &Run,
    n: usize,
    step: &Step,
    outcome: &Outcome,
    versions_added: u64,
) -> Result<(), Failure> {
    let operation = match step.op {
        Op::CreateIndex(_) => "create_index",
        Op::Append { .. } => "write",
        Op::Delete { .. } => "delete",
        Op::MergeInsert { .. } => "merge_insert",
        Op::OptimizeIndices => "optimize_indices",
        Op::Compact => "compaction",
        Op::Scan | Op::Cleanup { .. } => return Ok(()),
    };
    let phase = run.state.phase();
    let wrong = |detail: String| Err(fail("memory_events", n, format_args!("{phase}: {detail}")));
    let in_this_step = |line: &&str| field(line, "phase") == Some(phase.as_str());
    let log = fs::read_to_string(run.seed_dir().join(MEMORY_LOG)).unwrap_or_default();
    // The last line of a dead process can be torn.
    let events: Vec<&str> = log
        .lines()
        .filter(|line| line.ends_with(" end=1"))
        .filter(in_this_step)
        .filter(|line| {
            !(run.self_test == Some(&MISSING_COMMIT)
                && phase.ends_with(".retry")
                && field(line, "event") == Some("stage_complete")
                && field(line, "stage") == Some("commit"))
        })
        .collect();
    if let Some(first) = events.first() {
        let id = field(first, "operation_id");
        if id.is_none() || field(first, "event") != Some("operation_start") {
            return wrong(format!("missing start of {operation}: {first}"));
        }
        for line in &events {
            if field(line, "operation") != Some(operation) || field(line, "operation_id") != id {
                return wrong(format!("event outside {operation} {id:?}: {line}"));
            }
        }
    }
    if !phase.ends_with(".retry")
        && let Some(limit) = limit_of_step(run.seed_dir(), n)
    {
        for line in &events {
            let bytes = |name: &str| field(line, name).and_then(|v| v.parse::<u64>().ok());
            if bytes("cgroup_limit_bytes") != Some(limit) {
                return wrong(format!("the limit of the step is {limit}, but: {line}"));
            }
            // A kernel can charge past the limit, but not by much.
            if bytes("cgroup_bytes").is_none_or(|current| current > limit + (1 << 20)) {
                return wrong(format!("the limit of the step is {limit}, but: {line}"));
            }
        }
    }
    let of_kind = |name: &'static str| {
        events
            .iter()
            .filter(move |line| field(line, "event") == Some(name))
    };
    let starts = of_kind("operation_start").count();
    let ends = of_kind("operation_complete").count();
    if starts > 1
        || ends > 1
        || (ends == 1 && field(events.last().unwrap(), "event") != Some("operation_complete"))
    {
        return wrong(format!("out-of-order {operation} events: {events:?}"));
    }
    if outcome.is_ok() && (starts != 1 || ends != 1) {
        return wrong(format!(
            "a finished {operation} logged {starts} starts and {ends} ends"
        ));
    }
    if ends == 1 {
        // A kill after publication can leave a complete report without a
        // return value. Compaction's reservation alone is not publication.
        let published = match step.op {
            Op::OptimizeIndices => true, // May have had no work.
            Op::Compact => versions_added != 1,
            _ => versions_added == 1,
        };
        if !published || matches!(outcome, Outcome::Failed { .. }) {
            return wrong(format!(
                "unfinished {operation} logged its end after {versions_added} versions: {events:?}"
            ));
        }
        let end = events.last().expect("an operation_complete event");
        let peak = |line: &str| field(line, "peak_bytes").and_then(|peak| peak.parse::<u64>().ok());
        let Some(whole_peak) = peak(end).filter(|peak| *peak > 0) else {
            return wrong(format!("a finished {operation} logged no peak: {end}"));
        };
        for line in of_kind("stage_complete") {
            if peak(line).is_none_or(|stage_peak| stage_peak == 0 || stage_peak > whole_peak) {
                return wrong(format!(
                    "{operation} logged a peak of {whole_peak}, but: {line}"
                ));
            }
        }
        // Retried attempts may have an unfinished commit stage. A successful
        // attempt must still have both edges of each required stage in order.
        let required = match step.op {
            Op::Append { .. } => &["write_fragments", "commit"][..],
            Op::Delete { .. } | Op::MergeInsert { .. } => &["execute", "commit"],
            Op::OptimizeIndices if versions_added > 0 => {
                &["plan", "build_segments", "merge_segments", "commit"]
            }
            Op::OptimizeIndices => &["plan"],
            Op::Compact if versions_added > 0 => &["rewrite_files", "commit"],
            _ => &[],
        };
        let mut edges = events
            .iter()
            .filter_map(|line| {
                let stage = field(line, "stage")?;
                required
                    .contains(&stage)
                    .then_some((field(line, "event")?, stage))
            })
            .peekable();
        for stage in required {
            if edges.next() != Some(("stage_start", *stage))
                || edges.next() != Some(("stage_complete", *stage))
            {
                return wrong(format!(
                    "{operation} did not report a completed {stage} stage: {events:?}"
                ));
            }
            // A retryable conflict starts another execute after an unfinished
            // commit. Do not pair that commit's start with the retry's end.
            if *stage == "execute" {
                while edges.peek() == Some(&("stage_start", "commit")) {
                    let mut next = edges.clone();
                    next.next();
                    if next.peek() != Some(&("stage_start", "execute")) {
                        break;
                    }
                    next.next();
                    if next.next() != Some(("stage_complete", "execute")) {
                        return wrong(format!("incomplete {operation} retry: {events:?}"));
                    }
                    edges = next;
                }
            }
        }
        if let Some(extra) = edges.next() {
            return wrong(format!("unexpected {operation} stage event {extra:?}"));
        }
    }
    if !matches!(step.op, Op::CreateIndex(_)) {
        return Ok(());
    }
    let calls = fs::read_to_string(run.seed_dir().join(CALLS_LOG)).unwrap_or_default();
    let hooks_saw = |name: &str| -> Vec<String> {
        calls
            .lines()
            .filter(in_this_step)
            .filter_map(|line| {
                let mut tokens = line.split(' ').skip(2);
                (tokens.next() == Some(name))
                    .then(|| tokens.next().map(str::to_string))
                    .flatten()
            })
            .collect()
    };
    if ends == 0 {
        // An event goes out right before its hook, so a build that did not
        // end can only have logged one stage more than the hooks saw.
        for name in ["stage_start", "stage_complete"] {
            let logged: Vec<&str> = of_kind(name)
                .filter_map(|line| field(line, "stage"))
                .collect();
            let seen = hooks_saw(name);
            if logged.len() < seen.len()
                || logged.len() > seen.len() + 1
                || !logged.iter().zip(&seen).all(|(a, b)| a == b)
            {
                return wrong(format!(
                    "{name}: the events name {logged:?}, the progress hooks saw {seen:?}"
                ));
            }
        }
        return Ok(());
    }
    for name in ["stage_start", "stage_complete"] {
        let logged: Vec<&str> = of_kind(name)
            .filter_map(|line| field(line, "stage"))
            .collect();
        let seen = hooks_saw(name);
        if logged != seen {
            return wrong(format!(
                "{name}: the events name {logged:?}, the progress hooks saw {seen:?}"
            ));
        }
    }
    Ok(())
}

/// The limit a step was armed with, from the journal, which a death leaves
/// behind too.
fn limit_of_step(seed_dir: &Path, n: usize) -> Option<u64> {
    let journal = fs::read_to_string(seed_dir.join(STEPS_LOG)).ok()?;
    journal
        .lines()
        .filter(|line| field(line, "step") == Some(n.to_string().as_str()))
        .find(|line| line.split(' ').any(|token| token == "armed"))
        .and_then(|line| field(line, "limit")?.parse().ok())
}
