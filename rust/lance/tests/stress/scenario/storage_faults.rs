// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! `storage_faults`: object store errors in the calls of an operation, before a
//! request or after it, on a `shared-memory://` dataset.

use crate::engine::data::{SMALL, Scale};
use crate::engine::ops::{IndexKind, Op};
use crate::engine::run::{ORPHAN, RECENT_ORPHANS};
use crate::engine::steps::{
    self, COLUMN_MISMATCH, DAMAGED_INDEX, FAILED_APPEND_FILES, FAILED_FRAGMENT, FAILED_INDEX_FILES,
    HANG, MODEL_MISMATCH, OpMix, PANIC, PENDING_APPEND_FILES, PENDING_INDEX_FILES,
    PENDING_TRANSACTION, SKIPPED_OPTIMIZATION, StepCheck, StepPlanner, StepRules, TASK_LEAK,
    TMP_LEAK, TROUBLE, storage_calls,
};
use crate::engine::{Body, PlanInput, PlanRng, StoreChoice};
use crate::incidents::{Area, Incident, Method};
use crate::knobs::{Knob, Knobs, STEPS};
use crate::scenario::{Runtime, Scenario, SelfTest, Settings};

pub const SCENARIO: &dyn Scenario = &StorageFaults;

self_tests! {
    hang: HANG,
    panic: PANIC,
    task_leak: TASK_LEAK,
    tmp_leak: TMP_LEAK,
    model_mismatch: MODEL_MISMATCH,
    column_mismatch: COLUMN_MISMATCH,
    orphan: ORPHAN,
    recent_orphans: RECENT_ORPHANS,
    failed_index_files: FAILED_INDEX_FILES,
    damaged_index: DAMAGED_INDEX,
    failed_fragment: FAILED_FRAGMENT,
    pending_transaction: PENDING_TRANSACTION,
    failed_append_files: FAILED_APPEND_FILES,
    pending_append_files: PENDING_APPEND_FILES,
    pending_index_files: PENDING_INDEX_FILES,
    skipped_optimization: SKIPPED_OPTIMIZATION,
}

struct StorageFaults;

/// In the order a focus picks from.
const OPS: [&str; 5] = [
    "append",
    "delete",
    "create_index",
    "optimize_indices",
    "cleanup",
];

const INDICES: [IndexKind; 3] = [IndexKind::BTree, IndexKind::IvfFlat, IndexKind::Inverted];

const MIX: OpMix = OpMix {
    deletes: 35..55,
    cleanups: 20..26,
    optimizations: 26..32,
    others: &[],
};

const RULES: StepRules = StepRules {
    dies: false,
    absorbed: "fault_absorbed",
    incidents_explain_errors: true,
    stale_errors_are_conflicts: false,
    keeps_session: true,
    checks_kept_versions: true,
};

impl Scenario for StorageFaults {
    fn name(&self) -> &'static str {
        "storage_faults"
    }

    fn trouble_kinds(&self) -> &'static [&'static str] {
        &["faults"]
    }

    fn focusable_ops(&self) -> Vec<&'static str> {
        OPS.to_vec()
    }

    fn least_focus_steps(&self, focused: &[&str]) -> u64 {
        steps::least_focus_steps(focused)
    }

    fn knobs(&self) -> Vec<Knob> {
        steps::knobs(0.75)
    }

    fn settings(&self, _self_test: Option<&SelfTest>, knobs: &Knobs) -> Settings {
        steps::settings(STEPS.get(knobs))
    }

    fn self_tests(&self) -> &'static [&'static SelfTest] {
        SELF_TESTS
    }

    fn checks(&self) -> &'static [&'static dyn StepCheck] {
        &[]
    }

    fn runtime(&self, _knobs: &Knobs) -> Runtime {
        steps::RUNTIME
    }

    fn store(&self, _rng: &mut PlanRng) -> StoreChoice {
        StoreChoice::SharedMemory
    }

    fn scale(&self) -> Scale {
        SMALL
    }

    fn plan(&self, rng: &mut PlanRng, input: &PlanInput<'_>) -> Box<dyn Body> {
        let mut body = steps::plan(self, rng, input);
        // The first build gives the replacement an older index to preserve
        // and the optimization a segment to open after the append.
        let Some(test) = input.self_test else {
            return Box::new(body);
        };
        let index = Op::CreateIndex(IndexKind::BTree);
        let append = Op::Append {
            first_id: input.header.initial_rows,
            rows: if *test == FAILED_FRAGMENT {
                SMALL.rows_per_file as i64 + 1
            } else {
                SMALL.added_rows.0 as i64
            },
        };
        let (op, area) = if [DAMAGED_INDEX, FAILED_INDEX_FILES].contains(test) {
            (index, Area::Indices)
        } else if *test == FAILED_FRAGMENT {
            (append, Area::Data)
        } else if *test == FAILED_APPEND_FILES {
            (append, Area::Transactions)
        } else if *test == PENDING_APPEND_FILES {
            (append, Area::Manifests)
        } else if [PENDING_INDEX_FILES, PENDING_TRANSACTION].contains(test) {
            (index, Area::Manifests)
        } else if *test == SKIPPED_OPTIMIZATION {
            (Op::OptimizeIndices, Area::Indices)
        } else {
            return Box::new(body);
        };
        let steps = &mut body.steps;
        steps[0].op = index;
        let (target, method) = if *test == SKIPPED_OPTIMIZATION {
            steps[1].op = append;
            (2, Method::Get)
        } else {
            (1, Method::Put)
        };
        steps[target].op = op;
        steps[target].incident = Some(Incident::Fail {
            method,
            area,
            nth: if *test == FAILED_FRAGMENT { 2 } else { 1 },
            after_call: *test == FAILED_INDEX_FILES || *test == FAILED_FRAGMENT,
            sticky: *test == SKIPPED_OPTIMIZATION,
            blind: area == Area::Manifests,
        });
        Box::new(body)
    }
}

impl StepPlanner for StorageFaults {
    fn rules(&self) -> &'static StepRules {
        &RULES
    }

    fn op_mix(&self) -> &'static OpMix {
        &MIX
    }

    fn index_kinds(&self) -> &'static [IndexKind] {
        &INDICES
    }

    fn incident(
        &self,
        rng: &mut PlanRng,
        _store: StoreChoice,
        scale: &Scale,
        op: &Op,
        knobs: &Knobs,
    ) -> Option<Incident> {
        if !rng.chance(TROUBLE.get(knobs)) {
            return None;
        }
        let targets = storage_calls(op, scale);
        let (method, area, max_nth) = targets[rng.range(0..=targets.len() as u64 - 1) as usize];
        let nth = rng.range(1..=max_nth);
        let after_call = method == Method::Put && rng.chance(0.5);
        let sticky = rng.chance(0.3);
        // Only a failed manifest write goes on to verify its outcome.
        let blind = method == Method::Put && area == Area::Manifests && rng.chance(0.5);
        Some(Incident::Fail {
            method,
            area,
            nth,
            after_call,
            sticky,
            blind,
        })
    }
}

#[test]
fn selection_draws_every_focusable_operation() {
    steps::check_draws(&StorageFaults);
}

#[test]
fn selection_focus_takes_every_other_step() {
    steps::check_focus(&StorageFaults, 16);
}
