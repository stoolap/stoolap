// Copyright 2025 Stoolap Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use parking_lot::Mutex;
use std::sync::atomic::AtomicBool;

thread_local! {
    static QUANTIFIED_MEMBER_COMPARISONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ONE_SHOT_COMPILES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ONE_SHOT_LITERAL_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PROGRAM_COMPILES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

static RECORDING_PROGRAMS: AtomicBool = AtomicBool::new(false);
static PROGRAMS_RAN: Mutex<Vec<(String, usize)>> = Mutex::new(Vec::new());

/// Every program the expression VM ran while `run` ran, on any thread, as
/// its listing with how many times the VM was entered for it (a boolean
/// entry that falls back counts twice), in the order first run
pub fn programs_ran(run: impl FnOnce()) -> Vec<(String, usize)> {
    PROGRAMS_RAN.lock().clear();
    RECORDING_PROGRAMS.store(true, std::sync::atomic::Ordering::SeqCst);
    run();
    RECORDING_PROGRAMS.store(false, std::sync::atomic::Ordering::SeqCst);
    std::mem::take(&mut *PROGRAMS_RAN.lock())
}

pub(crate) fn program_ran(program: &crate::expr::program::Program) {
    if !RECORDING_PROGRAMS.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let listing = program.disassemble();
    let mut ran = PROGRAMS_RAN.lock();
    match ran.iter_mut().find(|(seen, _)| *seen == listing) {
        Some((_, times)) => *times += 1,
        None => ran.push((listing, 1)),
    }
}

/// Expressions this thread compiled into programs, so far
pub fn program_compiles() -> usize {
    PROGRAM_COMPILES.with(std::cell::Cell::get)
}

pub(crate) fn program_compiled() {
    PROGRAM_COMPILES.with(|n| n.set(n.get() + 1));
}

/// Programs compiled for a one-shot evaluation on this thread, so far
pub fn one_shot_compiles() -> usize {
    ONE_SHOT_COMPILES.with(std::cell::Cell::get)
}

pub(crate) fn one_shot_compiled() {
    ONE_SHOT_COMPILES.with(|n| n.set(n.get() + 1));
}

/// Literals a one-shot evaluation read on this thread, so far
pub fn one_shot_literal_reads() -> usize {
    ONE_SHOT_LITERAL_READS.with(std::cell::Cell::get)
}

pub(crate) fn one_shot_literal_read() {
    ONE_SHOT_LITERAL_READS.with(|n| n.set(n.get() + 1));
}

/// Members an ANY or ALL compared one by one on this thread, so far
pub fn quantified_member_comparisons() -> usize {
    QUANTIFIED_MEMBER_COMPARISONS.with(std::cell::Cell::get)
}

pub(crate) fn quantified_member_compared() {
    QUANTIFIED_MEMBER_COMPARISONS.with(|n| n.set(n.get() + 1));
}
