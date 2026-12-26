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

use parking_lot::{Mutex, MutexGuard};

// Serializes tests that use process-wide failpoints.
static FAILPOINT_LOCK: Mutex<()> = Mutex::new(());

pub(crate) struct ResetGuard {
    _lock: MutexGuard<'static, ()>,
    reset: fn(),
}

impl ResetGuard {
    pub(crate) fn new(reset: fn()) -> Self {
        let lock = FAILPOINT_LOCK.lock();
        reset();
        Self { _lock: lock, reset }
    }
}

impl Drop for ResetGuard {
    fn drop(&mut self) {
        (self.reset)();
    }
}

/// Deadlines a test has passed: 0 none, 1 every one, 2 plus a site's
/// number those charged at that site alone
static DEADLINES_PASSED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The charges at a site a test lets pass before its deadline does, or
/// the charges counted there
static DEADLINE_CHARGES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Modes of [`DEADLINES_PASSED`] past 1: a site's number plus one of these
const PASSED_AT: usize = 2;
const PASSED_AFTER: usize = 64;
const COUNTED_AT: usize = 128;

#[derive(Clone, Copy)]
enum DeadlineHere {
    Check,
    At(crate::common::deadline::DeadlineSite),
    After(crate::common::deadline::DeadlineSite, usize),
}

thread_local! {
    static DEADLINE_HERE: std::cell::Cell<Option<DeadlineHere>> = const { std::cell::Cell::new(None) };
}

/// Every statement with a deadline finds it passed at its next check or
/// charge, on any thread, until [`keep_deadlines`]
pub fn pass_deadlines() {
    DEADLINES_PASSED.store(1, std::sync::atomic::Ordering::Release);
}

/// A statement with a deadline on this thread alone finds it passed at a
/// check that reads the clock; charges keep their beat and pass
pub fn pass_deadline_checks_here() {
    DEADLINE_HERE.with(|here| here.set(Some(DeadlineHere::Check)));
}

/// On this thread alone, fail deadline charges at `site` and nowhere else.
pub fn pass_deadline_at_here(site: crate::common::deadline::DeadlineSite) {
    DEADLINE_HERE.with(|here| here.set(Some(DeadlineHere::At(site))));
}

/// On this thread alone, the first `charges` charges at `site` pass; after
/// them the deadline is passed at `site` and at every check
pub fn pass_deadline_after_here(site: crate::common::deadline::DeadlineSite, charges: usize) {
    DEADLINE_HERE.with(|here| here.set(Some(DeadlineHere::After(site, charges))));
}

/// A deadline an hour away, for a storage call a test passes it to
pub fn an_hour_away() -> crate::common::deadline::Deadline {
    crate::common::deadline::Deadline::after_ms(3_600_000)
}

/// Every statement with a deadline finds it passed at its next charge at
/// `site` alone, until [`keep_deadlines`]
pub fn pass_deadline_at(site: crate::common::deadline::DeadlineSite) {
    DEADLINES_PASSED.store(
        PASSED_AT + site as usize,
        std::sync::atomic::Ordering::Release,
    );
}

/// The first `charges` charges at `site` pass; after them the deadline is
/// passed at `site` and at every check, until [`keep_deadlines`]
pub fn pass_deadline_after(site: crate::common::deadline::DeadlineSite, charges: usize) {
    DEADLINE_CHARGES.store(charges, std::sync::atomic::Ordering::Release);
    DEADLINES_PASSED.store(
        PASSED_AFTER + site as usize,
        std::sync::atomic::Ordering::Release,
    );
}

/// Every charge at `site` is counted and passes, until [`keep_deadlines`];
/// [`deadline_charges`] reads the count
pub fn count_deadline_charges(site: crate::common::deadline::DeadlineSite) {
    DEADLINE_CHARGES.store(0, std::sync::atomic::Ordering::Release);
    DEADLINES_PASSED.store(
        COUNTED_AT + site as usize,
        std::sync::atomic::Ordering::Release,
    );
}

/// The charges [`count_deadline_charges`] counted
pub fn deadline_charges() -> usize {
    DEADLINE_CHARGES.load(std::sync::atomic::Ordering::Acquire)
}

/// Deadlines are read from the clock alone again, the calling thread's
/// own mode cleared too
pub fn keep_deadlines() {
    DEADLINES_PASSED.store(0, std::sync::atomic::Ordering::Release);
    DEADLINE_HERE.with(|here| here.set(None));
}

#[cfg(test)]
pub(crate) fn deadline_override_is_set_here() -> bool {
    DEADLINE_HERE.with(|here| here.get().is_some())
}

/// Whether a test passes some deadlines, so a charge reads them at once
pub(crate) fn deadline_forced() -> bool {
    match DEADLINE_HERE.with(std::cell::Cell::get) {
        Some(here) => !matches!(here, DeadlineHere::Check),
        None => DEADLINES_PASSED.load(std::sync::atomic::Ordering::Acquire) != 0,
    }
}

/// Whether a test has passed the deadline read at `site`, or at a
/// statement's step for None
pub(crate) fn deadline_passed_at(site: Option<crate::common::deadline::DeadlineSite>) -> bool {
    use std::sync::atomic::Ordering;
    if let Some(here) = DEADLINE_HERE.with(std::cell::Cell::get) {
        return match (here, site) {
            (DeadlineHere::Check, site) => site.is_none(),
            (DeadlineHere::At(at), site) => site == Some(at),
            (DeadlineHere::After(_, left), None) => left == 0,
            (DeadlineHere::After(at, left), Some(site)) if at == site => {
                if left > 0 {
                    DEADLINE_HERE.with(|here| here.set(Some(DeadlineHere::After(at, left - 1))));
                }
                left == 0
            }
            (DeadlineHere::After(..), Some(_)) => false,
        };
    }
    let at = |base: usize| site.map(|site| site as usize + base);
    match DEADLINES_PASSED.load(Ordering::Acquire) {
        0 => false,
        1 => true,
        mode if mode >= COUNTED_AT => {
            if at(COUNTED_AT) == Some(mode) {
                DEADLINE_CHARGES.fetch_add(1, Ordering::AcqRel);
            }
            false
        }
        mode if mode >= PASSED_AFTER => match site {
            None => DEADLINE_CHARGES.load(Ordering::Acquire) == 0,
            Some(_) if at(PASSED_AFTER) != Some(mode) => false,
            Some(_) => {
                let mut left = DEADLINE_CHARGES.load(Ordering::Acquire);
                loop {
                    if left == 0 {
                        return true;
                    }
                    match DEADLINE_CHARGES.compare_exchange_weak(
                        left,
                        left - 1,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => return false,
                        Err(now) => left = now,
                    }
                }
            }
        },
        mode => at(PASSED_AT) == Some(mode),
    }
}
