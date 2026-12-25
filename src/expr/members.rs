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

//! The members a value block gave, and the tests a program asks of them

use crate::common::CompactArc;
use crate::core::predicate::PredicateSet;
use crate::core::Value;

/// A value block's members as one test asks them
#[derive(Debug)]
pub enum MemberSet {
    /// The IN members of one key of a correlated block
    In(PredicateSet),
    /// An uncorrelated block's IN members, shared with the member tests a
    /// program is bound to
    SharedIn(CompactArc<PredicateSet>),
    Quantified(super::ops::QuantifiedMembers),
    /// A row block's members, which a row of their width is tested against
    Rows(super::ops::RowMembers),
}

/// A value block's members for a whole run, and the first error one of
/// its candidates raised
#[derive(Debug)]
pub struct KeptMembers {
    pub set: MemberSet,
    pub failed: Option<crate::core::Error>,
}

impl KeptMembers {
    /// `value` tested against the members: a member that settles the test
    /// (TRUE for IN and ANY, FALSE for ALL) wins; else the first error a
    /// candidate raised; else what the members say
    #[inline]
    pub(crate) fn answer(&self, value: &crate::core::Value) -> crate::core::Result<Option<bool>> {
        let (answer, decides) = match &self.set {
            MemberSet::In(set) => (set.contains(value), true),
            MemberSet::SharedIn(set) => (set.contains(value), true),
            MemberSet::Quantified(members) => (members.answer(value), !members.parts().1),
            MemberSet::Rows(_) => return Err(one_value_against_rows()),
        };
        self.settle(answer, decides)
    }

    /// `row` tested against a row block's members as [`Self::answer`] tests
    /// a value
    pub(crate) fn answer_row(&self, row: &[Value]) -> crate::core::Result<Option<bool>> {
        let MemberSet::Rows(members) = &self.set else {
            return Err(one_value_against_rows());
        };
        match (members.decides(), &self.failed) {
            (Some(decides), _) => self.settle(members.answer(row)?, decides),
            // A row compared with the one member has no member that decides
            (None, Some(e)) => Err(e.clone()),
            (None, None) => members.answer(row),
        }
    }

    /// `tested`, one value or a row, as [`Self::answer`] or
    /// [`Self::answer_row`] tests it
    #[inline]
    pub(crate) fn answer_values(&self, tested: &[Value]) -> crate::core::Result<Option<bool>> {
        match tested {
            [value] => self.answer(value),
            row => self.answer_row(row),
        }
    }

    #[inline]
    fn settle(&self, answer: Option<bool>, decides: bool) -> crate::core::Result<Option<bool>> {
        match (&self.failed, answer) {
            (_, Some(answer)) if answer == decides => Ok(Some(answer)),
            (Some(e), _) => Err(e.clone()),
            (None, answer) => Ok(answer),
        }
    }
}

#[cold]
fn one_value_against_rows() -> crate::core::Error {
    crate::core::Error::internal("a value and a block's members of other widths")
}
