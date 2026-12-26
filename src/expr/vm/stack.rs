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

//! The value stack of one run.

use std::borrow::Cow;

use smallvec::SmallVec;

use crate::core::{Result, Value, NULL_VALUE};

/// The VM's value stack for one run: a value loaded from the row, the
/// program's constants or the parameters is borrowed, a computed one owned.
/// Aligned so a run's speed depends less on where its frame starts
#[repr(align(64))]
pub(super) struct Stack<'a>(SmallVec<[Cow<'a, Value>; STACK_INLINE_CAPACITY]>);

impl<'a> Stack<'a> {
    #[inline(always)]
    pub(super) fn new() -> Self {
        Self(SmallVec::new())
    }

    #[inline]
    pub(super) fn push(&mut self, value: Value) {
        self.0.push(Cow::Owned(value));
    }

    #[inline]
    pub(super) fn push_ref(&mut self, value: &'a Value) {
        self.0.push(Cow::Borrowed(value));
    }

    #[inline]
    pub(super) fn push_cow(&mut self, value: Cow<'a, Value>) {
        self.0.push(value);
    }

    /// The values from `start` to the top replaced by the one at `kept`,
    /// or by NULL when there is none
    #[inline]
    pub(super) fn take_one(&mut self, start: usize, kept: Option<usize>) {
        let value = match kept {
            Some(at) => self.0.swap_remove(at),
            None => Cow::Borrowed(&NULL_VALUE),
        };
        self.0.truncate(start);
        self.0.push(value);
    }

    /// The top value, NULL when the stack is empty
    #[inline]
    pub(super) fn pop(&mut self) -> Cow<'a, Value> {
        self.0.pop().unwrap_or(Cow::Borrowed(&NULL_VALUE))
    }

    /// The top two values replaced by `rule`'s answer, written over the left
    /// one; a missing value reads as NULL
    #[inline(always)]
    pub(super) fn binary(
        &mut self,
        rule: impl FnOnce(&Value, &Value) -> Result<Value>,
    ) -> Result<()> {
        if self.0.len() < 2 {
            self.fill_operands();
        }
        if let [.., a, b] = self.0.as_mut_slice() {
            *a = Cow::Owned(rule(a, b)?);
            self.0.pop();
        }
        Ok(())
    }

    /// NULLs put under the values until there are two
    #[cold]
    #[inline(never)]
    fn fill_operands(&mut self) {
        while self.0.len() < 2 {
            self.0.insert(0, Cow::Borrowed(&NULL_VALUE));
        }
    }

    #[inline]
    pub(super) fn last(&self) -> Option<&Value> {
        self.0.last().map(|v| &**v)
    }

    #[inline]
    pub(super) fn last_mut(&mut self) -> Option<&mut Value> {
        self.0.last_mut().map(Cow::to_mut)
    }

    /// The top value replaced by `value`, without copying a borrowed one
    #[inline]
    pub(super) fn replace_last(&mut self, value: Value) {
        if let Some(top) = self.0.last_mut() {
            *top = Cow::Owned(value);
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    pub(super) fn truncate(&mut self, len: usize) {
        self.0.truncate(len);
    }

    /// The values from `start` to the top
    #[inline]
    pub(super) fn from(&self, start: usize) -> &[Cow<'a, Value>] {
        &self.0[start..]
    }

    /// The values from `start` to the top, taken off the stack
    #[inline]
    pub(super) fn drain(&mut self, start: usize) -> impl Iterator<Item = Value> + use<'_, 'a> {
        self.0.drain(start..).map(Cow::into_owned)
    }
}

/// Stack capacity for inline storage (avoids heap allocation for simple expressions)
/// Most expressions need 4-8 stack slots; a deeper one, a long concatenation
/// or a call with many arguments, still runs without allocating
pub(super) const STACK_INLINE_CAPACITY: usize = 32;
