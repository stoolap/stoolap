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

//! A JSON path is walked as it is read, without a copy of its steps, and
//! JSON_EACH makes each row as it is read

// The jemalloc feature, on by default, sets the library's own global allocator
#![cfg(not(feature = "jemalloc"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use stoolap::core::{Row, Value};
use stoolap::functions::scalar::{JsonExtractFunction, JsonTypeFunction};
use stoolap::functions::tvf::{JsonEachFunction, TableValuedFunction};
use stoolap::functions::ScalarFunction;

struct ThreadCounting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for ThreadCounting {
    // SAFETY: forwards to the system allocator; the counter is a const
    // thread-local Cell, which never allocates
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|a| a.set(a.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.with(|a| a.set(a.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static COUNTING: ThreadCounting = ThreadCounting;

/// The allocations `run` makes, and what it returns, dropped after the count
fn allocations<T>(run: impl FnOnce() -> T) -> (usize, T) {
    let before = ALLOCATIONS.with(Cell::get);
    let out = run();
    (ALLOCATIONS.with(Cell::get) - before, out)
}

#[test]
fn a_json_path_allocates_nothing_per_step() {
    let doc = Value::text(r#"{"x": 1, "a": {"b": {"c": [2, 3]}}}"#);
    let path = |p: &str| Value::text(p);

    // Both read a number; the longer path walks five steps instead of one
    let (short, one) = allocations(|| JsonExtractFunction.evaluate(&[doc.clone(), path("$.x")]));
    let (long, three) =
        allocations(|| JsonExtractFunction.evaluate(&[doc.clone(), path("$.a.b.c[1]")]));
    assert_eq!(one.unwrap(), Value::Integer(1));
    assert_eq!(three.unwrap(), Value::Integer(3));
    assert_eq!(long, short, "JSON_EXTRACT over five steps against one");

    // A path costs JSON_TYPE its own copy of the path text and nothing more
    let (bare, object) = allocations(|| JsonTypeFunction.evaluate(std::slice::from_ref(&doc)));
    let (walked, number) =
        allocations(|| JsonTypeFunction.evaluate(&[doc.clone(), path("$.a.b.c[1]")]));
    assert_eq!(object.unwrap(), Value::text("object"));
    assert_eq!(number.unwrap(), Value::text("number"));
    assert_eq!(walked, bare + 1, "JSON_TYPE with a path against without");
}

#[test]
fn json_each_makes_a_row_only_when_it_is_read() {
    let array = |n: usize| {
        let items: Vec<String> = (0..n).map(|i| i.to_string()).collect();
        Value::text(format!("[{}]", items.join(",")))
    };
    let first_row = |doc: &Value| {
        let (count, row) = allocations(|| {
            let mut rows = JsonEachFunction
                .generate(std::slice::from_ref(doc), None)
                .unwrap();
            let mut row = Row::new();
            assert!(rows.next_into(&mut row).unwrap(), "no first row");
            row
        });
        assert_eq!(
            [row.get(0), row.get(1), row.get(2)],
            [
                Some(&Value::Integer(0)),
                Some(&Value::json("0")),
                Some(&Value::text("number")),
            ]
        );
        count
    };
    let (small, large) = (array(1_000), array(100_000));
    let short = first_row(&small);
    let long = first_row(&large);
    // The parse's array grows by doubling; the rows not read cost nothing
    assert!(
        long <= short + 32,
        "first row of 100000 elements: {long} allocations, of 1000: {short}"
    );
}
