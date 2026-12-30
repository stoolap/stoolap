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

//! The spans versioned commits take, each from its stamp to its completion.
//! A system-versioned table shows a commit from its stamp on, any other
//! table from its completion on: a statement that reads both at a time
//! inside a span has no single answer.

use std::collections::VecDeque;

/// Spans allocated together: 16 KiB
const CHUNK_SPANS: usize = 1 << 10;

/// One completed versioned commit
#[derive(Clone, Copy, Debug)]
pub(super) struct StampSpan {
    stamp: i64,
    completed: i64,
}

/// Room for more spans, made outside the lock the spans are kept under
pub(super) type SpanChunk = Vec<StampSpan>;

/// What a time is to the spans kept
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SpanAt {
    /// Inside no span
    Outside,
    /// Inside the span of these bounds
    Inside { stamp: i64, completed: i64 },
    /// Before the oldest span kept: one let go may hold it
    Forgotten,
}

/// The spans of versioned commits, which run one after another: a later one
/// begins after an earlier one ends. The oldest go once `capacity` newer
/// ones are kept
pub(super) struct StampSpans {
    /// The stamp and the sequence of the commit not yet complete
    in_flight: Option<(i64, i64)>,
    /// Oldest first; every chunk but the last is full
    chunks: VecDeque<SpanChunk>,
    chunk_spans: usize,
    max_chunks: usize,
    /// The largest time a span let go may hold, exclusive
    forgotten_until: i64,
}

impl StampSpans {
    pub(super) fn new(capacity: usize) -> Self {
        let chunk_spans = CHUNK_SPANS.min(capacity).max(1);
        Self {
            in_flight: None,
            chunks: VecDeque::new(),
            chunk_spans,
            // A whole chunk goes at a time, so one more is kept
            max_chunks: capacity.div_ceil(chunk_spans) + 1,
            forgotten_until: i64::MIN,
        }
    }

    /// Room for the spans of the next commits
    pub(super) fn chunk() -> SpanChunk {
        Vec::with_capacity(CHUNK_SPANS)
    }

    /// The stamp of the versioned commit not yet complete
    pub(super) fn in_flight(&self) -> Option<i64> {
        self.in_flight.map(|(stamp, _)| stamp)
    }

    /// Whether a completion now finds no room
    fn full(&self) -> bool {
        (self.chunks.back()).is_none_or(|chunk| chunk.len() >= self.chunk_spans)
    }

    /// The commit of sequence `seq` took `stamp`; `spare` is taken when the
    /// chunks at hand are full
    pub(super) fn begin(&mut self, stamp: i64, seq: i64, spare: Option<SpanChunk>) {
        self.in_flight = Some((stamp, seq));
        if !self.full() {
            return;
        }
        let chunk = match self.chunks.len() >= self.max_chunks {
            true => self.chunks.pop_front().map(|mut oldest| {
                if let Some(last) = oldest.last() {
                    self.forgotten_until = last.completed;
                }
                oldest.clear();
                oldest
            }),
            false => spare,
        };
        self.chunks.push_back(chunk.unwrap_or_else(Self::chunk));
    }

    /// The commit of sequence `seq` completed at `time`; false when it is
    /// not the versioned one in flight
    #[inline]
    pub(super) fn complete(&mut self, seq: i64, time: i64) -> bool {
        let Some((stamp, _)) = self.in_flight.filter(|&(_, own)| own == seq) else {
            return false;
        };
        self.in_flight = None;
        if let Some(chunk) = self.chunks.back_mut() {
            chunk.push(StampSpan {
                stamp,
                completed: time,
            });
        }
        true
    }

    /// The commit of sequence `seq` was undone: it leaves no span. False
    /// when it is not the versioned one in flight
    pub(super) fn undone(&mut self, seq: i64) -> bool {
        let own = self.in_flight.is_some_and(|(_, own)| own == seq);
        if own {
            self.in_flight = None;
        }
        own
    }

    /// Whether the next commit wants a spare chunk
    pub(super) fn wants_chunk(&self) -> bool {
        self.full() && self.chunks.len() < self.max_chunks
    }

    /// Lets every completed span go: no time before `now` is known to be
    /// outside one
    pub(super) fn forget(&mut self, now: i64) {
        self.chunks.clear();
        self.forgotten_until = self.forgotten_until.max(now);
    }

    /// How many chunks and spans there is room for
    #[cfg(test)]
    pub(super) fn room(&self) -> usize {
        self.chunks.capacity() + self.chunks.iter().map(Vec::capacity).sum::<usize>()
    }

    /// What `time` is to the spans of completed commits
    pub(super) fn at(&self, time: i64) -> SpanAt {
        if time < self.forgotten_until {
            return SpanAt::Forgotten;
        }
        // The last span that begins at or before `time`: an earlier one ended
        // before it began
        let begins = |span: &StampSpan| span.stamp <= time;
        let chunks = (self.chunks).partition_point(|chunk| chunk.first().is_some_and(begins));
        let last = chunks.checked_sub(1).and_then(|at| {
            let chunk = &self.chunks[at];
            chunk[..chunk.partition_point(begins)].last()
        });
        match last {
            Some(span) if time < span.completed => SpanAt::Inside {
                stamp: span.stamp,
                completed: span.completed,
            },
            _ => SpanAt::Outside,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs commit `n`: its stamp is 10n, its completion 10n + 5
    fn commit(spans: &mut StampSpans, n: i64) {
        spans.begin(10 * n, n, None);
        assert_eq!(spans.in_flight(), Some(10 * n));
        assert!(spans.complete(n, 10 * n + 5));
        assert_eq!(spans.in_flight(), None);
    }

    fn inside(n: i64) -> SpanAt {
        SpanAt::Inside {
            stamp: 10 * n,
            completed: 10 * n + 5,
        }
    }

    #[test]
    fn a_span_holds_its_stamp_and_not_its_completion() {
        let mut spans = StampSpans::new(4);
        assert_eq!(spans.at(i64::MAX), SpanAt::Outside, "nothing kept");
        assert_eq!(spans.at(i64::MIN), SpanAt::Outside, "nothing let go");
        for n in 1..=3 {
            commit(&mut spans, n);
        }
        for n in 1..=3 {
            assert_eq!(spans.at(10 * n - 1), SpanAt::Outside);
            assert_eq!(spans.at(10 * n), inside(n));
            assert_eq!(spans.at(10 * n + 4), inside(n));
            assert_eq!(spans.at(10 * n + 5), SpanAt::Outside);
        }
    }

    #[test]
    fn an_undone_commit_leaves_no_span() {
        let mut spans = StampSpans::new(4);
        spans.begin(10, 1, None);
        assert!(!spans.complete(2, 12), "another commit's completion");
        assert!(!spans.undone(2), "another commit's end");
        assert_eq!(spans.in_flight(), Some(10));
        assert!(spans.undone(1));
        assert_eq!(spans.in_flight(), None);
        assert_eq!(spans.at(10), SpanAt::Outside);
        assert!(!spans.complete(1, 15), "it ended already");
        assert_eq!(spans.at(12), SpanAt::Outside);
    }

    #[test]
    fn a_time_a_span_let_go_may_hold_is_not_taken_for_outside() {
        // Chunks of 4 spans, two of them kept
        let mut spans = StampSpans::new(4);
        for n in 1..=8 {
            commit(&mut spans, n);
        }
        assert_eq!(spans.at(9), SpanAt::Outside, "all eight are kept");
        assert_eq!(spans.at(12), inside(1));
        commit(&mut spans, 9);
        // The first four went: the last of them ended at 45
        assert_eq!(spans.at(12), SpanAt::Forgotten);
        assert_eq!(spans.at(44), SpanAt::Forgotten);
        assert_eq!(spans.at(45), SpanAt::Outside);
        assert_eq!(spans.at(52), inside(5));
        assert_eq!(spans.at(92), inside(9));
        for n in 10..=100 {
            commit(&mut spans, n);
        }
        assert_eq!(spans.chunks.len(), 2, "the chunks are used again");
        assert_eq!(spans.at(1002), inside(100));
        assert_eq!(spans.at(932), inside(93), "the oldest kept");
        assert_eq!(spans.at(924), SpanAt::Forgotten);
    }

    #[test]
    fn a_chunk_is_wanted_only_while_more_may_be_kept() {
        let mut spans = StampSpans::new(2);
        assert!(spans.wants_chunk(), "none yet");
        commit(&mut spans, 1);
        assert!(!spans.wants_chunk(), "room for one more");
        commit(&mut spans, 2);
        assert!(spans.wants_chunk(), "the first chunk is full");
        commit(&mut spans, 3);
        commit(&mut spans, 4);
        assert!(!spans.wants_chunk(), "the oldest chunk is used again");
    }

    #[test]
    fn a_restore_knows_no_time_before_it() {
        let mut spans = StampSpans::new(4);
        commit(&mut spans, 1);
        spans.forget(50);
        assert_eq!(spans.at(12), SpanAt::Forgotten);
        assert_eq!(spans.at(49), SpanAt::Forgotten);
        assert_eq!(spans.at(50), SpanAt::Outside);
        commit(&mut spans, 6);
        assert_eq!(spans.at(62), inside(6));
    }
}
