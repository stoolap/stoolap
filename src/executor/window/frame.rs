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

//! The frame of a window call and its bounds at each row

use super::*;

/// Reads a RANGE frame offset, a distance in the units of the ORDER BY:
/// a number of zero or more
fn range_distance(value: &Value) -> Result<f64> {
    let distance = match value {
        Value::Integer(n) => *n as f64,
        Value::Float(f) => *f,
        _ => f64::NAN,
    };
    if distance >= 0.0 {
        Ok(distance)
    } else {
        Err(Error::invalid_argument(format!(
            "a RANGE frame offset must be a number of at least 0, got {value}"
        )))
    }
}

/// How far a frame edge lies from the current row
#[derive(Clone, Copy)]
enum FrameOffset {
    Rows(usize),
    Range(f64),
}

#[derive(Clone, Copy)]
enum FrameEdge {
    UnboundedPreceding,
    Preceding(FrameOffset),
    CurrentRow,
    Following(FrameOffset),
    UnboundedFollowing,
}

/// The frame of one window function call, its offsets read once and the
/// default filled in; `range` makes CURRENT ROW reach the row's peers
pub(super) struct Frame {
    start: FrameEdge,
    end: FrameEdge,
    range: bool,
}

impl Frame {
    pub(super) fn read(
        wf_info: &WindowFunctionInfo,
        args: &CallArgs,
        read: (&ExecutionContext, Option<&dyn SubqueryExecutor>),
    ) -> Result<Self> {
        let Some(frame) = &wf_info.frame else {
            let end = if wf_info.order_by.is_empty() {
                FrameEdge::UnboundedFollowing
            } else {
                FrameEdge::CurrentRow
            };
            return Ok(Frame {
                start: FrameEdge::UnboundedPreceding,
                end,
                range: true,
            });
        };
        let range = frame.unit == WindowFrameUnit::Range;
        let offset = |arg: &Option<ConstArg>| -> Result<FrameOffset> {
            let arg = arg
                .as_ref()
                .ok_or_else(|| Error::internal("a frame offset with no argument"))?;
            let value = arg.evaluate(read)?;
            Ok(if range {
                FrameOffset::Range(range_distance(&value)?)
            } else {
                FrameOffset::Rows(window_count(&value, "a ROWS frame offset", 0)?)
            })
        };
        let edge = |bound: &WindowFrameBound, arg: &Option<ConstArg>| -> Result<FrameEdge> {
            Ok(match bound {
                WindowFrameBound::UnboundedPreceding => FrameEdge::UnboundedPreceding,
                WindowFrameBound::Preceding(_) => FrameEdge::Preceding(offset(arg)?),
                WindowFrameBound::CurrentRow => FrameEdge::CurrentRow,
                WindowFrameBound::Following(_) => FrameEdge::Following(offset(arg)?),
                WindowFrameBound::UnboundedFollowing => FrameEdge::UnboundedFollowing,
            })
        };
        Ok(Frame {
            start: edge(&frame.start, &args.frame_start)?,
            end: match &frame.end {
                Some(end) => edge(end, &args.frame_end)?,
                None => FrameEdge::CurrentRow,
            },
            range,
        })
    }

    /// Whether the frame never loses a row as the current row advances,
    /// so an aggregate can accumulate it instead of recomputing
    pub(super) fn only_grows(&self) -> bool {
        matches!(self.start, FrameEdge::UnboundedPreceding)
            && match self.end {
                FrameEdge::UnboundedPreceding | FrameEdge::Preceding(_) => false,
                // A NULL key frames to its peers, which can end before an earlier row's frame
                FrameEdge::Following(FrameOffset::Range(_)) => false,
                _ => true,
            }
    }
}

/// What the frame bounds of one sorted partition read: its peer groups,
/// and for a RANGE offset each row's first ORDER BY key as a number
/// measured in the sort direction (None for a key that is not a number)
pub(super) struct PartitionFrames {
    pub(super) peers: Vec<(usize, usize)>,
    keys: Vec<Option<f64>>,
}

impl PartitionFrames {
    pub(super) fn new(frame: &Frame, sorted: &[usize], order_by: &ColumnarOrderByValues) -> Self {
        let has_range_offset = |edge: FrameEdge| {
            matches!(
                edge,
                FrameEdge::Preceding(FrameOffset::Range(_))
                    | FrameEdge::Following(FrameOffset::Range(_))
            )
        };
        let keys = if has_range_offset(frame.start) || has_range_offset(frame.end) {
            let sign = if order_by.is_ascending(0) { 1.0 } else { -1.0 };
            sorted
                .iter()
                .map(|&idx| match order_by.get_first(idx) {
                    Some(Value::Integer(i)) => Some(sign * *i as f64),
                    Some(Value::Float(f)) if !f.is_nan() => Some(sign * *f),
                    _ => None,
                })
                .collect()
        } else {
            Vec::new()
        };
        PartitionFrames {
            peers: Executor::precompute_peer_groups(sorted, order_by),
            keys,
        }
    }

    /// The frame of position `i` as a range of positions, end exclusive
    pub(super) fn bounds(&self, frame: &Frame, i: usize) -> (usize, usize) {
        let len = self.peers.len();
        let start = match frame.start {
            FrameEdge::UnboundedPreceding => 0,
            FrameEdge::CurrentRow if frame.range => self.peers[i].0,
            FrameEdge::CurrentRow => i,
            FrameEdge::Preceding(FrameOffset::Rows(n)) => i.saturating_sub(n),
            FrameEdge::Following(FrameOffset::Rows(n)) => i.saturating_add(n).min(len),
            FrameEdge::Preceding(FrameOffset::Range(d)) => self.first_key_at_least(i, -d),
            FrameEdge::Following(FrameOffset::Range(d)) => self.first_key_at_least(i, d),
            FrameEdge::UnboundedFollowing => len,
        };
        let end = match frame.end {
            FrameEdge::UnboundedPreceding => 0,
            FrameEdge::CurrentRow if frame.range => self.peers[i].1,
            FrameEdge::CurrentRow => i + 1,
            FrameEdge::Preceding(FrameOffset::Rows(n)) => (i + 1).saturating_sub(n),
            FrameEdge::Following(FrameOffset::Rows(n)) => {
                i.saturating_add(n).saturating_add(1).min(len)
            }
            FrameEdge::Preceding(FrameOffset::Range(d)) => self.past_last_key_at_most(i, -d),
            FrameEdge::Following(FrameOffset::Range(d)) => self.past_last_key_at_most(i, d),
            FrameEdge::UnboundedFollowing => len,
        };
        (start, end.max(start))
    }

    /// The first position whose key is at least the current key plus
    /// `shift`; a row without a numeric key starts at its peers. An infinite
    /// key shifted by an infinite distance has every numeric key within it.
    fn first_key_at_least(&self, i: usize, shift: f64) -> usize {
        let Some(current) = self.keys[i] else {
            return self.peers[i].0;
        };
        let bound = current + shift;
        self.keys
            .iter()
            .position(|key| key.is_some_and(|k| k >= bound || bound.is_nan()))
            .unwrap_or(self.keys.len())
    }

    /// One past the last position whose key is at most the current key
    /// plus `shift`; a row without a numeric key ends at its peers
    fn past_last_key_at_most(&self, i: usize, shift: f64) -> usize {
        let Some(current) = self.keys[i] else {
            return self.peers[i].1;
        };
        let bound = current + shift;
        self.keys
            .iter()
            .rposition(|key| key.is_some_and(|k| k <= bound || bound.is_nan()))
            .map_or(0, |j| j + 1)
    }
}

impl Executor {
    /// The peer group of each sorted position as (start, exclusive end):
    /// rows with equal ORDER BY values, every row without an ORDER BY
    fn precompute_peer_groups(
        sorted_indices: &[usize],
        order_by: &ColumnarOrderByValues,
    ) -> Vec<(usize, usize)> {
        let n = sorted_indices.len();
        let mut groups = Vec::with_capacity(n);
        let mut group_start = 0;
        for i in 1..=n {
            if i == n || !order_by.rows_equal(sorted_indices[i - 1], sorted_indices[i]) {
                groups.resize(i, (group_start, i));
                group_start = i;
            }
        }
        groups
    }
}
