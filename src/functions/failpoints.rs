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

/// Process-wide: values RANDOM() has drawn
static RANDOM_DRAWS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Values RANDOM() has drawn, so far
pub fn random_draws() -> usize {
    RANDOM_DRAWS.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn random_drawn() {
    RANDOM_DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
