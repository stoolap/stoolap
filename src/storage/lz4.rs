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

//! LZ4 blocks with their decoded length first, as WAL records, snapshot
//! rows and V4 volume metadata store them: the length as a little-endian
//! u32, then the block

pub(crate) use lz4rip::block::Compressor;
use lz4rip::block::DecompressError;

/// A payload above this size gives the scratch buffer back once encoded
const KEPT_SCRATCH_BYTES: usize = 64 * 1024;

/// Lets a scratch buffer go after an outsized payload
pub(crate) fn trim_scratch(buffer: &mut Vec<u8>) {
    if buffer.capacity() > KEPT_SCRATCH_BYTES {
        *buffer = Vec::new();
    }
}

/// Appends `data` compressed to `out`, its length first; false if LZ4
/// refuses it, with nothing of use appended
pub(crate) fn append_compressed(
    compressor: &mut Compressor,
    data: &[u8],
    out: &mut Vec<u8>,
) -> bool {
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    let block = out.len();
    out.resize(block + lz4rip::get_maximum_output_size(data.len()), 0);
    match compressor.compress_into(data, &mut out[block..]) {
        Ok(len) => {
            out.truncate(block + len);
            true
        }
        Err(_) => false,
    }
}

/// What a writer of many small payloads keeps: the LZ4 compressor, whose
/// table is not cleared between payloads of up to 1 KiB, and the output
/// buffer
pub(crate) struct PrefixedCompressor {
    compressor: Compressor,
    packed: Vec<u8>,
}

impl PrefixedCompressor {
    pub(crate) fn new() -> Self {
        Self {
            compressor: Compressor::new(),
            packed: Vec::new(),
        }
    }

    /// `data` compressed, its length first; None if LZ4 refuses it
    pub(crate) fn compress(&mut self, data: &[u8]) -> Option<&[u8]> {
        self.packed.clear();
        append_compressed(&mut self.compressor, data, &mut self.packed).then_some(&self.packed)
    }

    /// Lets the buffer go after an outsized payload
    pub(crate) fn trim(&mut self) {
        trim_scratch(&mut self.packed);
    }
}

/// `data` compressed, its length first
pub(crate) fn compress_prepend_size(data: &[u8]) -> Vec<u8> {
    let mut packed = Vec::with_capacity(4 + lz4rip::get_maximum_output_size(data.len()));
    packed.extend_from_slice(&(data.len() as u32).to_le_bytes());
    lz4rip::compress_append(data, &mut packed);
    packed
}

/// The data of a block written with its length first
pub(crate) fn decompress_size_prepended(packed: &[u8]) -> Result<Vec<u8>, DecompressError> {
    let (len, block) = packed
        .split_first_chunk::<4>()
        .ok_or(DecompressError::ExpectedAnotherByte)?;
    lz4rip::decompress(block, u32::from_le_bytes(*len) as usize)
}
