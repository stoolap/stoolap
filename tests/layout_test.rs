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

//! Tests live in a few binaries, one per directory under tests/, each file a
//! module its main.rs declares. A file of its own at the top is a binary of
//! its own: only a test that sets the global allocator, or one listed here.
//! Under src/ each module reads only the layers below its own

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// Top-level test files that are binaries of their own without setting the
/// global allocator: a feature of their own, a long stress run, or a
/// process where no function is ever registered
const OWN_BINARIES: &[&str] = &[
    "concurrency_history_test.rs",
    "crash_soak_test.rs",
    "ffi_test.rs",
    "heap_profile_test.rs",
    "layout_test.rs",
    "limited_index_truncate_rerun_test.rs",
    "metamorphic_test.rs",
    "upsert_commit_rerun_test.rs",
];

fn tests_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests")
}

#[test]
fn every_file_in_a_group_is_a_module_of_its_main() {
    let mut missing = Vec::new();
    for group in fs::read_dir(tests_dir()).unwrap() {
        let dir = group.unwrap().path();
        let main = dir.join("main.rs");
        if !main.is_file() {
            continue;
        }
        let declared = fs::read_to_string(&main).unwrap();
        for file in fs::read_dir(&dir).unwrap() {
            let path = file.unwrap().path();
            let name = path.file_name().unwrap().to_str().unwrap().to_string();
            let Some(stem) = name.strip_suffix(".rs") else {
                continue;
            };
            if stem != "main" && !declared.lines().any(|l| l == format!("mod {stem};")) {
                missing.push(path.display().to_string());
            }
        }
    }
    assert!(
        missing.is_empty(),
        "never compiled: add `mod <name>;` to the group's main.rs for {missing:?}"
    );
}

/// The literal `memory://` names and registered function names a file uses
fn shared_names(text: &str) -> Vec<String> {
    let mut names = Vec::new();
    for (start, _) in text.match_indices("\"memory://") {
        let rest = &text[start + 1..];
        let name = &rest[..rest.find('"').unwrap()];
        if !name.contains('{') {
            names.push(name.to_string());
        }
    }
    for (start, _) in text.match_indices("fn name(&self)") {
        let rest = &text[start..];
        let open = rest.find('"').unwrap() + 1;
        let close = open + rest[open..].find('"').unwrap();
        names.push(format!("function {}", rest[open..close].to_uppercase()));
    }
    names
}

#[test]
fn no_two_files_of_a_group_share_a_database_or_function_name() {
    let mut shared = Vec::new();
    for group in fs::read_dir(tests_dir()).unwrap() {
        let dir = group.unwrap().path();
        if !dir.join("main.rs").is_file() {
            continue;
        }
        let mut owner = std::collections::HashMap::new();
        for file in fs::read_dir(&dir).unwrap() {
            let path = file.unwrap().path();
            if path.extension().is_none_or(|e| e != "rs") {
                continue;
            }
            for name in shared_names(&fs::read_to_string(&path).unwrap()) {
                let first = owner.entry(name.clone()).or_insert_with(|| path.clone());
                if *first != path {
                    shared.push(format!(
                        "{name}: {} and {}",
                        first.display(),
                        path.display()
                    ));
                }
            }
        }
    }
    shared.sort();
    shared.dedup();
    assert!(
        shared.is_empty(),
        "tests of one group run in one process under cargo test, rename one side: {shared:#?}"
    );
}

#[test]
fn a_top_level_test_file_is_one_that_needs_a_binary_of_its_own() {
    let mut extra = Vec::new();
    for file in fs::read_dir(tests_dir()).unwrap() {
        let path = file.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap().to_string();
        if !name.ends_with(".rs") || OWN_BINARIES.contains(&name.as_str()) {
            continue;
        }
        // CI's allocation step finds these files by this line, at its start
        if !fs::read_to_string(&path)
            .unwrap()
            .lines()
            .any(|l| l.starts_with("#[global_allocator]"))
        {
            extra.push(name);
        }
    }
    assert!(
        extra.is_empty(),
        "each top-level file links a binary of its own: move {extra:?} into the group under tests/ it tests"
    );
}

/// The modules of src/, the lowest layer first; those of one layer may read
/// each other
const LAYERS: &[&[&str]] = &[
    &["common", "core"],
    &["functions"],
    &["parser"],
    &["expr"],
    &["storage"],
    &["optimizer"],
    &["planner"],
    &["executor"],
    &["api"],
    &["ffi", "wasm"],
];

/// The files of src/ outside the layers: the crate root and its tools
const NO_LAYER: &[&str] = &["bin", "heap_profile", "lib", "test_failpoints"];

/// The macros a layer below the API reads: one is always at the crate root
const ROOT_MACROS: &[&str] = &["validate_arg_count"];

/// The reads of a higher layer still to be moved, as a file, the path it
/// reads, each name of a group included, and how many times. A line leaves
/// with its read; none is added
const UPWARD_READS: &[(&str, &str, usize)] = &[];

fn layer(module: &str) -> Option<usize> {
    LAYERS.iter().position(|layer| layer.contains(&module))
}

/// `text` without its comment lines and its `#[cfg(test)]` modules, as
/// rustfmt lays them out
fn shipped(text: &str) -> String {
    let mut kept = String::new();
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        if line.trim_start().starts_with("//") {
            continue;
        }
        if line.trim() != "#[cfg(test)]" {
            kept.extend([line, "\n"]);
            continue;
        }
        let Some(item) = lines.next() else { break };
        if item.contains("mod ") && item.ends_with('{') {
            let close = format!("{}}}", &item[..item.len() - item.trim_start().len()]);
            lines.by_ref().find(|line| *line == close);
        } else {
            kept.extend([item, "\n"]);
        }
    }
    kept
}

/// How many modules written inside the file are open where `before` ends, as
/// rustfmt lays them out
fn open_modules(before: &str) -> usize {
    let mut open: Vec<&str> = Vec::new();
    for line in before.lines() {
        let item = line.trim_start();
        let indent = &line[..line.len() - item.len()];
        let named = item.strip_prefix("pub").map_or(item, |rest| {
            rest.trim_start_matches(|c| c != ' ').trim_start()
        });
        if named.starts_with("mod ") && item.ends_with('{') {
            open.push(indent);
        } else if item == "}" && open.last() == Some(&indent) {
            open.pop();
        }
    }
    open.len()
}

/// The path `rest` starts with, a `{group}` or `*` it ends in included, on
/// one line whatever its layout
fn whole_path(rest: &str) -> String {
    let name = |c: char| c.is_alphanumeric() || c == '_' || c == ':';
    let end = rest.find(|c| !name(c)).unwrap_or(rest.len());
    let (path, tail) = rest.split_at(end);
    if !path.is_empty() && !path.ends_with("::") {
        return path.to_string();
    }
    if tail.starts_with('*') {
        return format!("{path}*");
    }
    let mut open = 0;
    let close = tail.find(|c| {
        open += i32::from(c == '{') - i32::from(c == '}');
        open == 0
    });
    let group = &tail[..close.map_or(0, |at| at + 1)];
    let group = group.split_whitespace().collect::<Vec<_>>().join(" ");
    let group = group.replace("{ ", "{").replace(", }", "}");
    format!("{path}{}", group.replace(" }", "}"))
}

/// Each path from the crate root `text` spells, by `crate::` or by as many
/// `super::` as its file, `depth` modules down, has above it. A `super::`
/// inside a group is taken for one that reaches the root
fn root_paths(text: &str, depth: usize) -> Vec<String> {
    let word = |c: char| c.is_alphanumeric() || c == '_';
    let mut paths = Vec::new();
    for root in ["crate::", "super::"] {
        for (start, _) in text.match_indices(root) {
            let before = &text[..start];
            if before.ends_with(word) || before.ends_with("::") {
                continue;
            }
            let mut rest = &text[start + root.len()..];
            let mut supers = usize::from(root == "super::");
            while let Some(above) = rest.strip_prefix("super::") {
                rest = above;
                supers += 1;
            }
            let path = whole_path(rest);
            if root == "crate::" || supers >= depth + open_modules(before) {
                paths.push(path);
            } else if path.contains("super::") {
                paths.push(path[path.find('{').unwrap()..].to_string());
            }
        }
    }
    paths
}

fn source_files(dir: &Path, files: &mut Vec<std::path::PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            source_files(&path, files);
        } else if path.extension().is_some_and(|e| e == "rs") {
            files.push(path);
        }
    }
}

fn misplaced_failpoint_read(read: &str, own: usize) -> bool {
    let group = read.strip_prefix('{').unwrap_or(read);
    let mut braces = 0;
    group
        .split(|c| {
            braces += i32::from(c == '{') - i32::from(c == '}');
            c == ',' && braces == 0
        })
        .any(|path| {
            let path = path
                .trim()
                .trim_end_matches('}')
                .trim_end()
                .trim_start_matches("super::");
            let (module, rest) = path.split_once("::").unwrap_or((path, ""));
            let module = module.split_whitespace().next().unwrap_or("");
            module == "test_failpoints"
                || layer(module).is_some_and(|from| from > own)
                    && rest
                        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                        .any(|name| name == "failpoints")
        })
}

#[test]
fn grouped_failpoint_imports_obey_the_layer_boundary() {
    let own = layer("storage").unwrap();
    let misplaced = |text: &str| {
        root_paths(text, 2)
            .iter()
            .any(|read| misplaced_failpoint_read(read, own))
    };
    let forbidden = [
        "use crate::{storage, test_failpoints as fp};",
        "use super::{super::test_failpoints::count_ids_walked, Other};",
        "use super::{super::executor::failpoints::program_statement_done, Other};",
    ];
    let rejected: Vec<_> = forbidden
        .into_iter()
        .filter(|text| misplaced(text))
        .collect();
    assert_eq!(rejected, forbidden);
    assert!(!misplaced(
        "use super::{super::common::failpoints as fp, Other};"
    ));
}

#[test]
fn layers_read_failpoints_only_from_their_own_layer_or_below() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    source_files(&src, &mut files);
    let mut invalid = Vec::new();
    for path in files {
        let relative = path.strip_prefix(&src).unwrap();
        let module = relative.iter().next().unwrap().to_str().unwrap();
        let Some(own) = layer(module.trim_end_matches(".rs")) else {
            continue;
        };
        let depth = relative.iter().count() - usize::from(path.ends_with("mod.rs"));
        let text = fs::read_to_string(&path).unwrap();
        let text: String = text
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .flat_map(|line| [line, "\n"])
            .collect();
        for read in root_paths(&text, depth) {
            if misplaced_failpoint_read(&read, own) {
                invalid.push(format!("{}: {read}", relative.display()));
            }
        }
    }
    invalid.sort_unstable();
    assert!(
        invalid.is_empty(),
        "read failpoints from defining modules in the same layer or below:\n{}",
        invalid.join("\n")
    );
}

#[test]
fn no_module_reads_a_layer_above_its_own() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let api = layer("api").unwrap();
    let mut files = Vec::new();
    source_files(&src, &mut files);
    let mut upward = BTreeMap::new();
    for path in files {
        let parts: Vec<&str> = path
            .strip_prefix(&src)
            .unwrap()
            .iter()
            .map(|part| part.to_str().unwrap())
            .collect();
        let module = parts[0].trim_end_matches(".rs");
        if NO_LAYER.contains(&module) || path.ends_with("tests.rs") {
            continue;
        }
        let own = layer(module).unwrap_or_else(|| panic!("give src/{module} a layer"));
        let depth = parts.len() - usize::from(path.ends_with("mod.rs"));
        let text = shipped(&fs::read_to_string(&path).unwrap());
        for read in root_paths(&text, depth) {
            let first = read.split("::").next().unwrap();
            let from = layer(first);
            assert!(
                from.is_some()
                    || own >= api && !first.starts_with(['{', '*'])
                    || NO_LAYER.contains(&first)
                    || ROOT_MACROS.contains(&first),
                "{}: `{read}` is read from the crate root, which hides its layer: name its module",
                path.display()
            );
            if from.is_some_and(|read| read > own) {
                *upward
                    .entry((parts.join("/"), read.to_string()))
                    .or_insert(0) += 1;
            }
        }
    }
    let listed: BTreeMap<_, _> = UPWARD_READS
        .iter()
        .map(|(file, read, times)| ((file.to_string(), read.to_string()), *times))
        .collect();
    assert_eq!(
        upward, listed,
        "left, the reads of a higher layer found: move a new one down, and take one that is gone off UPWARD_READS"
    );
}

#[test]
fn a_read_of_a_higher_layer_is_seen_in_each_spelling() {
    let text = "use crate::api::Database;\n\
                // crate::ffi is only named here\n\
                fn f(p: &crate::ParamVec) { super::super::executor::run(super::near()) }\n\
                #[cfg(test)]\n\
                mod tests {\n    use crate::wasm::Db;\n}\n\
                #[cfg(test)]\n\
                use crate::ffi::Handle;\n";
    let text = shipped(text);
    assert_eq!(
        root_paths(&text, 2),
        ["api::Database", "ParamVec", "ffi::Handle", "executor::run"]
    );
}

#[test]
fn a_super_chain_that_reaches_the_root_is_read_as_crate() {
    // As src/parser/ast/mod.rs spells them, two modules down
    let read = |text: &str| root_paths(text, 2);
    assert_eq!(read("use super::super::Database;"), ["Database"]);
    assert_eq!(read("use super::super::*;"), ["*"]);
    assert_eq!(
        read("use super::super::{api::Database, executor::Executor};"),
        ["{api::Database, executor::Executor}"]
    );
    assert_eq!(
        read("use super::{super::api::Database, token::Token};"),
        ["{super::api::Database, token::Token}"]
    );
    let below_the_root = [
        "use super::token::Token;",
        "use super::{ast::Expression, token::Token};",
        "pub(crate) mod kind {\n    use super::super::DataType;\n}",
    ];
    for text in below_the_root {
        assert!(read(text).is_empty(), "{text}");
    }
    assert_eq!(
        read("mod kind {\n}\nuse super::super::Database;"),
        ["Database"]
    );
}

#[test]
fn a_group_is_read_with_each_of_its_names() {
    let read = |group: &str| root_paths(&format!("use crate::executor::expression::{group};"), 3);
    let listed = "executor::expression::{ArgumentProgram, ArgumentRun}";
    assert_eq!(read("{ArgumentProgram, ArgumentRun}"), [listed]);
    assert_eq!(
        read("{\n    ArgumentProgram,\n    ArgumentRun,\n}"),
        [listed]
    );
    assert_ne!(
        read("{ArgumentProgram, ArgumentRun, ExprCompiler}"),
        [listed]
    );
    assert_ne!(read("{ArgumentProgram, ExprCompiler}"), [listed]);
    assert_eq!(read("*"), ["executor::expression::*"]);
}
