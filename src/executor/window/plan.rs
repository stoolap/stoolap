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

//! The plan of a statement's windows: its select list, calls and OVER clauses

use super::*;

/// The prefix of the name a window function's result column carries inside
/// the executor: unwritable, so no column a statement names shares it
const WINDOW_COLUMN: &str = "\u{0}wf#";

/// Whether this expression yields the same value every time it is evaluated
/// against the same row within the statement
fn expr_is_deterministic(expr: &Expression, registry: &FunctionRegistry) -> bool {
    expression_volatility(expr, registry) != Volatility::PerCall
}

/// Identity of one ORDER BY item: the expression as written, direction and
/// NULLS placement
type OrderByItemKey = (ExprKey, bool, Option<bool>);
pub(super) type OrderByKey = SmallVec<[OrderByItemKey; 2]>;

/// Identity of a whole OVER clause: partition items then ORDER BY items
pub(super) type OverClauseKey = (SmallVec<[ExprKey; 2]>, OrderByKey);

/// Information about a window function call in a SELECT list
#[derive(Clone, Debug)]
pub struct WindowFunctionInfo {
    /// The window function name (ROW_NUMBER, RANK, etc.)
    pub name: String,
    /// Arguments to the function (for LEAD, LAG, NTILE)
    pub arguments: Vec<Expression>,
    /// Partition by column names (simple identifiers only, for fast-path lookups)
    pub partition_by: Vec<String>,
    /// Original PARTITION BY expressions (includes function calls, complex exprs)
    pub partition_by_exprs: Vec<Expression>,
    /// Order by expressions
    pub order_by: Vec<OrderByExpression>,
    /// Window frame specification (e.g., ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING)
    pub frame: Option<WindowFrame>,
    /// Result column name (may include alias)
    pub column_name: String,
    /// Whether DISTINCT was specified (for COUNT(DISTINCT col) OVER())
    pub is_distinct: bool,
    /// The aggregate's FILTER (WHERE ...) clause
    pub filter: Option<Box<Expression>>,
    /// The aggregate's own ORDER BY, for an aggregate that orders its input
    pub call_order_by: Box<[OrderByExpression]>,
    /// An aggregate's arguments after the first, read once for the statement
    pub extra_args: Vec<Value>,
    /// The error one of them gave, reported once there is a row to aggregate
    pub extra_error: Option<Error>,
    /// Whether they are read for each row instead, one of them not one
    /// value for the call
    pub(crate) row_args: bool,
    /// The structural identity of its ORDER BY, and of its whole OVER
    /// clause, which caches of sorted values and partitions are keyed by
    pub(crate) order_key: OrderByKey,
    pub(crate) over_key: OverClauseKey,
    /// Its programs when a held plan holds it
    pub(crate) held: Option<Arc<WindowPrograms>>,
}

/// What a windowed statement computes over rows of known columns, which no
/// row and no run changes: its window functions and how each output
/// column is made of them
pub(crate) struct WindowPlan<'s> {
    /// The statement, a window only its ORDER BY reads added to its items
    pub(super) stmt: std::borrow::Cow<'s, SelectStatement>,
    /// The items the statement wrote, before the ORDER BY's own windows
    pub(super) written_items: usize,
    pub(super) window_functions: Vec<WindowFunctionInfo>,
    /// Every OVER clause shares its partitions, one partition map serving all
    pub(super) streams: bool,
    pub(super) col_index_map: StringMap<usize>,
    pub(super) select_items: Vec<SelectItem>,
    /// The item each output column computes, for the ORDER BY's layout
    pub(super) item_of: Vec<usize>,
    /// Each item with windows inside it, the windows read as columns
    pub(super) transformed: Vec<Option<Expression>>,
    /// The input columns, then the windows an expression item reads
    pub(super) extended_columns: Vec<String>,
    pub(super) added_wf_names: Vec<String>,
    /// The item programs, when a prepared statement holds them
    pub(super) held: Option<Arc<ItemPrograms>>,
}

impl WindowPlan<'_> {
    /// This plan holding the programs `held` keeps for its statement, each
    /// compiled by its first run
    fn holding(mut self, held: &HeldWindow) -> Self {
        let PlanPrograms { windows, items } = held.0.get_or_init(|| {
            let windows = (self.window_functions.iter())
                .map(|wf| {
                    Arc::new(WindowPrograms {
                        partition: held_programs(wf.partition_by_exprs.len()),
                        order: held_programs(wf.order_by.len()),
                        call_order: held_programs(wf.call_order_by.len()),
                        args: held_programs(wf.arguments.len().saturating_sub(1)),
                        extra: (1..wf.arguments.len()).map(|_| HeldOnce::new()).collect(),
                        ..WindowPrograms::default()
                    })
                })
                .collect();
            let base = (self.select_items.iter())
                .filter(|item| matches!(item.source, SelectItemSource::Expression(_)))
                .count();
            let items = Arc::new(ItemPrograms {
                base: held_programs(base),
                ext: held_programs(self.transformed.iter().flatten().count()),
                items: held_programs(self.select_items.len()),
            });
            PlanPrograms { windows, items }
        });
        debug_assert_eq!(windows.len(), self.window_functions.len());
        debug_assert_eq!(items.items.len(), self.select_items.len());
        for (wf, held) in self.window_functions.iter_mut().zip(windows.iter()) {
            wf.held = Some(Arc::clone(held));
        }
        self.held = Some(Arc::clone(items));
        self
    }
}

impl std::fmt::Debug for WindowPlan<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindowPlan")
            .field("windows", &self.window_functions.len())
            .field("items", &self.select_items.len())
            .finish_non_exhaustive()
    }
}

/// Information about a SELECT list item for window function processing
pub struct SelectItem {
    pub output_name: String,
    pub source: SelectItemSource,
}

/// Source of a SELECT item value
#[allow(clippy::large_enum_variant)]
pub enum SelectItemSource {
    BaseColumn(usize),
    /// Window function name - stored in lowercase for O(1) lookup in window_value_map
    WindowFunction(String),
    Expression(Expression),
    /// Expression containing one or more window functions.
    /// Stores (expression, list_of_window_function_names_lowercase).
    /// Each Window node in the expression is replaced with a placeholder identifier
    /// referencing the corresponding name at the same index.
    ExpressionWithWindow(Expression, Vec<String>),
}

/// The definition among `defs` that `window` names and resolves to, by its
/// position, and whether the window reads that definition's ORDER BY and frame
fn definition_read(
    window: &WindowExpression,
    defs: &[WindowDefinition],
) -> Option<(usize, bool, bool)> {
    let (Some((at, def)), Some((_, order_by, frame))) = (window.named(defs), window.resolved(defs))
    else {
        return None;
    };
    let frame_read = frame.is_some_and(|f| def.frame.as_ref().is_some_and(|d| std::ptr::eq(f, d)));
    Some((
        at,
        std::ptr::eq(order_by, def.order_by.as_slice()),
        frame_read,
    ))
}

impl Executor {
    /// Execute SELECT with window functions
    /// Accepts &[(i64, Row)] to allow RowVec to be passed directly via deref
    /// The window functions ORDER BY reads that no select column is named
    /// for, each as a column named by its identity, so the sort finds it by
    /// that and the projection drops it afterwards
    pub(crate) fn hidden_order_by_windows(stmt: &SelectStatement) -> Vec<Expression> {
        let mut keys: Vec<ExprKey> = Vec::new();
        stmt.order_by
            .iter()
            .map(|ob| &ob.expression)
            .filter(|expr| {
                super::query_classification::QueryClassification::expression_has_window_function(
                    expr,
                )
            })
            .filter_map(|expr| {
                // Named by its identity, which the sort reads, so a visible
                // column that only writes alike is never taken for it
                let key = ExprKey::of(expr);
                let carried = keys.contains(&key)
                    || stmt.columns.iter().any(|c| match c {
                        Expression::Aliased(a) => ExprKey::of(&a.expression) == key,
                        _ => false,
                    });
                if carried {
                    return None;
                }
                keys.push(key);
                let name = key.hidden_column_name();
                let token = crate::parser::token::Token::new(
                    crate::parser::token::TokenType::Identifier,
                    name.clone(),
                    crate::parser::token::Position::default(),
                );
                Some(Expression::Aliased(crate::parser::ast::AliasedExpression {
                    token: token.clone(),
                    expression: Box::new(expr.clone()),
                    alias: crate::parser::ast::Identifier::new(token, name),
                }))
            })
            .collect()
    }

    /// `stmt` with each window only its ORDER BY reads added to its items
    pub(super) fn with_hidden_order_by_windows(
        stmt: &SelectStatement,
    ) -> std::borrow::Cow<'_, SelectStatement> {
        let hidden = Self::hidden_order_by_windows(stmt);
        if hidden.is_empty() {
            return std::borrow::Cow::Borrowed(stmt);
        }
        let mut extended = stmt.clone();
        extended.columns.extend(hidden);
        std::borrow::Cow::Owned(extended)
    }

    /// The window plan of a windowed statement a prepared plan runs, over
    /// rows of `columns`, made once with the statement and holding the
    /// programs `held` keeps for it; None, read nothing, when a run would
    /// change it
    pub(crate) fn prepared_window_plan(
        &self,
        stmt: &SelectStatement,
        columns: &[String],
        ctx: &ExecutionContext,
        held: &HeldWindow,
    ) -> Result<Option<WindowPlan<'static>>> {
        let extended = Self::with_hidden_order_by_windows(stmt).into_owned();
        // An argument after the first that is no literal is read with the
        // run's parameters, a subquery answered, as the plan is made
        let mut windows = Vec::new();
        for item in &extended.columns {
            Self::collect_all_windows_in_expression(item, &mut windows);
        }
        let fixed = windows.iter().all(|window| {
            let arguments = &window.function.arguments;
            super::aggregation::extra_args_literal(arguments)
                && !arguments.iter().any(has_subqueries)
        });
        if !fixed {
            return Ok(None);
        }
        self.window_plan(
            std::borrow::Cow::Owned(extended),
            (columns, columns.len(), stmt.columns.len()),
            &KeyMap::default(),
            (ctx, None, Some(held)),
        )
        .map(Some)
    }

    /// The window plan of `stmt` over rows of `base_columns`, of which the
    /// first `visible_columns` are the read's own, its first `written_items`
    /// items the ones it wrote; holding the programs `held` keeps for it,
    /// through which it reads each aggregate's later arguments
    pub(super) fn window_plan<'s>(
        &self,
        stmt: std::borrow::Cow<'s, SelectStatement>,
        (base_columns, visible_columns, written_items): (&[String], usize, usize),
        group_slots: &KeyMap<ExprKey, usize>,
        (ctx, blocks, held): (
            &ExecutionContext,
            Option<&dyn SubqueryExecutor>,
            Option<&HeldWindow>,
        ),
    ) -> Result<WindowPlan<'s>> {
        // Parse window functions from the SELECT list
        let read = held.is_none().then_some((ctx, blocks));
        let window_functions = self.parse_window_functions(&stmt, base_columns, read)?;
        // Over groups each name was bound to its source when the rows were grouped
        if group_slots.is_empty() {
            let parts = window_functions.iter().flat_map(|wf| {
                wf.arguments
                    .iter()
                    .chain(&wf.partition_by_exprs)
                    .chain(wf.order_by.iter().map(|o| &o.expression))
                    .chain(wf.call_order_by.iter().map(|o| &o.expression))
                    .chain(wf.filter.as_deref())
            });
            refuse_ambiguous_inputs(&stmt, base_columns, parts)?;
        }

        // LIMIT pushdown for PARTITION BY queries is safe only when there is
        // no top-level ORDER BY, when every window function shares the same
        // PARTITION BY, and when no OVER clause is volatile. The streamed
        // rows meet the LIMIT before DISTINCT runs, so DISTINCT keeps it off
        let streams = window_functions
            .iter()
            .all(|wf| self.over_clause_is_shareable(wf))
            && stmt.order_by.is_empty()
            && stmt.offset.is_none()
            && !stmt.distinct
            && stmt.distinct_on.is_empty()
            && window_functions
                .iter()
                .any(|wf| !wf.partition_by_exprs.is_empty())
            && Self::all_partitions_match(&window_functions);

        let col_index_map = build_column_index_map(base_columns);

        // Parse the SELECT list to determine output column order
        let laid_out = !stmt.order_by.is_empty() || !stmt.distinct_on.is_empty();
        let mut item_of = Vec::new();
        let select_items = self.parse_select_list_for_window(
            &stmt,
            base_columns,
            visible_columns,
            &window_functions,
            group_slots,
            laid_out.then_some(&mut item_of),
        );

        // Each window inside an expression item is read as a column of its own
        let transformed: Vec<Option<Expression>> = select_items
            .iter()
            .map(|item| match &item.source {
                SelectItemSource::ExpressionWithWindow(expr, wf_names) => {
                    let mut counter = 0;
                    Some(Self::replace_windows_with_identifiers(
                        expr,
                        wf_names,
                        &mut counter,
                    ))
                }
                _ => None,
            })
            .collect();
        let mut extended_columns = base_columns.to_vec();
        let mut added_wf_names: Vec<String> = Vec::new();
        for item in &select_items {
            if let SelectItemSource::ExpressionWithWindow(_, wf_names) = &item.source {
                for wf_name in wf_names {
                    if !added_wf_names.contains(wf_name) {
                        extended_columns.push(wf_name.clone());
                        added_wf_names.push(wf_name.clone());
                    }
                }
            }
        }
        let plan = WindowPlan {
            stmt,
            written_items,
            window_functions,
            streams,
            col_index_map,
            select_items,
            item_of,
            transformed,
            extended_columns,
            added_wf_names,
            held: None,
        };
        let Some(held) = held else {
            return Ok(plan);
        };
        let mut plan = plan.holding(held);
        for wf in &mut plan.window_functions {
            if global_registry().is_aggregate(&wf.name) && !wf.row_args {
                let later = wf.arguments.get(1..).unwrap_or_default();
                let held = wf.held.as_deref().map(|held| &*held.extra);
                let read = aggregate_extra_args(later, Some(ctx), blocks, held)?;
                (wf.extra_args, wf.extra_error) = read;
            }
        }
        Ok(plan)
    }

    /// Parse SELECT list to determine output order and sources, and into
    /// `item_of` the SELECT item each output column comes from
    fn parse_select_list_for_window(
        &self,
        stmt: &SelectStatement,
        base_columns: &[String],
        visible_columns: usize,
        window_functions: &[WindowFunctionInfo],
        group_slots: &KeyMap<ExprKey, usize>,
        mut item_of: Option<&mut Vec<usize>>,
    ) -> Vec<SelectItem> {
        let col_index_map = build_column_index_map(base_columns);

        let mut items = Vec::new();
        let mut wf_idx = 0;

        for (item, col_expr) in stmt.columns.iter().enumerate() {
            match col_expr {
                Expression::Window(_) => {
                    // Window function - use pre-computed values, named as written
                    let output_name = super::utils::expression_to_string(col_expr);
                    let key = if wf_idx < window_functions.len() {
                        window_functions[wf_idx].column_name.to_lowercase()
                    } else {
                        output_name.to_lowercase()
                    };
                    items.push(SelectItem {
                        output_name,
                        source: SelectItemSource::WindowFunction(key),
                    });
                    wf_idx += 1;
                }
                Expression::Aliased(aliased) => {
                    if let Expression::Window(_) = aliased.expression.as_ref() {
                        // Aliased window function
                        let key = if wf_idx < window_functions.len() {
                            window_functions[wf_idx].column_name.to_lowercase()
                        } else {
                            aliased.alias.value.to_string().to_lowercase()
                        };
                        items.push(SelectItem {
                            output_name: aliased.alias.value.to_string(),
                            source: SelectItemSource::WindowFunction(key),
                        });
                        wf_idx += 1;
                    } else if let Expression::Identifier(_) = aliased.expression.as_ref() {
                        // Aliased column reference
                        if let Some(idx) =
                            base_column(&aliased.expression, &col_index_map, group_slots)
                        {
                            items.push(SelectItem {
                                output_name: aliased.alias.value.to_string(),
                                source: SelectItemSource::BaseColumn(idx),
                            });
                        } else {
                            items.push(SelectItem {
                                output_name: aliased.alias.value.to_string(),
                                source: SelectItemSource::Expression(
                                    aliased.expression.as_ref().clone(),
                                ),
                            });
                        }
                    } else {
                        // Collect all embedded window functions
                        let mut embedded_windows = Vec::new();
                        Self::collect_all_windows_in_expression(
                            aliased.expression.as_ref(),
                            &mut embedded_windows,
                        );
                        if !embedded_windows.is_empty() {
                            let mut wf_names = Vec::with_capacity(embedded_windows.len());
                            for _ in &embedded_windows {
                                let name = if wf_idx < window_functions.len() {
                                    window_functions[wf_idx].column_name.to_lowercase()
                                } else {
                                    format!("{WINDOW_COLUMN}{wf_idx}")
                                };
                                wf_names.push(name);
                                wf_idx += 1;
                            }
                            items.push(SelectItem {
                                output_name: aliased.alias.value.to_string(),
                                source: SelectItemSource::ExpressionWithWindow(
                                    aliased.expression.as_ref().clone(),
                                    wf_names,
                                ),
                            });
                        } else if let Expression::FunctionCall(_) = aliased.expression.as_ref() {
                            // An aggregate computed before the window reads its slot
                            if let Some(&idx) = group_slots.get(&ExprKey::of(&aliased.expression)) {
                                items.push(SelectItem {
                                    output_name: aliased.alias.value.to_string(),
                                    source: SelectItemSource::BaseColumn(idx),
                                });
                            } else {
                                items.push(SelectItem {
                                    output_name: aliased.alias.value.to_string(),
                                    source: SelectItemSource::Expression(
                                        aliased.expression.as_ref().clone(),
                                    ),
                                });
                            }
                        } else {
                            items.push(SelectItem {
                                output_name: aliased.alias.value.to_string(),
                                source: SelectItemSource::Expression(
                                    aliased.expression.as_ref().clone(),
                                ),
                            });
                        }
                    }
                }
                // A column a star shows, read by its position under its name
                Expression::Column(column) => items.push(SelectItem {
                    output_name: column.name.value.to_string(),
                    source: SelectItemSource::BaseColumn(column.index as usize),
                }),
                Expression::Identifier(id) => {
                    // Simple column reference
                    if let Some(idx) = base_column(col_expr, &col_index_map, group_slots) {
                        items.push(SelectItem {
                            output_name: id.value.to_string(),
                            source: SelectItemSource::BaseColumn(idx),
                        });
                    } else {
                        // A name no column alone carries is compiled, which
                        // reads it as every compiled name is read
                        items.push(SelectItem {
                            output_name: id.value.to_string(),
                            source: SelectItemSource::Expression(col_expr.clone()),
                        });
                    }
                }
                Expression::QualifiedIdentifier(_) => {
                    if let Some(idx) = base_column(col_expr, &col_index_map, group_slots) {
                        items.push(SelectItem {
                            output_name: item_name(col_expr),
                            source: SelectItemSource::BaseColumn(idx),
                        });
                    } else {
                        // Column not found - treat as expression and let evaluator handle it
                        items.push(SelectItem {
                            output_name: item_name(col_expr),
                            source: SelectItemSource::Expression(col_expr.clone()),
                        });
                    }
                }
                Expression::Star(_) => {
                    // SELECT * - include all base columns but a row id slot
                    let columns = base_columns.iter().take(visible_columns).enumerate();
                    for (idx, col) in columns.filter(|(_, col)| *col != ROWID_SLOT) {
                        items.push(SelectItem {
                            output_name: col.clone(),
                            source: SelectItemSource::BaseColumn(idx),
                        });
                    }
                }
                Expression::QualifiedStar(qs) => {
                    let table_alias = stmt
                        .table_expr
                        .as_deref()
                        .and_then(get_table_alias_from_expr);
                    let visible = &base_columns[..visible_columns.min(base_columns.len())];
                    for_each_qualified_star_column(
                        visible,
                        &qs.qualifier,
                        table_alias.as_deref(),
                        |idx, start| {
                            if visible[idx] != ROWID_SLOT {
                                items.push(SelectItem {
                                    output_name: visible[idx][start..].to_string(),
                                    source: SelectItemSource::BaseColumn(idx),
                                })
                            }
                        },
                    );
                }
                Expression::FunctionCall(func) => {
                    // First check for embedded window functions (e.g., ABS(ROW_NUMBER() OVER (...)))
                    let mut embedded_windows = Vec::new();
                    Self::collect_all_windows_in_expression(col_expr, &mut embedded_windows);
                    if !embedded_windows.is_empty() {
                        let mut wf_names = Vec::with_capacity(embedded_windows.len());
                        for _ in &embedded_windows {
                            let name = if wf_idx < window_functions.len() {
                                window_functions[wf_idx].column_name.to_lowercase()
                            } else {
                                format!("{WINDOW_COLUMN}{wf_idx}")
                            };
                            wf_names.push(name);
                            wf_idx += 1;
                        }
                        items.push(SelectItem {
                            output_name: item_name(col_expr),
                            source: SelectItemSource::ExpressionWithWindow(
                                col_expr.clone(),
                                wf_names,
                            ),
                        });
                    } else {
                        // An aggregate computed before the window reads its slot
                        let source = match group_slots.get(&ExprKey::of_call(func)) {
                            Some(&idx) => SelectItemSource::BaseColumn(idx),
                            None => SelectItemSource::Expression(col_expr.clone()),
                        };
                        items.push(SelectItem {
                            output_name: item_name(col_expr),
                            source,
                        });
                    }
                }
                _ => {
                    // Other expressions - collect all embedded window functions
                    let mut embedded_windows = Vec::new();
                    Self::collect_all_windows_in_expression(col_expr, &mut embedded_windows);
                    if !embedded_windows.is_empty() {
                        let mut wf_names = Vec::with_capacity(embedded_windows.len());
                        for _ in &embedded_windows {
                            let name = if wf_idx < window_functions.len() {
                                window_functions[wf_idx].column_name.to_lowercase()
                            } else {
                                format!("{WINDOW_COLUMN}{wf_idx}")
                            };
                            wf_names.push(name);
                            wf_idx += 1;
                        }
                        items.push(SelectItem {
                            output_name: item_name(col_expr),
                            source: SelectItemSource::ExpressionWithWindow(
                                col_expr.clone(),
                                wf_names,
                            ),
                        });
                    } else {
                        items.push(SelectItem {
                            output_name: item_name(col_expr),
                            source: SelectItemSource::Expression(col_expr.clone()),
                        });
                    }
                }
            }
            if let Some(item_of) = item_of.as_deref_mut() {
                item_of.resize(items.len(), item);
            }
        }

        items
    }

    /// Parse window functions from SELECT list.
    /// Collects ALL window functions, including multiple ones nested in a single expression.
    /// An aggregate's later arguments are read as `read` says, else left unread
    fn parse_window_functions(
        &self,
        stmt: &SelectStatement,
        _base_columns: &[String],
        read: Option<(&ExecutionContext, Option<&dyn SubqueryExecutor>)>,
    ) -> Result<Vec<WindowFunctionInfo>> {
        let mut window_functions = Vec::new();
        let mut col_idx = 0;

        for col_expr in &stmt.columns {
            match col_expr {
                Expression::Window(window_expr) => {
                    let mut wf_info =
                        self.extract_window_function_info(window_expr, &stmt.window_defs, read)?;
                    // Two unaliased windows of the same function would share a
                    // name; the internal one is unique, the output keeps the
                    // function's own
                    wf_info.column_name = format!("{WINDOW_COLUMN}{col_idx}_0");
                    window_functions.push(wf_info);
                    col_idx += 1;
                }
                Expression::Aliased(aliased) => {
                    if let Expression::Window(window_expr) = aliased.expression.as_ref() {
                        let mut wf_info = self.extract_window_function_info(
                            window_expr,
                            &stmt.window_defs,
                            read,
                        )?;
                        // The alias is only the output name; the internal name
                        // cannot collide with an alias or another window
                        wf_info.column_name = format!("{WINDOW_COLUMN}{col_idx}_0");
                        window_functions.push(wf_info);
                    } else {
                        // Collect ALL window functions in the expression
                        let mut windows = Vec::new();
                        Self::collect_all_windows_in_expression(
                            aliased.expression.as_ref(),
                            &mut windows,
                        );
                        for (i, window_expr) in windows.into_iter().enumerate() {
                            let mut wf_info = self.extract_window_function_info(
                                window_expr,
                                &stmt.window_defs,
                                read,
                            )?;
                            wf_info.column_name = format!("{WINDOW_COLUMN}{col_idx}_{i}");
                            window_functions.push(wf_info);
                        }
                    }
                    col_idx += 1;
                }
                _ => {
                    let mut windows = Vec::new();
                    Self::collect_all_windows_in_expression(col_expr, &mut windows);
                    for (i, window_expr) in windows.into_iter().enumerate() {
                        let mut wf_info = self.extract_window_function_info(
                            window_expr,
                            &stmt.window_defs,
                            read,
                        )?;
                        wf_info.column_name = format!("{WINDOW_COLUMN}{col_idx}_{i}");
                        window_functions.push(wf_info);
                    }
                    col_idx += 1;
                }
            }
        }

        Ok(window_functions)
    }

    /// The named windows of `stmt` as its windows read them: the parts an
    /// OVER resolves to, the others emptied, and a window no OVER names left out
    pub(crate) fn used_window_defs(stmt: &SelectStatement) -> Vec<WindowDefinition> {
        if stmt.window_defs.is_empty() {
            return Vec::new();
        }
        // Whether each definition is named, and its ORDER BY and frame read
        let mut used = vec![(false, false, false); stmt.window_defs.len()];
        let mut windows: SmallVec<[&WindowExpression; 4]> = SmallVec::new();
        Self::windows_read(stmt, &mut windows);
        for window in windows {
            let Some((at, order_by, frame)) = definition_read(window, &stmt.window_defs) else {
                continue;
            };
            let read = &mut used[at];
            read.0 = true;
            read.1 |= order_by;
            read.2 |= frame;
        }
        stmt.window_defs
            .iter()
            .zip(used)
            .filter(|(_, (named, ..))| *named)
            .map(|(def, (_, order_by, frame))| WindowDefinition {
                name: def.name.clone(),
                partition_by: def.partition_by.clone(),
                order_by: if order_by {
                    def.order_by.clone()
                } else {
                    Vec::new()
                },
                frame: def.frame.clone().filter(|_| frame),
            })
            .collect()
    }

    /// `f` over each value of a named window of `stmt` that one of its
    /// windows reads, the parts [`Self::used_window_defs`] keeps, once for
    /// each window naming it
    pub(crate) fn try_for_each_used_window_value<'a, E>(
        stmt: &'a SelectStatement,
        f: &mut impl FnMut(&'a Expression) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        if stmt.window_defs.is_empty() {
            return Ok(());
        }
        let defs = &stmt.window_defs;
        for expr in Self::window_sites(stmt) {
            expr.try_for_each_window(&mut |window| {
                let Some((at, order_by, frame)) = definition_read(window, defs) else {
                    return Ok(());
                };
                let def = &defs[at];
                def.partition_by.iter().try_for_each(&mut *f)?;
                if order_by {
                    def.order_by.iter().try_for_each(|o| f(&o.expression))?;
                }
                match def.frame.as_ref().filter(|_| frame) {
                    Some(frame) => frame.offsets().try_for_each(&mut *f),
                    None => Ok(()),
                }
            })?;
        }
        Ok(())
    }

    /// Every window `stmt` reads, in its SELECT list, ORDER BY and DISTINCT
    /// ON, into `out`
    fn windows_read<'a>(stmt: &'a SelectStatement, out: &mut impl Extend<&'a WindowExpression>) {
        for expr in Self::window_sites(stmt) {
            Self::collect_all_windows_in_expression(expr, out);
        }
    }

    /// The expressions of `stmt` a window may stand in
    fn window_sites(stmt: &SelectStatement) -> impl Iterator<Item = &Expression> {
        stmt.columns
            .iter()
            .chain(stmt.order_by.iter().map(|ob| &ob.expression))
            .chain(&stmt.distinct_on)
    }

    /// Each window expression of `expr` outside its subqueries, in the order
    /// the children rule meets them, which `replace_windows_with_identifiers`
    /// replaces them in
    pub(crate) fn collect_all_windows_in_expression<'a>(
        expr: &'a Expression,
        out: &mut impl Extend<&'a WindowExpression>,
    ) {
        let _ = expr.try_for_each_window(&mut |window| {
            out.extend([window]);
            Ok::<(), ()>(())
        });
    }

    /// Replace window expressions in an expression tree with identifier references.
    /// Each Window node is replaced with a unique placeholder from `wf_names` in
    /// depth-first order (matching `collect_all_windows_in_expression`).
    pub(super) fn replace_windows_with_identifiers(
        expr: &Expression,
        wf_names: &[String],
        counter: &mut usize,
    ) -> Expression {
        use crate::parser::token::{Position, Token, TokenType};

        match expr {
            Expression::Window(_) => {
                let unknown = format!("{WINDOW_COLUMN}unknown");
                let name = wf_names
                    .get(*counter)
                    .map_or(unknown.as_str(), |s| s.as_str());
                *counter += 1;
                let dummy_token = Token::new(TokenType::Identifier, name, Position::new(0, 0, 0));
                Expression::Identifier(Identifier::new(dummy_token, name.to_string()))
            }
            other => {
                let replaced = other.try_map_children(&mut |child| {
                    Ok::<_, std::convert::Infallible>(Self::replace_windows_with_identifiers(
                        child, wf_names, counter,
                    ))
                });
                match replaced {
                    Ok(replaced) => replaced,
                    Err(never) => match never {},
                }
            }
        }
    }

    /// Extract window function info from WindowExpression
    fn extract_window_function_info(
        &self,
        window_expr: &WindowExpression,
        window_defs: &[WindowDefinition],
        read: Option<(&ExecutionContext, Option<&dyn SubqueryExecutor>)>,
    ) -> Result<WindowFunctionInfo> {
        let func = &window_expr.function;

        let (partition_by_exprs, order_by, frame) = match window_expr.resolved(window_defs) {
            Some((partition_by, order_by, frame)) => {
                (partition_by.to_vec(), order_by.to_vec(), frame.cloned())
            }
            None => {
                let name = window_expr.window_ref.as_deref().unwrap_or_default();
                return Err(Error::NotSupported(format!(
                    "Unknown window name: {}",
                    name
                )));
            }
        };

        // Extract partition by column names (identifiers only, for fast-path)
        // For qualified identifiers (e.g., l.grp), keep the full qualified name
        // to properly match columns from JOINs
        let partition_by: Vec<String> = partition_by_exprs
            .iter()
            .filter_map(|e| match e {
                Expression::Identifier(id) => Some(id.value.to_string()),
                Expression::QualifiedIdentifier(qid) => {
                    Some(qualified(&qid.qualifier.value, &qid.name.value))
                }
                _ => None,
            })
            .collect();

        // Build column name
        let column_name = format!("{}()", func.function);
        let aggregate = global_registry().is_aggregate(&func.function);
        let row_args = aggregate
            && super::aggregation::row_args(&func.arguments, read.and_then(|(_, blocks)| blocks))
                .is_some();
        let (extra_args, extra_error) = match read {
            Some((ctx, blocks)) if aggregate && !row_args => {
                let later = func.arguments.get(1..).unwrap_or_default();
                super::aggregation::aggregate_extra_args(later, Some(ctx), blocks, None)?
            }
            _ => (Vec::new(), None),
        };

        // OPTIMIZATION: func.function is already uppercase from parsing
        let order_key = Self::order_by_cache_key(&order_by);
        let over_key = Self::over_clause_cache_key(&partition_by_exprs, order_key.clone());
        Ok(WindowFunctionInfo {
            name: func.function.to_string(),
            arguments: func.arguments.clone(),
            partition_by,
            partition_by_exprs: partition_by_exprs.to_vec(),
            order_by,
            frame,
            column_name,
            is_distinct: func.is_distinct,
            filter: func.filter.clone(),
            call_order_by: func.order_by.clone().into_boxed_slice(),
            extra_args,
            extra_error,
            row_args,
            order_key,
            over_key,
            held: None,
        })
    }

    /// Structural cache key for a (PARTITION BY, ORDER BY) pair; window
    /// functions sharing both reuse one partition map and one sort
    fn over_clause_cache_key(partition_by: &[Expression], order_key: OrderByKey) -> OverClauseKey {
        let partition = partition_by.iter().map(ExprKey::exact).collect();
        (partition, order_key)
    }

    /// Window functions whose OVER clause contains a volatile expression
    /// (RANDOM, UUID, NOW, ...) must not share partitions: each function
    /// evaluates its own draw
    pub(super) fn over_clause_is_shareable(&self, wf: &WindowFunctionInfo) -> bool {
        wf.partition_by_exprs
            .iter()
            .all(|e| expr_is_deterministic(e, global_registry()))
            && wf
                .order_by
                .iter()
                .all(|ob| expr_is_deterministic(&ob.expression, global_registry()))
    }

    /// Structural identity of an ORDER BY clause. Rendered SQL cannot
    /// serve here: Display prints bare positional parameters as "?"
    /// without their index, so two clauses binding different values
    /// would share a cache entry.
    #[inline]
    fn order_by_cache_key(order_by: &[OrderByExpression]) -> OrderByKey {
        order_by
            .iter()
            .map(|ob| (ExprKey::exact(&ob.expression), ob.ascending, ob.nulls_first))
            .collect()
    }

    /// Check that ALL window functions share the exact same PARTITION BY clause.
    /// Returns false if any window function is unpartitioned (global) or uses a
    /// different partition scheme, because the streaming path builds only one
    /// partition map and computes per-partition subsets.
    fn all_partitions_match(window_functions: &[WindowFunctionInfo]) -> bool {
        let mut canonical: Option<SmallVec<[ExprKey; 2]>> = None;
        for wf in window_functions {
            // A global (unpartitioned) window must see all rows, so
            // per-partition streaming is unsafe.
            if wf.partition_by_exprs.is_empty() {
                return false;
            }
            // Same identity the partition cache uses, per item
            let key: SmallVec<[ExprKey; 2]> =
                wf.partition_by_exprs.iter().map(ExprKey::exact).collect();
            match &canonical {
                None => canonical = Some(key),
                Some(c) if c != &key => return false,
                _ => {}
            }
        }
        canonical.is_some()
    }
}
