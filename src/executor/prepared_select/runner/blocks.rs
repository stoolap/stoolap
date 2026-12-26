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

use super::*;

impl PreparedRunner<'_> {
    /// A scalar block's value for a call from `caller` at `site`
    pub(super) fn scalar_at(
        &self,
        subquery_index: u16,
        caller: &ExecuteContext,
        site: &HoleSet,
    ) -> Result<Value> {
        let index = subquery_index as usize;
        let sq = self
            .prepared
            .subqueries
            .get(index)
            .ok_or_else(|| Error::internal("unknown prepared subquery"))?;
        if sq.uncorrelated()
            && let Some(value) = self.blocks[index].value.borrow().as_ref()
        {
            return Ok(value.clone());
        }
        let call = self.parent_call(sq);
        if let Some(BlockAnswer::Value(value)) = self.answered(index, call) {
            return Ok(value);
        }
        self.ctx.charge(DeadlineSite::Block, 1)?;
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::prepared_scalar_next();
        if let Answer::Statement(kept, block) = &sq.answer {
            let read = || {
                let mut rows = self.block_statement(index, block, caller, site, false)?;
                let mut value = None;
                while rows.next() {
                    if value.is_some() {
                        return Err(more_than_one_row());
                    }
                    value = Some(first_value(rows.take_row()));
                }
                if let Some(e) = rows.last_error() {
                    return Err(e);
                }
                Ok(value.unwrap_or_else(Value::null_unknown))
            };
            if !sq.uncorrelated() {
                return read();
            }
            let answer =
                self.read_once(index, || self.kept(kept, || read().map(BlockAnswer::Value)))?;
            let BlockAnswer::Value(value) = answer else {
                return Err(Error::internal("a set kept for a scalar value"));
            };
            *self.blocks[index].value.borrow_mut() = Some(value.clone());
            return Ok(value);
        }
        let Answer::Value(projection, kept) = &sq.answer else {
            return Err(Error::internal("an EXISTS block run for a value"));
        };
        if !sq.uncorrelated() {
            let value = self.scalar_value(index, sq, projection, caller, site)?;
            self.answer_call(index, call, || BlockAnswer::Value(value.clone()));
            return Ok(value);
        }
        let answer = self.read_once(index, || {
            self.kept_value(index, sq, kept, || {
                self.scalar_value(index, sq, projection, caller, site)
                    .map(BlockAnswer::Value)
            })
        })?;
        let BlockAnswer::Value(value) = answer else {
            return Err(Error::internal("a set kept for a scalar value"));
        };
        *self.blocks[index].value.borrow_mut() = Some(value.clone());
        Ok(value)
    }
}

impl PreparedRunner<'_> {
    /// A scalar block's value for the row of `caller`: its one row's
    /// SELECT expression, NULL for no row
    fn scalar_value(
        &self,
        index: usize,
        sq: &PreparedSubquery,
        projection: &SharedProgram,
        caller: &ExecuteContext,
        site: &HoleSet,
    ) -> Result<Value> {
        if let Some(grouping) = &sq.grouping {
            let Some(statement) = &grouping.statement else {
                return self.grouped_value(index, grouping, projection, caller, site);
            };
            let mut values = self.statement_values(statement, 1)?;
            if values.len() > 1 {
                return Err(more_than_one_row());
            }
            return Ok(values.pop().unwrap_or_else(Value::null_unknown));
        }
        if let Some(order) = &sq.order {
            return self.cut_value(index, order, projection, caller, site);
        }
        let mut vm = self.blocks[index].vm.borrow_mut();
        self.fill(index, &mut vm, caller, site)?;
        // Read-only from here on: a nested subquery copies these values
        let params = self.blocks[index].buffer.borrow();
        let mut value = None;
        // A WHERE that is one primary key equality reads that key's row
        if let Some((table, key)) = self.point_key(index, sq, &params) {
            let mut rows = self.blocks[index].point_rows.borrow_mut();
            rows.clear();
            let all = ConstBoolExpr::true_expr();
            table.fetch_rows_by_ids_into(&[key], &all, &mut rows, Deadline::NONE)?;
            KeyReadPath::BlockPointValue.taken();
            for (_, row) in rows.iter() {
                self.take_one(&mut vm, projection, row, &params, &mut value)?;
            }
            return Ok(value.unwrap_or_else(Value::null_unknown));
        }
        // A block without FROM reads one row without columns, opening no scan
        if self.tables[index].is_none() {
            let row = Row::new();
            let passes = match &sq.filter {
                Some(filter) => {
                    let exec = self.exec_over(&row, &params).with_subquery_executor(self);
                    vm.execute_bool_checked(filter, &exec)?
                }
                None => true,
            };
            if passes {
                self.take_one(&mut vm, projection, &row, &params, &mut value)?;
            }
            return Ok(value.unwrap_or_else(Value::null_unknown));
        }
        // The scanner keeps what it needs of the expression, so the next
        // call may rebind it once this scan is set up
        let pushed = self.bind_pushdown(index, &params);
        let mut scanner = if pushed {
            let bound = self.blocks[index].bound.borrow();
            self.point_or_scan(index, bound.as_ref().map(BoundPushdown::expr))?
        } else {
            self.scan(index, None)?
        };
        let filter = sq.filter.as_ref().filter(|_| !(pushed && sq.pushed_whole));
        while scanner.next() {
            self.ctx.charge(DeadlineSite::Block, 1)?;
            if let Some(filter) = filter {
                let exec = self
                    .exec_over(scanner.row(), &params)
                    .with_subquery_executor(self);
                if !vm.execute_bool_checked(filter, &exec)? {
                    continue;
                }
            }
            self.take_one(&mut vm, projection, scanner.row(), &params, &mut value)?;
        }
        if let Some(err) = scanner.err() {
            return Err(err.clone());
        }
        Ok(value.unwrap_or_else(Value::null_unknown))
    }

    /// The table and key of block `index` when its WHERE is one equality
    /// on the table's primary key, given this call's integer
    pub(super) fn point_key(
        &self,
        index: usize,
        sq: &PreparedSubquery,
        params: &[Value],
    ) -> Option<(&dyn Table, i64)> {
        let point = sq
            .point
            .filter(|_| sq.pushed_whole && sq.pushdown.len() == 1)?;
        let table = self.tables[index].as_ref()?.table()?;
        match sq.pushdown[point].value(params)? {
            Value::Integer(key) => Some((table, key)),
            _ => None,
        }
    }

    /// `value` taking the SELECT expression over a candidate `row` that
    /// passed; a second candidate is the scalar's error
    fn take_one(
        &self,
        vm: &mut ExprVM,
        projection: &SharedProgram,
        row: &Row,
        params: &[Value],
        value: &mut Option<Value>,
    ) -> Result<()> {
        if value.is_some() {
            return Err(more_than_one_row());
        }
        let exec = self.exec_over(row, params).with_subquery_executor(self);
        *value = Some(vm.execute(projection, &exec)?);
        Ok(())
    }

    /// [`Self::scalar_value`] of a block with a LIMIT or OFFSET
    #[inline(never)]
    fn cut_value(
        &self,
        index: usize,
        order: &BlockOrder,
        projection: &SharedProgram,
        caller: &ExecuteContext,
        site: &HoleSet,
    ) -> Result<Value> {
        self.fill(index, &mut self.blocks[index].vm.borrow_mut(), caller, site)?;
        let rows = self.cut_rows(index, order, Some(projection), CutReader::Scalar)?;
        let mut vm = self.blocks[index].vm.borrow_mut();
        let params = self.blocks[index].buffer.borrow();
        let mut value = None;
        for (mut keys, row) in rows {
            match order.item {
                Some(_) if value.is_some() => return Err(more_than_one_row()),
                Some(item) => value = Some(keys.swap_remove(item)),
                None => self.take_one(&mut vm, projection, &row, &params, &mut value)?,
            }
        }
        Ok(value.unwrap_or_else(Value::null_unknown))
    }

    /// Block `index`'s LIMIT, if any, and OFFSET, both checked. They read
    /// literals and parameters only, which stand in the buffer before a
    /// fill, so the run's first call reads them for every call
    pub(super) fn counts(
        &self,
        index: usize,
        order: &BlockOrder,
        vm: &mut ExprVM,
        params: &[Value],
    ) -> Result<(Option<usize>, usize)> {
        let kept = &self.blocks[index].counts;
        if let Some(&counts) = kept.get() {
            return Ok(counts);
        }
        let empty = Row::new();
        let none = self.exec_over(&empty, params);
        let mut count = |program: &Option<SharedProgram>, clause| {
            program
                .as_ref()
                .map(|program| super::row_count::count_of(vm.execute(program, &none)?, clause))
                .transpose()
        };
        let limit = count(&order.limit, "LIMIT")?;
        let counts = (limit, count(&order.offset, "OFFSET")?.unwrap_or(0));
        let _ = kept.set(counts);
        Ok(counts)
    }

    /// The rows block `index` answers from for the buffer filled, with
    /// their key values: those its WHERE passes in its ORDER BY, a tie in
    /// the order read, the first of each DISTINCT ON key, past its OFFSET
    /// and up to its LIMIT, or as few as its reader needs. A candidate's error
    /// is the block's
    pub(super) fn cut_rows(
        &self,
        index: usize,
        order: &BlockOrder,
        item: Option<&SharedProgram>,
        reader: CutReader,
    ) -> Result<Vec<(SmallVec<[Value; 2]>, Row)>> {
        self.ctx.charge(DeadlineSite::Block, 1)?;
        let sq = &self.prepared.subqueries[index];
        let mut vm = self.blocks[index].vm.borrow_mut();
        let params = self.blocks[index].buffer.borrow();
        let slots_failed = self.blocks[index].failed.borrow();
        let (limit, offset) = self.counts(index, order, &mut vm, &params)?;
        if !order.keys.is_empty() && (limit.is_some() || offset > 0) {
            super::result::OrderLimitPath::PreparedBlockCut.taken();
        }
        let requested = limit.map(|limit| limit.saturating_add(offset));
        let mut keep = requested.unwrap_or(usize::MAX);
        if keep == 0 {
            return Ok(Vec::new());
        }
        let unordered = limit.is_none() && order.keys.is_empty() && order.distinct.is_empty();
        match reader {
            CutReader::Exists => keep = keep.min(offset.saturating_add(1)),
            CutReader::Scalar if unordered => keep = keep.min(offset.saturating_add(2)),
            CutReader::Scalar | CutReader::Members => {}
        }
        let pushed = slots_failed.is_empty() && self.bind_pushdown(index, &params);
        let decided = pushed && sq.pushed_whole;
        let top = match decided {
            true => self.top_rows(index, order, keep)?,
            false => None,
        };
        let mut scanner = match (top, &self.tables[index]) {
            (Some(rows), _) => self.widened_block(index, Box::new(PointRows { rows, at: None })),
            (None, Some(BlockInput::Function(args))) => {
                let first = requested.filter(|_| {
                    order.function_filter.is_none()
                        && order.keys.is_empty()
                        && order.distinct.is_empty()
                });
                self.block_function_scan(index, args, first)?
            }
            (None, _) if pushed => {
                let bound = self.blocks[index].bound.borrow();
                self.point_or_scan(index, bound.as_ref().map(BoundPushdown::expr))?
            }
            (None, _) => self.scan(index, None)?,
        };
        let (mut kept, mut all) = (Vec::new(), Vec::new());
        // The worst row held on top, which a better one replaces
        let mut held = std::collections::BinaryHeap::new();
        let mut passed = 0usize;
        while scanner.next() {
            self.ctx.charge(DeadlineSite::Block, 1)?;
            let row = scanner.row();
            let exec = self.exec_over(row, &params).with_subquery_executor(self);
            if !decided {
                if let Some(candidates) = &sq.candidates
                    && !vm.execute_bool_checked(candidates, &exec)?
                {
                    continue;
                }
                // fill already checked the failed slots this cut reads itself.
                if let Some(filter) = &sq.filter
                    && !vm.execute_bool_checked(filter, &exec)?
                {
                    continue;
                }
            }
            passed += 1;
            // Without keys the rows come in the order read: OFFSET's are passed
            if order.keys.is_empty() && order.distinct.is_empty() {
                if passed > offset {
                    kept.push((SmallVec::new(), row.clone()));
                }
                if passed == keep {
                    break;
                }
                continue;
            }
            let mut keys: SmallVec<[Value; 2]> = SmallVec::new();
            for (i, (key, ..)) in order.keys.iter().enumerate() {
                let repeated = order.repeats.iter().find(|(at, _)| *at == i);
                let value = match (key, order.item, repeated) {
                    (Some(key), ..) => vm.execute(key, &exec)?,
                    (None, _, Some(&(_, first))) => keys[first].clone(),
                    (None, Some(first), None) if first < i => keys[first].clone(),
                    (None, ..) => {
                        let item =
                            item.ok_or_else(|| Error::internal("a sort key without item"))?;
                        vm.execute(item, &exec)?
                    }
                };
                keys.push(value);
            }
            // A DISTINCT ON keeps the first row of a key in the whole order
            if !order.distinct.is_empty() {
                let mut seen = Row::with_capacity(order.distinct.len());
                for key in &order.distinct {
                    seen.push(vm.execute(key, &exec)?);
                }
                all.push((keys, seen, row.clone()));
                continue;
            }
            // A tie goes to the lower row id, a table's or the source's place
            let tie = scanner.current_row_id();
            if held.len() < keep {
                let row = row.clone();
                held.push(HeldRow {
                    keys,
                    tie,
                    row,
                    order,
                });
            } else if let Some(mut worst) = held.peek_mut()
                && (order.compare(&keys, &worst.keys))
                    .then(tie.cmp(&worst.tie))
                    .is_lt()
            {
                worst.keys = keys;
                worst.tie = tie;
                worst.row.copy_from(row);
            }
        }
        if let Some(err) = scanner.err() {
            return Err(err.clone());
        }
        if !order.distinct.is_empty() {
            // A stable sort: a tie stays in the order read
            self.ctx.charge(DeadlineSite::Sort, all.len())?;
            all.sort_by(|a, b| order.compare(&a.0, &b.0));
            self.ctx.check_deadline()?;
            let mut first = super::result::DistinctRows::new(order.distinct.len());
            let rows = all.into_iter().filter(|(_, seen, _)| first.is_new(seen));
            let rows = rows.skip(offset).take(keep - offset);
            return Ok(rows.map(|(keys, _, row)| (keys, row)).collect());
        }
        if order.keys.is_empty() {
            return Ok(kept);
        }
        let held = held.into_sorted_vec().into_iter().skip(offset);
        Ok(held.map(|held| (held.keys, held.row)).collect())
    }

    pub(super) fn exists_answer(
        &self,
        index: usize,
        caller: &ExecuteContext,
        site: &HoleSet,
    ) -> Result<bool> {
        let sq = self
            .prepared
            .subqueries
            .get(index)
            .ok_or_else(|| Error::internal("unknown prepared subquery"))?;
        if let Answer::Statement(kept, block) = &sq.answer {
            let read = || {
                let mut rows = self.block_statement(index, block, caller, site, false)?;
                let exists = rows.next();
                match rows.last_error() {
                    Some(e) => Err(e),
                    None => Ok(exists),
                }
            };
            if !sq.uncorrelated() {
                return read();
            }
            if let Some(Value::Boolean(exists)) = self.blocks[index].value.borrow().as_ref() {
                return Ok(*exists);
            }
            let answer =
                self.read_once(index, || self.kept(kept, || read().map(BlockAnswer::Once)))?;
            let BlockAnswer::Once(exists) = answer else {
                return Err(Error::internal("a set kept for an EXISTS value"));
            };
            *self.blocks[index].value.borrow_mut() = Some(Value::Boolean(exists));
            return Ok(exists);
        }
        let Answer::Exists(existence) = &sq.answer else {
            return Err(Error::internal("a scalar block run for EXISTS"));
        };
        if sq.uncorrelated()
            && let Some(Value::Boolean(exists)) = self.blocks[index].value.borrow().as_ref()
        {
            return Ok(*exists);
        }
        let call = self.parent_call(sq);
        if let Some(BlockAnswer::Once(exists)) = self.answered(index, call) {
            return Ok(exists);
        }
        let exists = match (&sq.grouping, sq.uncorrelated()) {
            (Some(grouping), false) => {
                self.with_groups(index, grouping, caller, site, |rows, params, vm| {
                    self.any_group_passes(grouping, rows, params, vm)
                })?
            }
            (grouping, true) => {
                #[cfg(feature = "test-failpoints")]
                crate::executor::failpoints::prepared_strategy_ran(
                    crate::executor::failpoints::PreparedStrategy::Once,
                );
                let once = || match grouping.as_deref() {
                    Some(Grouping {
                        statement: Some(statement),
                        ..
                    }) => self
                        .statement_values(statement, 1)
                        .map(|rows| !rows.is_empty()),
                    Some(grouping) => {
                        self.with_groups(index, grouping, caller, site, |rows, params, vm| {
                            self.any_group_passes(grouping, rows, params, vm)
                        })
                    }
                    None => {
                        self.fill(index, &mut self.blocks[index].vm.borrow_mut(), caller, site)?;
                        self.probe(index)
                    }
                };
                match self.read_once(index, || {
                    self.kept(existence, || once().map(BlockAnswer::Once))
                })? {
                    BlockAnswer::Once(exists) => exists,
                    _ => return Err(Error::internal("a set kept for an EXISTS value")),
                }
            }
            (None, false) => {
                self.fill(index, &mut self.blocks[index].vm.borrow_mut(), caller, site)?;
                match &existence.keyed {
                    Some(plan)
                        if self.takes_keyed_set(index, plan) && self.keys_fit(index, plan) =>
                    {
                        self.keyed_lookup(index, existence, plan)?
                    }
                    _ => self.probe(index)?,
                }
            }
        };
        if sq.uncorrelated() {
            *self.blocks[index].value.borrow_mut() = Some(Value::Boolean(exists));
        }
        self.answer_call(index, call, || BlockAnswer::Once(exists));
        Ok(exists)
    }
}

/// A row's first value, NULL for a row without columns
fn first_value(row: Row) -> Value {
    let mut values = row.into_values();
    match values.is_empty() {
        true => Value::null_unknown(),
        false => values.swap_remove(0),
    }
}

/// `values` as `test` asks them, NULL members included; an uncorrelated
/// block's IN set `shared`, a key's kept in place. A row block's members
/// are `width` values each
fn member_set(test: MemberTest, width: usize, values: Vec<Value>, shared: bool) -> MemberSet {
    let (op, all) = match test {
        MemberTest::One(comparison) => {
            return MemberSet::Rows(RowMembers::new(RowTest::One(comparison), width, values));
        }
        MemberTest::In => (CompareOp::Eq, false),
        MemberTest::Quantified(op, all) => (op, all),
    };
    if width > 1 {
        let test = RowTest::Quantified(op, all);
        return MemberSet::Rows(RowMembers::new(test, width, values));
    }
    match test {
        MemberTest::In => {
            let set = PredicateSet::of(CompactArc::new(values.into_iter().collect()));
            match shared {
                true => MemberSet::SharedIn(CompactArc::new(set)),
                false => MemberSet::In(set),
            }
        }
        _ => {
            let has_null = values.iter().any(Value::is_null);
            let members: Vec<Value> = values.into_iter().filter(|v| !v.is_null()).collect();
            MemberSet::Quantified(QuantifiedMembers::new(
                op,
                all,
                CompactArc::new(members),
                has_null,
            ))
        }
    }
}

impl PreparedRunner<'_> {
    /// A row block's answer to `row` for the row it runs for. A row compared
    /// with the block's one row reads every row the block gives first; an
    /// uncorrelated block keeps them for the run
    pub(super) fn row_members_answer(
        &self,
        index: usize,
        row: &[Value],
        caller: &ExecuteContext,
        site: &HoleSet,
    ) -> Result<Option<bool>> {
        let sq = &self.prepared.subqueries[index];
        let one = match &sq.answer {
            Answer::Members(_, members) => matches!(members.test, MemberTest::One(_)),
            Answer::Statement(_, block) => {
                matches!(block.form, StatementForm::Members(_, MemberTest::One(_)))
            }
            _ => false,
        };
        if !one || sq.uncorrelated() {
            return self.members_answer(index, row, caller, site);
        }
        let set = match &sq.answer {
            Answer::Statement(_, block) => {
                let StatementForm::Members(read_as, test) = block.form else {
                    return Err(Error::internal("a block run for its members that has none"));
                };
                let mut rows = self.block_statement(index, block, caller, site, true)?;
                let mut values = Vec::new();
                while rows.next() {
                    Member::of_row(rows.take_row(), row.len(), read_as).push_into(&mut values);
                }
                if let Some(e) = rows.last_error() {
                    return Err(e);
                }
                KeptMembers {
                    set: member_set(test, row.len(), values, false),
                    failed: None,
                }
            }
            Answer::Members(_, members) => {
                self.fill(index, &mut self.blocks[index].vm.borrow_mut(), caller, site)?;
                self.collect_members(index, members, None)?
            }
            _ => return Err(Error::internal("a block run for its members that has none")),
        };
        set.answer_row(row)
    }

    /// A value block's answer to `tested`, a value or a row of the block's
    /// width, for the row it runs for
    pub(super) fn members_answer(
        &self,
        index: usize,
        tested: &[Value],
        caller: &ExecuteContext,
        site: &HoleSet,
    ) -> Result<Option<bool>> {
        let sq = self
            .prepared
            .subqueries
            .get(index)
            .ok_or_else(|| Error::internal("unknown prepared subquery"))?;
        if let Answer::Statement(_, block) = &sq.answer {
            let StatementForm::Members(read_as, test) = block.form else {
                return Err(Error::internal("a block run for its members that has none"));
            };
            // One that binds nothing beyond itself reads its members once
            if sq.uncorrelated() {
                self.read_member_set(index, caller, site)?;
                let Some(BlockAnswer::Members(set)) = self.blocks[index].members.get() else {
                    return Err(Error::internal("a value block's members not kept"));
                };
                return set.answer_values(tested);
            }
            let mut rows = self.block_statement(index, block, caller, site, false)?;
            let mut fold = MemberFold::new(test);
            while rows.next() {
                let member = Member::of_row(rows.take_row(), tested.len(), read_as);
                if let Some(answer) = fold.take(tested, Ok(member))? {
                    return Ok(Some(answer));
                }
            }
            if let Some(e) = rows.last_error() {
                return Err(e);
            }
            return fold.finish();
        }
        let Answer::Members(kept, members) = &sq.answer else {
            return Err(Error::internal("a block run for its members that has none"));
        };
        if sq.uncorrelated() {
            #[cfg(feature = "test-failpoints")]
            crate::executor::failpoints::kept_member_called();
            // Read on the first row; every row after takes the kept members
            if self.blocks[index].members.get().is_none() {
                self.read_members(index, kept, members, caller, site)?;
            }
            let Some(BlockAnswer::Members(set)) = self.blocks[index].members.get() else {
                return Err(Error::internal("a value block's members not kept"));
            };
            return set.answer_values(tested);
        }
        let call = self.parent_call(sq);
        if let Some(BlockAnswer::Members(set)) = self.answered(index, call) {
            return set.answer_values(tested);
        }
        if call.is_some() {
            // A keyed set read for the run answers each call by lookup already
            self.fill(index, &mut self.blocks[index].vm.borrow_mut(), caller, site)?;
            let keyed = match &sq.grouping {
                Some(grouping) => grouping.keyed.as_ref(),
                None => kept.keyed.as_ref(),
            };
            if !keyed
                .is_some_and(|plan| self.takes_keyed_set(index, plan) && self.keys_fit(index, plan))
            {
                let set = CompactArc::new(self.collect_members(index, members, None)?.into());
                self.answer_call(index, call, || {
                    BlockAnswer::Members(CompactArc::clone(&set))
                });
                return set.answer_values(tested);
            }
        }
        if let Some(grouping) = &sq.grouping {
            return match tested {
                [value] => {
                    self.fold_groups(index, grouping, members, caller, site, |fold, vm, exec| {
                        fold.member(value, self.member(members, vm, exec))
                    })
                }
                row => {
                    self.fold_groups(index, grouping, members, caller, site, |fold, vm, exec| {
                        fold.row(row, self.member_row(members, vm, exec))
                    })
                }
            };
        }
        self.fill(index, &mut self.blocks[index].vm.borrow_mut(), caller, site)?;
        match &kept.keyed {
            Some(plan) if self.takes_keyed_set(index, plan) && self.keys_fit(index, plan) => {
                self.keyed_members_answer(index, kept, members, plan, tested)
            }
            _ => self.probe_members(index, members, tested),
        }
    }

    /// A grouped block's answer for the call: `take` folds each passing
    /// group's member
    fn fold_groups(
        &self,
        index: usize,
        grouping: &Grouping,
        members: &Members,
        caller: &ExecuteContext,
        site: &HoleSet,
        mut take: impl FnMut(&mut MemberFold, &mut ExprVM, &ExecuteContext) -> Result<Option<bool>>,
    ) -> Result<Option<bool>> {
        self.with_groups(index, grouping, caller, site, |rows, params, vm| {
            let mut fold = MemberFold::new(members.test);
            for slot_row in rows {
                let exec = self.slot_context(slot_row, params);
                match self.group_passes(grouping, vm, &exec) {
                    Ok(true) => {}
                    Ok(false) => continue,
                    Err(e) => {
                        fold.fail(e)?;
                        continue;
                    }
                }
                if let Some(answer) = take(&mut fold, vm, &exec)? {
                    return Ok(Some(answer));
                }
            }
            fold.finish()
        })
    }

    /// The members uncorrelated block `index` holds, read once per run on
    /// first need whether it is a value block or a statement
    pub(super) fn read_member_set(
        &self,
        index: usize,
        caller: &ExecuteContext,
        site: &HoleSet,
    ) -> Result<()> {
        let sq = &self.prepared.subqueries[index];
        let (kept, block, read_as, test) = match &sq.answer {
            Answer::Members(kept, members) => {
                return self.read_members(index, kept, members, caller, site)
            }
            Answer::Statement(kept, block) if sq.uncorrelated() => match block.form {
                StatementForm::Members(read_as, test) => (kept, block, read_as, test),
                _ => return Err(Error::internal("a block run for its members that has none")),
            },
            _ => return Err(Error::internal("a block run for its members that has none")),
        };
        if self.blocks[index].members.get().is_some() {
            return Ok(());
        }
        let width = sq.member_width();
        let answer = self.read_once(index, || {
            self.kept(kept, || {
                let mut rows = self.block_statement(index, block, caller, site, true)?;
                let mut values = Vec::new();
                while rows.next() {
                    Member::of_row(rows.take_row(), width, read_as).push_into(&mut values);
                }
                if let Some(e) = rows.last_error() {
                    return Err(e);
                }
                let set = member_set(test, width, values, true);
                let members = KeptMembers { set, failed: None };
                Ok(BlockAnswer::Members(CompactArc::new(members.into())))
            })
        })?;
        let _ = self.blocks[index].members.set(answer);
        Ok(())
    }

    /// An uncorrelated value block's members, read once per run on first
    /// need, or taken from a run before whose stamp still holds
    fn read_members(
        &self,
        index: usize,
        kept: &Kept,
        members: &Members,
        caller: &ExecuteContext,
        site: &HoleSet,
    ) -> Result<()> {
        if self.blocks[index].members.get().is_some() {
            return Ok(());
        }
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::prepared_strategy_ran(
            crate::executor::failpoints::PreparedStrategy::MemberSet,
        );
        let answer = self.read_once(index, || {
            self.fill(index, &mut self.blocks[index].vm.borrow_mut(), caller, site)?;
            self.kept(kept, || {
                self.collect_members(index, members, None)
                    .map(|set| BlockAnswer::Members(CompactArc::new(set.into())))
            })
        })?;
        let _ = self.blocks[index].members.set(answer);
        Ok(())
    }

    /// `program` with its member tests bound to the sets this run read, so
    /// it answers without the run as a test over a literal set does; None
    /// when it asks another block, a read fails or a candidate failed,
    /// whose error stays with the row that needs it
    pub(crate) fn bound_program(&self, program: &SharedProgram) -> Option<SharedProgram> {
        if !program.has_subqueries() {
            return Some(self.bound_now(program, false));
        }
        if program.ops().iter().any(|op| {
            matches!(op, Op::ExecScalarSubquery(_) | Op::ExecExists(_))
                && self.known_op(op).is_none()
        }) {
            return None;
        }
        for op in program.ops() {
            if let Op::ExecInSubquery(index) | Op::ExecQuantified(index, ..) = op {
                self.read_set(*index as usize)?;
            }
        }
        let bound = self.bound_now(program, program.ops().iter().any(|op| self.asks_block(op)));
        (!bound.has_subqueries()).then_some(bound)
    }

    /// `program` as [`Self::bound_program`] binds it, for a scan's caller
    pub(super) fn bound_ahead(&self, program: &SharedProgram) -> Option<Bound> {
        self.bound_program(program).map(|program| Bound {
            source: CompactArc::clone(&program),
            program,
            pending: SmallVec::new(),
        })
    }

    /// `program` bound to what this run knows, for a caller that asks it of
    /// each row in order and binds it again once a row read a set it asks;
    /// None when it asks a block whose answer is no such set. A set a run
    /// before kept is taken now, and none is read
    pub(super) fn bound_as_read(&self, program: &SharedProgram) -> Option<Bound> {
        if program.has_subqueries() {
            let mut sets: SmallVec<[usize; 2]> = SmallVec::new();
            for op in program.ops() {
                match *op {
                    Op::ExecScalarSubquery(_) | Op::ExecExists(_) => drop(self.known_op(op)?),
                    Op::ExecInSubquery(index) | Op::ExecQuantified(index, ..) => {
                        let index = index as usize;
                        let sq = self.prepared.subqueries.get(index)?;
                        let test = sq.member_set_test()?;
                        if sq.member_width() > 1 || matches!(test, MemberTest::One(_)) {
                            return None;
                        }
                        sets.push(index);
                    }
                    Op::ExecRowMembers(..) => return None,
                    _ => {}
                }
            }
            sets.into_iter().for_each(|index| self.take_kept_set(index));
        }
        Some(self.bind(program))
    }

    /// Uncorrelated block `index`'s members, taken from a run before when
    /// their stamp still holds
    fn take_kept_set(&self, index: usize) {
        let members = &self.blocks[index].members;
        let (Answer::Members(kept, _) | Answer::Statement(kept, _)) =
            &self.prepared.subqueries[index].answer
        else {
            return;
        };
        if members.get().is_none() {
            let (origin, key, stamp) = self.kept_origin(kept);
            if let Some(answer) = Self::kept_before((&origin, key, stamp.as_ref())) {
                #[cfg(feature = "test-failpoints")]
                if matches!(self.prepared.subqueries[index].answer, Answer::Members(..)) {
                    use crate::executor::failpoints::{prepared_strategy_ran, PreparedStrategy};
                    prepared_strategy_ran(PreparedStrategy::MemberSet);
                }
                let _ = members.set(answer);
            }
        }
    }

    /// Whether binding would need a set the row evaluator has not read yet.
    pub(in crate::executor::prepared_select) fn needs_member_set(
        &self,
        program: &SharedProgram,
    ) -> bool {
        program.has_subqueries()
            && program.ops().iter().any(|op| {
                matches!(op, Op::ExecInSubquery(_) | Op::ExecQuantified(..)) && !self.knows(op)
            })
    }

    /// `program` bound as [`Self::bound_program`] binds it, once the values
    /// of the uncorrelated blocks it asks are read: a side read once asks
    /// them alike of each of its rows. None when a read or a run slot failed,
    /// whose error stays with the row that needs it
    pub(crate) fn bound_reading(&self, program: &SharedProgram) -> Option<SharedProgram> {
        if self.failed_slots.is_some() {
            return None;
        }
        let empty = Row::new();
        let caller = self.exec_over(&empty, &self.base);
        for op in program.ops().iter().filter(|op| self.asks_block(op)) {
            let read = match *op {
                Op::ExecScalarSubquery(index) => self.execute_scalar(index, &caller).map(drop),
                Op::ExecExists(index) => self.execute_exists(index, &caller).map(drop),
                _ => Ok(()),
            };
            read.ok()?;
        }
        self.bound_program(program)
    }

    /// `program` with the member tests of `slots` bound to the sets this run
    /// read, read now, and all else this run knows bound; a test whose set
    /// is not read stays one the run answers
    pub(super) fn with_bound_sets(&self, program: &SharedProgram, slots: &[SetSlot]) -> Bound {
        for slot in slots {
            if program.ops().iter().any(|op| {
                matches!(op, Op::ExecInSubquery(index) | Op::ExecQuantified(index, ..) if *index == slot.id)
            }) && self.read_set(slot.id as usize).is_some()
            {
                #[cfg(feature = "test-failpoints")]
                crate::executor::failpoints::prepared_strategy_ran(
                    crate::executor::failpoints::PreparedStrategy::RowsTakeMembers,
                );
            }
        }
        self.bind(program)
    }

    /// The members uncorrelated block `index` holds for this run, read now,
    /// when a test over them binds; None when the read fails or a candidate
    /// failed, whose error stays with the row that needs it
    fn read_set(&self, index: usize) -> Option<()> {
        self.prepared.subqueries.get(index)?.member_set_test()?;
        let empty = Row::new();
        self.read_member_set(index, &ExecuteContext::new(&empty), self.holes)
            .ok()?;
        self.members_op(index).map(drop)
    }

    /// The test over the members uncorrelated block `index` has read in
    /// this run; None before the read, or when it failed for a candidate
    fn members_op(&self, index: usize) -> Option<Op> {
        if !self.prepared.subqueries.get(index)?.uncorrelated() {
            return None;
        }
        let Some(BlockAnswer::Members(set)) = self.blocks[index].members.get() else {
            return None;
        };
        if set.failed.is_some() {
            return None;
        }
        Some(match &set.set {
            MemberSet::SharedIn(set) => Op::InSet(CompactArc::clone(set)),
            MemberSet::Quantified(set) => Op::QuantifiedSet(CompactArc::new(set.clone())),
            MemberSet::In(_) | MemberSet::Rows(_) => return None,
        })
    }

    /// What `op` reads in this run, when the run knows it already: a
    /// parameter or run slot, an uncorrelated block's value or members read.
    /// A slot whose value failed stays read, which raises its error
    fn known_op(&self, op: &Op) -> Option<Op> {
        let value = |slot: u32| {
            if self
                .slot_failures()
                .iter()
                .any(|(at, _)| *at == slot as usize)
            {
                return None;
            }
            self.base.get(slot as usize).cloned()
        };
        match *op {
            Op::LoadParam(slot) => value(slot).map(Op::LoadConst),
            Op::ExecScalarSubquery(index) | Op::ExecExists(index) => {
                if !self.prepared.subqueries.get(index as usize)?.uncorrelated() {
                    return None;
                }
                let value = self.blocks[index as usize].value.borrow();
                value.clone().map(Op::LoadConst)
            }
            Op::ExecInSubquery(index) | Op::ExecQuantified(index, ..) => {
                self.members_op(index as usize)
            }
            _ => known_params(op, value),
        }
    }

    /// `program` bound to all this run knows now; one that asks no
    /// uncorrelated block binds only when that shrinks it
    fn bound_now(&self, program: &SharedProgram, asks_blocks: bool) -> SharedProgram {
        let bound = match asks_blocks || self.failed_slots.is_some() {
            true => program.bind_with(|op| self.known_op(op)),
            false => program.bind(&self.base),
        };
        match bound {
            Some(bound) => CompactArc::new(bound),
            None => CompactArc::clone(program),
        }
    }

    /// Whether `op` asks an uncorrelated block, whose answer a run reads once
    fn asks_block(&self, op: &Op) -> bool {
        match *op {
            Op::ExecScalarSubquery(index)
            | Op::ExecExists(index)
            | Op::ExecInSubquery(index)
            | Op::ExecQuantified(index, ..) => self
                .prepared
                .subqueries
                .get(index as usize)
                .is_some_and(|sq| sq.uncorrelated()),
            _ => false,
        }
    }

    /// Whether the run has read the answer block op `op` asks, as
    /// [`Self::known_op`] binds it
    fn knows(&self, op: &Op) -> bool {
        match *op {
            Op::ExecScalarSubquery(index) | Op::ExecExists(index) => {
                self.blocks[index as usize].value.borrow().is_some()
            }
            Op::ExecInSubquery(index) | Op::ExecQuantified(index, ..) => matches!(
                self.blocks[index as usize].members.get(),
                Some(BlockAnswer::Members(set))
                    if set.failed.is_none() && !matches!(set.set, MemberSet::In(_))
            ),
            _ => false,
        }
    }

    /// `program` bound to all this run knows now, to bind again once it
    /// knows more
    pub(crate) fn bind(&self, program: &SharedProgram) -> Bound {
        let pending: SmallVec<[Op; 2]> = program
            .ops()
            .iter()
            .filter(|op| self.asks_block(op))
            .cloned()
            .collect();
        let program_bound = self.bound_now(program, !pending.is_empty());
        Bound {
            source: CompactArc::clone(program),
            program: program_bound,
            pending: pending.into_iter().filter(|op| !self.knows(op)).collect(),
        }
    }

    /// `bound`'s program, bound again when a block it asks was read since
    #[inline]
    pub(crate) fn current<'b>(&self, bound: &'b mut Bound) -> &'b SharedProgram {
        self.rebound(bound);
        &bound.program
    }

    /// Whether `bound` was bound again, a block it asks having been read since
    #[inline]
    pub(crate) fn rebound(&self, bound: &mut Bound) -> bool {
        let read = bound.pending.iter().any(|op| self.knows(op));
        if read {
            *bound = self.bind(&bound.source);
        }
        read
    }

    /// `read` of block `index`'s set or uncorrelated value, or the error a
    /// read of it raised before in this run, which every row that needs it
    /// raises
    pub(super) fn read_once<T>(&self, index: usize, read: impl FnOnce() -> Result<T>) -> Result<T> {
        if let Some(e) = self.blocks[index].read_error.borrow().as_ref() {
            return Err(e.clone());
        }
        read().inspect_err(|e| *self.blocks[index].read_error.borrow_mut() = Some(e.clone()))
    }

    /// The member a candidate's SELECT expression gives, read as the tested
    /// value's column reads it
    fn member(&self, members: &Members, vm: &mut ExprVM, exec: &ExecuteContext) -> Result<Value> {
        Ok(members.read(vm.execute(&members.projection, exec)?))
    }

    /// The values a candidate gives a row block's members
    fn member_row(
        &self,
        members: &Members,
        vm: &mut ExprVM,
        exec: &ExecuteContext,
    ) -> Result<SmallVec<[Value; 2]>> {
        std::iter::once(&members.projection)
            .chain(&members.rest)
            .map(|program| vm.execute(program, exec))
            .collect()
    }

    /// The candidate's member, a value or a row's values
    fn candidate(
        &self,
        members: &Members,
        vm: &mut ExprVM,
        exec: &ExecuteContext,
    ) -> Result<Member> {
        match members.rest.is_empty() {
            true => self.member(members, vm, exec).map(Member::Value),
            false => self.member_row(members, vm, exec).map(Member::Row),
        }
    }

    /// `fold` given the candidate's member, tested against `tested`
    #[inline(always)]
    fn fold_member(
        &self,
        fold: &mut MemberFold,
        tested: &[Value],
        members: &Members,
        vm: &mut ExprVM,
        exec: &ExecuteContext,
    ) -> Result<Option<bool>> {
        match tested {
            [value] => fold.member(value, self.member(members, vm, exec)),
            row => fold.row(row, self.member_row(members, vm, exec)),
        }
    }

    /// Appends the candidate's member, a value or a row's values, to `values`
    #[inline]
    fn push_member(
        &self,
        members: &Members,
        vm: &mut ExprVM,
        exec: &ExecuteContext,
        values: &mut Vec<Value>,
    ) -> Result<()> {
        match members.rest.is_empty() {
            true => values.push(self.member(members, vm, exec)?),
            false => values.extend(self.member_row(members, vm, exec)?),
        }
        Ok(())
    }

    /// The member of a row a block's LIMIT kept: the SELECT expression's
    /// value its sort computed, or the expression over the row
    fn cut_member(
        &self,
        members: &Members,
        order: &BlockOrder,
        (mut keys, row): (SmallVec<[Value; 2]>, Row),
        vm: &mut ExprVM,
        params: &[Value],
    ) -> Result<Member> {
        if let Some(item) = order.item {
            return Ok(Member::Value(members.read(keys.swap_remove(item))));
        }
        let exec = self.exec_over(&row, params).with_subquery_executor(self);
        if order.values.is_empty() {
            return self.candidate(members, vm, &exec);
        }
        let programs = std::iter::once(&members.projection).chain(&members.rest);
        let mut values = SmallVec::with_capacity(order.values.len());
        for (key, program) in order.values.iter().zip(programs) {
            values.push(match key {
                Some(key) => std::mem::replace(&mut keys[*key], Value::null_unknown()),
                None => vm.execute(program, &exec)?,
            });
        }
        Ok(Member::Row(values))
    }

    /// `value` tested by the probe against the buffer filled: a member that
    /// settles the test ends it; else the first error a candidate raised;
    /// else what the members say, the test of no members included
    fn probe_members(
        &self,
        index: usize,
        members: &Members,
        tested: &[Value],
    ) -> Result<Option<bool>> {
        self.ctx.charge(DeadlineSite::Block, 1)?;
        #[cfg(feature = "test-failpoints")]
        {
            crate::executor::failpoints::prepared_exists_probed();
            crate::executor::failpoints::in_subquery_ran();
        }
        let sq = &self.prepared.subqueries[index];
        if let Some(order) = &sq.order {
            let rows =
                self.cut_rows(index, order, Some(&members.projection), CutReader::Members)?;
            let mut vm = self.blocks[index].vm.borrow_mut();
            let params = self.blocks[index].buffer.borrow();
            let mut fold = MemberFold::new(members.test);
            for row in rows {
                let member = self.cut_member(members, order, row, &mut vm, &params);
                if let Some(answer) = fold.take(tested, member)? {
                    return Ok(Some(answer));
                }
            }
            return fold.finish();
        }
        let mut vm = self.blocks[index].vm.borrow_mut();
        let params = self.blocks[index].buffer.borrow();
        let slots_failed = self.blocks[index].failed.borrow();
        let pushed = slots_failed.is_empty() && self.bind_pushdown(index, &params);
        let mut scanner = if pushed {
            let bound = self.blocks[index].bound.borrow();
            self.point_or_scan(index, bound.as_ref().map(BoundPushdown::expr))?
        } else {
            self.scan(index, None)?
        };
        let decided = pushed && sq.pushed_whole;
        let mut fold = MemberFold::new(members.test);
        while scanner.next() {
            self.ctx.charge(DeadlineSite::Block, 1)?;
            let exec = self
                .exec_over(scanner.row(), &params)
                .with_subquery_executor(self);
            if !decided {
                if let Some(candidates) = &sq.candidates
                    && !vm.execute_bool_checked(candidates, &exec)?
                {
                    continue;
                }
                match self.passes_rest(sq, &mut vm, &exec, &slots_failed) {
                    Ok(true) => {}
                    Ok(false) => continue,
                    Err(e) => {
                        fold.fail(e)?;
                        continue;
                    }
                }
            }
            if let Some(answer) = self.fold_member(&mut fold, tested, members, &mut vm, &exec)? {
                return Ok(Some(answer));
            }
        }
        if let Some(err) = scanner.err() {
            return Err(err.clone());
        }
        fold.finish()
    }

    /// Every member the block's candidates give, with the first error a
    /// candidate raised; grouped by key when `plan` is given, a row with a
    /// NULL key no key's candidate
    fn collect_members(
        &self,
        index: usize,
        members: &Members,
        plan: Option<&KeyedPlan>,
    ) -> Result<KeptMembers> {
        let width = members.width();
        if let Some(grouping) = &self.prepared.subqueries[index].grouping {
            if let Some(statement) = &grouping.statement {
                let values = self.statement_values(statement, width)?;
                let values = match members.read_as {
                    Some(column_type) => values
                        .into_iter()
                        .map(|value| read_as_column(column_type, value))
                        .collect(),
                    None => values,
                };
                return Ok(KeptMembers {
                    set: member_set(members.test, width, values, true),
                    failed: None,
                });
            }
            let rows = self.group_rows(index, grouping)?;
            let mut vm = self.blocks[index].vm.borrow_mut();
            let params = self.blocks[index].buffer.borrow();
            let (mut values, mut failed) = (Vec::with_capacity(rows.len() * width), None);
            for slot_row in &rows {
                let exec = self.slot_context(slot_row, &params);
                let pushed = match self.group_passes(grouping, &mut vm, &exec) {
                    Ok(true) => self.push_member(members, &mut vm, &exec, &mut values),
                    Ok(false) => continue,
                    Err(e) => Err(e),
                };
                if let Err(e) = pushed {
                    failed.get_or_insert(deferred(e)?);
                }
            }
            return Ok(KeptMembers {
                set: member_set(members.test, width, values, true),
                failed,
            });
        }
        let mut grouped = self.group_members(index, members, plan)?;
        Ok(grouped.remove(&[][..]).unwrap_or_else(|| KeptMembers {
            set: member_set(members.test, width, Vec::new(), true),
            failed: None,
        }))
    }

    /// The members per key the block's candidates give, the key empty
    /// without `plan`
    fn group_members(
        &self,
        index: usize,
        members: &Members,
        plan: Option<&KeyedPlan>,
    ) -> Result<MemberKeys> {
        #[cfg(feature = "test-failpoints")]
        {
            crate::executor::failpoints::prepared_exists_set_built();
            crate::executor::failpoints::inner_table_read_whole();
            crate::executor::failpoints::in_subquery_ran();
        }
        let sq = &self.prepared.subqueries[index];
        if let Some(order) = &sq.order {
            let rows =
                self.cut_rows(index, order, Some(&members.projection), CutReader::Members)?;
            let mut vm = self.blocks[index].vm.borrow_mut();
            let params = self.blocks[index].buffer.borrow();
            let (mut values, mut failed) = (Vec::with_capacity(rows.len() * members.width()), None);
            for row in rows {
                match self.cut_member(members, order, row, &mut vm, &params) {
                    Ok(member) => member.push_into(&mut values),
                    Err(e) => {
                        failed.get_or_insert(deferred(e)?);
                    }
                }
            }
            let set = member_set(members.test, members.width(), values, true);
            return Ok(std::iter::once((SmallVec::new(), KeptMembers { set, failed })).collect());
        }
        let mut vm = self.blocks[index].vm.borrow_mut();
        let params = self.blocks[index].buffer.borrow();
        let slots_failed = self.blocks[index].failed.borrow();
        let (pushdown, pushed_whole) = match plan {
            Some(plan) => (&plan.pushdown, plan.pushed_whole),
            None => (&sq.pushdown, sq.pushed_whole),
        };
        let values: Option<Vec<Value>> = pushdown.iter().map(|c| c.value(&params)).collect();
        let mut bound = None;
        if let Some(values) = values.filter(|_| !pushdown.is_empty() && slots_failed.is_empty()) {
            BoundPushdown::bind(pushdown, &mut bound, values);
        }
        let mut scanner = self.scan(index, bound.as_ref().map(BoundPushdown::expr))?;
        // A plan's keys take the place of the correlation equalities
        let candidates = sq.candidates.as_ref().filter(|_| plan.is_none());
        let decided =
            (sq.filter.is_none() && candidates.is_none()) || (bound.is_some() && pushed_whole);
        let mut groups: KeyMap<SmallVec<[Value; 1]>, MemberGroup> = KeyMap::default();
        'rows: while scanner.next() {
            self.ctx.charge(DeadlineSite::Block, 1)?;
            let row = scanner.row();
            let mut key: SmallVec<[Value; 1]> = SmallVec::new();
            for (column, _, _) in plan.map_or(&[][..], |plan| &plan.keys) {
                match row.get(*column) {
                    Some(value) if !value.is_null() => key.push(value.clone()),
                    _ => continue 'rows,
                }
            }
            let exec = self.exec_over(row, &params).with_subquery_executor(self);
            if let Some(candidates) = candidates.filter(|_| !decided)
                && !vm.execute_bool_checked(candidates, &exec)?
            {
                continue;
            }
            let passed = if decided {
                Ok(true)
            } else {
                self.passes_rest(sq, &mut vm, &exec, &slots_failed)
            };
            if let Ok(false) = passed {
                continue;
            }
            let group = groups.entry(key).or_default();
            let pushed =
                passed.and_then(|_| self.push_member(members, &mut vm, &exec, &mut group.0));
            if let Err(e) = pushed {
                group.1.get_or_insert(deferred(e)?);
            }
        }
        if let Some(err) = scanner.err() {
            return Err(err.clone());
        }
        Ok(groups
            .into_iter()
            .map(|(key, (values, failed))| {
                (
                    key,
                    KeptMembers {
                        set: member_set(members.test, members.width(), values, plan.is_none()),
                        failed,
                    },
                )
            })
            .collect())
    }

    /// The statement's rows an uncorrelated `column IN (b)` or `column NOT
    /// IN (b)` in its top-level AND may pass, read by the block's members,
    /// and whether each passes that conjunct. The members are read
    /// before the scan, as a block compared with a column there is; a
    /// member's error leaves the rows to the scan, which raises it
    pub(super) fn rows_by_members(
        &self,
        table: &dyn Table,
        index: usize,
        column: usize,
        whole: bool,
        negated: bool,
        target: Option<usize>,
    ) -> Result<Option<(RowVec, bool)>> {
        if self.prepared.subqueries[index].member_set_test().is_none() {
            return Ok(None);
        }
        // An error reading the members belongs to the row that needs them
        let empty = Row::new();
        let read = self.read_member_set(index, &ExecuteContext::new(&empty), self.holes);
        if read.is_err() {
            return Ok(None);
        }
        let Some(BlockAnswer::Members(set)) = self.blocks[index].members.get() else {
            return Ok(None);
        };
        let MemberSet::SharedIn(set_of) = &set.set else {
            return Ok(None);
        };
        if set.failed.is_some() {
            return Ok(None);
        }
        let schema_column = &table.schema().columns[column];
        let Some((values, unknown)) =
            Executor::members_for_column(Some(schema_column.data_type), set_of)
        else {
            return Ok(None);
        };
        let name = &schema_column.name_lower;
        let values = values.iter().filter(|v| !v.is_null());
        if negated {
            // A member NULL or UNKNOWN to every value leaves NOT IN TRUE for no row
            if set_of.has_null() || unknown {
                return Ok(whole.then(|| (RowVec::new(), true)));
            }
            let rows = Executor::rows_without_members(
                table,
                name,
                &set.left_out,
                values,
                target.filter(|_| whole),
                self.ctx.deadline_of_call(),
            )?;
            return Ok(rows.map(|rows| (rows, true)));
        }
        let rows = Executor::rows_of_members(
            table,
            name,
            values,
            target.is_some(),
            target.filter(|_| whole),
            self.ctx.deadline_of_call(),
        )?;
        Ok(rows.map(|rows| (rows, true)))
    }

    /// A keyed IN block's answer to `value` for the buffer filled: no
    /// candidates for a NULL key or a key without rows
    fn keyed_members_answer(
        &self,
        index: usize,
        kept: &Kept,
        members: &Members,
        plan: &KeyedPlan,
        tested: &[Value],
    ) -> Result<Option<bool>> {
        if self.blocks[index].members.get().is_none() {
            #[cfg(feature = "test-failpoints")]
            crate::executor::failpoints::prepared_strategy_ran(
                crate::executor::failpoints::PreparedStrategy::KeyedMembers,
            );
            let answer = self.kept(kept, || {
                self.group_members(index, members, Some(plan))
                    .map(|groups| BlockAnswer::KeyedMembers(CompactArc::new(groups)))
            })?;
            let _ = self.blocks[index].members.set(answer);
        }
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::prepared_exists_looked_up();
        let Some(BlockAnswer::KeyedMembers(groups)) = self.blocks[index].members.get() else {
            return Err(Error::internal("a keyed IN block's members not kept"));
        };
        let params = self.blocks[index].buffer.borrow();
        let no_candidates = Ok(Some(!members.test.decides()));
        if plan.keys.iter().any(|(_, slot, _)| params[*slot].is_null()) {
            return no_candidates;
        }
        let group = match plan.keys.as_slice() {
            [(_, slot, _)] => groups.get(std::slice::from_ref(&params[*slot])),
            keys => {
                let key: SmallVec<[Value; 4]> = keys
                    .iter()
                    .map(|(_, slot, _)| params[*slot].clone())
                    .collect();
                groups.get(key.as_slice())
            }
        };
        match group {
            Some(group) => group.answer_values(tested),
            None => no_candidates,
        }
    }
}

/// What a candidate gives a block's members: its SELECT value, or a row's
/// values
enum Member {
    Value(Value),
    Row(SmallVec<[Value; 2]>),
}

impl Member {
    /// A statement block's row as a member of `width` values
    fn of_row(row: Row, width: usize, read_as: Option<DataType>) -> Self {
        match width {
            1 => {
                let member = first_value(row);
                Member::Value(match read_as {
                    Some(column_type) => read_as_column(column_type, member),
                    None => member,
                })
            }
            _ => {
                let mut values = row.into_values();
                values.resize(width, Value::null_unknown());
                Member::Row(values.into_iter().collect())
            }
        }
    }

    /// Appends the member's values to `values`
    fn push_into(self, values: &mut Vec<Value>) {
        match self {
            Member::Value(value) => values.push(value),
            Member::Row(row) => values.extend(row),
        }
    }
}

/// A value tested against a block's members one at a time: a member that
/// settles the test ends it; else the first error one raised; else what
/// the members say, the test of no members included
struct MemberFold {
    op: CompareOp,
    decides: bool,
    any: bool,
    unknown: bool,
    failed: Option<Error>,
}

impl MemberFold {
    fn new(test: MemberTest) -> Self {
        debug_assert!(
            !matches!(test, MemberTest::One(_)),
            "a row compared with a block's one row reads all its rows first"
        );
        let (op, decides) = match test {
            MemberTest::In | MemberTest::One(_) => (CompareOp::Eq, true),
            MemberTest::Quantified(op, all) => (op, !all),
        };
        Self {
            op,
            decides,
            any: false,
            unknown: false,
            failed: None,
        }
    }

    /// The answer, once `member` settles the test
    fn member(&mut self, value: &Value, member: Result<Value>) -> Result<Option<bool>> {
        match member {
            Ok(member) => {
                self.any = true;
                match QuantifiedMembers::compares(self.op, value, &member) {
                    Some(answer) if answer == self.decides => return Ok(Some(answer)),
                    Some(_) => {}
                    None => self.unknown = true,
                }
            }
            Err(e) => self.fail(e)?,
        }
        Ok(None)
    }

    /// The answer, once a row block's `member` settles the test of `row`
    fn row(&mut self, row: &[Value], member: Result<SmallVec<[Value; 2]>>) -> Result<Option<bool>> {
        match member {
            Ok(member) => Ok(self.settle(self.op.compare_rows(row, &member))),
            Err(e) => self.fail(e).map(|_| None),
        }
    }

    /// [`Self::member`] or [`Self::row`], as `tested` and `member` are
    fn take(&mut self, tested: &[Value], member: Result<Member>) -> Result<Option<bool>> {
        match (tested, member) {
            ([value], Ok(Member::Value(member))) => self.member(value, Ok(member)),
            (row, Ok(Member::Row(member))) => self.row(row, Ok(member)),
            (_, Err(e)) => self.fail(e).map(|_| None),
            _ => Err(Error::internal("a block's members of another width")),
        }
    }

    /// The answer one member's comparison settles
    #[inline]
    fn settle(&mut self, answer: Option<bool>) -> Option<bool> {
        self.any = true;
        match answer {
            Some(answer) if answer == self.decides => Some(answer),
            Some(_) => None,
            None => {
                self.unknown = true;
                None
            }
        }
    }

    /// Keeps the first error a candidate raised; a cancel ends the test
    fn fail(&mut self, e: Error) -> Result<()> {
        let e = deferred(e)?;
        self.failed.get_or_insert(e);
        Ok(())
    }

    fn finish(self) -> Result<Option<bool>> {
        match self.failed {
            Some(e) => Err(e),
            None if !self.any => Ok(Some(!self.decides)),
            None => Ok((!self.unknown).then_some(!self.decides)),
        }
    }
}

impl PreparedRunner<'_> {
    /// The first value of every row an uncorrelated block that aggregates
    /// gives, run as a statement of its own under the run's view
    /// The rows of statement block `index` for the row it runs for, its
    /// slots filled and read as the statement's parameters
    fn block_statement(
        &self,
        index: usize,
        block: &StatementBlock,
        caller: &ExecuteContext,
        site: &HoleSet,
        read_ahead: bool,
    ) -> Result<Box<dyn crate::storage::traits::QueryResult>> {
        let statement = &block.run.statement;
        if block.volatile_key && statement.limit.is_some() {
            let kept = &self.blocks[index].counts;
            let counts = match kept.get() {
                Some(&counts) => counts,
                None => {
                    let counts = super::row_count::row_counts(statement, &self.ctx)?;
                    let counts = (counts.limit, counts.offset);
                    let _ = kept.set(counts);
                    counts
                }
            };
            if counts == (Some(0), 0) {
                if let Some(e) = &block.unbound {
                    return Err(e.clone());
                }
                return Ok(Box::new(super::result::ExecResult::empty()));
            }
        }
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::prepared_strategy_ran(
            crate::executor::failpoints::PreparedStrategy::BlockStatement,
        );
        self.fill(index, &mut self.blocks[index].vm.borrow_mut(), caller, site)?;
        let ctx = self
            .ctx
            .with_slot_params(self.blocks[index].buffer.borrow().clone());
        self.executor.execute_select_with_plan(
            statement,
            &ctx,
            Some(&block.run.classification),
            Some(&block.run.compiled),
            super::query::CacheReadAhead::for_consumer(read_ahead),
        )
    }

    fn statement_values(&self, run: &StatementRun, width: usize) -> Result<Vec<Value>> {
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::prepared_strategy_ran(
            crate::executor::failpoints::PreparedStrategy::Statement,
        );
        // Read whole below
        let mut result = self.executor.execute_select_with_plan(
            &run.statement,
            &self.ctx,
            Some(&run.classification),
            Some(&run.compiled),
            super::query::CacheReadAhead::Whole,
        )?;
        let mut values = Vec::new();
        while result.next() {
            Member::of_row(result.take_row(), width, None).push_into(&mut values);
        }
        match result.last_error() {
            Some(e) => Err(e),
            None => Ok(values),
        }
    }

    /// The context a grouped block's HAVING and SELECT expression read a
    /// slot row in, with the buffer filled for the call
    fn slot_context<'r>(&'r self, slot_row: &'r Row, params: &'r [Value]) -> ExecuteContext<'r> {
        self.exec_over(slot_row, params)
    }

    /// Whether a slot row passes the block's HAVING
    fn group_passes(
        &self,
        grouping: &Grouping,
        vm: &mut ExprVM,
        exec: &ExecuteContext,
    ) -> Result<bool> {
        match &grouping.having {
            Some(having) => vm.execute_bool_checked(having, exec),
            None => Ok(true),
        }
    }

    /// A grouped scalar block's value: the SELECT expression over the one
    /// slot row HAVING passes, NULL for none
    fn grouped_value(
        &self,
        index: usize,
        grouping: &Grouping,
        projection: &SharedProgram,
        caller: &ExecuteContext,
        site: &HoleSet,
    ) -> Result<Value> {
        self.with_groups(index, grouping, caller, site, |rows, params, vm| {
            let mut value = None;
            for slot_row in rows {
                let exec = self.slot_context(slot_row, params);
                if !self.group_passes(grouping, vm, &exec)? {
                    continue;
                }
                if value.is_some() {
                    return Err(more_than_one_row());
                }
                value = Some(vm.execute(projection, &exec)?);
            }
            Ok(value.unwrap_or_else(Value::null_unknown))
        })
    }

    /// Whether a slot row passes HAVING: TRUE at the first that does; else
    /// the first error HAVING raised; else FALSE
    fn any_group_passes(
        &self,
        grouping: &Grouping,
        rows: &[Row],
        params: &[Value],
        vm: &mut ExprVM,
    ) -> Result<bool> {
        let mut failed = None;
        for slot_row in rows {
            match self.group_passes(grouping, vm, &self.slot_context(slot_row, params)) {
                Ok(true) => return Ok(true),
                Ok(false) => {}
                Err(e) => {
                    failed.get_or_insert(deferred(e)?);
                }
            }
        }
        failed.map_or(Ok(false), Err)
    }

    /// `answer` over the block's slot rows for `row`, with the buffer they
    /// read and the block's VM: looked up in the run's keyed groups when it
    /// takes them, else aggregated for this call
    fn with_groups<T>(
        &self,
        index: usize,
        grouping: &Grouping,
        caller: &ExecuteContext,
        site: &HoleSet,
        answer: impl FnOnce(&[Row], &[Value], &mut ExprVM) -> Result<T>,
    ) -> Result<T> {
        self.fill(index, &mut self.blocks[index].vm.borrow_mut(), caller, site)?;
        if let Some(plan) = grouping.keyed.as_ref()
            && self.takes_keyed_set(index, plan)
            && self.keys_fit(index, plan)
        {
            if self.blocks[index].grouped.borrow().is_none() {
                let keys = self.grouped_keys(index, grouping, plan)?;
                *self.blocks[index].grouped.borrow_mut() = Some(keys);
            }
            let keys = self.blocks[index].grouped.borrow();
            let keys = keys
                .as_ref()
                .ok_or_else(|| Error::internal("a keyed block's groups not read"))?;
            let params = self.blocks[index].buffer.borrow();
            let group = if plan.keys.iter().any(|(_, slot, _)| params[*slot].is_null()) {
                None
            } else {
                match plan.keys.as_slice() {
                    [(_, slot, _)] => keys.groups.get(std::slice::from_ref(&params[*slot])),
                    many => {
                        let key: SmallVec<[Value; 4]> = many
                            .iter()
                            .map(|(_, slot, _)| params[*slot].clone())
                            .collect();
                        keys.groups.get(key.as_slice())
                    }
                }
            };
            let rows = match group {
                Some(Ok(rows)) => rows.as_slice(),
                Some(Err(e)) => return Err(e.clone()),
                None => keys.missing.as_slice(),
            };
            return answer(rows, &params, &mut self.blocks[index].vm.borrow_mut());
        }
        let rows = self.group_rows(index, grouping)?;
        let params = self.blocks[index].buffer.borrow();
        answer(&rows, &params, &mut self.blocks[index].vm.borrow_mut())
    }

    /// The block's slot rows for the buffer filled: every candidate its
    /// WHERE passes, fed to its group
    fn group_rows(&self, index: usize, grouping: &Grouping) -> Result<Vec<Row>> {
        self.ctx.charge(DeadlineSite::Block, 1)?;
        if let Some(rows) = self.index_count(index, grouping)? {
            return Ok(rows);
        }
        AggregatePath::PreparedBlock.taken();
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::prepared_strategy_ran(
            crate::executor::failpoints::PreparedStrategy::Grouped,
        );
        let sq = &self.prepared.subqueries[index];
        let mut vm = self.blocks[index].vm.borrow_mut();
        let mut feed_vm = self.blocks[index].feed_vm.borrow_mut();
        let params = self.blocks[index].buffer.borrow();
        let pushed = self.bind_pushdown(index, &params);
        let mut scanner = if pushed {
            let bound = self.blocks[index].bound.borrow();
            self.point_or_scan(index, bound.as_ref().map(BoundPushdown::expr))?
        } else {
            self.scan(index, None)?
        };
        let decided = pushed && sq.pushed_whole;
        let no_row = Row::new();
        let call = (!grouping.extra.is_empty()).then(|| self.exec_over(&no_row, &params));
        let registry = global_registry();
        let mut groups =
            grouping.groups(0, call.as_ref().map(|exec| (&mut *vm, exec, registry)))?;
        let mut key = KeyReader::new(grouping, Vec::new());
        'rows: while scanner.next() {
            self.ctx.charge(DeadlineSite::Block, 1)?;
            let row = scanner.row();
            let exec = self.exec_over(row, &params).with_subquery_executor(self);
            if !decided {
                for program in sq.candidates.iter().chain(&sq.filter) {
                    if !vm.execute_bool_checked(program, &exec)? {
                        continue 'rows;
                    }
                }
            }
            if let Some(group) = key.group(grouping, &mut groups, row, &mut vm, &exec)? {
                grouping.feed(&mut groups, group, row, &exec, &mut feed_vm)?;
            }
        }
        if let Some(err) = scanner.err() {
            return Err(err.clone());
        }
        Ok(groups
            .into_rows()?
            .into_iter()
            .map(|(_, row)| row)
            .collect())
    }

    /// The slot row of a block whose calls count rows and whose WHERE is one
    /// equality an index holds, counted from the index's ids as the
    /// statement sees them; None when the index cannot answer for this call
    fn index_count(&self, index: usize, grouping: &Grouping) -> Result<Option<Vec<Row>>> {
        let sq = &self.prepared.subqueries[index];
        let (CallRead::CountByIndex, [equality]) = (grouping.read, sq.pushdown.as_slice()) else {
            return Ok(None);
        };
        let Some(table) = self.tables[index].as_ref().and_then(BlockInput::table) else {
            return Ok(None);
        };
        let params = self.blocks[index].buffer.borrow();
        // An equality with NULL holds for no row, a value read as NULL by
        // the column's type included
        let count = match equality.value(&params) {
            _ if equality.compares_null(&params) => 0,
            Some(key) if key.is_null() => 0,
            Some(key) => match self.key_count(index, table, equality, &key)? {
                Some(count) => count,
                None => return Ok(None),
            },
            None => return Ok(None),
        };
        drop(params);
        AggregatePath::IndexCount.taken();
        let count = CompiledAggregate::CountStar {
            count: i64::try_from(count).map_err(|_| Error::internal("a count past i64"))?,
        };
        let mut groups = grouping.groups(0, None)?;
        for run in groups.aggregates(0) {
            run.merge(&count);
        }
        Ok(Some(
            groups
                .into_rows()?
                .into_iter()
                .map(|(_, row)| row)
                .collect(),
        ))
    }

    /// How many rows the statement sees holding `key` in the column of
    /// `equality`, read from the ids its index holds for the key; None when
    /// the index cannot answer, the key crosses the column's type or the
    /// index moved while the ids were taken
    fn key_count(
        &self,
        index: usize,
        table: &dyn Table,
        equality: &PreparedComparison,
        key: &Value,
    ) -> Result<Option<usize>> {
        let Some(epoch) = table.index_view_epoch() else {
            return Ok(None);
        };
        let column = &table.schema().columns[equality.index];
        if crosses_inner_key(KeySide::of_kinds(kind::of_type(column.data_type)), key) {
            return Ok(None);
        }
        let mut held = self.blocks[index].count_ids.borrow_mut();
        let (ids, scratch) = &mut **held.get_or_insert_with(Box::default);
        ids.clear();
        // The cap bounds sealed reads; hot ids cost only their visibility
        let cap = match table.has_sealed_rows() {
            true => EQUALITY_CANDIDATE_CAP,
            false => usize::MAX,
        };
        let found = table.equality_candidates(&equality.column, key, cap, ids, scratch)?;
        if !matches!(found, Some(CappedEqual::Copied)) {
            return Ok(None);
        }
        let count =
            table.count_equal_candidates(ids, equality.index, key, usize::MAX, Some(epoch))?;
        // A key that held many rows does not keep their room for every call
        if ids.capacity() > COUNT_IDS_KEPT {
            *ids = Vec::new();
        }
        Ok((table.index_view_epoch() == Some(epoch)).then_some(count))
    }

    /// Every candidate of a keyed grouped block fed to its group under its
    /// key, in one pass. A row with a NULL key is no key's candidate; a key
    /// whose candidate raised an error answers with it
    fn grouped_keys(
        &self,
        index: usize,
        grouping: &Grouping,
        plan: &KeyedPlan,
    ) -> Result<GroupedKeys> {
        AggregatePath::PreparedBlock.taken();
        #[cfg(feature = "test-failpoints")]
        {
            crate::executor::failpoints::prepared_strategy_ran(
                crate::executor::failpoints::PreparedStrategy::KeyedGroups,
            );
            crate::executor::failpoints::inner_table_read_whole();
        }
        let sq = &self.prepared.subqueries[index];
        let mut vm = self.blocks[index].vm.borrow_mut();
        let mut feed_vm = self.blocks[index].feed_vm.borrow_mut();
        let params = self.blocks[index].buffer.borrow();
        let values: Option<Vec<Value>> = plan.pushdown.iter().map(|c| c.value(&params)).collect();
        let mut bound = None;
        if let Some(values) = values.filter(|_| !plan.pushdown.is_empty()) {
            BoundPushdown::bind(&plan.pushdown, &mut bound, values);
        }
        let mut scanner = self.scan(index, bound.as_ref().map(BoundPushdown::expr))?;
        let decided = sq.filter.is_none() || (bound.is_some() && plan.pushed_whole);
        let prefix: Vec<usize> = plan.keys.iter().map(|(own, _, _)| *own).collect();
        let mut groups = grouping.groups(prefix.len(), None)?;
        let mut key = KeyReader::new(grouping, prefix.clone());
        let mut failed: KeyMap<SmallVec<[Value; 1]>, Error> = KeyMap::default();
        'rows: while scanner.next() {
            self.ctx.charge(DeadlineSite::Block, 1)?;
            let row = scanner.row();
            for column in &prefix {
                if row.get(*column).is_none_or(Value::is_null) {
                    continue 'rows;
                }
            }
            let exec = self.exec_over(row, &params).with_subquery_executor(self);
            let fed = (|| {
                if let (false, Some(filter)) = (decided, &sq.filter)
                    && !vm.execute_bool_checked(filter, &exec)?
                {
                    return Ok(());
                }
                match key.group(grouping, &mut groups, row, &mut vm, &exec)? {
                    Some(group) => grouping.feed(&mut groups, group, row, &exec, &mut feed_vm),
                    None => Ok(()),
                }
            })();
            if let Err(e) = fed {
                let at: SmallVec<[Value; 1]> = prefix
                    .iter()
                    .map(|column| {
                        row.get(*column)
                            .cloned()
                            .unwrap_or_else(Value::null_unknown)
                    })
                    .collect();
                failed.entry(at).or_insert(deferred(e)?);
            }
        }
        if let Some(err) = scanner.err() {
            return Err(err.clone());
        }
        let mut by_key: KeyMap<SmallVec<[Value; 1]>, Result<Vec<Row>>> = KeyMap::default();
        // A group's error belongs to its key alone
        for group in groups.into_group_results()? {
            match group {
                Ok(row) => {
                    let mut values = row.into_values();
                    let rest = values.split_off(prefix.len());
                    let rows = by_key
                        .entry(values.into_iter().collect())
                        .or_insert_with(|| Ok(Vec::new()));
                    if let Ok(rows) = rows {
                        rows.push(Row::from_values(rest));
                    }
                }
                Err((values, e)) => {
                    let at = values.into_iter().take(prefix.len()).collect();
                    failed.entry(at).or_insert(deferred(e)?);
                }
            }
        }
        for (at, e) in failed {
            by_key.insert(at, Err(e));
        }
        let missing = if grouping.items.is_empty() {
            let none = grouping.groups(0, None)?.into_rows()?;
            none.into_iter().map(|(_, row)| row).collect()
        } else {
            Vec::new()
        };
        Ok(GroupedKeys {
            groups: by_key,
            missing,
        })
    }
}
