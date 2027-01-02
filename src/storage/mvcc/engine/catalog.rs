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

/// The change a column DDL makes to a table's history, checked against its
/// volumes before it is recorded
pub(crate) enum ColumnEvent<'a> {
    Added(&'a str),
    Dropped(&'a str),
    Renamed(&'a str, &'a str),
}

/// The tables `schema`, the schema of `table`, references by foreign key and
/// the tables in `schemas` whose foreign keys reference `table`, lower case
pub(super) fn fk_neighbors(
    schemas: &KeyMap<String, CompactArc<Schema>>,
    schema: Option<&Schema>,
    table: &str,
) -> Vec<String> {
    let parents = schema
        .into_iter()
        .flat_map(|schema| &schema.foreign_keys)
        .map(|fk| fk.referenced_table.to_lowercase());
    let children = schemas
        .iter()
        .filter(|(name, schema)| {
            name.as_str() != table
                && schema
                    .foreign_keys
                    .iter()
                    .any(|fk| fk.referenced_table.eq_ignore_ascii_case(table))
        })
        .map(|(name, _)| name.clone());
    let mut names: Vec<String> = parents.chain(children).collect();
    names.sort_unstable();
    names.dedup();
    names
}

/// An error of `what` when `table` is system-versioned or a history table,
/// or when it, or a table whose foreign key names it, was left read-only: a
/// drop or a rename of `table` rewrites that table's catalog entry too
pub(super) fn check_name_changeable(
    schemas: &KeyMap<String, CompactArc<Schema>>,
    managers: &KeyMap<String, Arc<crate::storage::volume::manifest::SegmentManager>>,
    table: &str,
    what: &str,
) -> Result<()> {
    refuse_on_versioned(schemas, table, what)?;
    let touched = schemas.iter().filter(|(name, schema)| {
        name.as_str() == table
            || (schema.foreign_keys.iter()).any(|fk| fk.referenced_table == table)
    });
    for (name, _) in touched {
        if let Some(mgr) = managers.get(name.as_str()) {
            mgr.check_replaceable()?;
        }
    }
    Ok(())
}

/// Holds commits off `store`, the table named `table` that a drop, a rename
/// or a truncate changes, until the hold goes: the change and its record
/// land between two commits, so the log names the table in each commit's
/// records as it is named there and holds them on the side of a truncate
/// they were published on. A write conflict naming `statement` when a commit
/// is still publishing, or an index build holds the table, after 2 s
pub(crate) fn hold_commits_for_statement<'a>(
    store: &'a VersionStore,
    table: &str,
    statement: &str,
) -> Result<super::version_store::CommitsHold<'a>> {
    let deadline = Instant::now() + std::time::Duration::from_secs(2);
    store.hold_commits(deadline).ok_or_else(|| {
        Error::write_conflict(
            table,
            None,
            None,
            format!(
                "{statement} '{table}' waited 2 s for a commit or an index build on the table \
                 and changed nothing"
            ),
        )
    })
}

/// Takes the store and the segment manager of the dropped table `name`,
/// lower case, out of reach as one step: a commit that finds the hot rows
/// gone finds no sealed rows whose deletes it would log after the drop
#[allow(clippy::type_complexity)]
pub(super) fn unlist_table(
    ddl: &DdlShared,
    stores: &RwLock<KeyMap<String, Arc<VersionStore>>>,
    managers: &RwLock<KeyMap<String, Arc<crate::storage::volume::manifest::SegmentManager>>>,
    name: &str,
) -> (
    Option<Arc<VersionStore>>,
    Option<Arc<crate::storage::volume::manifest::SegmentManager>>,
) {
    let mut stores = stores.write();
    ddl.name_leaves();
    let mgr = managers.write().remove(name);
    (stores.remove(name), mgr)
}

/// Remove FK constraints referencing `parent_table_lower` from all child schemas.
/// Updates both the schemas map and each affected VersionStore's schema.
/// Caller must hold schemas as write-locked and version_stores as read-locked.
pub(super) fn strip_fk_references(
    schemas: &mut KeyMap<String, CompactArc<Schema>>,
    version_stores: &KeyMap<String, Arc<VersionStore>>,
    parent_table_lower: &str,
) {
    let children_to_update: Vec<String> = schemas
        .iter()
        .filter(|(_, schema)| {
            schema
                .foreign_keys
                .iter()
                .any(|fk| fk.referenced_table == parent_table_lower)
        })
        .map(|(name, _)| name.clone())
        .collect();

    for child_name in &children_to_update {
        if let Some(old_schema_arc) = schemas.get(child_name) {
            let old_schema: &Schema = old_schema_arc;
            let mut new_fks: Vec<ForeignKeyConstraint> = old_schema
                .foreign_keys
                .iter()
                .filter(|fk| fk.referenced_table != parent_table_lower)
                .cloned()
                .collect();
            if new_fks.len() < old_schema.foreign_keys.len() {
                let mut new_schema = Schema::with_timestamps_and_foreign_keys(
                    old_schema.table_name.clone(),
                    old_schema.columns.clone(),
                    Vec::new(),
                    old_schema.created_at,
                    old_schema.updated_at,
                );
                std::mem::swap(&mut new_schema.foreign_keys, &mut new_fks);
                new_schema.cluster_key = old_schema.cluster_key.clone();
                new_schema.table_checks = old_schema.table_checks.clone();
                let new_arc = CompactArc::new(new_schema);

                if let Some(vs) = version_stores.get(child_name.as_str()) {
                    *vs.schema_mut() = new_arc.clone();
                }

                schemas.insert(child_name.clone(), new_arc);
            }
        }
    }
}

/// Point every FK constraint referencing `from` at `to`, both lower case, in
/// the schemas map and each affected VersionStore's schema.
/// Caller must hold schemas as write-locked and version_stores as read-locked.
pub(super) fn retarget_fk_references(
    schemas: &mut KeyMap<String, CompactArc<Schema>>,
    version_stores: &KeyMap<String, Arc<VersionStore>>,
    from: &str,
    to: &str,
) {
    retarget_fks(
        schemas,
        version_stores,
        |fk| fk.referenced_table == from,
        |fk| fk.referenced_table = to.to_string(),
    );
}

/// Apply `retarget` to every FK constraint `matches` in the schemas map and
/// each affected VersionStore's schema; the names of the tables changed.
/// Caller must hold schemas as write-locked and version_stores as read-locked.
fn retarget_fks(
    schemas: &mut KeyMap<String, CompactArc<Schema>>,
    version_stores: &KeyMap<String, Arc<VersionStore>>,
    matches: impl Fn(&ForeignKeyConstraint) -> bool,
    retarget: impl Fn(&mut ForeignKeyConstraint),
) -> Vec<String> {
    let mut changed = Vec::new();
    for (name, schema_arc) in schemas.iter_mut() {
        if !schema_arc.foreign_keys.iter().any(&matches) {
            continue;
        }
        let schema = CompactArc::make_mut(schema_arc);
        schema
            .foreign_keys
            .iter_mut()
            .filter(|fk| matches(fk))
            .for_each(&retarget);
        if let Some(vs) = version_stores.get(name.as_str()) {
            *vs.schema_mut() = schema_arc.clone();
        }
        changed.push(name.clone());
    }
    changed
}

/// Register a virtual PkIndex on an INTEGER PRIMARY KEY column.
/// This allows the optimizer to find the PK index via `get_index_by_column()`.
pub(super) fn register_pk_index(schema: &Schema, version_store: &Arc<VersionStore>) {
    if let Some(pk_idx) = schema.pk_column_index() {
        let pk_col = &schema.columns[pk_idx];
        let index_name = format!("__pk_{}_{}", schema.table_name_lower, pk_col.name);
        let pk_index = Arc::new(PkIndex::new(
            index_name.clone(),
            schema.table_name.clone(),
            pk_col.id as i32,
            pk_col.name.clone(),
        ));
        version_store.add_index(index_name, pk_index);
    }
}

/// The store of a new table `schema`, with its primary key and `indexes`
/// built before anything can reach it
pub(super) fn new_table_store(
    schema: &Schema,
    registry: &Arc<TransactionRegistry>,
    indexes: &[NewIndex],
) -> Result<Arc<VersionStore>> {
    let version_store = Arc::new(VersionStore::with_visibility_checker(
        schema.table_name.clone(),
        schema.clone(),
        registry_as_visibility_checker(registry),
    ));
    register_pk_index(schema, &version_store);
    if !indexes.is_empty() {
        let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), 0);
        let table = MVCCTable::new(0, Arc::clone(&version_store), txn_versions);
        for index in indexes {
            let columns: Vec<&str> = index.columns.iter().map(String::as_str).collect();
            table.create_index(&index.name, &columns, index.unique)?;
        }
    }
    Ok(version_store)
}

/// View definition storing the query that defines the view
#[derive(Debug, Clone)]
pub struct ViewDefinition {
    /// View name (lowercase for case-insensitive lookup)
    pub name: String,
    /// Original view name (preserves case)
    pub original_name: String,
    /// The SQL query string that defines the view
    pub query: String,
    /// The names of its columns, fixed when it was created; a view recorded
    /// without them takes the ones its query first gives
    columns: OnceLock<Vec<String>>,
}

impl ViewDefinition {
    /// Create a new view definition
    pub fn new(name: &str, query: String) -> Self {
        Self {
            name: name.to_lowercase(),
            original_name: name.to_string(),
            query,
            columns: OnceLock::new(),
        }
    }

    /// The names of its columns, None until they are known
    pub fn columns(&self) -> Option<&[String]> {
        self.columns.get().map(Vec::as_slice)
    }

    /// Fix the names of its columns, unless they are fixed already
    pub fn record_columns(&self, columns: Vec<String>) -> &[String] {
        self.columns.get_or_init(|| columns)
    }

    /// Serialize view definition to binary format for WAL
    pub fn serialize(&self) -> Vec<u8> {
        let mut buf = Vec::new();

        // Original name (length-prefixed)
        buf.extend_from_slice(&(self.original_name.len() as u16).to_le_bytes());
        buf.extend_from_slice(self.original_name.as_bytes());

        // Query (length-prefixed, using u32 for longer queries)
        buf.extend_from_slice(&(self.query.len() as u32).to_le_bytes());
        buf.extend_from_slice(self.query.as_bytes());

        // Column names, after the query, where a reader before them stops
        if let Some(columns) = self.columns() {
            buf.extend_from_slice(&(columns.len() as u32).to_le_bytes());
            for column in columns {
                buf.extend_from_slice(&(column.len() as u32).to_le_bytes());
                buf.extend_from_slice(column.as_bytes());
            }
        }

        buf
    }

    /// Deserialize view definition from binary format
    pub fn deserialize(data: &[u8]) -> crate::core::Result<Self> {
        let mut pos = 0;

        // Original name
        if pos + 2 > data.len() {
            return Err(crate::core::Error::internal(
                "invalid view: missing name length",
            ));
        }
        let name_len = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
        pos += 2;

        if pos + name_len > data.len() {
            return Err(crate::core::Error::internal("invalid view: missing name"));
        }
        let original_name = String::from_utf8(data[pos..pos + name_len].to_vec())
            .map_err(|e| crate::core::Error::internal(format!("invalid view name: {}", e)))?;
        pos += name_len;

        // Query
        if pos + 4 > data.len() {
            return Err(crate::core::Error::internal(
                "invalid view: missing query length",
            ));
        }
        let query_len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;

        if pos + query_len > data.len() {
            return Err(crate::core::Error::internal("invalid view: missing query"));
        }
        let query = String::from_utf8(data[pos..pos + query_len].to_vec())
            .map_err(|e| crate::core::Error::internal(format!("invalid view query: {}", e)))?;
        pos += query_len;

        let view = Self::new(&original_name, query);
        if pos == data.len() {
            return Ok(view);
        }
        let invalid = || crate::core::Error::internal("invalid view: bad column names");
        let read_u32 = |pos: &mut usize| {
            let bytes = data.get(*pos..*pos + 4).ok_or_else(invalid)?;
            *pos += 4;
            let bytes = [bytes[0], bytes[1], bytes[2], bytes[3]];
            Ok::<_, crate::core::Error>(u32::from_le_bytes(bytes) as usize)
        };
        let count = read_u32(&mut pos)?;
        let mut columns = Vec::with_capacity(count.min(data.len()));
        for _ in 0..count {
            let len = read_u32(&mut pos)?;
            let bytes = data.get(pos..pos + len).ok_or_else(invalid)?;
            columns.push(String::from_utf8(bytes.to_vec()).map_err(|_| invalid())?);
            pos += len;
        }
        view.record_columns(columns);
        Ok(view)
    }
}

/// Cached reverse FK mapping: (schema_epoch, parent_table → Arc<Vec<(child_table, constraint)>>)
/// Arc-wrapped so lookups are a ref-count bump (no Vec clone on every FK check).
pub(super) type FkReverseCache = (u64, StringMap<Arc<Vec<(String, ForeignKeyConstraint)>>>);

/// What a DDL change shares with the transactions that can make one
pub(super) struct DdlShared {
    /// Held across a DDL statement's schema change and its WAL record, so
    /// the log replays in the order the changes were applied; the thread
    /// holding it takes it again for an undo, never for a DDL statement.
    /// A table handle holds it across an index build
    pub(super) serial: Arc<parking_lot::ReentrantMutex<()>>,
    /// Schema epoch counter - increments on any CREATE/ALTER/DROP TABLE
    /// Used for fast cache invalidation without HashMap lookup
    pub(super) schema_epoch: AtomicU64,
    /// The epoch of the last change to each table or view, by lower-case
    /// name; a name absent last changed at or before `name_floor`
    pub(super) name_epochs: parking_lot::RwLock<KeyMap<String, u64>>,
    /// The epoch at which every name last changed together, by an open or
    /// a restore
    pub(super) name_floor: AtomicU64,
    /// Whether the open or a restore found a table whose column takes the
    /// row identity's name; a table's reads ask its schema only then
    pub(super) reserved_names: AtomicBool,
    /// How many times a table left its name, by a rename, a drop or a
    /// restore: a name found before and after an unchanged count names one
    /// table
    names_left: AtomicU64,
}

impl DdlShared {
    pub(super) fn new(serial: Arc<parking_lot::ReentrantMutex<()>>) -> Self {
        Self {
            serial,
            schema_epoch: AtomicU64::new(0),
            name_epochs: parking_lot::RwLock::new(KeyMap::default()),
            name_floor: AtomicU64::new(0),
            reserved_names: AtomicBool::new(false),
            names_left: AtomicU64::new(0),
        }
    }

    /// Counts a table that leaves its name; called with the version stores
    /// locked to write, before the table leaves them, so whoever finds it
    /// gone reads the new count
    pub(super) fn name_leaves(&self) {
        self.names_left.fetch_add(1, Ordering::Release);
    }

    /// The count of tables that left their names
    #[inline]
    pub(super) fn names_left(&self) -> u64 {
        self.names_left.load(Ordering::Acquire)
    }

    /// The DDL guard, waited for while another thread holds it
    pub(super) fn guard(&self) -> parking_lot::ReentrantMutexGuard<'_, ()> {
        #[cfg(feature = "test-failpoints")]
        {
            if let Some(guard) = self.serial.try_lock() {
                return guard;
            }
            crate::storage::failpoints::mvcc::ddl_guard_waiting();
        }
        self.serial.lock()
    }

    /// An error when `store`'s table has a column of the row identity's
    /// name, as only an older build let one: it serves DDL alone
    #[inline]
    pub(super) fn check_reserved(&self, store: &VersionStore) -> Result<()> {
        if self.reserved_names.load(Ordering::Acquire) {
            store.schema().check_column_names()?;
        }
        Ok(())
    }

    /// Moves the schema epoch for a change to the tables or views `names`,
    /// lower case, which take the new epoch as their own
    pub(super) fn changed(&self, names: &[&str]) {
        let mut epochs = self.name_epochs.write();
        let epoch = self.schema_epoch.fetch_add(1, Ordering::Release) + 1;
        for name in names {
            match epochs.get_mut(*name) {
                Some(at) => *at = epoch,
                None => {
                    epochs.insert(name.to_string(), epoch);
                }
            }
        }
    }

    /// Moves the schema epoch for a change to `table`, lower case, and to the
    /// tables its foreign keys reference or that reference it in `schemas`,
    /// whose constraints the change may alter
    pub(super) fn changed_table(&self, schemas: &KeyMap<String, CompactArc<Schema>>, table: &str) {
        let mut names = fk_neighbors(schemas, schemas.get(table).map(|s| &**s), table);
        names.push(table.to_string());
        self.changed(&names.iter().map(String::as_str).collect::<Vec<_>>());
    }

    /// Moves the schema epoch to at least `epoch` for a change to every name
    pub(super) fn changed_all(&self, epoch: u64) {
        let mut epochs = self.name_epochs.write();
        let previous = self.schema_epoch.fetch_max(epoch, Ordering::AcqRel);
        self.name_floor
            .store(previous.max(epoch), Ordering::Release);
        epochs.clear();
    }

    /// The epoch of the last change to the table or view `name`, lower case
    pub(super) fn name_epoch(&self, name: &str) -> u64 {
        let epochs = self.name_epochs.read();
        let floor = self.name_floor.load(Ordering::Acquire);
        epochs.get(name).map_or(floor, |&at| at.max(floor))
    }
}

/// Get or create a segment manager for a table.
pub(super) fn get_or_create_segment_manager(
    segment_managers: &RwLock<
        KeyMap<String, Arc<crate::storage::volume::manifest::SegmentManager>>,
    >,
    persistence: &Option<PersistenceManager>,
    table_name: &str,
) -> Arc<crate::storage::volume::manifest::SegmentManager> {
    // Fast path: read lock (common case during WAL replay — manager already exists)
    {
        let mgrs = segment_managers.read();
        if let Some(mgr) = mgrs.get(table_name) {
            return Arc::clone(mgr);
        }
    }
    // Slow path: write lock (first access, creates new manager)
    let mut mgrs = segment_managers.write();
    mgrs.entry(table_name.to_string())
        .or_insert_with(|| {
            let vol_dir = persistence.as_ref().map(|pm| pm.path().join("volumes"));
            Arc::new(crate::storage::volume::manifest::SegmentManager::new(
                table_name, vol_dir,
            ))
        })
        .clone()
}

/// Whether the directory of `mgr` holds a volume file, whatever its
/// manifest lists: a dropped table's can list volumes that went with it
pub(super) fn holds_volume_file(mgr: &crate::storage::volume::manifest::SegmentManager) -> bool {
    mgr.table_dir()
        .is_some_and(|dir| !crate::storage::volume::io::list_volumes(&dir).is_empty())
}

/// Removes a dropped table's files once its emptied manifest is durable:
/// its volumes retire, then its manifest goes, then its directory if
/// nothing a reader still holds is left in it
pub(super) fn remove_dropped_table_files(
    persistence: &Option<PersistenceManager>,
    table_name: &str,
    mgr: Option<&crate::storage::volume::manifest::SegmentManager>,
) -> Result<()> {
    let Some(pm) = persistence.as_ref().filter(|pm| pm.is_enabled()) else {
        return Ok(());
    };
    let table_dir = mgr
        .and_then(|mgr| mgr.table_dir())
        .unwrap_or_else(|| pm.path().join("volumes").join(table_name));
    let _ = crate::storage::volume::io::delete_all_volumes(&table_dir);
    if let Some(mgr) = mgr {
        mgr.retire()?;
    }
    let _ = std::fs::remove_dir(&table_dir);
    Ok(())
}

/// The manager of table `table_name` created now, with a new id, whose
/// directory and empty manifest are durable before any record names the
/// table; None when the engine keeps no files
pub(super) fn create_table_files(
    persistence: &Option<PersistenceManager>,
    table_name: &str,
) -> Result<Option<Arc<crate::storage::volume::manifest::SegmentManager>>> {
    let Some(pm) = persistence.as_ref().filter(|pm| pm.is_enabled()) else {
        return Ok(None);
    };
    let mgr = crate::storage::volume::manifest::SegmentManager::with_id(
        table_name,
        crate::storage::volume::manifest::TableId::generate(),
        Some(pm.path().join("volumes")),
    );
    mgr.create_files()?;
    Ok(Some(Arc::new(mgr)))
}

/// The manager a column change of `table_name` moves: created when the
/// engine persists, so a seal starting later carries the change
fn column_change_manager(
    segment_managers: &RwLock<
        KeyMap<String, Arc<crate::storage::volume::manifest::SegmentManager>>,
    >,
    persistence: &Option<PersistenceManager>,
    table_name: &str,
) -> Result<Option<Arc<crate::storage::volume::manifest::SegmentManager>>> {
    if persistence.is_some() {
        return Ok(Some(get_or_create_segment_manager(
            segment_managers,
            persistence,
            table_name,
        )));
    }
    Ok(segment_managers.read().get(table_name).cloned())
}

pub(super) fn begin_column_change(
    segment_managers: &RwLock<
        KeyMap<String, Arc<crate::storage::volume::manifest::SegmentManager>>,
    >,
    persistence: &Option<PersistenceManager>,
    table_name: &str,
) -> Result<crate::storage::volume::manifest::ColumnSchemaChange> {
    let name = to_lowercase_cow(table_name);
    match column_change_manager(segment_managers, persistence, name.as_ref())? {
        Some(mgr) => mgr.begin_column_change(),
        None => Ok(crate::storage::volume::manifest::ColumnSchemaChange::hot_only()),
    }
}

/// The engine's schema cache takes the version store's schema of
/// `table_name`, the schema epoch moving under the same lock
pub(super) fn refresh_schema(
    version_stores: &RwLock<KeyMap<String, Arc<VersionStore>>>,
    schemas: &RwLock<KeyMap<String, CompactArc<Schema>>>,
    ddl: &DdlShared,
    table_name: &str,
) -> Result<()> {
    let table_name_lower = table_name.to_lowercase();

    // Get the schema from the version store, then release the lock
    // LOCK ORDERING: Release version_stores(R) before acquiring schemas(W)
    // to maintain consistent ordering with column DDL (schemas(W) -> version_stores(R))
    let vs_schema = {
        let stores = version_stores.read();
        let store = stores
            .get(&table_name_lower)
            .ok_or_else(|| Error::TableNotFound(table_name_lower.to_string()))?;
        store.schema().clone()
    };

    // Update the engine's schema cache
    let mut schemas = schemas.write();
    schemas.insert(table_name_lower.clone(), vs_schema);
    ddl.changed_table(&schemas, &table_name_lower);
    // The epoch moves under the same lock the schema does, so a reader
    // holding it sees the two together
    drop(schemas);

    Ok(())
}

impl MVCCEngine {
    /// Find all FK constraints in other tables that reference the given parent table.
    /// Uses a cached reverse mapping that is rebuilt only when schema_epoch changes.
    /// Returns Arc-wrapped Vec for zero-copy sharing (ref-count bump only).
    /// Zero cost for databases without FK constraints.
    pub fn find_referencing_fks(
        &self,
        parent_table: &str,
    ) -> Arc<Vec<(String, ForeignKeyConstraint)>> {
        static EMPTY: std::sync::LazyLock<Arc<Vec<(String, ForeignKeyConstraint)>>> =
            std::sync::LazyLock::new(|| Arc::new(Vec::new()));

        let current_epoch = self.ddl.schema_epoch.load(Ordering::Acquire);
        // The map is keyed by the lower case names the keys store
        let parent_table = to_lowercase_cow(parent_table);
        let parent_table = parent_table.as_ref();

        // Fast path: check if cache is valid (read lock only)
        {
            let cache = self.fk_reverse_cache.read();
            if cache.0 == current_epoch {
                return cache
                    .1
                    .get(parent_table)
                    .cloned()
                    .unwrap_or_else(|| Arc::clone(&EMPTY));
            }
        }

        // Cache miss: rebuild under write lock
        let mut cache = self.fk_reverse_cache.write();
        // Double-check after acquiring write lock (another thread may have rebuilt)
        if cache.0 == current_epoch {
            return cache
                .1
                .get(parent_table)
                .cloned()
                .unwrap_or_else(|| Arc::clone(&EMPTY));
        }

        // Rebuild the full reverse mapping
        let schemas = self.schemas.read();
        let mut map: StringMap<Vec<(String, ForeignKeyConstraint)>> = StringMap::default();
        for schema in schemas.values() {
            for fk in &schema.foreign_keys {
                map.entry(fk.referenced_table.clone())
                    .or_default()
                    .push((schema.table_name_lower.clone(), fk.clone()));
            }
        }
        // Wrap each Vec in Arc before storing in cache
        let arc_map: StringMap<Arc<Vec<(String, ForeignKeyConstraint)>>> =
            map.into_iter().map(|(k, v)| (k, Arc::new(v))).collect();
        *cache = (current_epoch, arc_map);

        cache
            .1
            .get(parent_table)
            .cloned()
            .unwrap_or_else(|| Arc::clone(&EMPTY))
    }

    /// Creates a new table
    pub fn create_table(&self, schema: Schema) -> Result<Schema> {
        self.create_table_with_indexes(schema, &[])
    }

    /// Creates a new table with `indexes`; when one fails no table is made
    /// and nothing is written to the WAL
    pub fn create_table_with_indexes(
        &self,
        schema: Schema,
        indexes: &[NewIndex],
    ) -> Result<Schema> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }

        let _ddl = self.ddl_guard();
        let table_name = schema.table_name_lower.clone();

        // Validate schema before acquiring locks
        self.validate_schema(&schema)?;

        let version_store = new_table_store(&schema, &self.registry, indexes)?;

        // Prepare WAL data before locks (avoids holding lock during serialization)
        let mut schema_data = Self::serialize_schema(&schema);
        if self.schemas.read().contains_key(&table_name) {
            return Err(Error::TableAlreadyExists(table_name.to_string()));
        }
        let mgr = create_table_files(&self.persistence, &table_name)?;
        write_catalog_trailer(
            &mut schema_data,
            mgr.as_ref().and_then(|m| m.table_id()),
            None,
        );

        // Atomically check-and-insert under write lock to prevent TOCTOU race
        let return_schema = schema.clone();
        {
            let mut schemas = self.schemas.write();
            if schemas.contains_key(&table_name) {
                drop(schemas);
                let _ = remove_dropped_table_files(&self.persistence, &table_name, mgr.as_deref());
                return Err(Error::TableAlreadyExists(table_name.to_string()));
            }
            if let Some(mgr) = mgr {
                self.segment_managers
                    .write()
                    .insert(table_name.clone(), mgr);
            }
            schemas.insert(table_name.clone(), CompactArc::new(schema));
        }
        {
            let mut stores = self.version_stores.write();
            stores.insert(table_name, version_store);
        }

        // Record DDL to WAL only after successful insertion
        self.record_ddl(
            &return_schema.table_name,
            WALOperationType::CreateTable,
            &schema_data,
        )?;
        self.record_table_indexes(&return_schema.table_name, indexes)?;

        // Increment schema epoch for cache invalidation
        self.ddl.changed_table(
            &self.schemas.read(),
            &return_schema.table_name.to_lowercase(),
        );

        Ok(return_schema)
    }

    /// Writes the CreateIndex records of `indexes`, built with new table
    /// `table_name`, of the type each was built as
    pub(crate) fn record_table_indexes(
        &self,
        table_name: &str,
        indexes: &[NewIndex],
    ) -> Result<()> {
        if indexes.is_empty() {
            return Ok(());
        }
        let store = self.get_version_store(table_name)?;
        for index in indexes {
            let index_type = store
                .get_index(&index.name)
                .map_or(crate::core::IndexType::BTree, |built| built.index_type());
            self.record_create_index(
                table_name,
                &index.name,
                &index.columns,
                index.unique,
                index_type,
                None,
                None,
                None,
                None,
            )?;
        }
        Ok(())
    }

    /// Drops a table
    pub fn drop_table_internal(&self, name: &str) -> Result<()> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        let _ddl = self.ddl_guard();
        let dropped = to_lowercase_cow(name);
        check_name_changeable(
            &self.schemas.read(),
            &self.segment_managers.read(),
            dropped.as_ref(),
            "DROP TABLE",
        )?;
        let going = self.version_stores.read().get(dropped.as_ref()).cloned();
        let _hold = (going
            .as_deref()
            .map(|store| hold_commits_for_statement(store, name, "DROP TABLE")))
        .transpose()?;
        // A view taken before the rows go, or while they go, is overtaken
        let _destruction = self.registry.begin_destruction();

        let table_name = name.to_lowercase();

        // Atomically remove schema AND strip FK references under single write lock.
        // This prevents a race where find_referencing_fks reads stale state between
        // schema removal and FK stripping.
        let mut neighbors = {
            let mut schemas = self.schemas.write();
            if !schemas.contains_key(&table_name) {
                return Err(Error::TableNotFound(table_name.to_string()));
            }
            let removed = schemas.remove(&table_name);
            let neighbors = fk_neighbors(&schemas, removed.as_deref(), &table_name);

            // Strip FK constraints from child tables that referenced the dropped table.
            // Done under the same schemas write lock for atomicity.
            let version_stores = self.version_stores.read();
            strip_fk_references(&mut schemas, &version_stores, &table_name);
            neighbors
        };

        // Close and remove version store
        let (store, mgr) = unlist_table(
            &self.ddl,
            &self.version_stores,
            &self.segment_managers,
            &table_name,
        );
        if let Some(store) = store {
            store.close();
        }

        // WAL FIRST: record the drop before deleting segment files.
        // If crash happens after WAL but before file deletion, WAL replay
        // will re-execute the drop. Orphan files are harmless.
        // Synced whatever the mode: a DROP that failed is not replayed.
        if !self.should_skip_wal()
            && let Some(ref pm) = *self.persistence
        {
            pm.record_ddl_operation_synced(name, WALOperationType::DropTable, &[])?;
        }

        // Clear in-memory segment state
        if let Some(mgr) = &mgr {
            mgr.clear();
            mgr.persist(self.persistence.as_ref().as_ref())?;
        }
        // A read still running may have made an empty one under the name
        self.segment_managers.write().remove(&table_name);
        remove_dropped_table_files(&self.persistence, &table_name, mgr.as_deref())?;

        // Increment schema epoch for cache invalidation
        neighbors.push(table_name);
        self.ddl
            .changed(&neighbors.iter().map(String::as_str).collect::<Vec<_>>());

        Ok(())
    }

    /// Whether the volumes of `table_name` still map once `column_name` is
    /// added to `schema`; WAL replay leaves the check to the open
    fn check_added_column(
        &self,
        table_name: &str,
        schema: &Schema,
        column_name: &str,
        data_type: DataType,
        nullable: bool,
    ) -> Result<()> {
        if self.loading_from_disk.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut added = Schema::clone(schema);
        added.add_column(crate::core::SchemaColumn::new(
            schema.columns.len(),
            column_name,
            data_type,
            nullable,
            false,
        ))?;
        self.check_column_change(table_name, &added, ColumnEvent::Added(column_name))
    }

    /// Creates a column in a table with an optional default expression, the
    /// value the existing rows take, read from the expression when absent,
    /// and an optional CHECK
    pub fn create_column_with_default(
        &self,
        table_name: &str,
        column_name: &str,
        data_type: DataType,
        nullable: bool,
        (default_expr, default_value, check_expr): (Option<String>, Option<Value>, Option<String>),
        vector_dimensions: u16,
    ) -> Result<()> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }

        let _ddl = self.ddl_guard();
        let table_name_lower = table_name.to_lowercase();
        self.refuse_versioned_change(table_name, "ADD COLUMN")?;
        let mut change = self.begin_column_change(table_name)?;

        // Validate under read lock first
        {
            let schemas = self.schemas.read();
            let schema_arc = schemas
                .get(&table_name_lower)
                .ok_or_else(|| Error::TableNotFound(table_name_lower.to_string()))?;
            if schema_arc.has_column(column_name) {
                return Err(Error::DuplicateColumn);
            }
            self.check_added_column(
                &table_name_lower,
                schema_arc,
                column_name,
                data_type,
                nullable,
            )?;
        }

        // Update version store schema first (source of truth) — if this fails,
        // engine schema is still consistent
        {
            let stores = self.version_stores.read();
            if let Some(store) = stores.get(&table_name_lower) {
                let mut col = crate::core::SchemaColumn::new(
                    store.schema().columns.len(),
                    column_name,
                    data_type,
                    nullable,
                    false,
                );
                // The rows the column is added to take its default now; a
                // record that carries none has its text read as its build did
                let leap_seconds = self.replayed_leap_seconds.load(Ordering::Acquire);
                col.default_value = default_value.or_else(|| {
                    default_expr.as_deref().and_then(|expr| {
                        default_of_text(expr, column_name, data_type, leap_seconds)
                    })
                });
                // A change the log replays was taken when it was made; one
                // made now gives the rows what a write of it would store
                if let (false, Some(Value::Timestamp(t))) = (
                    self.loading_from_disk.load(Ordering::Acquire),
                    &mut col.default_value,
                ) {
                    use crate::core::value::{timestamp_in_range, without_leap_second};
                    *t = timestamp_in_range(without_leap_second(*t))?;
                }
                col.default_expr = default_expr;
                col.check_expr = check_expr;
                col.vector_dimensions = vector_dimensions;
                self.check_added_default(&col)?;
                store.add_column(col)?;
                store.lay_out_rows();
            }
        }
        change.mark_changed();

        // Sync engine schema cache from version store
        {
            let vs_schema = {
                let stores = self.version_stores.read();
                stores
                    .get(&table_name_lower)
                    .map(|store| store.schema().clone())
            };
            if let Some(schema) = vs_schema {
                let mut schemas = self.schemas.write();
                schemas.insert(table_name_lower.clone(), schema);
                self.ddl.changed_table(&schemas, &table_name_lower);
            }
        }

        self.refresh_column_mappings(table_name)?;
        change.finish();
        Ok(())
    }

    /// Refresh the engine's schema cache for a table from the version store
    /// This is used after DDL operations that modify the table's schema directly
    pub fn refresh_schema_cache(&self, table_name: &str) -> Result<()> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        refresh_schema(&self.version_stores, &self.schemas, &self.ddl, table_name)
    }

    /// Notes whether a table's column takes the row identity's name, as only
    /// an older build let one, and warns of each: such a table serves DDL alone
    pub(super) fn note_reserved_names(&self) {
        for schema in self.schemas.read().values() {
            if let Err(e) = schema.check_column_names() {
                self.ddl.reserved_names.store(true, Ordering::Release);
                eprintln!("Warning: {e}");
            }
        }
    }

    /// Drops a column from a table
    pub fn drop_column(&self, table_name: &str, column_name: &str) -> Result<()> {
        let _ddl = self.ddl_guard();
        self.refuse_versioned_change(table_name, "DROP COLUMN")?;
        self.drop_column_inner(table_name, column_name, None)
    }

    /// Drops a column as a statement does: the change is in the log before
    /// the manifest takes it with its log position
    pub(crate) fn drop_column_logged(&self, table_name: &str, column_name: &str) -> Result<()> {
        let mut change = self.begin_column_change(table_name)?;
        change.mark_changed();
        let dropped = self.drop_column_transition(table_name, column_name, |engine| {
            engine.record_alter_table_drop_column(table_name, column_name)?;
            Ok(engine.recorded_ddl_lsn())
        });
        change.finish();
        dropped
    }

    /// A DROP COLUMN replayed from the log at `lsn`: the manifest records
    /// the drop only if it does not hold it already
    pub(super) fn drop_column_from_log(
        &self,
        table_name: &str,
        column_name: &str,
        lsn: u64,
    ) -> Result<()> {
        self.drop_column_inner(table_name, column_name, Some(lsn))
    }

    fn drop_column_inner(
        &self,
        table_name: &str,
        column_name: &str,
        replayed_lsn: Option<u64>,
    ) -> Result<()> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }

        let table_name_lower = table_name.to_lowercase();
        let mut change = self.begin_column_change(table_name)?;

        // Validate under read lock first
        {
            let schemas = self.schemas.read();
            let schema_arc = schemas
                .get(&table_name_lower)
                .ok_or_else(|| Error::TableNotFound(table_name_lower.to_string()))?;
            if schema_arc.find_column(column_name).is_none() {
                return Err(Error::ColumnNotFound(column_name.to_string()));
            }
        }

        change.mark_changed();
        let dropped = self.drop_column_transition(table_name, column_name, |_| Ok(replayed_lsn));
        change.finish();
        dropped
    }

    /// Drops a column from the hot store, the indexes and the cold mappings
    /// together. The table closes; `record` logs the change and returns the
    /// log position the manifest takes it at, and a refused record opens
    /// the table as it was. Then the indexes are rebound, the hot rows and
    /// schema published, the cold mappings moved, and the table opens
    pub(crate) fn drop_column_transition(
        &self,
        table_name: &str,
        column_name: &str,
        record: impl FnOnce(&Self) -> Result<Option<u64>>,
    ) -> Result<()> {
        let store = self.get_version_store(table_name)?;
        let without = store.close_for_drop(column_name)?;
        if !self.should_skip_wal() {
            let dropped = ColumnEvent::Dropped(column_name);
            if let Err(error) = self.check_column_change(table_name, &without, dropped) {
                store.reopen_after_refused_drop();
                return Err(error);
            }
        }
        let ddl_lsn = match record(self) {
            Ok(lsn) => lsn,
            Err(error) => {
                store.reopen_after_refused_drop();
                return Err(error);
            }
        };
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::drop_column_recorded();
        store.rebind_indexes_for_drop();
        store.publish_drop(without);
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::drop_hot_published();
        // The cold mappings follow while the table is closed, outside the
        // row, arena and schema locks
        let refreshed = self.refresh_schema_cache(table_name);
        let propagated = self.propagate_column_drop_inner(table_name, column_name, ddl_lsn);
        store.open_after_drop();
        refreshed?;
        propagated?;
        // On replay the catalog is not final yet; the open discards then
        if !self.should_skip_wal() {
            self.discard_uncovered_side_files(table_name);
        }
        Ok(())
    }

    /// A RENAME COLUMN replayed from the log at `lsn`: the manifest records
    /// the rename only if it does not hold it already
    pub(super) fn rename_column_from_log(
        &self,
        table_name: &str,
        old_name: &str,
        new_name: &str,
        lsn: u64,
    ) -> Result<()> {
        self.rename_column_inner(table_name, old_name, new_name, Some(lsn))
    }

    fn rename_column_inner(
        &self,
        table_name: &str,
        old_name: &str,
        new_name: &str,
        replayed_lsn: Option<u64>,
    ) -> Result<()> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }

        let _ddl = self.ddl_guard();
        let table_name_lower = table_name.to_lowercase();
        self.refuse_versioned_change(table_name, "RENAME COLUMN")?;
        self.check_referrers_writable(&table_name_lower, old_name)?;
        let mut change = self.begin_column_change(table_name)?;

        // Validate under read lock first
        {
            let schemas = self.schemas.read();
            let schema_arc = schemas
                .get(&table_name_lower)
                .ok_or_else(|| Error::TableNotFound(table_name_lower.to_string()))?;
            if !schema_arc.has_column(old_name) {
                return Err(Error::ColumnNotFound(old_name.to_string()));
            }
            if schema_arc.has_column(new_name) {
                return Err(Error::DuplicateColumn);
            }
            // Replay leaves the check to the open
            if replayed_lsn.is_none() && !self.should_skip_wal() {
                let mut renamed = Schema::clone(schema_arc);
                renamed.rename_column(old_name, new_name)?;
                let event = ColumnEvent::Renamed(old_name, new_name);
                self.check_column_change(&table_name_lower, &renamed, event)?;
            }
        }

        // Update version store schema first (source of truth)
        {
            let stores = self.version_stores.read();
            if let Some(store) = stores.get(&table_name_lower) {
                {
                    let mut vs_schema_guard = store.schema_mut();
                    CompactArc::make_mut(&mut *vs_schema_guard)
                        .rename_column(old_name, new_name)?;
                }
                store.rename_index_column(old_name, new_name);
            }
        }
        change.mark_changed();

        // Sync engine schema cache from version store
        {
            let vs_schema = {
                let stores = self.version_stores.read();
                stores
                    .get(&table_name_lower)
                    .map(|store| store.schema().clone())
            };
            if let Some(schema) = vs_schema {
                let mut schemas = self.schemas.write();
                schemas.insert(table_name_lower.clone(), schema);
                self.ddl.changed_table(&schemas, &table_name_lower);
            }
        }

        // Increment schema epoch for cache invalidation, before the rename
        // is recorded under it, as the SQL path does
        // Propagate rename to cold volumes (persists in manifest) and recompute mappings
        {
            let schema = self.schemas.read().get(&table_name_lower).cloned();
            if let Some(mgr) = self.segment_managers.read().get(&table_name_lower) {
                let held_already = replayed_lsn.is_some_and(|lsn| lsn <= mgr.ddl_recorded_lsn());
                if !held_already {
                    mgr.record_column_rename(
                        old_name,
                        new_name,
                        self.ddl.schema_epoch.load(Ordering::Acquire),
                        replayed_lsn,
                    );
                }
                if let Some(ref s) =
                    schema.filter(|_| !self.loading_from_disk.load(Ordering::Acquire))
                {
                    mgr.invalidate_mappings(s)?;
                }
            }
        }
        self.rename_referenced_column(table_name, old_name, new_name);

        change.finish();
        Ok(())
    }

    /// Serializes a DDL statement's schema change with its WAL record
    /// against other DDL and against a checkpoint's re-recording of the
    /// catalog, so replay applies the changes in the order they were made. A
    /// change called past the SQL path, which holds it already, takes it
    /// too: what it checked of the catalog holds until it is done
    pub fn ddl_guard(&self) -> parking_lot::ReentrantMutexGuard<'_, ()> {
        self.ddl.guard()
    }

    /// The DDL guard for a DDL statement, refused on a thread that holds it:
    /// a function a DDL statement calls runs no DDL statement of its own,
    /// which would land between that statement's checks and its change.
    /// Refused too once a close has begun, which waits for no statement after
    pub fn ddl_statement_guard(&self) -> Result<parking_lot::ReentrantMutexGuard<'_, ()>> {
        self.refuse_inside_ddl_statement("a DDL statement")?;
        let ddl = self.ddl.guard();
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        Ok(ddl)
    }

    /// An error on a thread that holds the DDL guard: a function a DDL
    /// statement calls starts no `what`, which would write the catalog as
    /// that statement has it before its record
    pub(crate) fn refuse_inside_ddl_statement(&self, what: &str) -> Result<()> {
        if self.ddl.serial.is_owned_by_current_thread() {
            return Err(Error::NotSupported(format!(
                "{what} inside a function another DDL statement calls"
            )));
        }
        Ok(())
    }

    /// An error when a read-only table's foreign key names `column` of
    /// `table`: renaming the column writes that key again
    pub(crate) fn check_referrers_writable(&self, table: &str, column: &str) -> Result<()> {
        let (table, column) = (table.to_lowercase(), column.to_lowercase());
        let schemas = self.schemas.read();
        let managers = self.segment_managers.read();
        let referrers = schemas.iter().filter(|(_, schema)| {
            (schema.foreign_keys.iter())
                .any(|fk| fk.referenced_table == table && fk.referenced_column == column)
        });
        for (name, _) in referrers {
            if let Some(mgr) = managers.get(name.as_str()) {
                mgr.check_replaceable()?;
            }
        }
        Ok(())
    }

    /// An error when `table_name` takes no change for the rest of this
    /// open; a statement that changes its schema or indexes asks first
    pub(crate) fn check_table_writable(&self, table_name: &str) -> Result<()> {
        let name = to_lowercase_cow(table_name);
        match self.segment_managers.read().get(name.as_ref()) {
            Some(mgr) => mgr.check_writable(),
            None => Ok(()),
        }
    }

    /// An error when `table_name` was left read-only or unsettled
    pub(crate) fn check_table_replaceable(&self, table_name: &str) -> Result<()> {
        let name = to_lowercase_cow(table_name);
        match self.segment_managers.read().get(name.as_ref()) {
            Some(mgr) => mgr.check_replaceable(),
            None => Ok(()),
        }
    }

    /// Whether `table_name` was left unavailable or read-only
    pub(crate) fn table_is_restricted(&self, table_name: &str) -> bool {
        let name = to_lowercase_cow(table_name);
        (self.segment_managers.read().get(name.as_ref())).is_some_and(|mgr| mgr.is_restricted())
    }

    /// Leaves `table` read-only for the rest of the process, for `reason`
    pub(super) fn mark_read_only(&self, table: &str, reason: String) {
        eprintln!("Warning: table '{table}' is read-only: {reason}");
        // A table with no volume yet has no manager until its first handle
        self.get_or_create_segment_manager(table)
            .mark_read_only(reason.clone());
        if let Some(store) = self.version_stores.read().get(table) {
            store.mark_cold_read_only(reason);
        }
    }

    /// Leaves `table` unread for the rest of the process: a volume its
    /// manifest lists did not load or does not read. Its files are kept too
    /// when what reads them is a rename recorded without its order
    pub(super) fn mark_unread(&self, table: &str, reason: String) {
        let mgr = self.get_or_create_segment_manager(table);
        if mgr.has_unversioned_renames() {
            let kept = "its column renames were recorded by an older version without their \
                        order, so no file of it is removed";
            return self.mark_unsettled(table, format!("{reason}; {kept}"));
        }
        mgr.mark_unavailable(reason);
        if let Some(store) = self.version_stores.read().get(table) {
            store.mark_cold_unavailable();
        }
    }

    /// Leaves `table` unread and unwritten for the rest of the process,
    /// with every file it has: what its manifest lists is not known
    pub(super) fn mark_unsettled(&self, table: &str, reason: String) {
        eprintln!("Warning: table '{table}' is unavailable: {reason}");
        self.get_or_create_segment_manager(table)
            .mark_unsettled(reason.clone());
        if let Some(store) = self.version_stores.read().get(table) {
            store.mark_cold_unsettled(reason);
        }
    }

    /// The tables this open leaves read-only, each with its reason
    pub(super) fn read_only_at_open(&self) -> Vec<(String, String)> {
        #[cfg(feature = "test-failpoints")]
        return crate::storage::failpoints::mvcc::read_only_at_open();
        #[cfg(not(feature = "test-failpoints"))]
        Vec::new()
    }

    pub(crate) fn begin_column_change(
        &self,
        table_name: &str,
    ) -> Result<crate::storage::volume::manifest::ColumnSchemaChange> {
        begin_column_change(&self.segment_managers, &self.persistence, table_name)
    }

    /// Whether every volume of `table_name` still maps under `schema` once
    /// `event` is in its history; a column change asks before it records
    /// or changes anything, and is refused when a volume would not
    pub(crate) fn check_column_change(
        &self,
        table_name: &str,
        schema: &Schema,
        event: ColumnEvent<'_>,
    ) -> Result<()> {
        check_stored_schema(schema)?;
        if let ColumnEvent::Added(column) = &event {
            let mark = crate::storage::volume::writer::add_marker(column).len();
            check_stored(mark, || {
                "an added column's name with its history mark".into()
            })?;
        }
        let name = to_lowercase_cow(table_name);
        let Some(mgr) = self.segment_managers.read().get(name.as_ref()).cloned() else {
            return Ok(());
        };
        // Above every version a volume or the history holds
        let version = self.ddl.schema_epoch.load(Ordering::Acquire) + 1;
        mgr.mappings_hold_after(schema, |history| match event {
            ColumnEvent::Added(column) => history.add_column(column, version),
            ColumnEvent::Dropped(column) => history.drop_column(column, version),
            ColumnEvent::Renamed(old, new) => history.rename_column(old, new, version),
        })
    }

    /// Replay leaves the mappings to the open, which remaps under the final
    /// schema once the volumes are repaired
    pub(crate) fn refresh_column_mappings(&self, table_name: &str) -> Result<()> {
        if self.loading_from_disk.load(Ordering::Acquire) {
            return Ok(());
        }
        let name = to_lowercase_cow(table_name);
        let schema = self.schemas.read().get(name.as_ref()).cloned();
        if let Some(schema) = schema
            && let Some(mgr) = self.segment_managers.read().get(name.as_ref())
        {
            mgr.invalidate_mappings(&schema)?;
        }
        Ok(())
    }

    /// Binds a table's indexes on column `old` to its new name, once the
    /// rename is recorded
    pub(crate) fn rename_index_column(&self, table_name: &str, old: &str, new: &str) -> Result<()> {
        self.get_version_store(table_name)?
            .rename_index_column(old, new);
        Ok(())
    }

    /// Points every foreign key referencing column `old` of `table_name` at
    /// its new name, once the rename is recorded
    pub(crate) fn rename_referenced_column(&self, table_name: &str, old: &str, new: &str) {
        let (table, old, new) = (
            table_name.to_lowercase(),
            old.to_lowercase(),
            new.to_lowercase(),
        );
        let changed = {
            let mut schemas = self.schemas.write();
            let stores = self.version_stores.read();
            retarget_fks(
                &mut schemas,
                &stores,
                |fk| fk.referenced_table == table && fk.referenced_column == old,
                |fk| fk.referenced_column = new.clone(),
            )
        };
        if !changed.is_empty() {
            self.ddl
                .changed(&changed.iter().map(String::as_str).collect::<Vec<_>>());
        }
    }

    pub(crate) fn restore_column_schema(
        &self,
        table_name: &str,
        schema: CompactArc<Schema>,
    ) -> Result<()> {
        let store = self.get_version_store(table_name)?;
        *store.schema_mut() = schema;
        self.refresh_schema_cache(table_name)?;
        self.refresh_column_mappings(table_name)
    }

    /// Records in the table's history that a column was just added as
    /// `column`, before the statement's log record: its checks read the
    /// rows already there through it
    pub(crate) fn note_column_added(&self, table_name: &str, column: &str) -> Result<()> {
        let name = to_lowercase_cow(table_name);
        let mgr = self.segment_managers.read().get(name.as_ref()).cloned();
        if let Some(mgr) = mgr {
            let version = self.ddl.schema_epoch.load(Ordering::Acquire);
            mgr.record_column_add(column, version, None);
        }
        self.refresh_column_mappings(table_name)
    }

    /// Puts `schema` back and opens the table after an added column that
    /// was refused; the history forgets the column
    pub(crate) fn reopen_after_refused_add(
        &self,
        table_name: &str,
        schema: CompactArc<Schema>,
    ) -> Result<()> {
        let store = self.get_version_store(table_name)?;
        let name = to_lowercase_cow(table_name);
        let mgr = self.segment_managers.read().get(name.as_ref()).cloned();
        if let (Some(mgr), Some(added)) = (mgr, store.schema().columns.last()) {
            mgr.forget_column_add(&added.name);
        }
        store.reopen_after_refused_add(schema);
        self.refresh_schema_cache(table_name)?;
        self.refresh_column_mappings(table_name)
    }

    /// Whether `table_name`, closed by an added column, holds a committed
    /// row once every commit that began publishing before the close is done
    pub(crate) fn added_column_finds_rows(&self, table_name: &str) -> Result<bool> {
        const SETTLE_WAIT: std::time::Duration = std::time::Duration::from_secs(2);
        let name = to_lowercase_cow(table_name);
        let store = self.get_version_store(&name)?;
        if !store.wait_until_quiet(Instant::now() + SETTLE_WAIT) {
            return Err(Error::TableHasOpenTransactionRows {
                table: name.to_string(),
            });
        }
        let mgr = self.segment_managers.read().get(name.as_ref()).cloned();
        let Some(mgr) = mgr else {
            return Ok(store.committed_row_count() > 0);
        };
        let _seal = mgr.acquire_seal_read();
        let hot = store
            .committed_row_count()
            .saturating_sub(mgr.seal_overlap());
        Ok(hot + mgr.deduped_row_count()? > 0)
    }

    /// Moves a table's hot rows to its schema's layout, once a column
    /// added or dropped is recorded
    pub(crate) fn lay_out_rows(&self, table_name: &str) -> Result<()> {
        self.get_version_store(table_name)?.lay_out_rows();
        Ok(())
    }

    /// Adds `column` to a table's schema, the rows to follow at
    /// `lay_out_rows` once the change is recorded
    pub(crate) fn add_column_schema(
        &self,
        table_name: &str,
        column: crate::core::SchemaColumn,
    ) -> Result<()> {
        self.check_added_default(&column)?;
        self.get_version_store(table_name)?.add_column(column)
    }

    /// Whether an added column's default, which the table's rows take past
    /// its write checks, is a value the column holds: a VECTOR default's
    /// dimension count and finite components. A change the log replays was
    /// taken when it was made
    fn check_added_default(&self, column: &crate::core::SchemaColumn) -> Result<()> {
        if self.loading_from_disk.load(Ordering::Acquire) {
            return Ok(());
        }
        match (&column.default_value, column.data_type) {
            (Some(value), DataType::Vector) => {
                value.check_vector_column(&column.name, column.vector_dimensions, true)
            }
            _ => Ok(()),
        }
    }

    /// Runs `judge` over each committed row of `table_name`, closed by an
    /// added column, once every commit that began publishing before the
    /// close is done: the hot rows before the column, the sealed with it
    pub(crate) fn judge_added_column_rows(
        &self,
        table_name: &str,
        judge: RowJudge<'_>,
    ) -> Result<()> {
        const SETTLE_WAIT: std::time::Duration = std::time::Duration::from_secs(2);
        let name = to_lowercase_cow(table_name);
        let store = self.get_version_store(&name)?;
        if !store.wait_until_quiet(Instant::now() + SETTLE_WAIT) {
            return Err(Error::TableHasOpenTransactionRows {
                table: name.to_string(),
            });
        }
        let mgr = self.segment_managers.read().get(name.as_ref()).cloned();
        let _seal = mgr.as_ref().map(|mgr| mgr.acquire_seal_read());
        retype::judge_rows(&store, mgr.as_deref(), judge)
    }

    /// Sets `table_name`'s id counter so its next generated id is `next`,
    /// or the one after the largest id a row holds when that is higher.
    /// Lowering is refused while a transaction holds rows of the table it
    /// has not committed. The change is logged before an insert can take an
    /// id under it
    pub fn set_auto_increment(&self, table_name: &str, next: i64) -> Result<()> {
        let _ddl = self.ddl_guard();
        self.check_table_writable(table_name)?;
        self.refuse_history_change(table_name, "AUTO_INCREMENT")?;
        let store = self.get_version_store(table_name)?;
        let wanted = next.saturating_sub(1);
        if store.get_auto_increment_counter() <= wanted {
            store.set_auto_increment_counter(wanted);
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::auto_increment_logging();
            return self.record_alter_table_auto_increment(table_name, next);
        }
        store
            .with_inserters_closed(|| {
                let counter = wanted.max(self.largest_row_id(table_name, &store)?);
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::mvcc::auto_increment_logging();
                self.record_auto_increment_set(table_name, counter)?;
                store.store_auto_increment_counter(counter);
                Ok(())
            })
            .unwrap_or_else(|| {
                Err(Error::invalid_argument(format!(
                    "AUTO_INCREMENT of table '{}' cannot be lowered while a transaction holds uncommitted rows of it",
                    table_name
                )))
            })
    }

    /// The largest id a row of `table_name` holds, hot or in a volume; a
    /// deletion not yet committed keeps its row
    pub(super) fn largest_row_id(&self, table_name: &str, store: &VersionStore) -> Result<i64> {
        // Hot first: a seal publishes its volume before the rows leave
        let hot = store.max_live_row_id(|txn_id| self.registry.is_open(txn_id));
        let mgr = self
            .segment_managers
            .read()
            .get(to_lowercase_cow(table_name).as_ref())
            .cloned();
        let cold = match mgr {
            Some(mgr) => max_volume_row_id(&mgr)?,
            None => 0,
        };
        Ok(hot.max(cold))
    }

    /// Logs a lowering of `table_name`'s id counter to `counter`
    fn record_auto_increment_set(&self, table_name: &str, counter: i64) -> Result<()> {
        // Serialize: operation_type(1) + table_name_len(2) + table_name + counter(8)
        let mut data = Vec::with_capacity(11 + table_name.len());
        data.push(ALTER_AUTO_INCREMENT_SET);
        data.extend_from_slice(&(table_name.len() as u16).to_le_bytes());
        data.extend_from_slice(table_name.as_bytes());
        data.extend_from_slice(&counter.to_le_bytes());
        self.record_ddl(table_name, WALOperationType::AlterTable, &data)
    }

    /// Order a table's sealed rows by `key` from the next seal on; the
    /// volumes already sealed keep their order and are read all the same
    pub fn set_cluster_key(&self, table_name: &str, key: Vec<usize>) -> Result<()> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        let _ddl = self.ddl_guard();
        self.check_table_writable(table_name)?;
        self.refuse_history_change(table_name, "CLUSTER BY")?;
        let table_name_lower = table_name.to_lowercase();

        // The version store schema is the source of truth; it validates the key
        {
            let stores = self.version_stores.read();
            let store = stores
                .get(&table_name_lower)
                .ok_or_else(|| Error::TableNotFound(table_name_lower.to_string()))?;
            let mut vs_schema_guard = store.schema_mut();
            CompactArc::make_mut(&mut *vs_schema_guard).set_cluster_key(key)?;
        }

        // Sync engine schema cache from version store
        {
            let vs_schema = {
                let stores = self.version_stores.read();
                stores
                    .get(&table_name_lower)
                    .map(|store| store.schema().clone())
            };
            if let Some(schema) = vs_schema {
                let mut schemas = self.schemas.write();
                schemas.insert(table_name_lower.clone(), schema);
                self.ddl.changed_table(&schemas, &table_name_lower);
            }
        }

        // The volumes already sealed are checked against the new key by
        // the next compaction, which rewrites the ones out of order
        if let Some(mgr) = self.segment_managers.read().get(&table_name_lower) {
            mgr.request_recluster();
        }

        Ok(())
    }

    /// `ddl_lsn` is the log position of the change's record: a statement's
    /// own, just written, or a replayed one, which the manifest may hold
    /// already and then records nothing for
    fn propagate_column_drop_inner(
        &self,
        table_name: &str,
        col_name: &str,
        ddl_lsn: Option<u64>,
    ) -> Result<()> {
        let table_name_lower = table_name.to_lowercase();
        let schema = self.schemas.read().get(&table_name_lower).cloned();
        let current_epoch = self.ddl.schema_epoch.load(Ordering::Acquire);
        if let Some(mgr) = self.segment_managers.read().get(&table_name_lower) {
            let held_already = ddl_lsn.is_some_and(|lsn| lsn <= mgr.ddl_recorded_lsn());
            if !held_already {
                mgr.record_column_drop(col_name, current_epoch, ddl_lsn);
            }
            if let Some(ref s) = schema {
                mgr.invalidate_mappings(s)?;
            }
        }
        Ok(())
    }

    /// The log position the last record took, when the log is on: a
    /// statement records itself before it propagates, so the manifest
    /// takes the change and the position it reaches in one write
    pub(crate) fn recorded_ddl_lsn(&self) -> Option<u64> {
        match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => Some(pm.current_lsn()),
            _ => None,
        }
    }

    /// Record a column rename and propagate alias to all cold volumes.
    /// Persists in the manifest so aliases survive restart.
    pub fn propagate_column_alias(
        &self,
        table_name: &str,
        new_name: &str,
        old_name: &str,
    ) -> Result<()> {
        let ddl_lsn = self.recorded_ddl_lsn();
        let table_name_lower = table_name.to_lowercase();
        let schema = self.schemas.read().get(&table_name_lower).cloned();
        if let Some(mgr) = self.segment_managers.read().get(&table_name_lower) {
            let held_already = ddl_lsn.is_some_and(|lsn| lsn <= mgr.ddl_recorded_lsn());
            if !held_already {
                mgr.record_column_rename(
                    old_name,
                    new_name,
                    self.ddl.schema_epoch.load(Ordering::Acquire),
                    ddl_lsn,
                );
            }
            if let Some(ref s) = schema {
                mgr.invalidate_mappings(s)?;
            }
        }
        Ok(())
    }

    /// Changes a column's type and nullability, a vector column keeping its
    /// dimension, with no log record
    pub fn modify_column(
        &self,
        table_name: &str,
        column_name: &str,
        data_type: DataType,
        nullable: bool,
    ) -> Result<()> {
        let schema = self.get_table_schema(table_name)?;
        let vector_dimensions = schema
            .find_column(column_name)
            .filter(|(_, column)| {
                column.data_type == DataType::Vector && data_type == DataType::Vector
            })
            .map_or(0, |(_, column)| column.vector_dimensions);
        self.modify_column_with_dimensions(
            table_name,
            column_name,
            data_type,
            nullable,
            vector_dimensions,
        )
    }

    /// Changes a column's type, nullability and vector dimension, recorded
    /// as the SQL statement records it; WAL replay applies it unrecorded
    pub fn modify_column_with_dimensions(
        &self,
        table_name: &str,
        column_name: &str,
        data_type: DataType,
        nullable: bool,
        vector_dimensions: u16,
    ) -> Result<()> {
        self.apply_column_change(&ColumnTypeChange {
            table: table_name,
            column: column_name,
            data_type,
            nullable,
            vector_dimensions,
            default: None,
            check: None,
            judge: None,
        })
    }

    /// `change` under the DDL guard; WAL replay applies it unrecorded
    pub(super) fn apply_column_change(&self, change: &ColumnTypeChange<'_>) -> Result<()> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        let _ddl = self.ddl_guard();
        self.change_column_type(change)
    }

    /// Changes a column's definition in every layer and records it, except
    /// in replay; the caller holds the DDL guard
    pub(crate) fn change_column_type(&self, change: &ColumnTypeChange<'_>) -> Result<()> {
        retype::change_column_type(
            &retype::Shared {
                version_stores: &self.version_stores,
                segment_managers: &self.segment_managers,
                persistence: &self.persistence,
                registry: &self.registry,
                schemas: &self.schemas,
                ddl: &self.ddl,
                replaying: self.loading_from_disk.load(Ordering::Acquire),
                leap_seconds: self.replayed_leap_seconds.load(Ordering::Acquire),
            },
            change,
        )
    }

    /// Renames a table
    pub fn rename_table(&self, old_name: &str, new_name: &str) -> Result<()> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        self.operations().rename_table(old_name, new_name)
    }

    /// Validates a schema
    pub(super) fn validate_schema(&self, schema: &Schema) -> Result<()> {
        if schema.table_name.is_empty() {
            return Err(Error::internal("schema missing table name"));
        }

        // Check for duplicate column names
        let mut seen_names = KeySet::default();
        for col in &schema.columns {
            if col.name.is_empty() {
                return Err(Error::internal("column name cannot be empty"));
            }

            if col.primary_key && col.data_type != DataType::Integer {
                return Err(Error::internal(format!(
                    "primary key column {} must be of type INTEGER",
                    col.name
                )));
            }

            if !seen_names.insert(col.name_lower.clone()) {
                return Err(Error::DuplicateColumn);
            }
        }
        check_new_table(schema)?;

        schema.validate_cluster_key()
    }

    // --- View Management Methods ---

    /// Create a new view with the names of its columns, None when they are
    /// to be taken from the rows its query first gives
    pub fn create_view(
        &self,
        name: &str,
        query: String,
        columns: Option<Vec<String>>,
        if_not_exists: bool,
    ) -> Result<()> {
        use crate::storage::mvcc::wal_manager::WALOperationType;

        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        check_stored_name(name, "the view name")?;
        let _ddl = self.ddl_guard();

        let name_lower = name.to_lowercase();

        // Check if a table with the same name exists (acquire schemas before views
        // to maintain consistent lock ordering and prevent deadlock)
        {
            let schemas = self.schemas.read();
            if schemas.contains_key(&name_lower) {
                return Err(Error::internal(format!(
                    "cannot create view '{}': a table with the same name exists",
                    name
                )));
            }
        }

        let mut views = self.views.write();

        // Check if view already exists
        if views.contains_key(&name_lower) {
            if if_not_exists {
                return Ok(());
            }
            return Err(Error::ViewAlreadyExists(name.to_string()));
        }

        // Create the view definition wrapped in Arc for cheap cloning
        let view_def = Arc::new(ViewDefinition::new(name, query));
        if let Some(columns) = columns {
            view_def.record_columns(columns);
        }
        views.insert(name_lower.clone(), Arc::clone(&view_def));
        // A plan reading a view of this name prepares again
        self.ddl.changed(&[&name_lower]);

        // Release the lock before recording to WAL
        drop(views);

        // Record to WAL for persistence
        let data = view_def.serialize();
        self.record_ddl(&name_lower, WALOperationType::CreateView, &data)?;

        Ok(())
    }

    /// Moves the schema epoch for an index created on or dropped from
    /// `table_name`: a plan reads the table by the indexes it had
    pub(crate) fn index_changed(&self, table_name: &str) {
        self.ddl.changed(&[&table_name.to_lowercase()]);
    }

    /// Drop a view
    pub fn drop_view(&self, name: &str, if_exists: bool) -> Result<()> {
        use crate::storage::mvcc::wal_manager::WALOperationType;

        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }

        let name_lower = name.to_lowercase();
        let mut views = self.views.write();

        if views.remove(&name_lower).is_none() {
            if if_exists {
                return Ok(());
            }
            return Err(Error::ViewNotFound(name.to_string()));
        }
        self.ddl.changed(&[&name_lower]);

        // Release the lock before recording to WAL
        drop(views);

        // Record to WAL for persistence (just the view name)
        self.record_ddl(&name_lower, WALOperationType::DropView, name.as_bytes())?;

        Ok(())
    }

    /// Check if a view exists
    pub fn view_exists(&self, name: &str) -> Result<bool> {
        self.view_exists_lowercase(&name.to_lowercase())
    }

    /// Check if a view exists (assumes name is already lowercase)
    /// Use this when you already have a lowercase name to avoid allocation
    #[inline]
    pub fn view_exists_lowercase(&self, name_lower: &str) -> Result<bool> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }

        let views = self.views.read();
        Ok(views.contains_key(name_lower))
    }

    /// Get a view definition
    pub fn get_view(&self, name: &str) -> Result<Option<Arc<ViewDefinition>>> {
        self.get_view_lowercase(&name.to_lowercase())
    }

    /// Get a view definition (assumes name is already lowercase)
    /// Use this when you already have a lowercase name to avoid allocation.
    /// Returns Arc clone (cheap pointer copy, no data clone).
    #[inline]
    pub fn get_view_lowercase(&self, name_lower: &str) -> Result<Option<Arc<ViewDefinition>>> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }

        let views = self.views.read();
        Ok(views.get(name_lower).cloned()) // Arc::clone is cheap
    }

    /// List all view names
    pub fn list_views(&self) -> Result<Vec<String>> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }

        let views = self.views.read();
        Ok(views.values().map(|v| v.original_name.clone()).collect())
    }
}

/// See MVCCEngine::close_for_column_change; the caller holds the DDL guard
pub(super) fn close_and_settle(
    version_stores: &RwLock<KeyMap<String, Arc<VersionStore>>>,
    segment_managers: &RwLock<
        KeyMap<String, Arc<crate::storage::volume::manifest::SegmentManager>>,
    >,
    persistence: &Option<PersistenceManager>,
    registry: &TransactionRegistry,
    table_name: &str,
) -> Result<super::version_store::ColumnClosure> {
    const SETTLE_WAIT: std::time::Duration = std::time::Duration::from_secs(2);
    let name = to_lowercase_cow(table_name);
    let store = version_stores
        .read()
        .get(name.as_ref())
        .cloned()
        .ok_or_else(|| Error::TableNotFound(name.to_string()))?;
    // Before the close: what maintenance prepares from now on carries it
    if let Some(mgr) = column_change_manager(segment_managers, persistence, name.as_ref())? {
        mgr.advance_definition_epoch();
    }
    let closure = super::version_store::ColumnClosure::close(store);
    #[cfg(feature = "test-failpoints")]
    crate::storage::failpoints::mvcc::column_change_waiting();
    let deadline = Instant::now() + SETTLE_WAIT;
    let refused = || Error::TableHasOpenTransactionRows {
        table: name.to_string(),
    };
    if !closure.store().wait_until_quiet(deadline) {
        return Err(refused());
    }
    let open = |txn_id: i64| txn_id > 0 && registry.is_open(txn_id);
    while closure.store().holds_versions_of(&open) {
        // Single-threaded: no other transaction can finish while this one waits
        if cfg!(target_arch = "wasm32") || Instant::now() >= deadline {
            return Err(refused());
        }
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    Ok(closure)
}
