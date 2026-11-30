//! Phase 8 — Persistent embedded SQLite Shader Research Database.
//!
//! Stores binary hashes, semantic fingerprints, instruction stats, resource bindings, CFG summaries,
//! compatibility & validation states, annotations, and cross-build shader relationships with
//! incremental indexing, duplicate clustering, similarity search, and schema-versioned JSON exports.

use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use thiserror::Error;

use crate::audit::AuditReport;
use crate::export::{SCHEMA_VERSION, build_export_package};
use crate::pipeline::{AuditSummaryRow, DecompiledShader};

#[derive(Debug, Error)]
pub enum DbError {
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredShaderRow {
    pub id: String,
    pub build_tag: String,
    pub name: String,
    pub source_file: String,
    pub stage: String,
    pub backend_kind: String,
    pub container_hash: String,
    pub semantic_hash: String,
    pub wave64: bool,
    pub vgprs: u16,
    pub sgprs: u16,
    pub lds_bytes: u32,
    pub spilled: bool,
    pub inst_count: usize,
    pub block_count: usize,
    pub loop_count: usize,
    pub bvh_count: usize,
    pub atomic_count: usize,
    pub unknown_ops: usize,
    pub complexity_score: u64,
    pub diagnostics: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderAnnotation {
    pub id: i64,
    pub shader_id: String,
    pub tag: String,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderRelationship {
    pub src_id: String,
    pub dst_id: String,
    pub kind: String,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DbDuplicateCluster {
    pub semantic_hash: String,
    pub count: usize,
    pub shader_names: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossBuildSummary {
    pub build_a: String,
    pub build_b: String,
    pub only_in_a: Vec<String>,
    pub only_in_b: Vec<String>,
    pub changed_semantic_hash: Vec<(String, String, String)>,
    pub unchanged_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatabaseExportBundle {
    pub schema_version: String,
    pub total_shaders: usize,
    pub shaders: Vec<StoredShaderRow>,
    pub duplicate_clusters: Vec<DbDuplicateCluster>,
}

pub struct ResearchDatabase {
    conn: Connection,
}

pub fn default_db_path() -> PathBuf {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    base.join("gtavi-shaderlab").join("shader_research.db")
}

impl ResearchDatabase {
    pub fn open(path: &Path) -> Result<Self, DbError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)?;
        let db = Self { conn };
        db.init_schema()?;
        Ok(db)
    }

    pub fn open_in_memory() -> Result<Self, DbError> {
        let conn = Connection::open_in_memory()?;
        let db = Self { conn };
        db.init_schema()?;
        Ok(db)
    }

    fn init_schema(&self) -> Result<(), DbError> {
        self.conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            CREATE TABLE IF NOT EXISTS shaders (
                pk TEXT PRIMARY KEY,
                id TEXT NOT NULL,
                build_tag TEXT NOT NULL,
                name TEXT NOT NULL,
                source_file TEXT NOT NULL,
                stage TEXT NOT NULL,
                backend_kind TEXT NOT NULL,
                container_hash TEXT NOT NULL,
                semantic_hash TEXT NOT NULL,
                wave64 INTEGER NOT NULL,
                vgprs INTEGER NOT NULL,
                sgprs INTEGER NOT NULL,
                lds_bytes INTEGER NOT NULL,
                spilled INTEGER NOT NULL,
                inst_count INTEGER NOT NULL,
                block_count INTEGER NOT NULL,
                loop_count INTEGER NOT NULL,
                bvh_count INTEGER NOT NULL,
                atomic_count INTEGER NOT NULL,
                unknown_ops INTEGER NOT NULL,
                complexity_score INTEGER NOT NULL,
                diagnostics_json TEXT NOT NULL,
                verification_json TEXT NOT NULL,
                compat_json TEXT NOT NULL,
                resources_json TEXT NOT NULL,
                cfg_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_shaders_semhash ON shaders(semantic_hash);
            CREATE INDEX IF NOT EXISTS idx_shaders_build ON shaders(build_tag, stage);
            CREATE TABLE IF NOT EXISTS annotations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                shader_id TEXT NOT NULL,
                tag TEXT NOT NULL,
                note TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS relationships (
                src_id TEXT NOT NULL,
                dst_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                score REAL NOT NULL,
                PRIMARY KEY (src_id, dst_id, kind)
            );
            ",
        )?;
        Ok(())
    }

    /// Incrementally upserts a fully decompiled shader record; returns `true` if inserted or changed.
    pub fn upsert_decompiled(
        &self,
        build_tag: &str,
        dec: &DecompiledShader,
    ) -> Result<bool, DbError> {
        let pk = format!("{build_tag}::{}", dec.loaded.id);
        let existing_hash: Option<String> = self
            .conn
            .query_row(
                "SELECT semantic_hash FROM shaders WHERE pk = ?1",
                params![&pk],
                |r| r.get(0),
            )
            .optional()?;
        if existing_hash.as_deref() == Some(dec.analysis.semantic_hash.as_str())
            && !dec.analysis.semantic_hash.is_empty()
        {
            return Ok(false);
        }

        let pkg = build_export_package(dec);
        let diags: Vec<String> = dec
            .analysis
            .diagnostics
            .iter()
            .map(|d| d.code.clone())
            .collect();
        self.conn.execute(
            "INSERT OR REPLACE INTO shaders (
                pk, id, build_tag, name, source_file, stage, backend_kind,
                container_hash, semantic_hash, wave64, vgprs, sgprs, lds_bytes, spilled,
                inst_count, block_count, loop_count, bvh_count, atomic_count, unknown_ops,
                complexity_score, diagnostics_json, verification_json, compat_json,
                resources_json, cfg_json
            ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22,?23,?24,?25,?26)",
            params![
                pk,
                dec.loaded.id,
                build_tag,
                dec.loaded.display_name,
                dec.loaded.source_path.display().to_string(),
                pkg.stage,
                pkg.backend_kind,
                dec.loaded.metadata.hash_hex,
                dec.analysis.semantic_hash,
                i64::from(dec.loaded.wave64),
                i64::from(dec.loaded.vgprs),
                i64::from(dec.loaded.sgprs),
                i64::from(dec.loaded.lds_bytes),
                i64::from(dec.loaded.is_spilled_user_data),
                dec.analysis.total_instructions as i64,
                dec.analysis.basic_block_count as i64,
                dec.analysis.loop_count as i64,
                dec.analysis.ray_tracing_count as i64,
                dec.analysis.atomic_count as i64,
                dec.analysis.unknown_opcodes.len() as i64,
                dec.analysis.complexity_score as i64,
                serde_json::to_string(&diags)?,
                serde_json::to_string(&dec.verification)?,
                serde_json::to_string(&dec.backend_report)?,
                serde_json::to_string(&pkg.resources)?,
                serde_json::to_string(&pkg.cfg_blocks)?,
            ],
        )?;
        Ok(true)
    }

    pub fn index_audit_report(
        &mut self,
        build_tag: &str,
        report: &AuditReport,
    ) -> Result<usize, DbError> {
        let tx = self.conn.transaction()?;
        let mut updated = 0usize;
        for row in &report.rows {
            if upsert_summary_row(&tx, build_tag, row)? {
                updated += 1;
            }
        }
        tx.commit()?;
        Ok(updated)
    }

    pub fn query_shaders(
        &self,
        build_tag: Option<&str>,
        stage_filter: Option<&str>,
        search: &str,
        limit: usize,
    ) -> Result<Vec<StoredShaderRow>, DbError> {
        let like = format!("%{search}%");
        let mut stmt = self.conn.prepare(
            "SELECT id, build_tag, name, source_file, stage, backend_kind, container_hash,
                    semantic_hash, wave64, vgprs, sgprs, lds_bytes, spilled,
                    inst_count, block_count, loop_count, bvh_count, atomic_count,
                    unknown_ops, complexity_score, diagnostics_json
             FROM shaders
             WHERE (?1 IS NULL OR build_tag = ?1)
               AND (?2 IS NULL OR stage = ?2)
               AND (name LIKE ?3 OR semantic_hash LIKE ?3 OR source_file LIKE ?3)
             ORDER BY bvh_count DESC, complexity_score DESC
             LIMIT ?4",
        )?;
        let rows = stmt.query_map(params![build_tag, stage_filter, like, limit as i64], |r| {
            let diag_s: String = r.get(20)?;
            let diagnostics: Vec<String> = serde_json::from_str(&diag_s).unwrap_or_default();
            Ok(StoredShaderRow {
                id: r.get(0)?,
                build_tag: r.get(1)?,
                name: r.get(2)?,
                source_file: r.get(3)?,
                stage: r.get(4)?,
                backend_kind: r.get(5)?,
                container_hash: r.get(6)?,
                semantic_hash: r.get(7)?,
                wave64: r.get::<_, i64>(8)? != 0,
                vgprs: r.get::<_, i64>(9)? as u16,
                sgprs: r.get::<_, i64>(10)? as u16,
                lds_bytes: r.get::<_, i64>(11)? as u32,
                spilled: r.get::<_, i64>(12)? != 0,
                inst_count: r.get::<_, i64>(13)? as usize,
                block_count: r.get::<_, i64>(14)? as usize,
                loop_count: r.get::<_, i64>(15)? as usize,
                bvh_count: r.get::<_, i64>(16)? as usize,
                atomic_count: r.get::<_, i64>(17)? as usize,
                unknown_ops: r.get::<_, i64>(18)? as usize,
                complexity_score: r.get::<_, i64>(19)? as u64,
                diagnostics,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn find_duplicate_clusters(&self) -> Result<Vec<DbDuplicateCluster>, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT semantic_hash, COUNT(*), GROUP_CONCAT(name, '|')
             FROM shaders
             WHERE semantic_hash != '' AND semantic_hash != 'cbf29ce4'
             GROUP BY semantic_hash
             HAVING COUNT(*) > 1
             ORDER BY COUNT(*) DESC
             LIMIT 100",
        )?;
        let rows = stmt.query_map([], |r| {
            let names_raw: String = r.get(2)?;
            Ok(DbDuplicateCluster {
                semantic_hash: r.get(0)?,
                count: r.get::<_, i64>(1)? as usize,
                shader_names: names_raw.split('|').map(ToOwned::to_owned).collect(),
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn find_similar_shaders(
        &self,
        target: &StoredShaderRow,
        limit: usize,
    ) -> Result<Vec<(StoredShaderRow, f64)>, DbError> {
        let candidates = self.query_shaders(None, Some(&target.stage), "", 500)?;
        let mut scored: Vec<(StoredShaderRow, f64)> = candidates
            .into_iter()
            .filter(|c| !(c.id == target.id && c.build_tag == target.build_tag))
            .map(|c| {
                let score =
                    if c.semantic_hash == target.semantic_hash && !c.semantic_hash.is_empty() {
                        100.0
                    } else {
                        let inst_diff = c.inst_count.abs_diff(target.inst_count) as f64;
                        let blk_diff = c.block_count.abs_diff(target.block_count) as f64;
                        (100.0 / (1.0 + 0.05 * inst_diff + 0.5 * blk_diff)).clamp(0.0, 99.0)
                    };
                (c, score)
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(limit);
        Ok(scored)
    }

    pub fn cross_build_diff(
        &self,
        build_a: &str,
        build_b: &str,
    ) -> Result<CrossBuildSummary, DbError> {
        let a_rows = self.query_shaders(Some(build_a), None, "", 50_000)?;
        let b_rows = self.query_shaders(Some(build_b), None, "", 50_000)?;
        let a_map: std::collections::BTreeMap<String, String> = a_rows
            .into_iter()
            .map(|r| (r.name, r.semantic_hash))
            .collect();
        let b_map: std::collections::BTreeMap<String, String> = b_rows
            .into_iter()
            .map(|r| (r.name, r.semantic_hash))
            .collect();

        let mut only_in_a = Vec::new();
        let mut only_in_b = Vec::new();
        let mut changed_semantic_hash = Vec::new();
        let mut unchanged_count = 0usize;

        for (name, ha) in &a_map {
            match b_map.get(name) {
                None => only_in_a.push(name.clone()),
                Some(hb) if hb != ha => {
                    changed_semantic_hash.push((name.clone(), ha.clone(), hb.clone()))
                }
                Some(_) => unchanged_count += 1,
            }
        }
        for name in b_map.keys() {
            if !a_map.contains_key(name) {
                only_in_b.push(name.clone());
            }
        }
        Ok(CrossBuildSummary {
            build_a: build_a.to_owned(),
            build_b: build_b.to_owned(),
            only_in_a,
            only_in_b,
            changed_semantic_hash,
            unchanged_count,
        })
    }

    pub fn add_annotation(&self, shader_id: &str, tag: &str, note: &str) -> Result<(), DbError> {
        self.conn.execute(
            "INSERT INTO annotations (shader_id, tag, note) VALUES (?1, ?2, ?3)",
            params![shader_id, tag, note],
        )?;
        Ok(())
    }

    pub fn list_annotations(&self, shader_id: &str) -> Result<Vec<ShaderAnnotation>, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT id, shader_id, tag, note FROM annotations WHERE shader_id = ?1 ORDER BY id DESC",
        )?;
        let rows = stmt.query_map(params![shader_id], |r| {
            Ok(ShaderAnnotation {
                id: r.get(0)?,
                shader_id: r.get(1)?,
                tag: r.get(2)?,
                note: r.get(3)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn link_shaders(
        &self,
        src_id: &str,
        dst_id: &str,
        kind: &str,
        score: f64,
    ) -> Result<(), DbError> {
        self.conn.execute(
            "INSERT OR REPLACE INTO relationships (src_id, dst_id, kind, score) VALUES (?1, ?2, ?3, ?4)",
            params![src_id, dst_id, kind, score],
        )?;
        Ok(())
    }

    pub fn list_relationships(&self, shader_id: &str) -> Result<Vec<ShaderRelationship>, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT src_id, dst_id, kind, score FROM relationships WHERE src_id = ?1 OR dst_id = ?1 ORDER BY score DESC",
        )?;
        let rows = stmt.query_map(params![shader_id], |r| {
            Ok(ShaderRelationship {
                src_id: r.get(0)?,
                dst_id: r.get(1)?,
                kind: r.get(2)?,
                score: r.get(3)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn export_bundle(&self) -> Result<DatabaseExportBundle, DbError> {
        let shaders = self.query_shaders(None, None, "", 50_000)?;
        let duplicate_clusters = self.find_duplicate_clusters()?;
        Ok(DatabaseExportBundle {
            schema_version: SCHEMA_VERSION.into(),
            total_shaders: shaders.len(),
            shaders,
            duplicate_clusters,
        })
    }
}

fn upsert_summary_row(
    tx: &rusqlite::Transaction<'_>,
    build_tag: &str,
    row: &AuditSummaryRow,
) -> Result<bool, DbError> {
    let pk = format!("{build_tag}::{}", row.id);
    let existing: Option<String> = tx
        .query_row(
            "SELECT semantic_hash FROM shaders WHERE pk = ?1",
            params![&pk],
            |r| r.get(0),
        )
        .optional()?;
    if existing.as_deref() == Some(row.semantic_hash.as_str()) && !row.semantic_hash.is_empty() {
        return Ok(false);
    }
    tx.execute(
        "INSERT OR REPLACE INTO shaders (
            pk, id, build_tag, name, source_file, stage, backend_kind,
            container_hash, semantic_hash, wave64, vgprs, sgprs, lds_bytes, spilled,
            inst_count, block_count, loop_count, bvh_count, atomic_count, unknown_ops,
            complexity_score, diagnostics_json, verification_json, compat_json,
            resources_json, cfg_json
        ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22,'{}','{}','{}','[]')",
        params![
            pk,
            row.id,
            build_tag,
            row.name,
            row.source_file,
            row.stage,
            row.backend_kind,
            row.id,
            row.semantic_hash,
            i64::from(row.wave64),
            i64::from(row.vgprs),
            i64::from(row.sgprs),
            i64::from(row.lds_bytes),
            i64::from(row.is_spilled_user_data),
            row.instructions as i64,
            row.blocks as i64,
            row.loops as i64,
            row.ray_tracing_ops as i64,
            row.atomic_ops as i64,
            row.unknown_opcodes as i64,
            row.complexity_score as i64,
            serde_json::to_string(&row.diagnostic_codes)?,
        ],
    )?;
    Ok(true)
}
