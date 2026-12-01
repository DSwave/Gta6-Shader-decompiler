//! Phase 10 modular workspaces for Debugger, Wavefront, Symbolic/SMT, Diff, Assembler,
//! Memory, Performance Profiler, SQLite Research DB, and Plugins.

use eframe::egui;
use eframe::egui::{Color32, RichText, ScrollArea};
use serde::{Deserialize, Serialize};

use gtavi_shader_decompiler::asm::{assemble, export_patched_dxbc};
use gtavi_shader_decompiler::db::{DbDuplicateCluster, ResearchDatabase, StoredShaderRow};
use gtavi_shader_decompiler::debugger::{SIMULATION_NOTICE, ShaderDebugger, StopReason, WatchOp};
use gtavi_shader_decompiler::decompiler::DecompileMode;
use gtavi_shader_decompiler::diff::{DiffTag, ShaderDiffReport, diff_shaders};
use gtavi_shader_decompiler::interp::{InterpConfig, WaveWidth};
use gtavi_shader_decompiler::ir::MemorySpace;
use gtavi_shader_decompiler::perf::{GpuArchProfile, PerfAnalysisReport, analyze_performance};
use gtavi_shader_decompiler::pipeline::DecompiledShader;
use gtavi_shader_decompiler::plugin::PluginRegistry;
use gtavi_shader_decompiler::replay::{
    ReplayReport, ShaderCaptureBundle, ToleranceConfig, replay_capture,
};
use gtavi_shader_decompiler::symbolic::{
    EquivalenceOutcome, SymExpr, SymbolicConfig, SymbolicReport, check_equivalence,
    explore_symbolic,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkbenchLayout {
    pub show_explorer: bool,
    pub show_inspector_dock: bool,
    pub explorer_width: f32,
    pub inspector_width: f32,
}

impl Default for WorkbenchLayout {
    fn default() -> Self {
        Self {
            show_explorer: true,
            show_inspector_dock: true,
            explorer_width: 280.0,
            inspector_width: 310.0,
        }
    }
}

pub fn load_layout() -> WorkbenchLayout {
    let path = layout_path();
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn save_layout(layout: &WorkbenchLayout) {
    let path = layout_path();
    if let Some(p) = path.parent() {
        let _ = std::fs::create_dir_all(p);
    }
    if let Ok(s) = serde_json::to_string_pretty(layout) {
        let _ = std::fs::write(path, s);
    }
}

fn layout_path() -> std::path::PathBuf {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    base.join("gtavi-shaderlab").join("layout.json")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchChoice {
    XboxSeriesX,
    DesktopRdna2,
    NvidiaAda,
}

pub struct WorkbenchState {
    pub debugger: Option<ShaderDebugger>,
    pub debug_entry: String,
    pub debug_entry_error: Option<String>,
    pub init_sgpr_reg: String,
    pub init_sgpr_val: String,
    pub init_vgpr_reg: String,
    pub init_vgpr_lane: String,
    pub init_vgpr_val: String,
    pub watch_reg: String,
    pub max_steps_input: usize,
    pub selected_wave_vgpr: u8,
    pub sym_cfg: SymbolicConfig,
    pub sym_report: Option<SymbolicReport>,
    pub smt_sym_a: String,
    pub smt_sym_b: String,
    pub smt_result: Option<EquivalenceOutcome>,
    pub asm_source: String,
    pub asm_status: String,
    pub perf_arch: ArchChoice,
    pub perf_report: Option<PerfAnalysisReport>,
    pub mem_vaddr_hex: String,
    pub mem_write_val: String,
    pub db: Option<ResearchDatabase>,
    pub db_rows: Vec<StoredShaderRow>,
    pub db_clusters: Vec<DbDuplicateCluster>,
    pub db_search: String,
    pub db_build_tag: String,
    pub db_anno_tag: String,
    pub db_anno_note: String,
    pub db_status: String,
    pub plugins: PluginRegistry,
    pub replay_status: String,
    pub replay_report: Option<ReplayReport>,
}

impl Default for WorkbenchState {
    fn default() -> Self {
        let asm_sample = concat!(
            "// RDNA2 / GFX10 Assembly Sandbox\n",
            "main:\n",
            "  v_mul_f32 v2, v0, v1\n",
            "  v_add_f32 v3, v2, v4\n",
            "  v_max_f32 v5, v3, 0.0\n",
            "  v_min_f32 v6, v5, 1.0\n",
            "  s_endpgm\n",
        )
        .to_owned();
        let db = ResearchDatabase::open(&gtavi_shader_decompiler::db::default_db_path()).ok();
        let (db_rows, db_clusters) = if let Some(ref d) = db {
            (
                d.query_shaders(None, None, "", 200).unwrap_or_default(),
                d.find_duplicate_clusters().unwrap_or_default(),
            )
        } else {
            (Vec::new(), Vec::new())
        };
        Self {
            debugger: None,
            debug_entry: "0x0".into(),
            debug_entry_error: None,
            init_sgpr_reg: "s0".into(),
            init_sgpr_val: "0x1000".into(),
            init_vgpr_reg: "v0".into(),
            init_vgpr_lane: "0".into(),
            init_vgpr_val: "0x3f800000".into(),
            watch_reg: "v2".into(),
            max_steps_input: 10_000,
            selected_wave_vgpr: 0,
            sym_cfg: SymbolicConfig::default(),
            sym_report: None,
            smt_sym_a: "(a + 0)".into(),
            smt_sym_b: "a".into(),
            smt_result: None,
            asm_source: asm_sample,
            asm_status: "Ready to assemble SP3 instructions".into(),
            perf_arch: ArchChoice::XboxSeriesX,
            perf_report: None,
            mem_vaddr_hex: "0x10000".into(),
            mem_write_val: "0x3f800000".into(),
            db,
            db_rows,
            db_clusters,
            db_search: String::new(),
            db_build_tag: "local-scan".into(),
            db_anno_tag: "verified-bvh".into(),
            db_anno_note: String::new(),
            db_status: "SQLite Research DB ready".into(),
            plugins: PluginRegistry::with_builtin_examples(),
            replay_status:
                "Load a capture JSON bundle to replay through software RDNA2 interpreter".into(),
            replay_report: None,
        }
    }
}

impl WorkbenchState {
    pub fn reset_for_shader(&mut self, dec: &DecompiledShader) {
        let mut cfg = InterpConfig {
            wave_width: if dec.loaded.wave64 {
                WaveWidth::Wave64
            } else {
                WaveWidth::Wave32
            },
            vgpr_count: usize::from(dec.loaded.vgprs.max(32)),
            lds_bytes: 65536,
            max_steps: self.max_steps_input.max(10),
            ..Default::default()
        };
        cfg.vmem.map_zeroed(0x1_0000, 4096, true, "default_uav0");
        self.debug_entry = "0x0".into();
        self.debug_entry_error = None;
        self.debugger = (!dec.instructions.is_empty())
            .then(|| ShaderDebugger::new(dec.instructions.clone(), cfg));
        self.sym_report = None;
        self.refresh_perf(dec);
    }

    pub fn refresh_perf(&mut self, dec: &DecompiledShader) {
        let profile = match self.perf_arch {
            ArchChoice::XboxSeriesX => GpuArchProfile::xbox_series_x_rdna2(),
            ArchChoice::DesktopRdna2 => GpuArchProfile::desktop_rdna2_rx6800(),
            ArchChoice::NvidiaAda => GpuArchProfile::nvidia_ada_translation(),
        };
        self.perf_report = Some(analyze_performance(dec, &profile));
    }
}

pub fn draw_debugger_workspace(ui: &mut egui::Ui, ws: &mut WorkbenchState, dec: &DecompiledShader) {
    ui.colored_label(Color32::from_rgb(245, 195, 110), SIMULATION_NOTICE);
    let Some(ref mut dbg) = ws.debugger else {
        ui.label(
            "No active debug session for this container (e.g. DXIL bitcode has no RDNA2 ISA).",
        );
        return;
    };

    ui.horizontal_wrapped(|ui| {
        ui.label("Start offset");
        let entry = ui.add(egui::TextEdit::singleline(&mut ws.debug_entry).desired_width(90.0));
        if ui.button("Start here").clicked()
            || entry.lost_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter))
        {
            ws.debug_entry_error = match parse_u32_hex(&ws.debug_entry) {
                Some(offset) => dbg
                    .restart_from_code(&dec.loaded.raw_code, offset as usize, dec.loaded.target)
                    .err(),
                None => Some("Enter a byte offset, such as 0x20.".into()),
            };
        }
        if ui.button("Reset to entry").clicked() {
            ws.debug_entry = "0x0".into();
            ws.debug_entry_error = dbg.restart_at(0).err().map(|error| error.to_string());
        }
        ui.monospace(format!("Session starts at {:#x}", dbg.start_offset()));
    });
    if let Some(error) = &ws.debug_entry_error {
        ui.colored_label(Color32::LIGHT_RED, error);
    }

    ui.horizontal_wrapped(|ui| {
        if ui.button("Run (F5)").clicked() {
            let _ = dbg.run_until_break();
        }
        if ui.button("Step (F10)").clicked() {
            let _ = dbg.step_forward();
        }
        if ui.button("Step Back (Shift+F10)").clicked() {
            dbg.step_back();
        }
        if ui.button("Pause").clicked() {
            dbg.pause();
        }
        if ui.button("Restart").clicked() {
            dbg.restart(None);
        }
        ui.separator();
        ui.label("MaxSteps:");
        ui.add(egui::DragValue::new(&mut ws.max_steps_input).range(10..=200_000));
        if ui.button("Apply Limit").clicked() {
            dbg.config.max_steps = ws.max_steps_input;
            dbg.interp.max_steps = ws.max_steps_input;
        }
        ui.separator();
        let sync = dbg.sync_locations(dec);
        ui.monospace(format!(
            "Step={} | PC={:?} | IR B={:?} | HLSL L={:?} | History={}/{} | Stop={:?}",
            dbg.interp.state.steps,
            sync.current_offset.map(|o| format!("{o:#06x}")),
            sync.ir_block,
            sync.hlsl_line,
            dbg.history_cursor,
            dbg.history.len().saturating_sub(1),
            stop_label(&dbg.last_stop)
        ));
    });

    ui.horizontal_wrapped(|ui| {
        ui.label("Init SGPR:");
        ui.add(egui::TextEdit::singleline(&mut ws.init_sgpr_reg).desired_width(45.0));
        ui.add(egui::TextEdit::singleline(&mut ws.init_sgpr_val).desired_width(75.0));
        if ui.button("Set SGPR & Restart").clicked()
            && let (Some(idx), Some(v)) = (
                ws.init_sgpr_reg
                    .trim()
                    .strip_prefix('s')
                    .and_then(|s| s.parse::<u8>().ok()),
                parse_u32_hex(&ws.init_sgpr_val),
            )
        {
            dbg.config.initial_sgprs.insert(idx, v);
            dbg.restart(None);
        }
        ui.separator();
        ui.label("VGPR:");
        ui.add(egui::TextEdit::singleline(&mut ws.init_vgpr_reg).desired_width(45.0));
        ui.label("L:");
        ui.add(egui::TextEdit::singleline(&mut ws.init_vgpr_lane).desired_width(30.0));
        ui.add(egui::TextEdit::singleline(&mut ws.init_vgpr_val).desired_width(80.0));
        if ui.button("Set VGPR & Restart").clicked()
            && let (Some(r), Ok(l), Some(v)) = (
                ws.init_vgpr_reg
                    .trim()
                    .strip_prefix('v')
                    .and_then(|s| s.parse::<u8>().ok()),
                ws.init_vgpr_lane.trim().parse::<u8>(),
                parse_u32_hex(&ws.init_vgpr_val),
            )
        {
            dbg.config.initial_vgprs.insert((r, l), v);
            dbg.restart(None);
        }
        ui.separator();
        ui.label("Watch Reg:");
        ui.add(egui::TextEdit::singleline(&mut ws.watch_reg).desired_width(45.0));
        if ui.button("+Watch").clicked() {
            dbg.add_register_watchpoint(ws.watch_reg.clone(), Some(0));
        }
        if ui.button("+CondBP v2==0").clicked() {
            dbg.add_reg_breakpoint(ws.watch_reg.clone(), 0, WatchOp::Eq, 0);
        }
    });

    ui.separator();
    let changed = dbg.modified_registers_since_prev();
    let cur_off = if dbg.interp.state.halted {
        None
    } else {
        Some(dbg.interp.state.pc_offset)
    };

    ui.columns(3, |cols| {
        cols[0].heading("Instructions");
        cols[0].label("Click for breakpoint / right-click to start here");
        ScrollArea::vertical()
            .id_salt("dbg_insts")
            .show(&mut cols[0], |ui| {
                let mut start = None;
                let mut breakpoint = None;
                for inst in &dbg.interp.instructions {
                    let is_pc = cur_off == Some(inst.offset);
                    let has_bp = dbg.has_breakpoint_at(inst.offset);
                    let marker = match (is_pc, has_bp) {
                        (true, true) => "*>",
                        (true, false) => "->",
                        (false, true) => "* ",
                        (false, false) => "  ",
                    };
                    let txt = format!(
                        "{marker} {:#06x}  {}",
                        inst.offset,
                        inst.text(dec.loaded.wave64)
                    );
                    let col = if is_pc {
                        Color32::from_rgb(120, 240, 140)
                    } else if has_bp {
                        Color32::from_rgb(255, 110, 110)
                    } else {
                        Color32::LIGHT_GRAY
                    };
                    let response =
                        ui.selectable_label(is_pc, RichText::new(txt).monospace().color(col));
                    if response.clicked() {
                        breakpoint = Some(inst.offset);
                    }
                    response.context_menu(|ui| {
                        if ui.button("Start debugging here").clicked() {
                            start = Some(inst.offset);
                            ui.close_menu();
                        }
                    });
                }
                if let Some(offset) = breakpoint {
                    dbg.toggle_address_breakpoint(offset);
                }
                if let Some(offset) = start {
                    ws.debug_entry = format!("{offset:#x}");
                    ws.debug_entry_error =
                        dbg.restart_at(offset).err().map(|error| error.to_string());
                }
            });

        cols[1].heading("Live Registers");
        ScrollArea::vertical()
            .id_salt("dbg_regs")
            .show(&mut cols[1], |ui| {
                ui.monospace(format!(
                    "EXEC = {:#018x} ({})\nVCC  = {:#018x}\nSCC  = {}\nM0   = {:#010x}",
                    dbg.interp.state.exec,
                    if changed.contains("exec") {
                        "CHANGED"
                    } else {
                        "unchanged"
                    },
                    dbg.interp.state.vcc,
                    dbg.interp.state.scc,
                    dbg.interp.state.m0,
                ));
                ui.separator();
                ui.label("SGPRs (s0..s31):");
                for s in 0..32u8 {
                    let val = dbg.interp.state.read_sgpr(s);
                    let tag = format!("s{s}");
                    let col = if changed.contains(&tag) {
                        Color32::from_rgb(255, 220, 110)
                    } else {
                        Color32::LIGHT_GRAY
                    };
                    ui.monospace(
                        RichText::new(format!("  s{s:<2} = {val:#010x} ({val})")).color(col),
                    );
                }
                ui.separator();
                ui.label("VGPR lane 0..3 (v0..v15):");
                for v in 0..16u8 {
                    let l0 = dbg.interp.state.read_vgpr(v, 0).unwrap_or(0);
                    let l1 = dbg.interp.state.read_vgpr(v, 1).unwrap_or(0);
                    let tag = format!("v{v}");
                    let col = if changed.contains(&tag) {
                        Color32::from_rgb(255, 220, 110)
                    } else {
                        Color32::LIGHT_GRAY
                    };
                    ui.monospace(
                        RichText::new(format!(
                            "  v{v:<2} [0]={l0:#010x} ({:.3})  [1]={l1:#010x}",
                            f32::from_bits(l0)
                        ))
                        .color(col),
                    );
                }
            });

        cols[2].heading("Branches & Exports");
        ScrollArea::vertical()
            .id_salt("dbg_hist")
            .show(&mut cols[2], |ui| {
                ui.label(format!(
                    "Breakpoints: {} | Watchpoints: {}",
                    dbg.breakpoints.len(),
                    dbg.watchpoints.len()
                ));
                ui.separator();
                ui.label(format!(
                    "Branch History ({})",
                    dbg.interp.state.branch_history.len()
                ));
                for br in dbg.interp.state.branch_history.iter().rev().take(25) {
                    ui.monospace(format!(
                        "  #{} {:#06x} {} -> {:#06x} ({}) EXEC={:#x}",
                        br.step,
                        br.offset,
                        br.mnemonic,
                        br.target_offset,
                        if br.taken { "TAKEN" } else { "NOT_TAKEN" },
                        br.exec_mask
                    ));
                }
                ui.separator();
                ui.label(format!("Exports ({})", dbg.interp.state.exports.len()));
                for exp in dbg.interp.state.exports.iter().take(20) {
                    ui.monospace(format!(
                        "  tgt={} lane={} {:?} done={}",
                        exp.target, exp.lane, exp.rgba, exp.done
                    ));
                }
            });
    });
}

pub fn draw_wavefront_and_replay(
    ui: &mut egui::Ui,
    ws: &mut WorkbenchState,
    dec: &DecompiledShader,
) {
    ui.colored_label(Color32::from_rgb(245, 195, 110), SIMULATION_NOTICE);
    ui.horizontal(|ui| {
        ui.label("Inspect VGPR:");
        let mut reg_u32 = u32::from(ws.selected_wave_vgpr);
        ui.add(egui::DragValue::new(&mut reg_u32).range(0..=63));
        ws.selected_wave_vgpr = reg_u32 as u8;

        if ui.button("Load & Replay Capture JSON").clicked()
            && let Some(p) = rfd::FileDialog::new().pick_file()
        {
            match std::fs::read_to_string(&p)
                .ok()
                .and_then(|s| serde_json::from_str::<ShaderCaptureBundle>(&s).ok())
            {
                Some(cap) => {
                    let rep = replay_capture(&dec.instructions, &cap, ToleranceConfig::default());
                    ws.replay_status = format!(
                        "Replay '{}': status={:?} waves={} lanes={} mismatches={} detail={:?}",
                        rep.event_name,
                        rep.status,
                        rep.waves_executed,
                        rep.lanes_executed,
                        rep.mismatches.len(),
                        rep.diagnostic
                    );
                    ws.replay_report = Some(rep);
                }
                None => ws.replay_status = "Failed to parse ShaderCaptureBundle JSON".into(),
            }
        }
    });
    ui.monospace(&ws.replay_status);
    ui.separator();

    if let Some(ref dbg) = ws.debugger {
        let lanes = dbg.interp.state.wave_width.lane_count();
        ui.heading(format!(
            "Wavefront Mask Visualization ({:?}) — EXEC={:#018x}, VCC={:#018x}",
            dbg.interp.state.wave_width, dbg.interp.state.exec, dbg.interp.state.vcc
        ));
        ui.horizontal_wrapped(|ui| {
            for l in 0..lanes {
                let active = ((dbg.interp.state.exec >> l) & 1) != 0;
                let vcc_bit = ((dbg.interp.state.vcc >> l) & 1) != 0;
                let label = if vcc_bit {
                    format!("{l:02}*")
                } else {
                    format!("{l:02}")
                };
                let col = if active {
                    Color32::from_rgb(80, 210, 120)
                } else {
                    Color32::from_rgb(90, 95, 105)
                };
                ui.monospace(RichText::new(label).color(col));
            }
        });
        ui.separator();
        ui.heading(format!(
            "Per-Lane Vector Register v{} Snapshot",
            ws.selected_wave_vgpr
        ));
        ScrollArea::vertical().show(ui, |ui| {
            for l in 0..lanes {
                let raw = dbg
                    .interp
                    .state
                    .read_vgpr(ws.selected_wave_vgpr, l)
                    .unwrap_or(0);
                let active = dbg.interp.state.lane_active(l);
                ui.monospace(format!(
                    "  lane {:>2} [{}]  u32={:#010x}  i32={:<12}  f32={}",
                    l,
                    if active { "ACT" } else { "OFF" },
                    raw,
                    raw as i32,
                    f32::from_bits(raw)
                ));
            }
        });
    }
}

pub fn draw_symbolic_workspace(ui: &mut egui::Ui, ws: &mut WorkbenchState, dec: &DecompiledShader) {
    ui.horizontal_wrapped(|ui| {
        ui.label("MaxPaths:");
        ui.add(egui::DragValue::new(&mut ws.sym_cfg.max_paths).range(1..=512));
        ui.label("MaxDepth:");
        ui.add(egui::DragValue::new(&mut ws.sym_cfg.max_depth).range(1..=256));
        ui.label("MaxLoopIters:");
        ui.add(egui::DragValue::new(&mut ws.sym_cfg.max_loop_iters).range(1..=16));
        if ui.button("Run Bounded Symbolic Exploration").clicked() {
            ws.sym_report = Some(explore_symbolic(&dec.ir_readable, &dec.cfg, &ws.sym_cfg));
        }
    });

    ui.horizontal_wrapped(|ui| {
        ui.label("SMT Equivalence Check (Expr A vs B):");
        ui.text_edit_singleline(&mut ws.smt_sym_a);
        ui.label("vs");
        ui.text_edit_singleline(&mut ws.smt_sym_b);
        if ui.button("Check Equivalence").clicked() {
            let a = parse_simple_sym_expr(&ws.smt_sym_a);
            let b = parse_simple_sym_expr(&ws.smt_sym_b);
            ws.smt_result = Some(check_equivalence(&a, &b));
        }
    });
    if let Some(ref eq) = ws.smt_result {
        ui.monospace(format!("Equivalence Result: {eq:?}"));
    }

    ui.separator();
    let Some(ref rep) = ws.sym_report else {
        ui.label("Click 'Run Bounded Symbolic Exploration' to trace paths, constraints & constant outputs.");
        return;
    };
    ScrollArea::vertical().show(ui, |ui| {
        ui.monospace(format!(
            "Solver: {} | Paths Explored: {} | BudgetExhausted={} | UnreachableBlocks={:?}",
            rep.solver_backend_note,
            rep.paths.len(),
            rep.budget_exhausted,
            rep.unreachable_blocks
        ));
        ui.separator();
        ui.heading(format!("Constant Outputs ({})", rep.constant_outputs.len()));
        for (k, v) in &rep.constant_outputs {
            ui.monospace(format!("  {k} == {v}"));
        }
        ui.separator();
        ui.heading(format!(
            "Input Dependencies ({})",
            rep.input_dependencies.len()
        ));
        for (out_k, deps) in rep.input_dependencies.iter().take(32) {
            ui.monospace(format!("  {out_k} <- {:?}", deps));
        }
        ui.separator();
        ui.heading(format!("Explored Paths ({})", rep.paths.len()));
        for p in &rep.paths {
            ui.monospace(format!(
                "Path #{} blocks={:?} constraints={:?} outputs={}",
                p.path_id,
                p.visited_blocks,
                p.constraints,
                p.final_values.len()
            ));
        }
    });
}

pub fn draw_shader_diff_workspace(
    ui: &mut egui::Ui,
    a: &DecompiledShader,
    b_opt: Option<&DecompiledShader>,
    mode: DecompileMode,
) {
    let Some(b) = b_opt else {
        ui.label("Ctrl+Click a second shader in Explorer to run full multi-layer Shader Diff.");
        return;
    };
    let report: ShaderDiffReport = diff_shaders(a, b);
    ui.monospace(format!(
        "Similarity: {:.1}% | NormalizedInstSim: {:.1}% | ExactSemHashMatch={} ({} vs {})",
        report.overall_similarity_pct,
        report.normalized_inst_similarity,
        report.semantic_exact_match,
        report.left_semantic_hash,
        report.right_semantic_hash
    ));
    ui.monospace(format!(
        "CFG: L({} blks, {} loops) vs R({} blks, {} loops) | ByteHunks={} | EquivIRExprs={}",
        report.cfg_diff.left_blocks,
        report.cfg_diff.left_loops,
        report.cfg_diff.right_blocks,
        report.cfg_diff.right_loops,
        report.raw_byte_hunks.len(),
        report.equivalent_ir_expr_count
    ));
    ui.separator();

    ScrollArea::vertical().show(ui, |ui| {
        ui.heading("Resource Binding Diff");
        for r in &report.resource_diff {
            let col = match r.tag {
                DiffTag::Same => Color32::GRAY,
                DiffTag::OnlyLeft => Color32::LIGHT_RED,
                DiffTag::OnlyRight => Color32::LIGHT_GREEN,
                DiffTag::Changed => Color32::YELLOW,
            };
            ui.monospace(RichText::new(format!("  [{:?}] {}", r.tag, r.descriptor)).color(col));
        }
        ui.separator();
        ui.heading("Instruction-Level Diff (register-normalized alignment)");
        for row in report.inst_diff.iter().take(200) {
            let col = match row.tag {
                DiffTag::Same => Color32::from_rgb(180, 185, 195),
                DiffTag::OnlyLeft => Color32::LIGHT_RED,
                DiffTag::OnlyRight => Color32::LIGHT_GREEN,
                DiffTag::Changed => Color32::YELLOW,
            };
            let ltxt = row.left_text.as_deref().unwrap_or("-");
            let rtxt = row.right_text.as_deref().unwrap_or("-");
            ui.monospace(
                RichText::new(format!("  {:?} | {ltxt:<45} | {rtxt}", row.tag)).color(col),
            );
        }
        ui.separator();
        ui.heading(format!("Side-by-Side HLSL ({})", mode.label()));
        ui.columns(2, |cols| {
            cols[0].monospace(&a.hlsl_for(mode).code);
            cols[1].monospace(&b.hlsl_for(mode).code);
        });
    });
}

pub fn draw_assembler_workspace(
    ui: &mut egui::Ui,
    ws: &mut WorkbenchState,
    active_dec: Option<&DecompiledShader>,
) -> Option<Vec<u8>> {
    let mut load_bytes_out = None;
    ui.horizontal_wrapped(|ui| {
        if ui.button("Load Disasm from Selected Shader").clicked()
            && let Some(dec) = active_dec
        {
            let mut s = String::new();
            for inst in &dec.instructions {
                s.push_str(&inst.text(dec.loaded.wave64));
                s.push('\n');
            }
            ws.asm_source = s;
        }
        if ui.button("Assemble & Round-Trip Verify").clicked() {
            match assemble(&ws.asm_source) {
                Ok(asm) => {
                    ws.asm_status = format!(
                        "Assembled OK: {} bytes ({} dwords, {} round-trip decoded insts, labels={:?})",
                        asm.bytes.len(),
                        asm.dwords.len(),
                        asm.round_trip_inst_count,
                        asm.labels
                    );
                    load_bytes_out = Some(asm.bytes);
                }
                Err(e) => ws.asm_status = format!("Assemble Error: {e}"),
            }
        }
        if ui.button("Export .rdna2 Binary").clicked()
            && let Ok(asm) = assemble(&ws.asm_source)
            && let Some(p) = rfd::FileDialog::new()
                .set_file_name("assembled.rdna2")
                .save_file()
        {
            let _ = std::fs::write(&p, &asm.bytes);
            ws.asm_status = format!("Exported {} bytes -> {}", asm.bytes.len(), p.display());
        }
        if ui.button("Test DXBC Container Repack Check").clicked() {
            let res = export_patched_dxbc(&[], &[]);
            ws.asm_status = format!("Container policy: {:?}", res.err());
        }
    });
    ui.monospace(&ws.asm_status);
    ui.separator();
    ScrollArea::vertical().show(ui, |ui| {
        ui.add(
            egui::TextEdit::multiline(&mut ws.asm_source)
                .font(egui::TextStyle::Monospace)
                .desired_width(f32::INFINITY)
                .desired_rows(26),
        );
    });
    load_bytes_out
}

pub fn draw_memory_workspace(ui: &mut egui::Ui, ws: &mut WorkbenchState) {
    let Some(ref mut dbg) = ws.debugger else {
        ui.label("Launch/select an RDNA2 program to inspect simulated LDS & Virtual GPU Memory.");
        return;
    };
    ui.horizontal(|ui| {
        ui.label("Map/Write VAddr (hex):");
        ui.add(egui::TextEdit::singleline(&mut ws.mem_vaddr_hex).desired_width(90.0));
        ui.label("u32 (hex):");
        ui.add(egui::TextEdit::singleline(&mut ws.mem_write_val).desired_width(90.0));
        if ui.button("Write Word").clicked()
            && let (Some(addr), Some(val)) = (
                parse_u64_hex(&ws.mem_vaddr_hex),
                parse_u32_hex(&ws.mem_write_val),
            )
        {
            let _ = dbg
                .interp
                .state
                .vmem
                .write_u32(MemorySpace::GlobalVirtualAddress, addr, val);
        }
        if ui.button("Add Mem Watchpoint").clicked()
            && let Some(addr) = parse_u64_hex(&ws.mem_vaddr_hex)
        {
            dbg.add_memory_watchpoint(MemorySpace::GlobalVirtualAddress, addr, addr + 256);
        }
    });
    ui.separator();
    ui.columns(2, |cols| {
        cols[0].heading("LDS Local Data Share (first 256 bytes)");
        ScrollArea::vertical()
            .id_salt("lds_hex")
            .show(&mut cols[0], |ui| {
                for row in 0..16 {
                    let base = row * 16;
                    let words: Vec<String> = (0..4)
                        .map(|w| {
                            let at = base + w * 4;
                            let u = u32::from_le_bytes(
                                dbg.interp.state.lds[at..at + 4].try_into().unwrap(),
                            );
                            format!("{u:08x}")
                        })
                        .collect();
                    ui.monospace(format!("  LDS[{base:#05x}]: {}", words.join(" ")));
                }
            });

        cols[1].heading(format!(
            "Virtual GPU Memory Regions ({}) & Access Log ({})",
            dbg.interp.state.vmem.regions.len(),
            dbg.interp.state.mem_log.len()
        ));
        ScrollArea::vertical()
            .id_salt("vmem_hex")
            .show(&mut cols[1], |ui| {
                for (base, reg) in &dbg.interp.state.vmem.regions {
                    ui.monospace(format!(
                        "  Region '{}' base={:#x} len={} writable={}",
                        reg.label,
                        base,
                        reg.data.len(),
                        reg.writable
                    ));
                    let words = dbg.interp.state.vmem.dump_words(*base, 16);
                    ui.monospace(format!(
                        "    words[0..16]: {}",
                        words
                            .iter()
                            .map(|w| format!("{w:08x}"))
                            .collect::<Vec<_>>()
                            .join(" ")
                    ));
                }
                ui.separator();
                for ev in dbg.interp.state.mem_log.iter().rev().take(40) {
                    ui.monospace(format!(
                        "  #{} @{:#06x} {:?} {} {:#x} ({}B) exec={:#x}",
                        ev.step,
                        ev.offset,
                        ev.space,
                        if ev.is_write { "WR" } else { "RD" },
                        ev.addr,
                        ev.bytes,
                        ev.active_lanes
                    ));
                }
            });
    });
}

pub fn draw_perf_workspace(ui: &mut egui::Ui, ws: &mut WorkbenchState, dec: &DecompiledShader) {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label("Target Architecture Profile:");
        changed |= ui
            .selectable_value(
                &mut ws.perf_arch,
                ArchChoice::XboxSeriesX,
                "Xbox Series X (RDNA2)",
            )
            .changed();
        changed |= ui
            .selectable_value(
                &mut ws.perf_arch,
                ArchChoice::DesktopRdna2,
                "RX 6800 (Desktop RDNA2)",
            )
            .changed();
        changed |= ui
            .selectable_value(
                &mut ws.perf_arch,
                ArchChoice::NvidiaAda,
                "NVIDIA Ada (PC Wave32)",
            )
            .changed();
        if ui.button("Recompute").clicked() {
            changed = true;
        }
    });
    if changed || ws.perf_report.is_none() {
        ws.refresh_perf(dec);
    }
    let Some(ref rep) = ws.perf_report else {
        return;
    };
    ui.colored_label(Color32::from_rgb(245, 195, 110), &rep.notice);
    ui.separator();

    ScrollArea::vertical().show(ui, |ui| {
        let occ = &rep.occupancy;
        ui.heading("Estimated SIMD Occupancy");
        ui.monospace(format!(
            "Profile: {}\nOccupancy: {:.1}% ({} active waves/SIMD) — Limiting Factor: {}\n  VGPR bound={} waves | SGPR bound={} waves | LDS bound={} waves",
            occ.profile_name,
            occ.occupancy_pct,
            occ.effective_waves_per_simd,
            occ.limiting_factor,
            occ.max_waves_by_vgpr,
            occ.max_waves_by_sgpr,
            occ.max_waves_by_lds
        ));
        ui.separator();
        ui.heading("Pipeline Latency, Dependencies & Contention");
        let st = &rep.stall_estimate;
        ui.monospace(format!(
            "Dominant Bottleneck: {}\nEst VALU cycles: {} | Est Memory cycles: {} | SSA Dep Chain: {}\nRAW Memory Deps: {} | Waitcnts: {} | Barriers: {}\nAtomic Contention: {} | Divergent Branches: {:.1}%",
            st.dominant_bottleneck,
            st.estimated_valu_cycles,
            st.estimated_mem_cycles,
            st.critical_chain_depth,
            st.raw_memory_deps,
            st.waitcnt_count,
            st.barrier_count,
            rep.atomic_contention_risk,
            rep.wave_divergence_risk_pct
        ));
        if !rep.translation_overhead_notes.is_empty() {
            ui.separator();
            ui.heading("Cross-Architecture Translation Overhead");
            for n in &rep.translation_overhead_notes {
                ui.colored_label(Color32::YELLOW, format!("  • {n}"));
            }
        }
        if !rep.coalescing_notes.is_empty() {
            ui.separator();
            ui.heading(format!("Memory Coalescing Analysis ({})", rep.coalescing_notes.len()));
            for c in &rep.coalescing_notes {
                ui.monospace(format!("  @{:#06x} {} -> {} [{}]", c.offset, c.op, c.pattern, c.risk));
            }
        }
    });
}

pub fn draw_database_and_plugins_workspace(
    ui: &mut egui::Ui,
    ws: &mut WorkbenchState,
    active_dec: Option<&DecompiledShader>,
) {
    ui.columns(2, |cols| {
        cols[0].heading("SQLite Shader Research Database");
        cols[0].horizontal_wrapped(|ui| {
            ui.label("Build:");
            ui.add(egui::TextEdit::singleline(&mut ws.db_build_tag).desired_width(90.0));
            if ui.button("Index Current Shader").clicked()
                && let (Some(db), Some(dec)) = (ws.db.as_ref(), active_dec)
            {
                match db.upsert_decompiled(&ws.db_build_tag, dec) {
                    Ok(inserted) => {
                        ws.db_status =
                            format!("Indexed '{}' (updated={inserted})", dec.loaded.display_name);
                        ws.db_rows = db
                            .query_shaders(None, None, &ws.db_search, 200)
                            .unwrap_or_default();
                        ws.db_clusters = db.find_duplicate_clusters().unwrap_or_default();
                    }
                    Err(e) => ws.db_status = format!("DB error: {e}"),
                }
            }
            if ui.button("Export DB JSON").clicked()
                && let Some(ref db) = ws.db
                && let Ok(bundle) = db.export_bundle()
                && let Some(p) = rfd::FileDialog::new()
                    .set_file_name("shader_db_export.json")
                    .save_file()
                && let Ok(txt) = serde_json::to_string_pretty(&bundle)
            {
                let _ = std::fs::write(&p, txt);
                ws.db_status = format!("Exported DB JSON -> {}", p.display());
            }
        });
        cols[0].horizontal(|ui| {
            ui.label("Search:");
            if ui.text_edit_singleline(&mut ws.db_search).changed()
                && let Some(ref db) = ws.db
            {
                ws.db_rows = db
                    .query_shaders(None, None, &ws.db_search, 200)
                    .unwrap_or_default();
            }
        });
        cols[0].horizontal(|ui| {
            ui.label("Tag:");
            ui.add(egui::TextEdit::singleline(&mut ws.db_anno_tag).desired_width(90.0));
            ui.label("Note:");
            ui.add(egui::TextEdit::singleline(&mut ws.db_anno_note).desired_width(140.0));
            if ui.button("Annotate Active").clicked()
                && let (Some(db), Some(dec)) = (ws.db.as_ref(), active_dec)
            {
                let _ = db.add_annotation(&dec.loaded.id, &ws.db_anno_tag, &ws.db_anno_note);
                ws.db_status = format!("Annotated {}", dec.loaded.display_name);
            }
        });
        cols[0].monospace(&ws.db_status);
        ScrollArea::vertical()
            .id_salt("db_rows")
            .show(&mut cols[0], |ui| {
                ui.label(format!(
                    "Indexed Shaders: {} | Duplicate Clusters: {}",
                    ws.db_rows.len(),
                    ws.db_clusters.len()
                ));
                for cl in ws.db_clusters.iter().take(8) {
                    ui.monospace(format!(
                        "  Cluster {} (x{}): {:?}",
                        &cl.semantic_hash[..8.min(cl.semantic_hash.len())],
                        cl.count,
                        cl.shader_names
                    ));
                }
                ui.separator();
                for r in &ws.db_rows {
                    ui.monospace(format!(
                        "  [{}|{}] {} | ops={} vgpr={} hash={}",
                        r.build_tag,
                        r.stage,
                        r.name,
                        r.inst_count,
                        r.vgprs,
                        &r.semantic_hash[..8.min(r.semantic_hash.len())]
                    ));
                }
            });

        cols[1].heading("Plugin Architecture & Extensions");
        ScrollArea::vertical()
            .id_salt("plugins_list")
            .show(&mut cols[1], |ui| {
                for meta in ws.plugins.list_plugins() {
                    ui.monospace(format!(
                        "  [{}] {} v{} — {}",
                        meta.capability, meta.id, meta.version, meta.description
                    ));
                }
                if let Some(dec) = active_dec {
                    ui.separator();
                    ui.heading("Plugin IR Pass Outputs on Active Shader");
                    for (pid, map) in ws.plugins.run_all_ir_analyses(&dec.ir_readable) {
                        ui.monospace(format!("  {pid}: {map:?}"));
                    }
                }
            });
    });
}

fn stop_label(r: &StopReason) -> &'static str {
    match r {
        StopReason::Stepped => "Stepped",
        StopReason::Paused => "Paused",
        StopReason::Halted => "Halted",
        StopReason::BreakpointHit(_) => "BreakpointHit",
        StopReason::WatchpointHit(_) => "WatchpointHit",
        StopReason::Error(_) => "Error",
    }
}

fn parse_u32_hex(s: &str) -> Option<u32> {
    let t = s.trim();
    if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u32::from_str_radix(h, 16).ok()
    } else {
        t.parse::<u32>().ok()
    }
}

fn parse_u64_hex(s: &str) -> Option<u64> {
    let t = s.trim();
    if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(h, 16).ok()
    } else {
        t.parse::<u64>().ok()
    }
}

fn parse_simple_sym_expr(s: &str) -> SymExpr {
    let t = s.trim();
    if let Some(inner) = t.strip_prefix('(').and_then(|x| x.strip_suffix(')')) {
        let parts: Vec<&str> = inner.split_whitespace().collect();
        if parts.len() == 3 {
            let op = match parts[1] {
                "+" => "Add",
                "-" => "Sub",
                "*" => "Mul",
                "&" => "BitAnd",
                "|" => "BitOr",
                "^" => "BitXor",
                _ => return SymExpr::Symbol(t.to_owned()),
            };
            return SymExpr::Binary(
                op.to_owned(),
                Box::new(parse_simple_sym_expr(parts[0])),
                Box::new(parse_simple_sym_expr(parts[2])),
            );
        }
    }
    if let Ok(u) = t.parse::<u32>() {
        SymExpr::ConstU32(u)
    } else if let Some(h) = t
        .strip_prefix("0x")
        .and_then(|x| u32::from_str_radix(x, 16).ok())
    {
        SymExpr::ConstU32(h)
    } else {
        SymExpr::Symbol(t.to_owned())
    }
}
