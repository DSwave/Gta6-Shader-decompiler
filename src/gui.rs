use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;

use eframe::egui;
use eframe::egui::{Color32, Pos2, Rect, RichText, ScrollArea, Sense, Stroke, Vec2};

use gtavi_shader_decompiler::analysis::analyze;
use gtavi_shader_decompiler::analysis::cfg::ControlFlowGraph;
use gtavi_shader_decompiler::audit::{AuditControl, AuditReport, run_audit_with_options};
use gtavi_shader_decompiler::backend::{
    BackendTarget, BinaryTarget, CompileOptions, CompileOutcome, compile_recompilable_hlsl_to_dxil,
    compile_shader,
};
use gtavi_shader_decompiler::container::metadata::DxbcMetadata;
use gtavi_shader_decompiler::container::native::HwStage;
use gtavi_shader_decompiler::container::{
    LoadedShader, ShaderBackend, XboxContainerFacts, collect_files, load_file, stage_short,
};
use gtavi_shader_decompiler::decompiler::DecompileMode;
use gtavi_shader_decompiler::export::build_export_package;
use gtavi_shader_decompiler::isa::coverage::describe_instruction;
use gtavi_shader_decompiler::pipeline::DecompiledShader;

use crate::gui_panels::{
    WorkbenchLayout, WorkbenchState, draw_assembler_workspace, draw_database_and_plugins_workspace,
    draw_debugger_workspace, draw_memory_workspace, draw_perf_workspace,
    draw_shader_diff_workspace, draw_symbolic_workspace, draw_wavefront_and_replay, load_layout,
    save_layout,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ViewTab {
    Split,
    Hlsl,
    Cfg,
    Debugger,
    Wavefront,
    Symbolic,
    Compare,
    Assembler,
    Memory,
    Perf,
    DatabasePlugins,
    RayTracingXbox,
    ResourcesDeps,
    BackendsValidation,
    BatchDashboard,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FilterMode {
    All,
    RayTracing,
    Spilled,
    Wave64Hazard,
    Barriers,
    Dxil,
    Issues,
}

#[derive(Clone)]
struct ShaderEntry {
    loaded: LoadedShader,
    summary_insts: usize,
    bvh_ops: usize,
    wave64_hazards: usize,
    barriers: usize,
    unknown_ops: usize,
}

enum BgMessage {
    Progress {
        done: usize,
        total: usize,
    },
    LoadedWorkspace {
        entries: Vec<ShaderEntry>,
        audit: Box<Option<AuditReport>>,
        label: String,
    },
    Error(String),
}

pub struct ShaderLabApp {
    entries: Vec<ShaderEntry>,
    selected: usize,
    compare_idx: Option<usize>,
    active: Option<DecompiledShader>,
    compare_active: Option<DecompiledShader>,
    batch_audit: Option<AuditReport>,
    last_error: Option<String>,
    search: String,
    filter: FilterMode,
    hlsl_mode: DecompileMode,
    tab: ViewTab,
    status: String,
    selected_offset: Option<usize>,
    selected_block: Option<usize>,
    cfg_pan: Vec2,
    cfg_zoom: f32,
    bg_rx: Option<mpsc::Receiver<BgMessage>>,
    bg_ctrl: Option<Arc<AuditControl>>,
    bg_progress: Option<(usize, usize)>,
    compile_job: Option<CompileJob>,
    layout: WorkbenchLayout,
    ws: WorkbenchState,
}

pub fn launch_gui(initial_path: Option<&Path>) -> Result<(), String> {
    let entries = if let Some(p) = initial_path {
        load_entries_sync(p, 500)
    } else {
        vec![demo_entry()]
    };

    let mut app = ShaderLabApp {
        entries,
        selected: 0,
        compare_idx: None,
        active: None,
        compare_active: None,
        batch_audit: None,
        last_error: None,
        search: String::new(),
        filter: FilterMode::All,
        hlsl_mode: DecompileMode::Readable,
        tab: ViewTab::Split,
        status: "Ready — open a shader, PE binary (XboxBvhBuilder.dll), or cache folder".into(),
        selected_offset: None,
        selected_block: None,
        cfg_pan: Vec2::new(24.0, 24.0),
        cfg_zoom: 1.0,
        bg_rx: None,
        bg_ctrl: None,
        bg_progress: None,
        compile_job: None,
        layout: load_layout(),
        ws: WorkbenchState::default(),
    };
    app.select_index(0);

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("GTA VI ShaderLab")
            .with_inner_size([1540.0, 940.0]),
        ..Default::default()
    };

    eframe::run_native(
        "GTA VI ShaderLab",
        options,
        Box::new(|cc| {
            configure_theme(&cc.egui_ctx);
            Ok(Box::new(app))
        }),
    )
    .map_err(|e| format!("failed to start GUI: {e}"))
}

fn configure_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = Color32::from_rgb(18, 20, 24);
    visuals.panel_fill = Color32::from_rgb(22, 24, 29);
    visuals.extreme_bg_color = Color32::from_rgb(14, 16, 20);
    visuals.widgets.noninteractive.bg_fill = Color32::from_rgb(30, 33, 40);
    visuals.selection.bg_fill = Color32::from_rgb(45, 98, 178);
    visuals.window_corner_radius = egui::CornerRadius::same(2);
    ctx.set_visuals(visuals);
}

fn make_entry(loaded: LoadedShader) -> ShaderEntry {
    let (summary_insts, bvh_ops, wave64_hazards, barriers, unknown_ops) = match loaded.backend {
        ShaderBackend::NativeRdna2 => {
            if let Ok(insts) = loaded.decode() {
                let cfg = ControlFlowGraph::build(&insts);
                let a = analyze(&loaded, &insts, &cfg);
                (
                    a.total_instructions,
                    a.ray_tracing_count,
                    a.wave64_hazard_count,
                    a.barrier_count,
                    a.unknown_opcodes.len(),
                )
            } else {
                (0, 0, 0, 0, 0)
            }
        }
        ShaderBackend::DxilBitcode { .. } => (0, 0, 0, 0, 0),
    };
    ShaderEntry {
        loaded,
        summary_insts,
        bvh_ops,
        wave64_hazards,
        barriers,
        unknown_ops,
    }
}

fn load_entries_sync(path: &Path, max_files: usize) -> Vec<ShaderEntry> {
    if path.is_file() {
        return load_file(path)
            .unwrap_or_default()
            .into_iter()
            .map(make_entry)
            .collect();
    }
    if path.is_dir() {
        let files = collect_files(path, Some(max_files));
        let mut out = Vec::new();
        for f in files {
            if let Ok(list) = load_file(&f) {
                for l in list {
                    out.push(make_entry(l));
                }
            }
        }
        return out;
    }
    Vec::new()
}

fn demo_entry() -> ShaderEntry {
    let words: [u32; 6] = [
        (0x08 << 25) | (2 << 17) | (1 << 9) | 256,
        (0x03 << 25) | (3 << 17) | (4 << 9) | (256 + 2),
        (0x10 << 25) | (5 << 17) | (3 << 9) | 128,
        (0x0f << 25) | (6 << 17) | (5 << 9) | 242,
        0xBF8A_0000,
        0xBF81_0000,
    ];
    let mut bytes = Vec::with_capacity(24);
    for w in &words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    make_entry(LoadedShader {
        id: "demo-saturate".into(),
        display_name: "Demo_SaturateFMA (Synthetic RDNA2)".into(),
        source_path: PathBuf::from("<synthetic>/demo.rdna2"),
        container_offset: 0,
        program_index: 0,
        backend: ShaderBackend::NativeRdna2,
        target: Default::default(),
        metadata: DxbcMetadata::default(),
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        sgprs: 4,
        lds_bytes: 0,
        cs_threads: Some([64, 1, 1]),
        user_sgprs: Some(2),
        is_spilled_user_data: false,
        xbox_facts: XboxContainerFacts::default(),
        native: None,
        raw_code: bytes,
    })
}

struct CompileJob {
    result: mpsc::Receiver<Result<String, String>>,
    cancel: Arc<AtomicBool>,
}

impl Drop for CompileJob {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

impl ShaderLabApp {
    fn export_binary(&mut self, ctx: &egui::Context, target: BinaryTarget) {
        let Some(active) = &self.active else {
            return;
        };
        let extension = match target {
            BinaryTarget::Dxil => "dxil",
            BinaryTarget::Spirv => "spv",
        };
        let Some(output) = rfd::FileDialog::new()
            .add_filter(extension, &[extension])
            .set_file_name(format!("shader.{extension}"))
            .save_file()
        else {
            return;
        };
        let source = active.hlsl_recompilable.clone();
        let stage = active.loaded.stage;
        let cancel = Arc::new(AtomicBool::new(false));
        let worker_cancel = Arc::clone(&cancel);
        let (sender, result) = mpsc::channel();
        self.compile_job = Some(CompileJob { result, cancel });
        self.status = format!("Compiling {target:?}");
        let ctx = ctx.clone();
        thread::spawn(move || {
            let options = CompileOptions {
                target,
                ..CompileOptions::default()
            };
            let result = compile_shader(&source, stage, &options, Some(&worker_cancel))
                .map_err(|error| error.to_string())
                .and_then(|artifact| {
                    if worker_cancel.load(Ordering::Relaxed) {
                        return Err("Compilation cancelled".into());
                    }
                    artifact.save(&output).map_err(|error| error.to_string())?;
                    Ok(format!(
                        "Saved {} bytes to {} ({:?})",
                        artifact.size_bytes,
                        output.display(),
                        artifact.validation
                    ))
                });
            let _ = sender.send(result);
            ctx.request_repaint();
        });
    }

    fn start_background_load(&mut self, path: PathBuf, max_files: Option<usize>) {
        if let Some(ref c) = self.bg_ctrl {
            c.cancel.store(true, Ordering::Relaxed);
        }
        let ctrl = Arc::new(AuditControl::default());
        let ctrl_bg = ctrl.clone();
        let (tx, rx) = mpsc::channel();
        self.bg_ctrl = Some(ctrl);
        self.bg_rx = Some(rx);
        self.bg_progress = Some((0, 1));
        self.status = format!("Scanning {} asynchronously...", path.display());

        thread::spawn(move || {
            let label = path.display().to_string();
            let audit = run_audit_with_options(&path, max_files, false, true, Some(&ctrl_bg)).ok();
            let files = if path.is_file() {
                vec![path.clone()]
            } else {
                collect_files(&path, Some(max_files.unwrap_or(1000).min(1000)))
            };
            let total = files.len().max(1);
            let mut entries = Vec::new();
            for (idx, f) in files.into_iter().enumerate() {
                if ctrl_bg.cancel.load(Ordering::Relaxed) {
                    break;
                }
                if let Ok(list) = load_file(&f) {
                    for l in list {
                        entries.push(make_entry(l));
                    }
                }
                if idx % 20 == 0 {
                    let _ = tx.send(BgMessage::Progress {
                        done: idx + 1,
                        total,
                    });
                }
            }
            if entries.is_empty() && audit.as_ref().is_none_or(|a| a.total_programs == 0) {
                let _ = tx.send(BgMessage::Error(format!(
                    "No DXBC, VSH1, or RDNA2 shaders decoded in {label}"
                )));
            } else {
                let _ = tx.send(BgMessage::LoadedWorkspace {
                    entries,
                    audit: Box::new(audit),
                    label,
                });
            }
        });
    }

    fn poll_background(&mut self) {
        let mut msgs = Vec::new();
        if let Some(ref rx) = self.bg_rx {
            while let Ok(msg) = rx.try_recv() {
                msgs.push(msg);
            }
        }
        let mut clear_rx = false;
        for msg in msgs {
            match msg {
                BgMessage::Progress { done, total } => {
                    self.bg_progress = Some((done, total));
                    self.status = format!("Scanning asynchronously... ({done}/{total} files)");
                }
                BgMessage::LoadedWorkspace {
                    entries,
                    audit,
                    label,
                } => {
                    let cnt = entries.len();
                    self.entries = entries;
                    self.batch_audit = *audit;
                    self.selected_offset = None;
                    self.selected_block = None;
                    self.bg_progress = None;
                    self.status = format!("Loaded {cnt} program(s) from {label}");
                    self.select_index(0);
                    clear_rx = true;
                }
                BgMessage::Error(e) => {
                    self.last_error = Some(e);
                    self.bg_progress = None;
                    clear_rx = true;
                }
            }
        }
        if clear_rx {
            self.bg_rx = None;
            self.bg_ctrl = None;
        }
    }

    fn select_index(&mut self, idx: usize) {
        if let Some(entry) = self.entries.get(idx) {
            self.selected = idx;
            self.selected_offset = None;
            self.selected_block = None;
            match DecompiledShader::from_loaded(entry.loaded.clone()) {
                Ok(dec) => {
                    self.status = format!(
                        "{} | {} insts | {} blks | {} loops | sem={}",
                        dec.loaded.display_name,
                        dec.analysis.total_instructions,
                        dec.analysis.basic_block_count,
                        dec.analysis.loop_count,
                        &dec.analysis.semantic_hash[..8.min(dec.analysis.semantic_hash.len())]
                    );
                    self.ws.reset_for_shader(&dec);
                    self.active = Some(dec);
                    self.last_error = None;
                }
                Err(e) => {
                    self.active = None;
                    self.last_error = Some(e.to_string());
                }
            }
        }
    }

    fn run_dxc_verify_on_active(&mut self) {
        let Some(ref mut dec) = self.active else {
            return;
        };
        let outcome = compile_recompilable_hlsl_to_dxil(
            &dec.hlsl_recompilable,
            dec.loaded.stage,
            !dec.loaded.metadata.outputs.is_empty(),
        );
        match outcome {
            CompileOutcome::CompiledVerified {
                output_bytes,
                tool_version,
            } => {
                dec.verification.compiled_dxil = Some(true);
                dec.verification.compiled_note =
                    format!("Compiled OK ({output_bytes} B DXIL) via {tool_version}");
            }
            CompileOutcome::BlockedUnsupportedOps { ops } => {
                dec.verification.compiled_dxil = Some(false);
                dec.verification.compiled_note =
                    format!("Blocked by unsupported ops: {}", ops.join(", "));
            }
            CompileOutcome::CompilationFailed { stderr } => {
                dec.verification.compiled_dxil = Some(false);
                dec.verification.compiled_note = format!("DXC error: {stderr}");
            }
            CompileOutcome::ToolUnavailable { reason } => {
                dec.verification.compiled_dxil = None;
                dec.verification.compiled_note = reason;
            }
        }
        self.status = dec.verification.compiled_note.clone();
    }
}

impl eframe::App for ShaderLabApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_background();
        if let Some(job) = &self.compile_job {
            match job.result.try_recv() {
                Ok(result) => {
                    self.status = result.unwrap_or_else(|error| error);
                    self.compile_job = None;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.status = "Compilation worker disconnected".into();
                    self.compile_job = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        if self.bg_rx.is_some() {
            ctx.request_repaint();
        }

        // Global reverse-engineering keyboard shortcuts
        ctx.input(|inp| {
            if inp.key_pressed(egui::Key::F5)
                && let Some(ref mut dbg) = self.ws.debugger
            {
                let _ = dbg.run_until_break();
            }
            if inp.key_pressed(egui::Key::F10)
                && let Some(ref mut dbg) = self.ws.debugger
            {
                if inp.modifiers.shift {
                    dbg.step_back();
                } else {
                    let _ = dbg.step_forward();
                }
            }
            if inp.key_pressed(egui::Key::F9)
                && let (Some(off), Some(dbg)) = (self.selected_offset, self.ws.debugger.as_mut())
            {
                dbg.toggle_address_breakpoint(off);
            }
            if inp.modifiers.ctrl {
                if inp.key_pressed(egui::Key::Num1) {
                    self.tab = ViewTab::Split;
                } else if inp.key_pressed(egui::Key::Num2) {
                    self.tab = ViewTab::Debugger;
                } else if inp.key_pressed(egui::Key::Num3) {
                    self.tab = ViewTab::Wavefront;
                } else if inp.key_pressed(egui::Key::Num4) {
                    self.tab = ViewTab::Symbolic;
                } else if inp.key_pressed(egui::Key::Num5) {
                    self.tab = ViewTab::Compare;
                } else if inp.key_pressed(egui::Key::Num6) {
                    self.tab = ViewTab::Assembler;
                } else if inp.key_pressed(egui::Key::Num7) {
                    self.tab = ViewTab::Memory;
                } else if inp.key_pressed(egui::Key::Num8) {
                    self.tab = ViewTab::Perf;
                } else if inp.key_pressed(egui::Key::Num9) {
                    self.tab = ViewTab::DatabasePlugins;
                }
            }
        });

        egui::TopBottomPanel::top("toolbar").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("GTA VI ShaderLab")
                        .size(16.0)
                        .strong()
                        .color(Color32::from_rgb(130, 195, 255)),
                );
                ui.separator();
                if ui.button("Open File").clicked()
                    && let Some(path) = rfd::FileDialog::new().pick_file()
                {
                    self.start_background_load(path, None);
                }
                if ui.button("Audit Folder").clicked()
                    && let Some(dir) = rfd::FileDialog::new().pick_folder()
                {
                    self.start_background_load(dir, Some(1000));
                }
                if ui.button("Synthetic Sample").clicked() {
                    self.entries = vec![demo_entry()];
                    self.batch_audit = None;
                    self.select_index(0);
                }
                if let Some((d, t)) = self.bg_progress {
                    ui.separator();
                    ui.label(format!("Scanning {d}/{t}..."));
                    if ui.button("Cancel").clicked()
                        && let Some(ref c) = self.bg_ctrl
                    {
                        c.cancel.store(true, Ordering::Relaxed);
                    }
                }

                ui.separator();
                ui.label("HLSL:");
                ui.selectable_value(&mut self.hlsl_mode, DecompileMode::Exact, "Exact");
                ui.selectable_value(&mut self.hlsl_mode, DecompileMode::Readable, "Readable");
                ui.selectable_value(
                    &mut self.hlsl_mode,
                    DecompileMode::Recompilable,
                    "Recompilable",
                );

                if self.active.is_some() {
                    ui.separator();
                    if ui.button("Verify DXC").clicked() {
                        self.run_dxc_verify_on_active();
                    }
                    if let Some(job) = &self.compile_job {
                        if ui.button("Cancel compile").clicked() {
                            job.cancel.store(true, Ordering::Relaxed);
                        }
                    } else {
                        if ui.button("Export DXIL").clicked() {
                            self.export_binary(ctx, BinaryTarget::Dxil);
                        }
                        if ui.button("Export SPIR-V").clicked() {
                            self.export_binary(ctx, BinaryTarget::Spirv);
                        }
                    }
                    if ui.button("Export JSON v1").clicked()
                        && let Some(ref dec) = self.active
                        && let Some(p) = rfd::FileDialog::new()
                            .set_file_name(format!("{}.shaderlab.json", dec.loaded.display_name))
                            .save_file()
                    {
                        let pkg = build_export_package(dec);
                        if let Ok(txt) = serde_json::to_string_pretty(&pkg) {
                            let _ = std::fs::write(&p, txt);
                            self.status = format!("Exported JSON schema v1 -> {}", p.display());
                        }
                    }
                    if ui.button("Export HLSL").clicked()
                        && let Some(ref dec) = self.active
                        && let Some(p) = rfd::FileDialog::new()
                            .set_file_name(format!("{}.hlsl", dec.loaded.display_name))
                            .save_file()
                    {
                        let _ = std::fs::write(&p, &dec.hlsl_for(self.hlsl_mode).code);
                        self.status = format!("Exported HLSL -> {}", p.display());
                    }
                }

                ui.separator();
                if ui
                    .selectable_label(self.layout.show_explorer, "Explorer Dock")
                    .clicked()
                {
                    self.layout.show_explorer = !self.layout.show_explorer;
                    save_layout(&self.layout);
                }
                if ui
                    .selectable_label(self.layout.show_inspector_dock, "Inspector Dock")
                    .clicked()
                {
                    self.layout.show_inspector_dock = !self.layout.show_inspector_dock;
                    save_layout(&self.layout);
                }
            });
        });

        egui::TopBottomPanel::bottom("statusbar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(&self.status).small().color(Color32::GRAY));
            });
        });

        if self.layout.show_explorer {
            egui::SidePanel::left("explorer")
                .default_width(self.layout.explorer_width)
                .show(ctx, |ui| {
                    ui.heading(format!("Explorer ({})", self.entries.len()));
                    ui.horizontal(|ui| {
                        ui.label("Filter:");
                        ui.text_edit_singleline(&mut self.search);
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.selectable_value(&mut self.filter, FilterMode::All, "All");
                        ui.selectable_value(&mut self.filter, FilterMode::RayTracing, "RT/BVH");
                        ui.selectable_value(&mut self.filter, FilterMode::Spilled, "Spilled");
                        ui.selectable_value(&mut self.filter, FilterMode::Wave64Hazard, "Wave64");
                        ui.selectable_value(&mut self.filter, FilterMode::Barriers, "Sync");
                        ui.selectable_value(&mut self.filter, FilterMode::Dxil, "DXIL");
                        ui.selectable_value(&mut self.filter, FilterMode::Issues, "UnknownOps");
                    });
                    ui.separator();

                    let q = self.search.to_ascii_lowercase();
                    let mut pick = None;
                    let mut pick_cmp = None;
                    ScrollArea::vertical().show(ui, |ui| {
                        for (idx, ent) in self.entries.iter().enumerate() {
                            let pass = match self.filter {
                                FilterMode::All => true,
                                FilterMode::RayTracing => ent.bvh_ops > 0,
                                FilterMode::Spilled => ent.loaded.is_spilled_user_data,
                                FilterMode::Wave64Hazard => ent.wave64_hazards > 0,
                                FilterMode::Barriers => ent.barriers > 0,
                                FilterMode::Dxil => {
                                    matches!(ent.loaded.backend, ShaderBackend::DxilBitcode { .. })
                                }
                                FilterMode::Issues => ent.unknown_ops > 0,
                            };
                            if !pass {
                                continue;
                            }
                            if !q.is_empty()
                                && !ent.loaded.display_name.to_ascii_lowercase().contains(&q)
                                && !stage_short(ent.loaded.stage)
                                    .to_ascii_lowercase()
                                    .contains(&q)
                            {
                                continue;
                            }
                            let is_sel = idx == self.selected;
                            let tag = if ent.bvh_ops > 0 {
                                " [RT]"
                            } else if ent.unknown_ops > 0 {
                                " [UNK]"
                            } else if ent.loaded.is_spilled_user_data {
                                " [SPILLED]"
                            } else {
                                ""
                            };
                            let resp = ui.selectable_label(
                                is_sel,
                                format!(
                                    "[{}] {}{}\n  {} ops | VGPR {} | Wave{}",
                                    stage_short(ent.loaded.stage),
                                    ent.loaded.display_name,
                                    tag,
                                    ent.summary_insts,
                                    ent.loaded.vgprs,
                                    if ent.loaded.wave64 { 64 } else { 32 }
                                ),
                            );
                            if resp.clicked() {
                                if ui.input(|i| i.modifiers.ctrl) {
                                    pick_cmp = Some(idx);
                                } else {
                                    pick = Some(idx);
                                }
                            }
                        }
                    });
                    if let Some(i) = pick {
                        self.select_index(i);
                    }
                    if let Some(c) = pick_cmp
                        && let Some(ent) = self.entries.get(c)
                    {
                        self.compare_idx = Some(c);
                        self.compare_active =
                            DecompiledShader::from_loaded(ent.loaded.clone()).ok();
                        self.tab = ViewTab::Compare;
                    }
                });
        }

        if self.layout.show_inspector_dock {
            egui::SidePanel::right("quick_inspector")
                .default_width(self.layout.inspector_width)
                .show(ctx, |ui| {
                    ui.heading("Quick Dock Inspector");
                    if let (Some(off), Some(dec)) = (self.selected_offset, self.active.as_ref())
                        && let Some(inst) = dec.instructions.iter().find(|i| i.offset == off)
                    {
                        let sem = describe_instruction(inst);
                        ui.monospace(format!(
                            "@{:#06x}  {}\nEnc={:?} Cat={}\nHLSL={:?} DXIL={:?}\n{}",
                            off,
                            sem.mnemonic,
                            inst.encoding,
                            sem.category,
                            sem.hlsl_support,
                            sem.dxil_support,
                            sem.summary
                        ));
                        ui.separator();
                    }
                    if let Some(ref dbg) = self.ws.debugger {
                        ui.label(format!(
                            "Sim Step {} | PC={:#06x}",
                            dbg.interp.state.steps, dbg.interp.state.pc_offset
                        ));
                        ui.monospace(format!(
                            "EXEC={:#x} VCC={:#x} SCC={}",
                            dbg.interp.state.exec, dbg.interp.state.vcc, dbg.interp.state.scc
                        ));
                        for v in 0..8u8 {
                            let val = dbg.interp.state.read_vgpr(v, 0).unwrap_or(0);
                            ui.monospace(format!(
                                "  v{v}[0]={val:#010x} ({:.3})",
                                f32::from_bits(val)
                            ));
                        }
                    } else {
                        ui.label("Select an instruction or launch Debugger (F5/F10).");
                    }
                });
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            if let Some(ref err) = self.last_error {
                ui.colored_label(Color32::LIGHT_RED, err);
            }
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut self.tab, ViewTab::Split, "1 Disasm|IR|HLSL");
                ui.selectable_value(&mut self.tab, ViewTab::Debugger, "2 Debugger");
                ui.selectable_value(&mut self.tab, ViewTab::Wavefront, "3 Wavefront & Replay");
                ui.selectable_value(&mut self.tab, ViewTab::Symbolic, "4 Symbolic & SMT");
                ui.selectable_value(&mut self.tab, ViewTab::Compare, "5 Compare");
                ui.selectable_value(&mut self.tab, ViewTab::Assembler, "6 Assembler");
                ui.selectable_value(&mut self.tab, ViewTab::Memory, "7 Memory");
                ui.selectable_value(&mut self.tab, ViewTab::Perf, "8 Perf Profiler");
                ui.selectable_value(&mut self.tab, ViewTab::DatabasePlugins, "9 DB & Plugins");
                ui.selectable_value(&mut self.tab, ViewTab::Hlsl, "HLSL");
                ui.selectable_value(&mut self.tab, ViewTab::Cfg, "CFG");
                ui.selectable_value(&mut self.tab, ViewTab::RayTracingXbox, "RT & Xbox");
                ui.selectable_value(&mut self.tab, ViewTab::ResourcesDeps, "Resources");
                ui.selectable_value(&mut self.tab, ViewTab::BackendsValidation, "Backends");
                ui.selectable_value(&mut self.tab, ViewTab::BatchDashboard, "Dashboard");
            });
            ui.separator();

            if self.tab == ViewTab::Assembler {
                if let Some(new_bytes) = draw_assembler_workspace(ui, &mut self.ws, self.active.as_ref()) {
                    let assembled_entry = make_entry(LoadedShader {
                        id: "assembled-custom".into(),
                        display_name: "Assembled_Custom.rdna2".into(),
                        source_path: PathBuf::from("<assembled>/custom.rdna2"),
                        container_offset: 0,
                        program_index: 0,
                        backend: ShaderBackend::NativeRdna2,
        target: Default::default(),
                        metadata: DxbcMetadata::default(),
                        stage: HwStage::Cs,
                        wave64: false,
                        vgprs: 32,
                        sgprs: 16,
                        lds_bytes: 0,
                        cs_threads: Some([64, 1, 1]),
                        user_sgprs: Some(2),
                        is_spilled_user_data: false,
                        xbox_facts: XboxContainerFacts::default(),
                        native: None,
                        raw_code: new_bytes,
                    });
                    self.entries.insert(0, assembled_entry);
                    self.select_index(0);
                    self.tab = ViewTab::Split;
                }
                return;
            }
            if self.tab == ViewTab::DatabasePlugins {
                draw_database_and_plugins_workspace(ui, &mut self.ws, self.active.as_ref());
                return;
            }
            if self.tab == ViewTab::Memory {
                draw_memory_workspace(ui, &mut self.ws);
                return;
            }

            let Some(ref dec) = self.active else {
                ui.label("Select a shader in Explorer or use Assembler / DB tabs.");
                return;
            };

            draw_summary_strip(ui, dec);
            ui.separator();

            match self.tab {
                ViewTab::Split => self.draw_split_view(ui),
                ViewTab::Hlsl => {
                    let hlsl = dec.hlsl_for(self.hlsl_mode);
                    if hlsl.used_irreducible_fallback {
                        ui.colored_label(Color32::YELLOW, "Notice: Irreducible CFG emitted via deterministic switch state machine.");
                    }
                    let sel = self.selected_offset;
                    draw_hlsl_with_sync(ui, hlsl, sel);
                }
                ViewTab::Cfg => self.draw_interactive_cfg(ui),
                ViewTab::Debugger => draw_debugger_workspace(ui, &mut self.ws, dec),
                ViewTab::Wavefront => draw_wavefront_and_replay(ui, &mut self.ws, dec),
                ViewTab::Symbolic => draw_symbolic_workspace(ui, &mut self.ws, dec),
                ViewTab::Compare => draw_shader_diff_workspace(ui, dec, self.compare_active.as_ref(), self.hlsl_mode),
                ViewTab::Perf => draw_perf_workspace(ui, &mut self.ws, dec),
                ViewTab::RayTracingXbox => draw_rt_and_xbox(ui, dec),
                ViewTab::ResourcesDeps => draw_resources_and_docs(ui, dec, self.selected_offset),
                ViewTab::BackendsValidation => draw_backends_and_validation(ui, dec),
                ViewTab::BatchDashboard => draw_batch_dashboard(ui, self.batch_audit.as_ref()),
                ViewTab::Assembler | ViewTab::DatabasePlugins | ViewTab::Memory => {}
            }
        });
    }
}

impl ShaderLabApp {
    fn draw_split_view(&mut self, ui: &mut egui::Ui) {
        let Some(ref dec) = self.active else {
            return;
        };
        let hlsl = dec.hlsl_for(self.hlsl_mode).clone();
        let disasm_lines: Vec<&str> = dec.disasm.lines().collect();
        let line_map: BTreeMap<usize, usize> = dec.disasm_line_offsets.iter().copied().collect();
        let mut clicked_off = self.selected_offset;
        let mut debug_here = None;
        let ir_text = dec.ir_text.clone();

        ui.columns(3, |cols| {
            cols[0].heading("Guest RDNA2 (click line to sync)");
            ScrollArea::vertical()
                .id_salt("dis_sync")
                .show(&mut cols[0], |ui| {
                    for (i, line) in disasm_lines.iter().enumerate() {
                        let lnum = i + 1;
                        let off_here = line_map.get(&lnum).copied();
                        let is_sel = off_here.is_some() && off_here == clicked_off;
                        let col = if line.contains("[CONSOLE/SPEC]") {
                            Color32::from_rgb(245, 185, 80)
                        } else if line.contains("[UNKNOWN_OPCODE") {
                            Color32::from_rgb(255, 100, 100)
                        } else if line.trim_start().starts_with(';') {
                            Color32::from_rgb(130, 170, 210)
                        } else {
                            Color32::from_rgb(220, 224, 232)
                        };
                        let resp = ui
                            .selectable_label(is_sel, RichText::new(*line).monospace().color(col));
                        if resp.clicked()
                            && let Some(o) = off_here
                        {
                            clicked_off = Some(o);
                        }
                        if let Some(offset) = off_here {
                            resp.context_menu(|ui| {
                                if ui.button("Start debugging here").clicked() {
                                    debug_here = Some(offset);
                                    ui.close_menu();
                                }
                            });
                        }
                    }
                });

            cols[1].heading("ShaderLab Typed SSA IR");
            ScrollArea::vertical()
                .id_salt("ir_sync")
                .show(&mut cols[1], |ui| {
                    let tag_pat = clicked_off.map(|o| format!("@{o:#06x}"));
                    for line in ir_text.lines() {
                        let hl = tag_pat.as_ref().is_some_and(|p| line.contains(p));
                        let col = if hl {
                            Color32::from_rgb(255, 225, 120)
                        } else if line.trim_start().starts_with("//") {
                            Color32::GRAY
                        } else {
                            Color32::from_rgb(200, 225, 200)
                        };
                        let _ = ui.selectable_label(hl, RichText::new(line).monospace().color(col));
                    }
                });

            cols[2].heading(format!("Decompiled HLSL ({})", self.hlsl_mode.label()));
            draw_hlsl_with_sync(&mut cols[2], &hlsl, clicked_off);
        });

        self.selected_offset = clicked_off;
        if let Some(offset) = debug_here
            && let Some(debugger) = &mut self.ws.debugger
        {
            self.ws.debug_entry = format!("{offset:#x}");
            self.ws.debug_entry_error = debugger
                .restart_at(offset)
                .err()
                .map(|error| error.to_string());
            self.tab = ViewTab::Debugger;
        }
    }

    fn draw_interactive_cfg(&mut self, ui: &mut egui::Ui) {
        let Some(ref dec) = self.active else {
            return;
        };
        ui.horizontal(|ui| {
            ui.label(format!(
                "Blocks: {} | Loops: {} | Drag to pan, +/- to zoom",
                dec.cfg.blocks.len(),
                dec.cfg.loops.len()
            ));
            if ui.button("Zoom +").clicked() {
                self.cfg_zoom = (self.cfg_zoom * 1.2).min(2.5);
            }
            if ui.button("Zoom -").clicked() {
                self.cfg_zoom = (self.cfg_zoom / 1.2).max(0.4);
            }
            if ui.button("Reset View").clicked() {
                self.cfg_pan = Vec2::new(24.0, 24.0);
                self.cfg_zoom = 1.0;
            }
        });

        let avail = ui.available_size();
        let (rect, resp) = ui.allocate_exact_size(
            egui::vec2(avail.x.max(400.0), (avail.y - 120.0).max(260.0)),
            Sense::drag(),
        );
        if resp.dragged() {
            self.cfg_pan += resp.drag_delta();
        }
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 2.0, Color32::from_rgb(15, 17, 22));

        let cols = ((dec.cfg.blocks.len() as f32).sqrt().ceil() as usize).max(1);
        let bw = 155.0 * self.cfg_zoom;
        let bh = 56.0 * self.cfg_zoom;
        let gx = 42.0 * self.cfg_zoom;
        let gy = 38.0 * self.cfg_zoom;

        let mut rects = Vec::with_capacity(dec.cfg.blocks.len());
        for (idx, b) in dec.cfg.blocks.iter().enumerate() {
            let row = idx / cols;
            let col = idx % cols;
            let x = rect.left() + self.cfg_pan.x + col as f32 * (bw + gx);
            let y = rect.top() + self.cfg_pan.y + row as f32 * (bh + gy);
            rects.push((
                b.id,
                Rect::from_min_size(Pos2::new(x, y), Vec2::new(bw, bh)),
            ));
        }

        // Draw edges
        for b in &dec.cfg.blocks {
            let from_r = rects[b.id].1;
            for edge in &b.succs {
                if let Some(&(_, to_r)) = rects.get(edge.to) {
                    let col = if edge.is_backedge {
                        Color32::from_rgb(235, 95, 95)
                    } else {
                        Color32::from_rgb(100, 170, 235)
                    };
                    painter.line_segment(
                        [from_r.center_bottom(), to_r.center_top()],
                        Stroke::new(1.5_f32, col),
                    );
                }
            }
        }

        // Draw blocks
        for (id, r) in &rects {
            let b = &dec.cfg.blocks[*id];
            let is_loop = dec.cfg.loop_for_header(*id).is_some();
            let fill = if self.selected_block == Some(*id) {
                Color32::from_rgb(45, 78, 130)
            } else if is_loop {
                Color32::from_rgb(46, 38, 62)
            } else {
                Color32::from_rgb(28, 32, 40)
            };
            painter.rect_filled(*r, 2.0_f32, fill);
            painter.rect_stroke(
                *r,
                2.0_f32,
                Stroke::new(1.0_f32, Color32::from_rgb(80, 90, 110)),
                egui::StrokeKind::Inside,
            );
            painter.text(
                r.left_top() + Vec2::new(6.0, 5.0),
                egui::Align2::LEFT_TOP,
                format!(
                    "B{} ({} ops)\n{:#x}..{:#x}",
                    b.id,
                    b.inst_indices.len(),
                    b.start_offset,
                    b.end_offset
                ),
                egui::FontId::monospace(11.0 * self.cfg_zoom.clamp(0.7, 1.3)),
                Color32::WHITE,
            );
            let clk = ui.interact(*r, egui::Id::new(("cfg_blk", *id)), Sense::click());
            if clk.clicked() {
                self.selected_block = Some(*id);
                self.selected_offset = Some(b.start_offset);
            }
        }
    }
}

fn draw_hlsl_with_sync(
    ui: &mut egui::Ui,
    hlsl: &gtavi_shader_decompiler::decompiler::DecompiledHlsl,
    selected_off: Option<usize>,
) {
    let mut synced_lines = Vec::new();
    if let Some(off) = selected_off {
        for s in &hlsl.spans {
            if s.guest_offset == Some(off) {
                synced_lines.push(s.hlsl_line);
            }
        }
    }
    ScrollArea::vertical()
        .id_salt("hlsl_scroll")
        .show(ui, |ui| {
            for (i, line) in hlsl.code.lines().enumerate() {
                let lnum = i + 1;
                let hl = synced_lines.contains(&lnum);
                let col = if hl {
                    Color32::from_rgb(255, 225, 110)
                } else if line.contains("UNSUPPORTED") {
                    Color32::from_rgb(255, 110, 110)
                } else if line.trim_start().starts_with("//") {
                    Color32::from_rgb(130, 165, 130)
                } else {
                    Color32::from_rgb(220, 228, 240)
                };
                let _ = ui.selectable_label(hl, RichText::new(line).monospace().color(col));
            }
        });
}

fn draw_summary_strip(ui: &mut egui::Ui, dec: &DecompiledShader) {
    let a = &dec.analysis;
    ui.horizontal_wrapped(|ui| {
        ui.strong(format!(
            "{} [{}]",
            dec.loaded.display_name,
            stage_short(dec.loaded.stage)
        ));
        ui.separator();
        ui.label(format!("Wave{}", if dec.loaded.wave64 { 64 } else { 32 }));
        ui.separator();
        ui.label(format!("{} insts", a.total_instructions));
        ui.separator();
        ui.label(format!(
            "VGPR={} SGPR={} LDS={}B",
            dec.loaded.vgprs, dec.loaded.sgprs, dec.loaded.lds_bytes
        ));
        ui.separator();
        ui.label(format!(
            "CF: {} blks / {} loops",
            a.basic_block_count, a.loop_count
        ));
        ui.separator();
        ui.label(format!(
            "DXC Verified: {:?}",
            dec.verification.compiled_dxil
        ));
        ui.separator();
        ui.label(format!(
            "Hash: {}",
            &a.semantic_hash[..8.min(a.semantic_hash.len())]
        ));
    });
}

fn draw_rt_and_xbox(ui: &mut egui::Ui, dec: &DecompiledShader) {
    ScrollArea::vertical().show(ui, |ui| {
        ui.heading("Ray-Tracing & BVH Traversal Analysis");
        ui.monospace(format!("Candidate Status: {:?}", dec.ray_tracing.candidate_status));
        ui.monospace(format!(
            "BVH Calls: {} | Loops w/ BVH: {} | LDS Access: {} | Scratch Access: {} | Global Loads: {} | Atomics: {}",
            dec.ray_tracing.bvh_call_count,
            dec.ray_tracing.traversal_loop_count,
            dec.ray_tracing.observed_lds_accesses,
            dec.ray_tracing.observed_scratch_accesses,
            dec.ray_tracing.global_pointer_loads,
            dec.ray_tracing.buffer_atomics,
        ));
        for r in &dec.ray_tracing.eligibility_reasons {
            ui.colored_label(Color32::from_rgb(130, 220, 140), format!("+ {r}"));
        }
        for b in &dec.ray_tracing.blockers {
            ui.colored_label(Color32::from_rgb(255, 175, 90), format!("- {b}"));
        }
        ui.separator();
        ui.heading("Xbox Scarlett Container & ABI Research");
        ui.monospace(format!(
            "Spilled User-Data: {} (slots={}) | 40-bit VA assumptions: {} | XDAT: {} | xbop: {} | VSH1: {}",
            dec.xbox.spilled_user_data,
            dec.xbox.spilled_root_slot_count,
            dec.xbox.has_raw_40bit_va_assumptions,
            dec.xbox.has_xdat,
            dec.xbox.has_xbop,
            dec.xbox.is_vsh1_cache_wrapper
        ));
        for n in &dec.xbox.wave_dependency_notes {
            ui.monospace(format!("  Wave: {n}"));
        }
        for n in &dec.xbox.synchronization_notes {
            ui.monospace(format!("  Sync: {n}"));
        }
        ui.separator();
        ui.heading("Diagnostics");
        for d in &dec.analysis.diagnostics {
            ui.monospace(format!("[{}] {}: {}", d.severity, d.code, d.message));
        }
    });
}

fn draw_resources_and_docs(ui: &mut egui::Ui, dec: &DecompiledShader, selected_off: Option<usize>) {
    ScrollArea::vertical().show(ui, |ui| {
        if let Some(off) = selected_off
            && let Some(inst) = dec.instructions.iter().find(|i| i.offset == off)
        {
            let sem = describe_instruction(inst);
            ui.heading(format!(
                "Selected Instruction @ {off:#06x}: {}",
                sem.mnemonic
            ));
            ui.monospace(format!(
                "Encoding: {} | Category: {} | HLSL={:?} DXIL={:?} SPIRV={:?}",
                sem.encoding, sem.category, sem.hlsl_support, sem.dxil_support, sem.spirv_support
            ));
            ui.label(sem.summary);
            ui.separator();
        }

        ui.heading("Metadata & Signatures (ISG1 / OSG1 / RTS0)");
        ui.monospace(format!(
            "Digest: {} | Parts: {:?}",
            dec.loaded.metadata.hash_hex, dec.loaded.metadata.parts
        ));
        if let Some(ref pdb) = dec.loaded.metadata.pdb_path {
            ui.monospace(format!("PDB: {pdb}"));
        }
        for p in &dec.loaded.metadata.root_params {
            ui.monospace(format!(
                "  Root[{}] {} ({}) {}",
                p.slot, p.kind, p.visibility, p.detail
            ));
        }
        for el in &dec.loaded.metadata.inputs {
            ui.monospace(format!(
                "  In  r{}: {}{} ({} {})",
                el.register,
                el.semantic_name,
                el.semantic_index,
                el.component_type,
                el.mask_str()
            ));
        }
        for el in &dec.loaded.metadata.outputs {
            ui.monospace(format!(
                "  Out r{}: {}{} ({} {})",
                el.register,
                el.semantic_name,
                el.semantic_index,
                el.component_type,
                el.mask_str()
            ));
        }

        ui.separator();
        ui.heading(format!(
            "Memory Dependencies ({})",
            dec.ir_readable.memory_deps.len()
        ));
        for dep in dec.ir_readable.memory_deps.iter().take(40) {
            ui.monospace(format!(
                "  B{} {:#06x} -> {:#06x}  [{:?}] {}",
                dep.block_id, dep.from_offset, dep.to_offset, dep.space, dep.kind
            ));
        }

        ui.separator();
        ui.heading(format!(
            "SSA Register & Value Table ({} values)",
            dec.ir_readable.values.len()
        ));
        for (id, meta) in dec.ir_readable.values.iter().take(80) {
            ui.monospace(format!(
                "  %{id:<4} {:<6} reg={:<4} {:?}/{:?}/{:?} uses={}",
                meta.ty.hlsl_name(),
                meta.reg_hint,
                meta.width,
                meta.uniformity,
                meta.precision,
                meta.use_count
            ));
        }
    });
}

fn draw_backends_and_validation(ui: &mut egui::Ui, dec: &DecompiledShader) {
    ScrollArea::vertical().show(ui, |ui| {
        ui.heading("5-Stage Verification Status");
        let v = &dec.verification;
        ui.monospace(format!("1. Decoded:              {}", v.decoded));
        ui.monospace(format!("2. Lifted (all ops):     {}", v.lifted));
        ui.monospace(format!("3. Decompiled HLSL:      {}", v.decompiled));
        ui.monospace(format!("4. Compiled DXIL (DXC):  {:?} — {}", v.compiled_dxil, v.compiled_note));
        ui.monospace(format!("5. Semantic Validation:  {:?} — {}", v.semantically_validated, v.validation_note));
        ui.separator();

        ui.heading("Backend Capability Matrix");
        for sum in &dec.backend_report.summaries {
            let name = match sum.backend {
                BackendTarget::Hlsl => "HLSL",
                BackendTarget::Dxil => "DXIL",
                BackendTarget::Spirv => "SPIR-V",
            };
            ui.monospace(format!(
                "{name:<7} Native={} Lowered={} Emulated={} Partial={} Unsupported={} Unknown={} Blockers={:?}",
                sum.native_count,
                sum.lowered_count,
                sum.emulated_count,
                sum.partial_count,
                sum.unsupported_count,
                sum.unknown_count,
                sum.blockers
            ));
        }
        ui.monospace(format!(
            "Detected tools: dxc={:?}, spirv-val={:?}",
            dec.backend_report.dxc_path, dec.backend_report.spirv_val_path
        ));
    });
}

fn draw_batch_dashboard(ui: &mut egui::Ui, report_opt: Option<&AuditReport>) {
    let Some(r) = report_opt else {
        ui.label("Open a multi-shader file (like XboxBvhBuilder.dll) or folder to view the Batch Dashboard.");
        return;
    };
    ScrollArea::vertical().show(ui, |ui| {
        ui.heading("Batch Shader Audit Dashboard");
        ui.monospace(format!(
            "Source: {}\nPrograms: {} ({} RDNA2, {} DXIL) | Time: {:.1} ms | Cache Hits: {} | Failures: {}",
            r.scanned_path,
            r.total_programs,
            r.rdna2_programs,
            r.dxil_programs,
            r.elapsed_ms,
            r.cache_hits,
            r.decode_failures
        ));
        ui.monospace(format!(
            "Instruction Coverage: {:.2}% ({} decoded, {} unknown) | Avg VGPR: {:.1} | Avg Divergent Branches: {:.1}%",
            r.instruction_coverage_pct,
            r.total_instructions_decoded,
            r.total_unknown_opcodes,
            r.avg_vgprs,
            r.avg_divergence_pct
        ));
        ui.monospace(format!("By Stage: {:?}", r.by_stage));
        ui.separator();
        ui.heading(format!("Duplicate Semantic Clusters ({})", r.duplicate_semantic_clusters));
        for cl in &r.top_similarity_groups {
            ui.monospace(format!("  {} (x{}): {:?}", &cl.semantic_hash[..12], cl.count, cl.sample_names));
        }
        ui.separator();
        ui.heading("Top Console / Special Instructions");
        for (op, cnt) in r.top_console_opcodes.iter().take(20) {
            ui.monospace(format!("  {op:<32} {cnt}"));
        }
    });
}
