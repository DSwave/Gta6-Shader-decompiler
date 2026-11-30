use std::path::{Path, PathBuf};

use eframe::egui;
use eframe::egui::{Color32, RichText, ScrollArea};

use crate::analysis::cfg::ControlFlowGraph;
use crate::analysis::{ShaderAnalysis, analyze};
use crate::container::metadata::DxbcMetadata;
use crate::container::native::HwStage;
use crate::container::{LoadedShader, ShaderBackend, collect_files, load_file, stage_short};
use crate::pipeline::DecompiledShader;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ViewTab {
    Split,
    Hlsl,
    Disasm,
    Ir,
    Cfg,
    MetadataDiag,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FilterMode {
    All,
    RayTracing,
    Spilled,
    Wave64Hazard,
    Barriers,
}

struct ShaderEntry {
    loaded: LoadedShader,
    summary_insts: usize,
    bvh_ops: usize,
    wave64_hazards: usize,
    barriers: usize,
}

pub struct ShaderLabApp {
    entries: Vec<ShaderEntry>,
    selected: usize,
    active: Option<DecompiledShader>,
    last_error: Option<String>,
    search: String,
    filter: FilterMode,
    tab: ViewTab,
    status: String,
}

pub fn launch_gui(initial_path: Option<&Path>) -> Result<(), String> {
    let entries = if let Some(p) = initial_path {
        load_entries_from_path(p)
    } else {
        vec![demo_entry()]
    };

    let mut app = ShaderLabApp {
        entries,
        selected: 0,
        active: None,
        last_error: None,
        search: String::new(),
        filter: FilterMode::All,
        tab: ViewTab::Split,
        status: "Ready — open a .dxbc shader, XboxBvhBuilder.dll, or Victory shader cache folder".into(),
    };
    app.select_index(0);

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("GTA VI ShaderLab — RDNA2 / Xbox Series Decompiler")
            .with_inner_size([1440.0, 900.0]),
        ..Default::default()
    };

    eframe::run_native(
        "GTA VI ShaderLab",
        options,
        Box::new(|cc| {
            configure_dark_theme(&cc.egui_ctx);
            Ok(Box::new(app))
        }),
    )
    .map_err(|e| format!("failed to start GUI: {e}"))
}

fn configure_dark_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = Color32::from_rgb(18, 20, 26);
    visuals.panel_fill = Color32::from_rgb(20, 22, 29);
    visuals.extreme_bg_color = Color32::from_rgb(13, 15, 20);
    visuals.widgets.noninteractive.bg_fill = Color32::from_rgb(28, 31, 40);
    visuals.selection.bg_fill = Color32::from_rgb(46, 108, 204);
    ctx.set_visuals(visuals);
}

fn make_entry(loaded: LoadedShader) -> ShaderEntry {
    let (summary_insts, bvh_ops, wave64_hazards, barriers) = match loaded.backend {
        ShaderBackend::NativeRdna2 => {
            if let Ok(insts) = crate::isa::decode(&loaded.raw_code) {
                let cfg = ControlFlowGraph::build(&insts);
                let a = analyze(&loaded, &insts, &cfg);
                (
                    a.total_instructions,
                    a.ray_tracing_count,
                    a.wave64_hazard_count,
                    a.barrier_count,
                )
            } else {
                (0, 0, 0, 0)
            }
        }
        ShaderBackend::DxilBitcode { .. } => (0, 0, 0, 0),
    };
    ShaderEntry {
        loaded,
        summary_insts,
        bvh_ops,
        wave64_hazards,
        barriers,
    }
}

fn load_entries_from_path(path: &Path) -> Vec<ShaderEntry> {
    if path.is_file() {
        return load_file(path)
            .unwrap_or_default()
            .into_iter()
            .map(make_entry)
            .collect();
    }
    if path.is_dir() {
        let files = collect_files(path, Some(500));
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

/// Built-in RDNA2 sample demonstrating `saturate(a * b + c)` expression recovery.
fn demo_entry() -> ShaderEntry {
    let words: [u32; 6] = [
        // v_mul_f32_e32 v2, v0, v1
        (0x08 << 25) | (2 << 17) | (1 << 9) | (256 + 0),
        // v_add_f32_e32 v3, v2, v4
        (0x03 << 25) | (3 << 17) | (4 << 9) | (256 + 2),
        // v_max_f32_e32 v5, 0.0, v3
        (0x10 << 25) | (5 << 17) | (3 << 9) | 128,
        // v_min_f32_e32 v6, 1.0, v5
        (0x0f << 25) | (6 << 17) | (5 << 9) | 242,
        // s_barrier
        0xBF8A_0000,
        // s_endpgm
        0xBF81_0000,
    ];
    let mut bytes = Vec::with_capacity(24);
    for w in &words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let loaded = LoadedShader {
        id: "demo-saturate".into(),
        display_name: "Demo_SaturateFMA (Built-In Sample)".into(),
        source_path: PathBuf::from("<built-in>/demo.rdna2"),
        container_offset: 0,
        program_index: 0,
        backend: ShaderBackend::NativeRdna2,
        metadata: DxbcMetadata::default(),
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        sgprs: 4,
        lds_bytes: 0,
        cs_threads: Some([64, 1, 1]),
        user_sgprs: Some(2),
        is_spilled_user_data: false,
        native: None,
        raw_code: bytes,
    };
    make_entry(loaded)
}

impl ShaderLabApp {
    fn select_index(&mut self, idx: usize) {
        if let Some(entry) = self.entries.get(idx) {
            self.selected = idx;
            match DecompiledShader::from_loaded(entry.loaded.clone()) {
                Ok(dec) => {
                    self.status = format!(
                        "Loaded {} ({} insts, {} blocks, {} loops)",
                        dec.loaded.display_name,
                        dec.analysis.total_instructions,
                        dec.analysis.basic_block_count,
                        dec.analysis.loop_count
                    );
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
}

impl eframe::App for ShaderLabApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        egui::TopBottomPanel::top("toolbar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("GTA VI ShaderLab")
                        .size(18.0)
                        .strong()
                        .color(Color32::from_rgb(120, 190, 255)),
                );
                ui.separator();
                if ui.button("Open File (.dxbc/.dll/blob)").clicked() {
                    if let Some(path) = rfd::FileDialog::new().pick_file() {
                        let loaded = load_entries_from_path(&path);
                        if loaded.is_empty() {
                            self.last_error = Some(format!("No RDNA2/DXBC shaders found in {}", path.display()));
                        } else {
                            self.entries = loaded;
                            self.select_index(0);
                        }
                    }
                }
                if ui.button("Scan Folder (first 500)").clicked() {
                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                        let loaded = load_entries_from_path(&dir);
                        if loaded.is_empty() {
                            self.last_error = Some(format!("No shaders found in {}", dir.display()));
                        } else {
                            self.entries = loaded;
                            self.select_index(0);
                        }
                    }
                }
                if ui.button("Built-in Sample").clicked() {
                    self.entries = vec![demo_entry()];
                    self.select_index(0);
                }
                if let Some(ref dec) = self.active {
                    ui.separator();
                    if ui.button("Export .hlsl").clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .set_file_name(format!("{}.hlsl", dec.loaded.display_name))
                            .save_file()
                        {
                            let _ = std::fs::write(&p, &dec.hlsl);
                            self.status = format!("Saved {}", p.display());
                        }
                    }
                    if ui.button("Export CFG .dot").clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .set_file_name(format!("{}.dot", dec.loaded.display_name))
                            .save_file()
                        {
                            let _ = std::fs::write(&p, &dec.dot_cfg);
                            self.status = format!("Saved {}", p.display());
                        }
                    }
                }
            });
        });

        egui::TopBottomPanel::bottom("statusbar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(&self.status).small().color(Color32::GRAY));
            });
        });

        egui::SidePanel::left("shader_list")
            .default_width(290.0)
            .show(ctx, |ui| {
                ui.heading(format!("Workspace ({})", self.entries.len()));
                ui.horizontal(|ui| {
                    ui.label("Search:");
                    ui.text_edit_singleline(&mut self.search);
                });
                ui.horizontal_wrapped(|ui| {
                    ui.selectable_value(&mut self.filter, FilterMode::All, "All");
                    ui.selectable_value(&mut self.filter, FilterMode::RayTracing, "BVH/RT");
                    ui.selectable_value(&mut self.filter, FilterMode::Spilled, "Spilled");
                    ui.selectable_value(&mut self.filter, FilterMode::Wave64Hazard, "Wave64");
                    ui.selectable_value(&mut self.filter, FilterMode::Barriers, "Sync");
                });
                ui.separator();

                let q = self.search.to_ascii_lowercase();
                let mut picked = None;
                ScrollArea::vertical().show(ui, |ui| {
                    for (idx, ent) in self.entries.iter().enumerate() {
                        let pass_filter = match self.filter {
                            FilterMode::All => true,
                            FilterMode::RayTracing => ent.bvh_ops > 0,
                            FilterMode::Spilled => ent.loaded.is_spilled_user_data,
                            FilterMode::Wave64Hazard => ent.wave64_hazards > 0,
                            FilterMode::Barriers => ent.barriers > 0,
                        };
                        if !pass_filter {
                            continue;
                        }
                        if !q.is_empty()
                            && !ent.loaded.display_name.to_ascii_lowercase().contains(&q)
                            && !stage_short(ent.loaded.stage).to_ascii_lowercase().contains(&q)
                        {
                            continue;
                        }
                        let selected = idx == self.selected;
                        let tag = if ent.bvh_ops > 0 {
                            " [RT]"
                        } else if ent.loaded.is_spilled_user_data {
                            " [SPILLED]"
                        } else {
                            ""
                        };
                        let label = format!(
                            "[{}] {}{}\n  {} insts | VGPR {} | Wave{}",
                            stage_short(ent.loaded.stage),
                            ent.loaded.display_name,
                            tag,
                            ent.summary_insts,
                            ent.loaded.vgprs,
                            if ent.loaded.wave64 { 64 } else { 32 }
                        );
                        if ui.selectable_label(selected, label).clicked() {
                            picked = Some(idx);
                        }
                    }
                });
                if let Some(i) = picked {
                    self.select_index(i);
                }
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            if let Some(ref err) = self.last_error {
                ui.colored_label(Color32::LIGHT_RED, err);
            }
            let Some(ref dec) = self.active else {
                ui.label("Select a shader from the left sidebar.");
                return;
            };

            draw_header_stats(ui, dec);
            ui.add_space(6.0);
            draw_distribution_bar(ui, &dec.analysis);
            ui.add_space(8.0);

            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.tab, ViewTab::Split, "Split (Assembly + HLSL)");
                ui.selectable_value(&mut self.tab, ViewTab::Hlsl, "Reconstructed HLSL");
                ui.selectable_value(&mut self.tab, ViewTab::Disasm, "SP3 Disassembly");
                ui.selectable_value(&mut self.tab, ViewTab::Ir, "ShaderLab SSA IR");
                ui.selectable_value(&mut self.tab, ViewTab::Cfg, "Control Flow Graph");
                ui.selectable_value(&mut self.tab, ViewTab::MetadataDiag, "Resources & Diagnostics");
            });
            ui.separator();

            match self.tab {
                ViewTab::Split => {
                    ui.columns(2, |cols| {
                        cols[0].heading("Guest Assembly (RDNA2 SP3)");
                        code_scroll(&mut cols[0], "disasm_split", &dec.disasm);
                        cols[1].heading("Reconstructed HLSL");
                        code_scroll(&mut cols[1], "hlsl_split", &dec.hlsl);
                    });
                }
                ViewTab::Hlsl => code_scroll(ui, "hlsl_full", &dec.hlsl),
                ViewTab::Disasm => code_scroll(ui, "disasm_full", &dec.disasm),
                ViewTab::Ir => code_scroll(ui, "ir_full", &dec.ir_text),
                ViewTab::Cfg => {
                    ui.label(format!(
                        "CFG: {} basic blocks, {} natural loops",
                        dec.cfg.blocks.len(),
                        dec.cfg.loops.len()
                    ));
                    ui.columns(2, |cols| {
                        cols[0].heading("Mermaid Graph");
                        code_scroll(&mut cols[0], "mermaid_cfg", &dec.mermaid_cfg);
                        cols[1].heading("Graphviz DOT");
                        code_scroll(&mut cols[1], "dot_cfg", &dec.dot_cfg);
                    });
                }
                ViewTab::MetadataDiag => draw_metadata_and_diag(ui, dec),
            }
        });
    }
}

fn draw_header_stats(ui: &mut egui::Ui, dec: &DecompiledShader) {
    let a = &dec.analysis;
    ui.horizontal_wrapped(|ui| {
        stat_card(
            ui,
            "Architecture",
            &format!("RDNA2 / Wave{}", if dec.loaded.wave64 { 64 } else { 32 }),
            Color32::from_rgb(100, 180, 255),
        );
        stat_card(
            ui,
            "Stage",
            stage_short(dec.loaded.stage),
            Color32::from_rgb(140, 220, 140),
        );
        stat_card(
            ui,
            "Instructions",
            &format!("{}", a.total_instructions),
            Color32::WHITE,
        );
        stat_card(
            ui,
            "Console / Spec",
            &format!("{}", a.console_only_count),
            if a.console_only_count > 0 {
                Color32::from_rgb(255, 190, 90)
            } else {
                Color32::LIGHT_GRAY
            },
        );
        stat_card(
            ui,
            "VGPR / SGPR",
            &format!("{} / {}", dec.loaded.vgprs, dec.loaded.sgprs),
            if dec.loaded.vgprs >= 96 {
                Color32::from_rgb(255, 110, 110)
            } else {
                Color32::from_rgb(180, 230, 180)
            },
        );
        stat_card(
            ui,
            "CFG",
            &format!("{} blks / {} loops", a.basic_block_count, a.loop_count),
            Color32::from_rgb(200, 180, 255),
        );
    });
}

fn stat_card(ui: &mut egui::Ui, title: &str, value: &str, val_color: Color32) {
    egui::Frame::new()
        .fill(Color32::from_rgb(28, 32, 42))
        .corner_radius(6.0)
        .inner_margin(egui::Margin::symmetric(10, 6))
        .show(ui, |ui| {
            ui.vertical(|ui| {
                ui.label(RichText::new(title).small().color(Color32::GRAY));
                ui.label(RichText::new(value).size(15.0).strong().color(val_color));
            });
        });
}

fn draw_distribution_bar(ui: &mut egui::Ui, a: &ShaderAnalysis) {
    let tot = a.total_instructions.max(1) as f32;
    let items = [
        ("ALU", a.arithmetic_count, Color32::from_rgb(76, 154, 246)),
        ("Mem", a.memory_count, Color32::from_rgb(70, 195, 140)),
        ("CF", a.control_flow_count, Color32::from_rgb(175, 125, 240)),
        ("RT/BVH", a.ray_tracing_count, Color32::from_rgb(245, 158, 56)),
        ("Sync/Spec", a.special_sync_count, Color32::from_rgb(235, 95, 95)),
    ];

    ui.horizontal(|ui| {
        for (name, cnt, col) in items {
            let pct = (cnt as f32) * 100.0 / tot;
            ui.colored_label(col, format!("{name}: {cnt} ({pct:.1}%)"));
            ui.separator();
        }
    });

    let avail = ui.available_width().max(100.0);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(avail, 10.0), egui::Sense::hover());
    let painter = ui.painter();
    let mut x = rect.left();
    for (_, cnt, col) in items {
        let w = (cnt as f32 / tot) * rect.width();
        if w > 0.5 {
            painter.rect_filled(
                egui::Rect::from_min_size(egui::pos2(x, rect.top()), egui::vec2(w, rect.height())),
                0.0,
                col,
            );
            x += w;
        }
    }
}

fn draw_metadata_and_diag(ui: &mut egui::Ui, dec: &DecompiledShader) {
    ScrollArea::vertical().show(ui, |ui| {
        ui.heading("Diagnostics & Translation Analysis");
        if dec.analysis.diagnostics.is_empty() {
            ui.label("No major translation hazards detected.");
        } else {
            for d in &dec.analysis.diagnostics {
                let col = match d.severity.as_str() {
                    "HIGH" => Color32::from_rgb(255, 110, 110),
                    "WARN" => Color32::from_rgb(255, 195, 90),
                    _ => Color32::from_rgb(130, 195, 255),
                };
                ui.colored_label(col, format!("[{}] {}: {}", d.severity, d.code, d.message));
            }
        }
        ui.separator();
        ui.heading("Console / Special Opcodes");
        for (op, cnt) in &dec.analysis.console_only_opcodes {
            ui.monospace(format!("  {op:<36} x{cnt}"));
        }
        ui.separator();
        ui.heading("Container Metadata & Root Signature");
        ui.monospace(format!("Hash: {}", dec.loaded.metadata.hash_hex));
        ui.monospace(format!("DXBC Parts: {:?}", dec.loaded.metadata.parts));
        if let Some(ref pdb) = dec.loaded.metadata.pdb_path {
            ui.monospace(format!("PDB: {pdb}"));
        }
        for p in &dec.loaded.metadata.root_params {
            ui.monospace(format!("  Slot[{}] {} ({}) {}", p.slot, p.kind, p.visibility, p.detail));
        }
    });
}

fn code_scroll(ui: &mut egui::Ui, id: &str, text: &str) {
    let mut view = text.to_owned();
    ScrollArea::vertical()
        .id_salt(id)
        .show(ui, |ui| {
            ui.add(
                egui::TextEdit::multiline(&mut view)
                    .font(egui::TextStyle::Monospace)
                    .desired_width(f32::INFINITY)
                    .interactive(true),
            );
        });
}
