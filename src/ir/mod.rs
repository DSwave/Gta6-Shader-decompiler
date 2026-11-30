pub mod lift;
pub mod opt;

use std::fmt::Write as _;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IrType {
    F32,
    F16,
    U32,
    I32,
    U64,
    Bool,
    Vec4F32,
    Unknown,
}

impl IrType {
    pub fn hlsl_name(&self) -> &'static str {
        match self {
            IrType::F32 => "float",
            IrType::F16 => "half",
            IrType::U32 => "uint",
            IrType::I32 => "int",
            IrType::U64 => "uint64_t",
            IrType::Bool => "bool",
            IrType::Vec4F32 => "float4",
            IrType::Unknown => "uint",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ValueId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnOp {
    Neg,
    Abs,
    BitNot,
    LogNot,
    Sqrt,
    Rsqrt,
    Rcp,
    Sin,
    Cos,
    Exp2,
    Log2,
    Floor,
    Ceil,
    Trunc,
    Frac,
    Saturate,
    FToI,
    FToU,
    IToF,
    UToF,
    F16ToF32,
    F32ToF16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Ashr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone)]
pub enum IrExpr {
    Val(ValueId),
    Input {
        name: String,
        ty: IrType,
    },
    ConstF32(f32),
    ConstU32(u32),
    ConstI32(i32),
    Unary(UnOp, Box<IrExpr>),
    Binary(BinOp, Box<IrExpr>, Box<IrExpr>),
    Fma(Box<IrExpr>, Box<IrExpr>, Box<IrExpr>),
    Lerp(Box<IrExpr>, Box<IrExpr>, Box<IrExpr>),
    Select {
        cond: Box<IrExpr>,
        if_true: Box<IrExpr>,
        if_false: Box<IrExpr>,
    },
    LoadSpilledParam {
        user_data_idx: u32,
        slot_desc: String,
    },
    Intrinsic {
        name: String,
        args: Vec<IrExpr>,
    },
}

#[derive(Debug, Clone)]
pub enum IrStmt {
    Assign {
        dst: ValueId,
        reg_hint: String,
        ty: IrType,
        expr: IrExpr,
        exec_guarded: bool,
    },
    Effect {
        op: String,
        args: Vec<IrExpr>,
        comment: Option<String>,
    },
    BvhIntersect {
        dst_regs: String,
        is_64bit: bool,
        node_addr: IrExpr,
        ray_extent: IrExpr,
        origin_or_addrs: Vec<IrExpr>,
    },
    Export {
        target: String,
        values: Vec<IrExpr>,
        done: bool,
    },
    Barrier {
        kind: String,
    },
}

#[derive(Debug, Clone)]
pub struct IrBlock {
    pub id: usize,
    pub stmts: Vec<IrStmt>,
    pub term_cond: Option<IrExpr>,
    pub term_cond_raw: Option<String>,
}

#[derive(Debug, Clone)]
pub struct IrProgram {
    pub blocks: Vec<IrBlock>,
    pub inputs: Vec<(String, IrType)>,
    pub value_count: u32,
}

impl IrProgram {
    pub fn dump_text(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "// ShaderLab SSA IR ({} blocks, {} SSA values)", self.blocks.len(), self.value_count);
        for b in &self.blocks {
            let _ = writeln!(s, "\nblock B{}:", b.id);
            for st in &b.stmts {
                match st {
                    IrStmt::Assign {
                        dst,
                        reg_hint,
                        ty,
                        expr,
                        ..
                    } => {
                        let _ = writeln!(
                            s,
                            "  %{} : {} /* {reg_hint} */ = {}",
                            dst.0,
                            ty.hlsl_name(),
                            fmt_ir_expr(expr)
                        );
                    }
                    IrStmt::Effect { op, args, comment } => {
                        let a: Vec<String> = args.iter().map(fmt_ir_expr).collect();
                        if let Some(c) = comment {
                            let _ = writeln!(s, "  {op}({})  // {c}", a.join(", "));
                        } else {
                            let _ = writeln!(s, "  {op}({})", a.join(", "));
                        }
                    }
                    IrStmt::BvhIntersect {
                        dst_regs,
                        is_64bit,
                        node_addr,
                        ray_extent,
                        origin_or_addrs,
                    } => {
                        let a: Vec<String> = origin_or_addrs.iter().map(fmt_ir_expr).collect();
                        let _ = writeln!(
                            s,
                            "  {dst_regs} = bvh{}_intersect_ray(node={}, tmax={}, [{}])",
                            if *is_64bit { "64" } else { "" },
                            fmt_ir_expr(node_addr),
                            fmt_ir_expr(ray_extent),
                            a.join(", ")
                        );
                    }
                    IrStmt::Export { target, values, done } => {
                        let a: Vec<String> = values.iter().map(fmt_ir_expr).collect();
                        let tag = if *done { " [done]" } else { "" };
                        let _ = writeln!(s, "  export {target} = ({}){tag}", a.join(", "));
                    }
                    IrStmt::Barrier { kind } => {
                        let _ = writeln!(s, "  barrier({kind})");
                    }
                }
            }
            if let Some(ref c) = b.term_cond {
                let _ = writeln!(s, "  br_cond ({})", fmt_ir_expr(c));
            } else if let Some(ref raw) = b.term_cond_raw {
                let _ = writeln!(s, "  br_cond ({raw})");
            }
        }
        s
    }
}

pub fn fmt_ir_expr(e: &IrExpr) -> String {
    match e {
        IrExpr::Val(v) => format!("%{}", v.0),
        IrExpr::Input { name, .. } => name.clone(),
        IrExpr::ConstF32(f) => fmt_f32(*f),
        IrExpr::ConstU32(u) => {
            if *u <= 64 {
                format!("{u}u")
            } else {
                format!("{u:#x}u")
            }
        }
        IrExpr::ConstI32(i) => format!("{i}"),
        IrExpr::Unary(op, x) => {
            let xs = fmt_ir_expr(x);
            match op {
                UnOp::Neg => format!("-({xs})"),
                UnOp::Abs => format!("abs({xs})"),
                UnOp::BitNot => format!("~({xs})"),
                UnOp::LogNot => format!("!({xs})"),
                UnOp::Sqrt => format!("sqrt({xs})"),
                UnOp::Rsqrt => format!("rsqrt({xs})"),
                UnOp::Rcp => format!("rcp({xs})"),
                UnOp::Sin => format!("sin({xs})"),
                UnOp::Cos => format!("cos({xs})"),
                UnOp::Exp2 => format!("exp2({xs})"),
                UnOp::Log2 => format!("log2({xs})"),
                UnOp::Floor => format!("floor({xs})"),
                UnOp::Ceil => format!("ceil({xs})"),
                UnOp::Trunc => format!("trunc({xs})"),
                UnOp::Frac => format!("frac({xs})"),
                UnOp::Saturate => format!("saturate({xs})"),
                UnOp::FToI => format!("(int)({xs})"),
                UnOp::FToU => format!("(uint)({xs})"),
                UnOp::IToF | UnOp::UToF => format!("(float)({xs})"),
                UnOp::F16ToF32 => format!("f16tof32({xs})"),
                UnOp::F32ToF16 => format!("f32tof16({xs})"),
            }
        }
        IrExpr::Binary(op, a, b) => {
            let sa = fmt_ir_expr(a);
            let sb = fmt_ir_expr(b);
            match op {
                BinOp::Add => format!("({sa} + {sb})"),
                BinOp::Sub => format!("({sa} - {sb})"),
                BinOp::Mul => format!("({sa} * {sb})"),
                BinOp::Div => format!("({sa} / {sb})"),
                BinOp::Min => format!("min({sa}, {sb})"),
                BinOp::Max => format!("max({sa}, {sb})"),
                BinOp::BitAnd => format!("({sa} & {sb})"),
                BinOp::BitOr => format!("({sa} | {sb})"),
                BinOp::BitXor => format!("({sa} ^ {sb})"),
                BinOp::Shl => format!("({sa} << {sb})"),
                BinOp::Shr | BinOp::Ashr => format!("({sa} >> {sb})"),
                BinOp::Eq => format!("({sa} == {sb})"),
                BinOp::Ne => format!("({sa} != {sb})"),
                BinOp::Lt => format!("({sa} < {sb})"),
                BinOp::Le => format!("({sa} <= {sb})"),
                BinOp::Gt => format!("({sa} > {sb})"),
                BinOp::Ge => format!("({sa} >= {sb})"),
            }
        }
        IrExpr::Fma(a, b, c) => format!(
            "({} * {} + {})",
            fmt_ir_expr(a),
            fmt_ir_expr(b),
            fmt_ir_expr(c)
        ),
        IrExpr::Lerp(a, b, t) => format!(
            "lerp({}, {}, {})",
            fmt_ir_expr(a),
            fmt_ir_expr(b),
            fmt_ir_expr(t)
        ),
        IrExpr::Select {
            cond,
            if_true,
            if_false,
        } => format!(
            "({} ? {} : {})",
            fmt_ir_expr(cond),
            fmt_ir_expr(if_true),
            fmt_ir_expr(if_false)
        ),
        IrExpr::LoadSpilledParam {
            user_data_idx,
            slot_desc,
        } => format!("root_spilled[{user_data_idx} /* {slot_desc} */]"),
        IrExpr::Intrinsic { name, args } => {
            let a: Vec<String> = args.iter().map(fmt_ir_expr).collect();
            format!("{name}({})", a.join(", "))
        }
    }
}

pub fn fmt_f32(f: f32) -> String {
    if !f.is_finite() {
        return format!("asfloat({:#x}u)", f.to_bits());
    }
    if (f - f.round()).abs() < 1e-6 && f.abs() < 1e6 {
        format!("{:.1}", f)
    } else {
        let s = format!("{f:.6}");
        s.trim_end_matches('0').trim_end_matches('.').to_owned() + "f"
    }
}
