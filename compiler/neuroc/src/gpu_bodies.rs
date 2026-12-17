// Kernel and tensor bodies: which functions run on the GPU, compiling their MLIR bodies for
// the host and the device, and the guards they report through.

use super::{Target, render_diagnostic, render_labeled};
use anyhow::{Context, Result};
use shared_types::SourceMap;

/// The `@gpu` functions in `hir`, `fallback: true` ones included, and the `@kernel` ones.
pub(super) fn gpu_functions(
    hir: &neuro_hir::HirProgram,
) -> impl Iterator<Item = &neuro_hir::HirFunction> {
    hir.items.iter().filter_map(|item| match item {
        neuro_hir::HirItem::Function(f) if f.target.has_gpu_body() => Some(f),
        _ => None,
    })
}

/// The tensor bodies `mlir-backend` computes, for the LLVM backend to link in place of
/// its own: the host ones, and the `@gpu` ones as kernels for `gpu`. A failure lowering a
/// host body is a compiler bug, so it stops the build rather than quietly handing the
/// body back to the LLVM backend, which would hide it. A `@gpu` body that cannot become
/// a kernel is the user's error, reported at its function.
pub(super) fn tensor_bodies(
    hir: &neuro_hir::HirProgram,
    sources: &SourceMap,
    target: &Target,
    overflow: mlir_backend::Overflow,
) -> Result<Vec<llvm_backend::ExternalBodies>> {
    let gpu = &target.gpu;
    let host = mlir_backend::lower_for_link(hir, overflow, target.cpu.vector_bytes())
        .map_err(|e| anyhow::anyhow!("MLIR lowering error: {}", e))
        .context("Failed to lower tensor bodies through MLIR")?;
    // Every tensor operation is outlined for MLIR to compute, and the LLVM backend has no
    // loop of its own to fall back on, so one MLIR did not lower is a compiler bug.
    for item in &hir.items {
        if let neuro_hir::HirItem::Function(f) = item
            && f.target.outlined()
            && !host
                .functions
                .iter()
                .any(|(function, _)| *function == f.name)
        {
            let message = format!(
                "internal error: no MLIR body computes the tensor operation `{}`",
                f.name
            );
            eprintln!("{}\n", render_diagnostic(sources, &message, f.span));
            anyhow::bail!("a tensor operation has no MLIR lowering");
        }
    }
    let mut bodies = vec![llvm_backend::ExternalBodies {
        llvm_ir: host.llvm_ir,
        functions: host.functions,
        memory: llvm_backend::BodyMemory::Host,
        guards: body_guards(host.guards),
    }];
    // A tensor operation outlined to run where its operands live wants a GPU body too,
    // though lacking one is no error.
    let follows_operands = hir.items.iter().any(|item| {
        matches!(item, neuro_hir::HirItem::Function(f) if f.target == neuro_hir::HirTarget::FollowsOperands)
    });
    if gpu_functions(hir).next().is_none() && !follows_operands {
        return Ok(bodies);
    }
    // The runtime opens the vendor library with `dlopen`, which Windows does not have,
    // and neither vendor ships a driver for macOS. A bare `@gpu` body cannot fall back to
    // the host, which is what the attribute forbids; a `fallback: true` one can, with a
    // warning.
    if cfg!(not(target_os = "linux")) {
        if without_gpu_bodies(
            hir,
            sources,
            "needs a GPU, which only Linux builds reach",
            "only Linux builds reach a GPU",
        ) {
            anyhow::bail!("`@gpu` and `@kernel` compile on Linux only");
        }
        return Ok(bodies);
    }

    let chip = gpu.chip.clone();
    let target = match gpu.vendor {
        llvm_backend::GpuVendor::Nvidia => mlir_backend::GpuTarget::Nvidia { chip },
        llvm_backend::GpuVendor::Amd => mlir_backend::GpuTarget::Amd { chip },
    };
    let device = mlir_backend::lower_for_gpu(hir, &target, overflow).map_err(|e| {
        match &e {
            mlir_backend::MlirError::GpuBodiesNotLowered(functions) => {
                for (name, span) in functions {
                    let message = format!("`@gpu` function '{name}' cannot become a GPU kernel");
                    eprintln!("{}\n", render_diagnostic(sources, &message, *span));
                }
            }
            mlir_backend::MlirError::KernelBodiesNotLowered(refusals) => {
                for refusal in refusals {
                    let message = format!(
                        "`@kernel` function '{}' cannot lower {} to the GPU",
                        refusal.function, refusal.what
                    );
                    eprintln!("{}\n", render_diagnostic(sources, &message, refusal.span));
                }
            }
            _ => {}
        }
        anyhow::anyhow!("MLIR lowering error: {}", e)
    })?;
    // A traversal whose function has no device form, one passed through a local among
    // them, runs on the host even for a device operand, after copying it there.
    for item in &hir.items {
        if let neuro_hir::HirItem::Function(f) = item
            && f.target == neuro_hir::HirTarget::FollowsOperands
            && f.params
                .iter()
                .any(|param| matches!(param.ty, neuro_hir::HirType::Function { .. }))
            && !device.functions.iter().any(|(name, _)| *name == f.name)
        {
            let message = "this traversal's function has no GPU form, so on a device tensor \
                it runs on the host, after copying the tensor there";
            eprintln!("{}\n", render_labeled("warning", sources, message, f.span));
        }
    }
    bodies.push(llvm_backend::ExternalBodies {
        llvm_ir: device.llvm_ir,
        functions: device.functions,
        memory: llvm_backend::BodyMemory::Device,
        guards: body_guards(device.guards),
    });
    Ok(bodies)
}

/// The checks of each linked symbol, as the LLVM backend raises them.
pub(super) fn body_guards(
    guards: Vec<(String, Vec<mlir_backend::Guard>)>,
) -> Vec<(String, Vec<llvm_backend::BodyGuard>)> {
    let kind = |kind| match kind {
        mlir_backend::GuardKind::Overflow => llvm_backend::BodyGuardKind::Overflow,
        mlir_backend::GuardKind::DivisionByZero => llvm_backend::BodyGuardKind::DivisionByZero,
        mlir_backend::GuardKind::RemainderByZero => llvm_backend::BodyGuardKind::RemainderByZero,
        mlir_backend::GuardKind::ShiftOverflow => llvm_backend::BodyGuardKind::ShiftOverflow,
        mlir_backend::GuardKind::RangeStep => llvm_backend::BodyGuardKind::RangeStep,
        mlir_backend::GuardKind::IndexOutOfBounds => llvm_backend::BodyGuardKind::IndexOutOfBounds,
    };
    guards
        .into_iter()
        .map(|(symbol, checks)| {
            let checks = checks
                .into_iter()
                .map(|guard| llvm_backend::BodyGuard {
                    kind: kind(guard.kind),
                    offset: guard.offset,
                })
                .collect();
            (symbol, checks)
        })
        .collect()
}

/// Report the `@gpu` functions of a build that cannot give them GPU bodies, each at its
/// declaration. A bare one is an error, `problem` completing its sentence. A `fallback:
/// true` one still builds with its host body, so it is a warning, saying `why` it will
/// never reach a GPU. Returns whether any function was refused.
pub(super) fn without_gpu_bodies(
    hir: &neuro_hir::HirProgram,
    sources: &SourceMap,
    problem: &str,
    why: &str,
) -> bool {
    let mut refused = false;
    for function in gpu_functions(hir) {
        let name = &function.name;
        let (label, message) = match function.target {
            neuro_hir::HirTarget::GpuOrHost => (
                "warning",
                format!("`@gpu(fallback: true)` function '{name}' always runs on the host: {why}"),
            ),
            neuro_hir::HirTarget::Kernel { .. } => {
                refused = true;
                ("error", format!("`@kernel` function '{name}' {problem}"))
            }
            _ => {
                refused = true;
                ("error", format!("`@gpu` function '{name}' {problem}"))
            }
        };
        eprintln!(
            "{}\n",
            render_labeled(label, sources, &message, function.span)
        );
    }
    refused
}
