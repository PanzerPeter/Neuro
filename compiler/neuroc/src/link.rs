// Linking the emitted object into an executable with the system C compiler, and the
// runtimes it links in.

use anyhow::{Context, Result};
use std::path::Path;
use std::process::Command;

/// Link an object file to a native executable via the platform's C compiler,
/// which acts as a linker driver (C runtime, startup code, etc.). Windows tries
/// clang, then lld-link, then MSVC cl.exe.
///
/// `libs` is ignored: the only libraries a program asks for serve `@gpu`, which is
/// refused on Windows before anything is linked.
#[cfg(target_os = "windows")]
pub(super) fn link_object_to_executable(
    object_path: &Path,
    output_path: &Path,
    _libs: &[&str],
) -> Result<()> {
    let mut attempts: Vec<String> = Vec::new();

    log::debug!("Attempting to link with clang");
    let clang_result = Command::new("clang")
        .arg(object_path)
        .arg("-o")
        .arg(output_path)
        .arg("-Wl,/subsystem:console")
        .output();

    match clang_result {
        Ok(output) if output.status.success() => {
            log::info!("Successfully linked with clang: {}", output_path.display());
            return Ok(());
        }
        other => record_attempt(&mut attempts, "clang", other),
    }

    log::debug!("Attempting to link with lld-link");
    let lld_result = Command::new("lld-link")
        .arg(format!("/OUT:{}", output_path.display()))
        .arg("/SUBSYSTEM:CONSOLE")
        .arg("/ENTRY:main")
        .arg(object_path)
        .output();

    match lld_result {
        Ok(output) if output.status.success() => {
            log::info!(
                "Successfully linked with lld-link: {}",
                output_path.display()
            );
            return Ok(());
        }
        other => record_attempt(&mut attempts, "lld-link", other),
    }

    // Fall back to MSVC: cl.exe acts as a linker driver and locates the real
    // link.exe (not Git's `link` utility).
    log::debug!("Attempting to link with MSVC link.exe via vcvarsall.bat");

    let msvc_result = Command::new("cl")
        .arg("/nologo")
        .arg(object_path)
        .arg(format!("/Fe{}", output_path.display())) // /Fe takes no colon or space
        .arg("/link") // subsequent args go to the linker
        .arg("/SUBSYSTEM:CONSOLE")
        .arg("/ENTRY:main")
        .output();

    match msvc_result {
        Ok(output) if output.status.success() => {
            log::info!("Successfully linked with MSVC: {}", output_path.display());
            return Ok(());
        }
        other => record_attempt(&mut attempts, "cl.exe (MSVC)", other),
    }

    Err(anyhow::anyhow!(
        "No linker produced an executable. Each driver was tried in turn:\n\n{}\n\nNote: if every driver is reported as not available, install LLVM or Visual Studio; \
         a driver that ran and failed reports the real reason above.",
        attempts.join("\n\n")
    ))
    .context(format!(
        "Failed to link object file {} to executable {}",
        object_path.display(),
        output_path.display()
    ))
}

/// Link an object file to a native executable via `cc`, the Unix linker driver, adding
/// the platform libraries in `libs`.
#[cfg(not(target_os = "windows"))]
pub(super) fn link_object_to_executable(
    object_path: &Path,
    output_path: &Path,
    libs: &[&str],
) -> Result<()> {
    // cc (gcc or clang) acts as the linker driver. `-lm` is explicit because
    // `Tensor::random_normal` and the elementwise math methods emit `log`, `exp`, `tanh`,
    // `pow` and `cos`, and the C math library is a separate archive on the older glibc
    // still in wide use; it is a no-op where the platform has already folded libm into libc.
    let output = Command::new("cc")
        .arg(object_path)
        .arg("-o")
        .arg(output_path)
        .arg("-lm")
        .args(libs)
        .output()
        .context("Failed to execute cc - ensure a C compiler (gcc/clang) is installed")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(anyhow::anyhow!(
            "Linking failed:\nstdout: {}\nstderr: {}",
            stdout,
            stderr
        ))
        .context(format!(
            "Failed to link object file {} to executable {}",
            object_path.display(),
            output_path.display()
        ));
    }

    log::info!("Successfully linked with cc: {}", output_path.display());
    Ok(())
}

/// Record why one linker did not produce the executable, for the error the last one raises.
///
/// Every attempt's diagnosis is kept rather than logged and dropped. A driver that is simply
/// absent is a different failure from one that ran and could not resolve a symbol, and only
/// the last driver's message used to survive: an unresolved symbol in the object file was
/// reported as a missing Visual Studio, since the earlier drivers had already rejected it
/// for the real reason.
#[cfg(target_os = "windows")]
fn record_attempt(
    attempts: &mut Vec<String>,
    driver: &str,
    result: std::io::Result<std::process::Output>,
) {
    match result {
        Ok(output) => {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            log::debug!("{driver} linking failed");
            log::debug!("  stdout: {stdout}");
            log::debug!("  stderr: {stderr}");
            attempts.push(format!(
                "{driver}: exited with {}\n{}{}",
                output.status,
                stdout.trim_end(),
                stderr.trim_end()
            ));
        }
        Err(e) => {
            log::debug!("{driver} not available: {e}");
            attempts.push(format!("{driver}: not available ({e})"));
        }
    }
}
