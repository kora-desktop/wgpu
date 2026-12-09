//! Metal libraries compiled ahead of time from the MSL that naga writes for a pipeline.
//!
//! The first launch of an app has an empty Metal shader cache, so every library is compiled
//! from source, and the first compile also starts the compiler: hundreds of milliseconds on a
//! phone. An app can register `.metallib` files built from the same source at build time; a
//! pipeline whose generated source matches one loads it instead of compiling.
//!
//! The sources come from [`dump_sources_to`]: run the app's pipelines once with it set, then
//! compile each `<key>.metal` with the flags in `<key>.flags`, for example
//! `xcrun -sdk iphoneos metal $(cat <key>.flags) <key>.metal -o <key>.metallib`.

use alloc::{format, string::String, vec::Vec};
use core::sync::atomic::{AtomicUsize, Ordering};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLDevice, MTLLibrary};
use std::{
    path::PathBuf,
    sync::{PoisonError, RwLock},
};

/// A library compiled ahead of time.
#[derive(Clone, Copy, Debug)]
pub struct PrecompiledLibrary {
    /// The [`source_key`] of the source it was compiled from.
    pub key: u64,
    /// The `.metallib` file.
    pub metallib: &'static [u8],
}

static LIBRARIES: RwLock<Vec<PrecompiledLibrary>> = RwLock::new(Vec::new());
static DUMP: RwLock<Option<PathBuf>> = RwLock::new(None);
static LOADED: AtomicUsize = AtomicUsize::new(0);
static MISSED: AtomicUsize = AtomicUsize::new(0);
static FAILED: AtomicUsize = AtomicUsize::new(0);

/// What became of the shaders pipelines asked for, since the process started.
///
/// Every shader that is not `loaded` was compiled from source, which is what the libraries
/// are there to avoid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Shaders loaded from a registered library.
    pub loaded: usize,
    /// Shaders with no registered library for their source.
    pub missed: usize,
    /// Shaders whose library was found but the device refused it.
    pub failed: usize,
}

/// How many shaders loaded from a library, had none, or had one the device refused.
pub fn stats() -> Stats {
    Stats {
        loaded: LOADED.load(Ordering::Relaxed),
        missed: MISSED.load(Ordering::Relaxed),
        failed: FAILED.load(Ordering::Relaxed),
    }
}

/// Adds libraries that pipelines created from now on load when their source matches.
pub fn register_precompiled_libraries(libraries: &[PrecompiledLibrary]) {
    LIBRARIES
        .write()
        .unwrap_or_else(PoisonError::into_inner)
        .extend_from_slice(libraries);
}

/// Writes the source of every library compiled from now on to `directory`, as `<key>.metal`
/// with its compiler flags in `<key>.flags`; `None` stops.
pub fn dump_sources_to(directory: Option<PathBuf>) {
    *DUMP.write().unwrap_or_else(PoisonError::into_inner) = directory;
}

/// Identifies a generated source and the options it is compiled with: FNV-1a over all three,
/// so a build machine and a device agree.
pub fn source_key(source: &str, language_version: (u8, u8), preserve_invariance: bool) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let options = [
        language_version.0,
        language_version.1,
        u8::from(preserve_invariance),
    ];
    for byte in source.bytes().chain(options) {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// The registered library for `key`, if any.
fn find(key: u64) -> Option<&'static [u8]> {
    let found = LIBRARIES
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .find(|library| library.key == key)
        .map(|library| library.metallib);
    if found.is_none() {
        MISSED.fetch_add(1, Ordering::Relaxed);
    }
    found
}

/// The library registered for `key`, loaded on `device`. `None` when there is none or the
/// device refuses it, and the caller compiles the source instead.
pub(super) fn load(
    device: &ProtocolObject<dyn MTLDevice>,
    key: u64,
    entry_point: &str,
) -> Option<Retained<ProtocolObject<dyn MTLLibrary>>> {
    let Some(metallib) = find(key) else {
        log::debug!("No precompiled library {key:016x} for '{entry_point}'");
        return None;
    };
    match super::library_from_metallib::new_library_from_metallib_bytes(device, metallib) {
        Ok(library) => {
            LOADED.fetch_add(1, Ordering::Relaxed);
            Some(library)
        }
        Err(err) => {
            FAILED.fetch_add(1, Ordering::Relaxed);
            log::warn!("Loading the precompiled library {key:016x} for '{entry_point}': {err}");
            None
        }
    }
}

/// Writes `source` for [`dump_sources_to`], when a directory is set.
pub(super) fn dump(key: u64, source: &str, language_version: (u8, u8), preserve_invariance: bool) {
    let Some(directory) = DUMP.read().unwrap_or_else(PoisonError::into_inner).clone() else {
        return;
    };
    let mut flags = String::new();
    if language_version.0 >= 2 {
        flags.push_str(&format!(
            "-std=metal{}.{}",
            language_version.0, language_version.1
        ));
    }
    if preserve_invariance {
        flags.push_str(" -fpreserve-invariance");
    }
    let name = format!("{key:016x}");
    let written = std::fs::create_dir_all(&directory)
        .and_then(|()| std::fs::write(directory.join(format!("{name}.metal")), source))
        .and_then(|()| std::fs::write(directory.join(format!("{name}.flags")), flags.trim()));
    if let Err(error) = written {
        log::warn!("Writing the MSL of {name}: {error}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_covers_source_and_options() {
        let key = source_key("fragment", (3, 1), true);
        assert_eq!(key, source_key("fragment", (3, 1), true));
        assert_ne!(key, source_key("fragment ", (3, 1), true));
        assert_ne!(key, source_key("fragment", (3, 0), true));
        assert_ne!(key, source_key("fragment", (3, 1), false));
    }

    #[test]
    fn missing_library_is_counted() {
        register_precompiled_libraries(&[PrecompiledLibrary {
            key: 0x11,
            metallib: b"MTLB",
        }]);
        let before = stats();
        assert_eq!(find(0x11), Some(&b"MTLB"[..]));
        assert!(find(0x22).is_none());
        // Other tests may build pipelines at the same time, so only a lower bound.
        assert!(stats().missed > before.missed);
    }
}
