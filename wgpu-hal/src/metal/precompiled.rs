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

use std::{
    format,
    path::PathBuf,
    string::String,
    sync::{PoisonError, RwLock},
    vec::Vec,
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
pub(super) fn find(key: u64) -> Option<&'static [u8]> {
    LIBRARIES
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .find(|library| library.key == key)
        .map(|library| library.metallib)
}

/// Writes `source` for [`dump_sources_to`], when a directory is set.
pub(super) fn dump(key: u64, source: &str, language_version: (u8, u8), preserve_invariance: bool) {
    let Some(directory) = DUMP
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
    else {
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
}
