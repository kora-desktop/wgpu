//! Opt-in: render a window's frames straight into its default framebuffer.
//!
//! By default every frame is drawn into an offscreen renderbuffer and blitted, flipped, onto the
//! window, because the GLSL wgpu generates flips Y so textures keep wgpu's top-left origin. That
//! blit reads and writes every pixel again. A surface opted in with
//! [`Surface::set_direct_present`](super::Surface::set_direct_present) draws into the window
//! instead, which leaves frames upside down in GL's bottom-left convention, so it is only used
//! where the compositor flips them back: on Android, through the window's sticky transform.
//!
//! The sticky transform is a private `ANativeWindow::perform` operation, used because the public
//! ways to get an upright frame do not hold: GL drivers set the window's buffer transform on
//! every swap, which overwrites `ANativeWindow_setBuffersTransform`, and drawing unflipped into
//! the window needs the opposite viewport, scissor, winding and `gl_FragCoord` origin for those
//! passes only, which GLES cannot change for `gl_FragCoord` (`origin_upper_left` is desktop GL).
//! It is guarded: Android 8 or later, a window backed by a `Surface`, and an accepted call; any
//! failure keeps the blit.
//!
//! `WGPU_GLES_DIRECT_PRESENT` overrides the opt-in for the process: `0` turns it off, `1` on for
//! every surface, and `force` draws direct on any platform, upside down where nothing flips it,
//! for tests. On Android, `setprop debug.wgpu.gles_direct_present 0` turns it off for every app.
//!
//! The window has no depth or stencil buffer and is a single color attachment, so a pass that
//! draws into it with a depth attachment or more color attachments draws into a stand-in
//! renderbuffer ([`Detour`]) that is copied from and back to the window.

use core::{
    ffi,
    sync::atomic::{AtomicBool, Ordering},
};

/// A window a swapchain draws into directly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub(super) surface: khronos_egl::Surface,
    /// The adapter turned `FRAMEBUFFER_SRGB` on.
    pub(super) srgb_toggle: bool,
    /// The swapchain format has no sRGB encoding.
    pub(super) linear: bool,
}

impl Window {
    /// Whether `FRAMEBUFFER_SRGB` goes off while drawing into the window, since desktop GL
    /// would encode writes to a linear format on an sRGB-capable window.
    pub(super) fn linear_writes(&self) -> bool {
        self.srgb_toggle && self.linear
    }
}

/// The renderbuffer that stands in for a window in passes that need a framebuffer object.
#[derive(Debug)]
pub(super) struct Detour {
    pub(super) renderbuffer: glow::Renderbuffer,
    pub(super) format: wgt::TextureFormat,
    pub(super) size: (u32, u32),
}

/// Logs, once per process, that a pass needed the [`Detour`].
pub(super) fn note_detour() {
    static NOTED: AtomicBool = AtomicBool::new(false);
    if !NOTED.swap(true, Ordering::Relaxed) {
        log::warn!(
            "direct present: a pass draws into the window with a depth attachment or several \
             color attachments; it draws offscreen and is copied to the window"
        );
    }
}

/// A switch's value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Switch {
    Unset,
    Off,
    On,
    Force,
}

pub(super) fn parse(value: Option<&str>) -> Switch {
    match value.map(str::trim) {
        Some("0" | "false" | "off") => Switch::Off,
        Some("1" | "true" | "on") => Switch::On,
        Some("force") => Switch::Force,
        _ => Switch::Unset,
    }
}

/// What a surface asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Want {
    Blit,
    /// Direct where the compositor can flip the frame.
    Direct,
    /// Direct everywhere, upside down where nothing flips it.
    Force,
}

/// Combines the surface's opt-in, the process switch and the system-wide switch, which can
/// only turn it off.
pub(super) fn decide(opted_in: bool, process: Switch, system: Switch) -> Want {
    match (process, system) {
        (Switch::Force, _) => Want::Force,
        (Switch::Off, _) | (_, Switch::Off) => Want::Blit,
        (Switch::On, _) => Want::Direct,
        _ if opted_in => Want::Direct,
        _ => Want::Blit,
    }
}

pub(super) fn want(opted_in: bool) -> Want {
    let process = parse(std::env::var("WGPU_GLES_DIRECT_PRESENT").ok().as_deref());
    #[cfg(target_os = "android")]
    let system = parse(android::property("debug.wgpu.gles_direct_present").as_deref());
    #[cfg(not(target_os = "android"))]
    let system = Switch::Unset;
    decide(opted_in, process, system)
}

/// A damage rectangle in wgpu's top-left convention, as EGL's bottom-left `[x, y, w, h]`.
///
/// The blitted frame is flipped on the way to the window, so its rows count from the other end;
/// the direct frame keeps wgpu's rows as GL rows.
pub(super) fn egl_damage(rect: &wgt::Rect<u32>, height: u32, direct: bool) -> [ffi::c_int; 4] {
    let y = if direct {
        rect.y
    } else {
        height - rect.y - rect.h
    };
    [
        rect.x as ffi::c_int,
        y as ffi::c_int,
        rect.w as ffi::c_int,
        rect.h as ffi::c_int,
    ]
}

/// Asks the compositor to flip every frame queued to `window` vertically.
///
/// Returns whether it could; the caller keeps the blit when it cannot.
///
/// # Safety
///
/// `window` must be a live `ANativeWindow`.
#[cfg(target_os = "android")]
pub(super) unsafe fn flip_window(window: *mut ffi::c_void) -> bool {
    let api = android::api_level();
    if api < android::MIN_API_LEVEL {
        log::info!("direct present: Android API {api}, keeping the blit");
        return false;
    }
    unsafe { android::set_sticky_transform(window.cast(), android::TRANSFORM_FLIP_V) }
}

#[cfg(not(target_os = "android"))]
pub(super) unsafe fn flip_window(_window: *mut ffi::c_void) -> bool {
    false
}

/// Undoes [`flip_window`] before the window goes back to the blit.
///
/// # Safety
///
/// `window` must be a live `ANativeWindow`.
#[cfg(target_os = "android")]
pub(super) unsafe fn unflip_window(window: *mut ffi::c_void) {
    unsafe { android::set_sticky_transform(window.cast(), 0) };
}

#[cfg(target_os = "android")]
mod android {
    use core::ffi;

    /// Android 8, from which the `ANativeWindow` layout below is part of the stable vendor ABI.
    pub(super) const MIN_API_LEVEL: u32 = 26;

    // From AOSP `system/window.h`: the layout of `ANativeWindow` up to `perform`, and the
    // private sticky-transform operation `Surface` implements. `Surface::queueBuffer` sends
    // `transform ^ stickyTransform`, so the driver setting the plain transform each frame
    // leaves the flip in place.
    const NATIVE_WINDOW_SET_BUFFERS_STICKY_TRANSFORM: ffi::c_int = 17;
    const NATIVE_WINDOW_CONCRETE_TYPE: ffi::c_int = 5;
    const NATIVE_WINDOW_SURFACE: ffi::c_int = 1;
    pub(super) const TRANSFORM_FLIP_V: ffi::c_int = 2;
    const ANDROID_NATIVE_WINDOW_MAGIC: ffi::c_int = ((b'_' as ffi::c_int) << 24)
        | ((b'w' as ffi::c_int) << 16)
        | ((b'n' as ffi::c_int) << 8)
        | b'd' as ffi::c_int;

    #[repr(C)]
    struct NativeBase {
        magic: ffi::c_int,
        version: ffi::c_int,
        reserved: [*mut ffi::c_void; 4],
        inc_ref: *const ffi::c_void,
        dec_ref: *const ffi::c_void,
    }

    #[repr(C)]
    pub(super) struct NativeWindow {
        common: NativeBase,
        flags: u32,
        min_swap_interval: ffi::c_int,
        max_swap_interval: ffi::c_int,
        xdpi: f32,
        ydpi: f32,
        oem: [isize; 4],
        set_swap_interval: *const ffi::c_void,
        dequeue_buffer_deprecated: *const ffi::c_void,
        lock_buffer_deprecated: *const ffi::c_void,
        queue_buffer_deprecated: *const ffi::c_void,
        query: Option<
            unsafe extern "C" fn(
                window: *const NativeWindow,
                what: ffi::c_int,
                value: *mut ffi::c_int,
            ) -> ffi::c_int,
        >,
        perform: Option<
            unsafe extern "C" fn(
                window: *mut NativeWindow,
                operation: ffi::c_int,
                ...
            ) -> ffi::c_int,
        >,
    }

    /// Sets the sticky transform of a window backed by a `Surface`; returns whether it took.
    pub(super) unsafe fn set_sticky_transform(
        window: *mut NativeWindow,
        transform: ffi::c_int,
    ) -> bool {
        if window.is_null() {
            return false;
        }
        let native = unsafe { &*window };
        if native.common.magic != ANDROID_NATIVE_WINDOW_MAGIC {
            log::warn!("direct present: not an ANativeWindow, keeping the blit");
            return false;
        }
        let (Some(query), Some(perform)) = (native.query, native.perform) else {
            return false;
        };
        let mut concrete_type = -1;
        let status = unsafe { query(window, NATIVE_WINDOW_CONCRETE_TYPE, &mut concrete_type) };
        if status != 0 || concrete_type != NATIVE_WINDOW_SURFACE {
            log::warn!(
                "direct present: window type {concrete_type} ({status}) is not a Surface, \
                 keeping the blit"
            );
            return false;
        }
        let status = unsafe {
            perform(
                window,
                NATIVE_WINDOW_SET_BUFFERS_STICKY_TRANSFORM,
                transform,
            )
        };
        if status != 0 {
            log::warn!("direct present: sticky transform refused ({status}), keeping the blit");
        }
        status == 0
    }

    unsafe extern "C" {
        fn __system_property_get(name: *const ffi::c_char, value: *mut ffi::c_char) -> ffi::c_int;
    }

    pub(super) fn property(name: &str) -> Option<alloc::string::String> {
        let name = alloc::ffi::CString::new(name).ok()?;
        // PROP_VALUE_MAX is 92.
        let mut value: [ffi::c_char; 92] = [0; 92];
        let len = unsafe { __system_property_get(name.as_ptr(), value.as_mut_ptr()) };
        if len <= 0 {
            return None;
        }
        let value = unsafe { ffi::CStr::from_ptr(value.as_ptr()) };
        Some(value.to_string_lossy().into_owned())
    }

    pub(super) fn api_level() -> u32 {
        property("ro.build.version.sdk")
            .and_then(|level| level.trim().parse().ok())
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_switch() {
        assert_eq!(parse(None), Switch::Unset);
        assert_eq!(parse(Some("")), Switch::Unset);
        assert_eq!(parse(Some("0")), Switch::Off);
        assert_eq!(parse(Some("1")), Switch::On);
        assert_eq!(parse(Some(" 1\n")), Switch::On);
        assert_eq!(parse(Some("force")), Switch::Force);
    }

    #[test]
    fn only_the_surface_or_the_process_turns_it_on() {
        use Switch::*;
        assert_eq!(decide(false, Unset, Unset), Want::Blit);
        assert_eq!(decide(true, Unset, Unset), Want::Direct);
        // The system-wide switch can only turn it off.
        assert_eq!(decide(false, Unset, On), Want::Blit);
        assert_eq!(decide(true, Unset, Off), Want::Blit);
        assert_eq!(decide(true, Off, Unset), Want::Blit);
        assert_eq!(decide(false, On, Unset), Want::Direct);
        assert_eq!(decide(false, On, Off), Want::Blit);
        assert_eq!(decide(false, Force, Off), Want::Force);
    }

    #[test]
    fn damage_follows_the_rows_each_path_writes() {
        let rect = wgt::Rect {
            x: 4,
            y: 10,
            w: 20,
            h: 30,
        };
        // The blit flips rows: a rect 10 px from the top is 60 px from the bottom of 100.
        assert_eq!(egl_damage(&rect, 100, false), [4, 60, 20, 30]);
        // Direct: GL row y holds wgpu row y; the compositor's flip puts it back on top.
        assert_eq!(egl_damage(&rect, 100, true), [4, 10, 20, 30]);
    }
}
