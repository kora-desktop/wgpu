//! Opt-in: render a window's frames straight into its default framebuffer.
//!
//! By default every frame is drawn into an offscreen renderbuffer and blitted, flipped, onto the
//! window, because the GLSL wgpu generates flips Y so textures keep wgpu's top-left origin. That
//! blit reads and writes every pixel again. With `WGPU_GLES_DIRECT_PRESENT=1` (or, on Android,
//! `setprop debug.wgpu.gles_direct_present 1`) frames are drawn into the window as they are, which
//! leaves them upside down in GL's bottom-left convention, and the compositor is asked to flip them:
//! on Android through the window's sticky transform, which the EGL driver's own per-frame
//! `setBuffersTransform` call does not reset. Where no such flip exists the window shows the
//! frame upside down, so the switch is only honoured on Android unless
//! `WGPU_GLES_DIRECT_PRESENT=force`.

use core::ffi;

/// What the switch asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Request {
    Off,
    /// Direct where the compositor can flip the frame.
    On,
    /// Direct everywhere, upside down where nothing flips it (tests and benches).
    Force,
}

pub(super) fn parse(value: Option<&str>) -> Request {
    match value.map(str::trim) {
        Some("1" | "true" | "on") => Request::On,
        Some("force") => Request::Force,
        _ => Request::Off,
    }
}

pub(super) fn request() -> Request {
    let env = std::env::var("WGPU_GLES_DIRECT_PRESENT").ok();
    if env.is_some() {
        return parse(env.as_deref());
    }
    #[cfg(target_os = "android")]
    {
        return parse(android::property("debug.wgpu.gles_direct_present").as_deref());
    }
    #[allow(unreachable_code)]
    Request::Off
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
/// Returns whether it could; the caller falls back to the blit when it cannot.
///
/// # Safety
///
/// `window` must be a live `ANativeWindow`.
#[cfg(target_os = "android")]
pub(super) unsafe fn flip_window(window: *mut ffi::c_void) -> bool {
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

    // From AOSP `system/window.h`: the layout of `ANativeWindow` up to `perform`, which is
    // part of the vendor ABI, and the private sticky-transform operation `Surface` implements.
    // `Surface::queueBuffer` sends `transform ^ stickyTransform`, so the driver setting the
    // plain transform each frame leaves the flip in place.
    const NATIVE_WINDOW_SET_BUFFERS_STICKY_TRANSFORM: ffi::c_int = 17;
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
        query: *const ffi::c_void,
        perform: Option<
            unsafe extern "C" fn(
                window: *mut NativeWindow,
                operation: ffi::c_int,
                ...
            ) -> ffi::c_int,
        >,
    }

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
        let Some(perform) = native.perform else {
            return false;
        };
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_switch() {
        assert_eq!(parse(None), Request::Off);
        assert_eq!(parse(Some("")), Request::Off);
        assert_eq!(parse(Some("0")), Request::Off);
        assert_eq!(parse(Some("1")), Request::On);
        assert_eq!(parse(Some(" 1\n")), Request::On);
        assert_eq!(parse(Some("force")), Request::Force);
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
