//! Opt-in: render a window's frames straight into its default framebuffer.
//!
//! By default every frame is drawn into an offscreen renderbuffer and blitted, flipped, onto the
//! window, because the GLSL wgpu generates flips Y so textures keep wgpu's top-left origin. That
//! blit reads and writes every pixel again. A surface opted in with
//! `egl::Surface::set_direct_present` draws into the window
//! instead, which leaves frames upside down in GL's bottom-left convention, so it is only used
//! where the compositor flips them back: on Android, through the window's sticky transform.
//!
//! The sticky transform is a private `ANativeWindow::perform` operation, used because the public
//! ways to get an upright frame do not hold: GL drivers set the window's buffer transform on
//! every swap, which overwrites `ANativeWindow_setBuffersTransform`, and drawing unflipped into
//! the window needs the opposite viewport, scissor, winding and `gl_FragCoord` origin for those
//! passes only, which GLES cannot change for `gl_FragCoord` (`origin_upper_left` is desktop GL).
//! It is guarded: Android 8 or later, a window backed by a `Surface`, an accepted call, and a
//! transform hint without a quarter turn (see `flip_holds`); any failure keeps the blit. The
//! flip is set before EGL connects to a new window, which keeps the hint the window had: none on
//! a new window, so drivers do not pre-rotate it.
//!
//! `WGPU_GLES_DIRECT_PRESENT` overrides the opt-in for the process: `0` turns it off, `1` on for
//! every surface, and `force` draws direct on any platform, upside down where nothing flips it,
//! for tests. On Android, `setprop debug.wgpu.gles_direct_present 0` turns it off for every app.
//! Both are read when a surface is configured, so a running app needs a force-stop to see a
//! changed property.
//!
//! The flip lasts while EGL stays connected to the window. A driver that reconnects on its own,
//! as ANGLE's Vulkan backend does when it re-creates its swapchain, clears it; every swap checks
//! that the frame still carried it, and if not that present and the next acquire report the
//! surface outdated, so the app configures it again, with the blit from then on. A context whose
//! renderer names ANGLE keeps the blit from the start.
//!
//! A direct frame needs the window's next buffer before its first draw, where the blit needs it
//! after its last. When the window's queue is full, taking it waits for the compositor to
//! release one, and everything the frame draws starts after that wait. So the take is timed
//! (`Pacing`): after one that waited, frames are drawn offscreen and copied to the window
//! unflipped, until the window hands buffers out at once again. The copy takes its buffer later
//! in the frame, so it may not wait where a direct frame would: when direct frames wait again
//! right after a return, the next offscreen spell is twice as long, up to about a second.
//!
//! Time is the signal because EGL does not tell how many buffers are out: a buffer's age counts
//! the buffers the window rotates, free or not. Both clocks start before `eglMakeCurrent`,
//! since a driver may take the buffer there, and with nothing left to flush.
//!
//! The offscreen target stays until the next configure: a full queue comes back within the
//! same scroll, and allocating it again would land on a frame that is already late. The first
//! frames after every configure are not judged, since a new size allocates new buffers.
//!
//! The window has no depth or stencil buffer and is a single color attachment, so a pass that
//! draws into it with a depth attachment or more color attachments draws into a stand-in
//! renderbuffer (`Detour`) that is copied from and back to the window.

use core::{
    ffi,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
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

/// Logs, once per process, that a full window queue sent frames offscreen.
pub(super) fn note_full_queue(wait: Duration) {
    static NOTED: AtomicBool = AtomicBool::new(false);
    if !NOTED.swap(true, Ordering::Relaxed) {
        log::info!(
            "direct present: the window had no free buffer for {wait:?}; frames draw offscreen \
             until it has one at once"
        );
    }
}

/// A take of the window's next buffer that lasted this long waited for the compositor.
///
/// A take that finds a free buffer returns in under 1 ms; one that waits returns when the
/// compositor releases a buffer, a few milliseconds into its next frame.
pub(super) const BUFFER_WAIT: Duration = Duration::from_micros(1500);

/// Decides, frame by frame, whether a direct window is drawn into or copied to.
#[derive(Debug)]
pub(super) struct Pacing {
    /// Frames whose take is not judged: the first ones allocate the window's buffers.
    warm_up: u8,
    offscreen: bool,
    /// Offscreen frames in a row whose take did not wait.
    free: u8,
    /// How many of those bring frames back to the window.
    needed: u8,
    /// Direct frames since frames came back to the window.
    since_return: Option<u8>,
}

/// Where a frame is drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Target {
    Window,
    Offscreen,
}

/// Where a swapchain's next frame is drawn. One without a `direct` window always draws
/// offscreen; a direct one only while `pacing` says so and its target exists.
pub(super) fn frame_target(direct: bool, has_offscreen: bool, pacing: &Pacing) -> Target {
    if !direct || (has_offscreen && pacing.offscreen()) {
        Target::Offscreen
    } else {
        Target::Window
    }
}

/// How `present` puts a frame on the window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ToWindow {
    /// The frame was drawn into the window.
    Drawn,
    /// Copied flipped: GL presents rows the other way. A swapchain without a direct window.
    FlippedCopy,
    /// Copied unflipped, as the compositor flips a direct window. This copy's take of the
    /// window's buffer is the one `Pacing` judges.
    TimedCopy,
}

/// How `present` puts a frame drawn into `drawn` on the window of a swapchain.
pub(super) fn to_window(direct: bool, drawn: Target, has_offscreen: bool) -> ToWindow {
    match (drawn, has_offscreen) {
        (Target::Offscreen, true) if direct => ToWindow::TimedCopy,
        (Target::Offscreen, true) => ToWindow::FlippedCopy,
        _ => ToWindow::Drawn,
    }
}

impl Default for Pacing {
    fn default() -> Self {
        Self {
            warm_up: Self::WARM_UP,
            offscreen: false,
            free: 0,
            needed: Self::FREE_FRAMES,
            since_return: None,
        }
    }
}

impl Pacing {
    const WARM_UP: u8 = 8;
    /// Offscreen frames whose take did not wait before frames draw into the window again.
    const FREE_FRAMES: u8 = 3;
    /// The most of them, about a second of frames.
    const MAX_FREE_FRAMES: u8 = 96;
    /// A wait within this many direct frames of a return doubles the next spell.
    const PROBATION: u8 = 8;

    /// Whether the next frame is drawn offscreen and copied to the window when presented.
    pub(super) fn offscreen(&self) -> bool {
        self.offscreen
    }

    /// Whether a direct swapchain needs its offscreen target created now.
    pub(super) fn needs_target(&self, has_offscreen: bool) -> bool {
        self.offscreen && !has_offscreen
    }

    /// Records how long the presented frame's take of the window's buffer lasted, `None` when
    /// it was not timed. Returns whether frames go offscreen from now.
    pub(super) fn presented(&mut self, wait: Option<Duration>) -> bool {
        let Some(wait) = wait else {
            return false;
        };
        if self.warm_up > 0 {
            self.warm_up -= 1;
            return false;
        }
        let waited = wait >= BUFFER_WAIT;
        if !self.offscreen {
            let on_probation = self.since_return.is_some_and(|n| n < Self::PROBATION);
            if let Some(n) = &mut self.since_return {
                *n = n.saturating_add(1);
            }
            if waited {
                self.needed = if on_probation {
                    self.needed.saturating_mul(2).min(Self::MAX_FREE_FRAMES)
                } else {
                    Self::FREE_FRAMES
                };
                self.offscreen = true;
                self.free = 0;
            }
            return waited;
        }
        self.free = if waited { 0 } else { self.free + 1 };
        if self.free >= self.needed {
            self.offscreen = false;
            self.since_return = Some(0);
        }
        false
    }
}

/// Whether a context with this `GL_RENDERER` reconnects to its window on its own, which clears
/// the flip: ANGLE does when it re-creates its swapchain.
pub(super) fn renderer_reconnects(renderer: &str) -> bool {
    renderer.contains("ANGLE")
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

/// Android's `NATIVE_WINDOW_TRANSFORM_*` bits. A transform flips first, then turns.
#[cfg(any(target_os = "android", test))]
const TRANSFORM_FLIP_V: u32 = 2;
#[cfg(any(target_os = "android", test))]
const TRANSFORM_ROT_90: u32 = 4;

/// Whether a sticky `FLIP_V` turns direct frames upright on a window with this transform hint.
///
/// A GL driver may pre-rotate frames by the hint and set it as the buffer transform, and
/// `Surface` sends that transform XOR the sticky one. Flips apply before the turn, so after a
/// quarter turn `FLIP_V` flips the shown frame horizontally: the frame ends up rotated 180
/// degrees. `FLIP_H` would be right there, but mirrors the frame on drivers that ignore the
/// hint, and the window does not say which kind it has. A half turn needs no change.
#[cfg(any(target_os = "android", test))]
fn flip_holds(hint: u32) -> bool {
    hint & TRANSFORM_ROT_90 == 0
}

/// Asks the compositor to flip every frame queued to `window` vertically.
///
/// Returns whether it could; the caller keeps the blit when it cannot. Call it before EGL
/// connects to a new window: `Surface` stops updating the transform hint while the flip is set.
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
    let window = window.cast();
    if !unsafe { android::set_sticky_transform(window, TRANSFORM_FLIP_V as ffi::c_int) } {
        return false;
    }
    // Read after the flip is set, which freezes the hint the driver will see.
    match unsafe { android::transform_hint(window) } {
        Some(hint) if flip_holds(hint) => true,
        hint => {
            log::info!("direct present: window transform hint {hint:?}, keeping the blit");
            unsafe { android::set_sticky_transform(window, 0) };
            false
        }
    }
}

#[cfg(not(target_os = "android"))]
pub(super) unsafe fn flip_window(_window: *mut ffi::c_void) -> bool {
    false
}

/// Whether the last frame queued to a window flipped by [`flip_window`] still carried the flip.
///
/// Reconnecting to the window clears it, and some drivers reconnect on their own: ANGLE's
/// Vulkan backend does when it re-creates its swapchain after a rotation or resize.
#[cfg(any(target_os = "android", test))]
fn flip_kept(sticky: Option<u32>) -> bool {
    sticky == Some(TRANSFORM_FLIP_V)
}

/// Checks after a swap that `window` is still flipped; the caller goes back to the blit if not.
///
/// # Safety
///
/// `window` must be a live `ANativeWindow` [`flip_window`] accepted.
#[cfg(target_os = "android")]
pub(super) unsafe fn window_still_flipped(window: *mut ffi::c_void) -> bool {
    let sticky = unsafe { android::sticky_transform(window.cast()) };
    let kept = flip_kept(sticky);
    if !kept {
        log::warn!("direct present: the window lost its flip ({sticky:?}), going back to the blit");
    }
    kept
}

#[cfg(not(target_os = "android"))]
pub(super) unsafe fn window_still_flipped(_window: *mut ffi::c_void) -> bool {
    true
}

/// Undoes [`flip_window`] before the window goes back to the blit.
///
/// # Safety
///
/// `window` must be a live `ANativeWindow`, or `None`.
pub(super) unsafe fn unflip_window(window: Option<*mut ffi::c_void>) {
    #[cfg(target_os = "android")]
    if let Some(window) = window {
        unsafe { android::set_sticky_transform(window.cast(), 0) };
    }
    #[cfg(not(target_os = "android"))]
    let _ = window;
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
    const NATIVE_WINDOW_TRANSFORM_HINT: ffi::c_int = 8;
    const NATIVE_WINDOW_STICKY_TRANSFORM: ffi::c_int = 11;
    const NATIVE_WINDOW_SURFACE: ffi::c_int = 1;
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

    /// The window's transform hint, on a window [`set_sticky_transform`] accepted.
    pub(super) unsafe fn transform_hint(window: *mut NativeWindow) -> Option<u32> {
        let query = unsafe { (*window).query }?;
        let mut hint = 0;
        let status = unsafe { query(window, NATIVE_WINDOW_TRANSFORM_HINT, &mut hint) };
        (status == 0).then_some(hint as u32)
    }

    /// The sticky transform of the last buffer queued to the window, which the window's
    /// `BufferQueue` answers.
    pub(super) unsafe fn sticky_transform(window: *mut NativeWindow) -> Option<u32> {
        let query = unsafe { (*window).query }?;
        let mut sticky = 0;
        let status = unsafe { query(window, NATIVE_WINDOW_STICKY_TRANSFORM, &mut sticky) };
        (status == 0).then_some(sticky as u32)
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

    const TRANSFORM_FLIP_H: u32 = 1;
    type Matrix = [[i32; 2]; 2];
    const UPRIGHT: Matrix = [[1, 0], [0, 1]];
    const ROT_180: u32 = TRANSFORM_FLIP_H | TRANSFORM_FLIP_V;
    const ROT_270: u32 = ROT_180 | TRANSFORM_ROT_90;

    fn mul(a: Matrix, b: Matrix) -> Matrix {
        let at = |i: usize, j: usize| a[i][0] * b[0][j] + a[i][1] * b[1][j];
        [[at(0, 0), at(0, 1)], [at(1, 0), at(1, 1)]]
    }

    /// AOSP `ui::Transform::set(flags)` without its translation: `FLIP_V`, then `FLIP_H`, then
    /// `ROT_90` clockwise, on y-down coordinates.
    fn matrix(flags: u32) -> Matrix {
        let mut m = UPRIGHT;
        if flags & TRANSFORM_FLIP_V != 0 {
            m = mul([[1, 0], [0, -1]], m);
        }
        if flags & TRANSFORM_FLIP_H != 0 {
            m = mul([[-1, 0], [0, 1]], m);
        }
        if flags & TRANSFORM_ROT_90 != 0 {
            m = mul([[0, -1], [1, 0]], m);
        }
        m
    }

    /// How the compositor shows a direct frame (rows bottom-up) that the driver pre-rotated by
    /// `prerotation`, sent with `Surface`'s `prerotation ^ sticky`.
    fn shown(prerotation: u32, sticky: u32) -> Matrix {
        let undo = matrix(prerotation);
        let undo = [[undo[0][0], undo[1][0]], [undo[0][1], undo[1][1]]];
        let drawn = mul(undo, matrix(TRANSFORM_FLIP_V));
        mul(matrix(prerotation ^ sticky), drawn)
    }

    #[test]
    fn flip_v_is_upright_without_a_quarter_turn() {
        for prerotation in [0, ROT_180] {
            assert!(flip_holds(prerotation));
            assert_eq!(
                shown(prerotation, TRANSFORM_FLIP_V),
                UPRIGHT,
                "{prerotation}"
            );
        }
        // A driver that ignores a half-turn hint.
        assert_eq!(shown(0, TRANSFORM_FLIP_V), UPRIGHT);
    }

    #[test]
    fn a_quarter_turn_hint_keeps_the_blit() {
        for hint in [TRANSFORM_ROT_90, ROT_270] {
            assert!(!flip_holds(hint));
            // What landscape showed on a PowerVR phone: the pre-rotated frame upside down.
            assert_eq!(shown(hint, TRANSFORM_FLIP_V), matrix(ROT_180), "{hint}");
            // FLIP_H is upright on a driver that pre-rotates, mirrored on one that does not.
            assert_eq!(shown(hint, TRANSFORM_FLIP_H), UPRIGHT, "{hint}");
            assert_ne!(shown(0, TRANSFORM_FLIP_H), UPRIGHT);
        }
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

    fn ms(tenths: u64) -> Option<Duration> {
        Some(Duration::from_micros(tenths * 100))
    }

    fn warm() -> Pacing {
        let mut pacing = Pacing::default();
        for _ in 0..Pacing::WARM_UP {
            assert!(!pacing.presented(ms(40)));
        }
        assert!(!pacing.offscreen());
        pacing
    }

    #[test]
    fn the_first_frames_may_wait_for_their_buffers() {
        let mut pacing = warm();
        assert!(!pacing.presented(ms(2)));
        assert!(!pacing.offscreen());
    }

    #[test]
    fn a_take_that_waited_sends_the_next_frames_offscreen() {
        let mut pacing = warm();
        // What the Motorola traces show: 0.15 ms with a free buffer, 3 ms with a full queue.
        assert!(!pacing.presented(ms(2)));
        assert!(pacing.presented(ms(30)));
        assert!(pacing.offscreen());
        // A copy whose take waits too says so only once.
        assert!(!pacing.presented(ms(27)));
        assert!(pacing.offscreen());
    }

    /// Offscreen frames until the window is drawn into again, with takes that do not wait.
    fn spell(pacing: &mut Pacing) -> u32 {
        let mut frames = 0;
        while pacing.offscreen() {
            pacing.presented(ms(2));
            frames += 1;
        }
        frames
    }

    #[test]
    fn three_takes_that_did_not_wait_bring_frames_back() {
        let mut pacing = warm();
        pacing.presented(ms(30));
        assert_eq!(spell(&mut pacing), 3);
    }

    #[test]
    fn a_wait_right_after_a_return_doubles_the_spell() {
        let mut pacing = warm();
        pacing.presented(ms(30));
        assert_eq!(spell(&mut pacing), 3);
        // The copy did not wait where the direct frame does: the queue is still full.
        pacing.presented(ms(30));
        assert_eq!(spell(&mut pacing), 6);
        pacing.presented(ms(2));
        pacing.presented(ms(30));
        assert_eq!(spell(&mut pacing), 12);
        for expected in [24, 48, 96, 96] {
            pacing.presented(ms(30));
            assert_eq!(spell(&mut pacing), expected);
        }
        // Eight direct frames without a wait: the next one starts over.
        for _ in 0..8 {
            assert!(!pacing.presented(ms(2)));
        }
        pacing.presented(ms(30));
        assert_eq!(spell(&mut pacing), 3);
    }

    #[test]
    fn a_seventh_direct_frame_after_a_return_is_still_on_probation() {
        let mut pacing = warm();
        pacing.presented(ms(30));
        spell(&mut pacing);
        for _ in 0..7 {
            pacing.presented(ms(2));
        }
        pacing.presented(ms(30));
        assert_eq!(spell(&mut pacing), 6);
    }

    #[test]
    fn only_a_direct_swapchain_with_a_target_follows_the_pacing() {
        let mut pacing = warm();
        assert_eq!(frame_target(false, true, &pacing), Target::Offscreen);
        assert_eq!(frame_target(true, false, &pacing), Target::Window);
        assert_eq!(frame_target(true, true, &pacing), Target::Window);
        pacing.presented(ms(30));
        assert_eq!(frame_target(true, true, &pacing), Target::Offscreen);
        // The target is created by the present that saw the wait; until then, the window.
        assert_eq!(frame_target(true, false, &pacing), Target::Window);
        assert_eq!(frame_target(false, true, &pacing), Target::Offscreen);
        spell(&mut pacing);
        assert_eq!(frame_target(true, true, &pacing), Target::Window);
    }

    #[test]
    fn only_an_offscreen_frame_is_copied_and_only_a_direct_copy_is_timed() {
        use {Target::*, ToWindow::*};
        // The compositor flips a direct window, so its copy must not.
        assert_eq!(to_window(true, Offscreen, true), TimedCopy);
        assert_eq!(to_window(false, Offscreen, true), FlippedCopy);
        // A direct frame drawn while the target exists is not covered by a stale copy.
        assert_eq!(to_window(true, Window, true), Drawn);
        assert_eq!(to_window(true, Window, false), Drawn);
    }

    #[test]
    fn the_offscreen_target_is_created_once() {
        let mut pacing = warm();
        assert!(!pacing.needs_target(false));
        pacing.presented(ms(30));
        assert!(pacing.needs_target(false));
        assert!(!pacing.needs_target(true));
        spell(&mut pacing);
        assert!(!pacing.needs_target(false));
    }

    #[test]
    fn frames_draw_direct_again_after_takes_that_did_not_wait() {
        let mut pacing = warm();
        pacing.presented(ms(30));
        pacing.presented(ms(2));
        pacing.presented(ms(2));
        // One wait starts the count again.
        pacing.presented(ms(30));
        assert!(pacing.offscreen());
        assert_eq!(spell(&mut pacing), 3);
    }

    #[test]
    fn a_frame_that_was_not_timed_changes_nothing() {
        let mut pacing = warm();
        assert!(!pacing.presented(None));
        assert!(!pacing.offscreen());
        pacing.presented(ms(30));
        for _ in 0..10 {
            pacing.presented(None);
        }
        assert!(pacing.offscreen());
        // Nor does it count as warm-up.
        let mut cold = Pacing::default();
        for _ in 0..20 {
            cold.presented(None);
        }
        assert!(!cold.presented(ms(30)));
    }

    #[test]
    fn angle_keeps_the_blit() {
        assert!(renderer_reconnects(
            "ANGLE (Samsung Xclipse 940) on Vulkan 1.3.279"
        ));
        assert!(!renderer_reconnects("Mali-G57 MC2"));
        assert!(!renderer_reconnects("PowerVR Rogue GE8320"));
    }

    #[test]
    fn a_frame_without_the_flip_goes_back_to_the_blit() {
        assert!(flip_kept(Some(TRANSFORM_FLIP_V)));
        // Reconnecting clears the sticky transform.
        assert!(!flip_kept(Some(0)));
        // A window that cannot say keeps the blit too.
        assert!(!flip_kept(None));
        assert!(!flip_kept(Some(TRANSFORM_FLIP_V | TRANSFORM_ROT_90)));
    }
}
