use alloc::{string::String, sync::Arc, vec::Vec};
use core::{
    ffi,
    mem::ManuallyDrop,
    ptr,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

use glow::HasContext;
use hashbrown::HashMap;
use wgpu_sync::{Lazy, MappedMutexGuard, Mutex, MutexGuard, RwLock};

/// The amount of time to wait while trying to obtain a lock to the adapter context
const CONTEXT_LOCK_TIMEOUT_SECS: u64 = 6;

const EGL_BUFFER_AGE_EXT: i32 = 0x313D;
const EGL_CONTEXT_FLAGS_KHR: i32 = 0x30FC;
const EGL_CONTEXT_OPENGL_DEBUG_BIT_KHR: i32 = 0x0001;
const EGL_CONTEXT_OPENGL_ROBUST_ACCESS_EXT: i32 = 0x30BF;
const EGL_PLATFORM_WAYLAND_KHR: u32 = 0x31D8;
const EGL_PLATFORM_X11_KHR: u32 = 0x31D5;
const EGL_PLATFORM_XCB_EXT: u32 = 0x31DC;
const EGL_PLATFORM_XCB_SCREEN_EXT: u32 = 0x31DE;
const EGL_PLATFORM_ANGLE_ANGLE: u32 = 0x3202;
const EGL_PLATFORM_ANGLE_NATIVE_PLATFORM_TYPE_ANGLE: u32 = 0x348F;
const EGL_PLATFORM_ANGLE_DEBUG_LAYERS_ENABLED: u32 = 0x3451;
const EGL_PLATFORM_SURFACELESS_MESA: u32 = 0x31DD;
const EGL_GL_COLORSPACE_KHR: u32 = 0x309D;
const EGL_GL_COLORSPACE_SRGB_KHR: u32 = 0x3089;

#[cfg(not(Emscripten))]
type EglInstance = khronos_egl::DynamicInstance<khronos_egl::EGL1_4>;

#[cfg(Emscripten)]
type EglInstance = khronos_egl::Instance<khronos_egl::Static>;

type EglLabel = *const ffi::c_void;

#[allow(clippy::upper_case_acronyms)]
type EGLDEBUGPROCKHR = Option<
    unsafe extern "system" fn(
        error: khronos_egl::Enum,
        command: *const ffi::c_char,
        message_type: u32,
        thread_label: EglLabel,
        object_label: EglLabel,
        message: *const ffi::c_char,
    ),
>;

const EGL_DEBUG_MSG_CRITICAL_KHR: u32 = 0x33B9;
const EGL_DEBUG_MSG_ERROR_KHR: u32 = 0x33BA;
const EGL_DEBUG_MSG_WARN_KHR: u32 = 0x33BB;
const EGL_DEBUG_MSG_INFO_KHR: u32 = 0x33BC;

type EglDebugMessageControlFun = unsafe extern "system" fn(
    proc: EGLDEBUGPROCKHR,
    attrib_list: *const khronos_egl::Attrib,
) -> ffi::c_int;

type EglSwapBuffersWithDamageFun = unsafe extern "system" fn(
    display: *const ffi::c_void,
    surface: *const ffi::c_void,
    rects: *const ffi::c_int,
    n_rects: ffi::c_int,
) -> ffi::c_uint;

unsafe extern "system" fn egl_debug_proc(
    error: khronos_egl::Enum,
    command_raw: *const ffi::c_char,
    message_type: u32,
    _thread_label: EglLabel,
    _object_label: EglLabel,
    message_raw: *const ffi::c_char,
) {
    let log_severity = match message_type {
        EGL_DEBUG_MSG_CRITICAL_KHR | EGL_DEBUG_MSG_ERROR_KHR => log::Level::Error,
        EGL_DEBUG_MSG_WARN_KHR => log::Level::Warn,
        // We intentionally suppress info messages down to debug
        // so that users are not inundated with info messages from
        // the runtime.
        EGL_DEBUG_MSG_INFO_KHR => log::Level::Debug,
        _ => log::Level::Trace,
    };
    let command = unsafe { ffi::CStr::from_ptr(command_raw) }.to_string_lossy();
    let message = if message_raw.is_null() {
        "".into()
    } else {
        unsafe { ffi::CStr::from_ptr(message_raw) }.to_string_lossy()
    };

    log::log!(log_severity, "EGL '{command}' code 0x{error:x}: {message}",);
}

#[derive(Clone, Copy, Debug)]
enum SrgbFrameBufferKind {
    /// No support for SRGB surface
    None,
    /// Using EGL 1.5's support for colorspaces
    Core,
    /// Using EGL_KHR_gl_colorspace
    Khr,
}

/// Choose GLES framebuffer configuration.
fn choose_config(
    egl: &EglInstance,
    display: khronos_egl::Display,
    srgb_kind: SrgbFrameBufferKind,
) -> Result<(khronos_egl::Config, bool), crate::InstanceError> {
    //TODO: EGL_SLOW_CONFIG
    let tiers = [
        (
            "off-screen",
            &[
                khronos_egl::SURFACE_TYPE,
                khronos_egl::PBUFFER_BIT,
                khronos_egl::RENDERABLE_TYPE,
                khronos_egl::OPENGL_ES2_BIT,
            ][..],
        ),
        (
            "presentation",
            &[khronos_egl::SURFACE_TYPE, khronos_egl::WINDOW_BIT][..],
        ),
        #[cfg(not(target_os = "android"))]
        (
            "native-render",
            &[khronos_egl::NATIVE_RENDERABLE, khronos_egl::TRUE as _][..],
        ),
    ];

    let mut attributes = Vec::with_capacity(9);
    for tier_max in (0..tiers.len()).rev() {
        let name = tiers[tier_max].0;
        log::debug!("\tTrying {name}");

        attributes.clear();
        let mut surface_type = 0;
        for &(_, tier_attr) in tiers[..=tier_max].iter() {
            for attribute in tier_attr.chunks_exact(2) {
                if attribute[0] == khronos_egl::SURFACE_TYPE {
                    surface_type |= attribute[1];
                } else {
                    attributes.extend_from_slice(attribute);
                }
            }
        }
        // Duplicate EGL attribute keys are undefined and make Mesa return no configs.
        attributes.extend_from_slice(&[khronos_egl::SURFACE_TYPE, surface_type]);
        // make sure the Alpha is enough to support sRGB
        match srgb_kind {
            SrgbFrameBufferKind::None => {}
            _ => {
                attributes.push(khronos_egl::ALPHA_SIZE);
                attributes.push(8);
            }
        }
        attributes.push(khronos_egl::NONE);

        match egl.choose_first_config(display, &attributes) {
            Ok(Some(config)) => {
                if tier_max == 1 {
                    //Note: this has been confirmed to malfunction on Intel+NV laptops,
                    // but also on Angle.
                    log::info!("EGL says it can present to the window but not natively",);
                }
                // Android emulator can't natively present either.
                let tier_threshold =
                    if cfg!(target_os = "android") || cfg!(windows) || cfg!(target_env = "ohos") {
                        1
                    } else {
                        2
                    };
                return Ok((config, tier_max >= tier_threshold));
            }
            Ok(None) => {
                log::debug!("No config found!");
            }
            Err(e) => {
                log::error!("error in choose_first_config: {e:?}");
            }
        }
    }

    // TODO: include diagnostic details that are currently logged
    Err(crate::InstanceError::new(String::from(
        "unable to find an acceptable EGL framebuffer configuration",
    )))
}

#[derive(Clone, Debug)]
struct EglContext {
    instance: Arc<EglInstance>,
    version: (i32, i32),
    display: khronos_egl::Display,
    raw: khronos_egl::Context,
    pbuffer: Option<khronos_egl::Surface>,
    /// The window a direct-present pass last drew into: made current instead of `pbuffer`, so
    /// the default framebuffer stays that window across submissions.
    draw_surface: Arc<Mutex<Option<khronos_egl::Surface>>>,
    /// Whether the driver tells a window buffer's age, which has it take the buffer.
    buffer_age: bool,
    /// How long the last direct pass waited for its window's buffer, for that window's present.
    window_wait: Arc<Mutex<Option<(khronos_egl::Surface, Duration)>>>,
}

impl EglContext {
    /// Has the driver take the next buffer of `surface`, which must be current, and returns the
    /// time since `start`. Android's own renderer takes its buffer the same way.
    fn take_window_buffer(
        &self,
        surface: khronos_egl::Surface,
        start: std::time::Instant,
    ) -> Option<Duration> {
        if !self.buffer_age {
            return None;
        }
        let _ = self
            .instance
            .query_surface(self.display, surface, EGL_BUFFER_AGE_EXT);
        Some(start.elapsed())
    }

    fn make_current(&self) {
        let surface = (*self.draw_surface.lock()).or(self.pbuffer);
        self.instance
            .make_current(self.display, surface, surface, Some(self.raw))
            .unwrap();
    }

    fn unmake_current(&self) {
        self.instance
            .make_current(self.display, None, None, None)
            .unwrap();
    }
}

/// A wrapper around a [`glow::Context`] and the required EGL context that uses locking to guarantee
/// exclusive access when shared with multiple threads.
#[derive(Debug)]
pub struct AdapterContext {
    glow: Mutex<ManuallyDrop<glow::Context>>,
    egl: Option<EglContext>,
    compile: Option<CompileContexts>,
}

unsafe impl Sync for AdapterContext {}
unsafe impl Send for AdapterContext {}

impl AdapterContext {
    pub fn is_owned(&self) -> bool {
        self.egl.is_some()
    }

    /// Returns the EGL instance.
    ///
    /// This provides access to EGL functions and the ability to load GL and EGL extension functions.
    pub fn egl_instance(&self) -> Option<&EglInstance> {
        self.egl.as_ref().map(|egl| &*egl.instance)
    }

    /// Returns the EGLDisplay corresponding to the adapter context.
    ///
    /// Returns [`None`] if the adapter was externally created.
    pub fn raw_display(&self) -> Option<&khronos_egl::Display> {
        self.egl.as_ref().map(|egl| &egl.display)
    }

    /// Returns the EGL version the adapter context was created with.
    ///
    /// Returns [`None`] if the adapter was externally created.
    pub fn egl_version(&self) -> Option<(i32, i32)> {
        self.egl.as_ref().map(|egl| egl.version)
    }

    /// Makes `surface` the default framebuffer of the locked context, and of later locks.
    /// `flush` runs first when the surface changes, so the switch has nothing left to flush
    /// while the take of the window's buffer is timed.
    pub(super) fn bind_window(&self, surface: khronos_egl::Surface, flush: impl FnOnce()) {
        let Some(egl) = self.egl.as_ref() else {
            return;
        };
        let mut current = egl.draw_surface.lock();
        if *current == Some(surface) {
            return;
        }
        flush();
        // From here: some drivers take the buffer when the window is made current.
        let start = std::time::Instant::now();
        match egl
            .instance
            .make_current(egl.display, Some(surface), Some(surface), Some(egl.raw))
        {
            Ok(()) => {
                *current = Some(surface);
                if let Some(wait) = egl.take_window_buffer(surface, start) {
                    *egl.window_wait.lock() = Some((surface, wait));
                }
            }
            Err(e) => log::error!("make_current(window) failed: {e}"),
        }
    }

    pub fn raw_context(&self) -> *mut ffi::c_void {
        match self.egl {
            Some(ref egl) => egl.raw.as_ptr(),
            None => ptr::null_mut(),
        }
    }
}

impl Drop for AdapterContext {
    fn drop(&mut self) {
        struct CurrentGuard<'a>(&'a EglContext);
        impl Drop for CurrentGuard<'_> {
            fn drop(&mut self) {
                self.0.unmake_current();
            }
        }

        // Context must be current when dropped. See safety docs on
        // `glow::HasContext`.
        //
        // NOTE: This is only set to `None` by `Adapter::new_external` which
        // requires the context to be current when anything that may be holding
        // the `Arc<AdapterShared>` is dropped.
        let _guard = self.egl.as_ref().map(|egl| {
            egl.make_current();
            CurrentGuard(egl)
        });
        let glow = self.glow.get_mut();
        // SAFETY: Field not used after this.
        unsafe { ManuallyDrop::drop(glow) };
    }
}

struct EglContextLock<'a> {
    instance: &'a Arc<EglInstance>,
    display: khronos_egl::Display,
}

/// A guard containing a lock to an [`AdapterContext`], while the GL context is kept current.
#[expect(missing_debug_implementations)]
pub struct AdapterContextLock<'a> {
    glow: MutexGuard<'a, ManuallyDrop<glow::Context>>,
    egl: Option<EglContextLock<'a>>,
}

impl<'a> core::ops::Deref for AdapterContextLock<'a> {
    type Target = glow::Context;

    fn deref(&self) -> &Self::Target {
        &self.glow
    }
}

impl<'a> Drop for AdapterContextLock<'a> {
    fn drop(&mut self) {
        if let Some(egl) = self.egl.take() {
            if let Err(err) = egl.instance.make_current(egl.display, None, None, None) {
                log::error!("Failed to make EGL context current: {err:?}");
            }
        }
    }
}

impl AdapterContext {
    /// Get's the [`glow::Context`] without waiting for a lock
    ///
    /// # Safety
    ///
    /// This should only be called when you have manually made sure that the current thread has made
    /// the EGL context current and that no other thread also has the EGL context current.
    /// Additionally, you must manually make the EGL context **not** current after you are done with
    /// it, so that future calls to `lock()` will not fail.
    ///
    /// > **Note:** Calling this function **will** still lock the [`glow::Context`] which adds an
    /// > extra safe-guard against accidental concurrent access to the context.
    pub unsafe fn get_without_egl_lock(&self) -> MappedMutexGuard<'_, glow::Context> {
        let guard = self
            .glow
            .try_lock_for(Duration::from_secs(CONTEXT_LOCK_TIMEOUT_SECS))
            .expect("Could not lock adapter context. This is most-likely a deadlock.");
        MutexGuard::map(guard, |glow| &mut **glow)
    }

    /// Obtain a lock to the EGL context and get handle to the [`glow::Context`] that can be used to
    /// do rendering.
    #[track_caller]
    pub fn lock<'a>(&'a self) -> AdapterContextLock<'a> {
        let glow = self
            .glow
            // Don't lock forever. If it takes longer than 1 second to get the lock we've got a
            // deadlock and should panic to show where we got stuck
            .try_lock_for(Duration::from_secs(CONTEXT_LOCK_TIMEOUT_SECS))
            .expect("Could not lock adapter context. This is most-likely a deadlock.");

        let egl = self.egl.as_ref().map(|egl| {
            egl.make_current();
            EglContextLock {
                instance: &egl.instance,
                display: egl.display,
            }
        });

        AdapterContextLock { glow, egl }
    }

    /// Makes current on this thread a context that shares objects with this one, for compiling
    /// pipelines without holding [`lock`](Self::lock), so a compile never stalls a frame.
    ///
    /// Returns [`None`] where no such context can be made; use [`lock`](Self::lock) then.
    /// Dropping the guard waits for the context's work, so what it linked is complete before
    /// another context uses it.
    pub(super) fn lock_compile(&self) -> Option<CompileContextLock<'_>> {
        let contexts = self.compile.as_ref()?;
        let context = contexts.acquire()?;
        Some(CompileContextLock {
            contexts,
            context: Some(context),
        })
    }
}

/// The most contexts compiling at once; each thread building a pipeline holds one.
const MAX_COMPILE_CONTEXTS: usize = 4;

/// Contexts sharing objects with an [`AdapterContext`], made when a pipeline build needs one.
struct CompileContexts {
    instance: Arc<EglInstance>,
    display: khronos_egl::Display,
    share: khronos_egl::Context,
    config: khronos_egl::Config,
    api: khronos_egl::Enum,
    attributes: Vec<khronos_egl::Int>,
    surfaceless: bool,
    /// GL functions by name, as the adapter's context loaded them: EGL gives every context of a
    /// display the same pointers, and looking each up again costs milliseconds on Android.
    functions: HashMap<String, usize>,
    pool: std::sync::Mutex<CompilePool>,
    freed: std::sync::Condvar,
}

impl core::fmt::Debug for CompileContexts {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CompileContexts").finish_non_exhaustive()
    }
}

#[derive(Default)]
struct CompilePool {
    idle: Vec<CompileContext>,
    count: usize,
    /// Set when the driver refused a context, so later builds use the adapter's at once.
    failed: bool,
}

struct CompileContext {
    raw: khronos_egl::Context,
    pbuffer: Option<khronos_egl::Surface>,
    glow: ManuallyDrop<glow::Context>,
}

impl CompileContexts {
    fn lock_pool(&self) -> std::sync::MutexGuard<'_, CompilePool> {
        self.pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Takes an idle context, or makes one, current on this thread.
    fn acquire(&self) -> Option<CompileContext> {
        let mut pool = self.lock_pool();
        loop {
            if pool.failed {
                return None;
            }
            if let Some(context) = pool.idle.pop() {
                drop(pool);
                if let Err(error) = self.make_current(Some(&context)) {
                    log::warn!("Making a GL compile context current failed: {error:?}");
                    let mut pool = self.lock_pool();
                    pool.failed = true;
                    pool.idle.push(context);
                    self.freed.notify_all();
                    return None;
                }
                return Some(context);
            }
            if pool.count < MAX_COMPILE_CONTEXTS {
                pool.count += 1;
                break;
            }
            pool = self
                .freed
                .wait(pool)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        drop(pool);

        match self.create() {
            Ok(context) => Some(context),
            Err(error) => {
                log::warn!("No shared GL context for compiling pipelines: {error:?}");
                let mut pool = self.lock_pool();
                pool.count -= 1;
                pool.failed = true;
                self.freed.notify_all();
                None
            }
        }
    }

    fn create(&self) -> Result<CompileContext, khronos_egl::Error> {
        profiling::scope!("create GL compile context");
        self.instance.bind_api(self.api)?;
        let raw = self.instance.create_context(
            self.display,
            self.config,
            Some(self.share),
            &self.attributes,
        )?;
        let pbuffer = if self.surfaceless {
            None
        } else {
            let attributes = [
                khronos_egl::WIDTH,
                1,
                khronos_egl::HEIGHT,
                1,
                khronos_egl::NONE,
            ];
            match self
                .instance
                .create_pbuffer_surface(self.display, self.config, &attributes)
            {
                Ok(surface) => Some(surface),
                Err(error) => {
                    let _ = self.instance.destroy_context(self.display, raw);
                    return Err(error);
                }
            }
        };
        if let Err(error) = self
            .instance
            .make_current(self.display, pbuffer, pbuffer, Some(raw))
        {
            if let Some(surface) = pbuffer {
                let _ = self.instance.destroy_surface(self.display, surface);
            }
            let _ = self.instance.destroy_context(self.display, raw);
            return Err(error);
        }
        let glow = unsafe {
            glow::Context::from_loader_function(|name| {
                self.functions
                    .get(name)
                    .map_or(ptr::null(), |&function| function as *const _)
            })
        };
        Ok(CompileContext {
            raw,
            pbuffer,
            glow: ManuallyDrop::new(glow),
        })
    }

    fn make_current(&self, context: Option<&CompileContext>) -> Result<(), khronos_egl::Error> {
        // The thread's bound API picks the context that a release lets go of.
        self.instance.bind_api(self.api)?;
        match context {
            Some(context) => self.instance.make_current(
                self.display,
                context.pbuffer,
                context.pbuffer,
                Some(context.raw),
            ),
            None => self.instance.make_current(self.display, None, None, None),
        }
    }

    fn release(&self, context: CompileContext) {
        if let Err(error) = self.make_current(None) {
            log::error!("Failed to release a GL compile context: {error:?}");
        }
        self.lock_pool().idle.push(context);
        self.freed.notify_one();
    }
}

impl Drop for CompileContexts {
    fn drop(&mut self) {
        let idle = core::mem::take(
            &mut self
                .pool
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .idle,
        );
        for mut context in idle {
            // glow must drop with its context current.
            if self.make_current(Some(&context)).is_ok() {
                unsafe { ManuallyDrop::drop(&mut context.glow) };
                let _ = self.make_current(None);
            }
            if let Some(surface) = context.pbuffer {
                let _ = self.instance.destroy_surface(self.display, surface);
            }
            if let Err(error) = self.instance.destroy_context(self.display, context.raw) {
                log::warn!("Error in destroy_context: {error:?}");
            }
        }
    }
}

/// A guard holding a [`CompileContexts`] context current on this thread.
pub(super) struct CompileContextLock<'a> {
    contexts: &'a CompileContexts,
    context: Option<CompileContext>,
}

impl core::ops::Deref for CompileContextLock<'_> {
    type Target = glow::Context;

    fn deref(&self) -> &Self::Target {
        &self.context.as_ref().unwrap().glow
    }
}

impl Drop for CompileContextLock<'_> {
    fn drop(&mut self) {
        if let Some(context) = self.context.take() {
            // Another context may use a program only once its link completed here, and one still
            // bound here would outlive its deletion.
            unsafe {
                context.glow.use_program(None);
                context.glow.finish();
            }
            self.contexts.release(context);
        }
    }
}

#[derive(Debug)]
struct Inner {
    /// Note: the context contains a dummy pbuffer (1x1).
    /// Required for `eglMakeCurrent` on platforms that doesn't supports `EGL_KHR_surfaceless_context`.
    egl: EglContext,
    version: (i32, i32),
    supports_native_window: bool,
    config: khronos_egl::Config,
    /// The client API and attributes `egl` was created with, which a context sharing its
    /// objects must repeat.
    api: khronos_egl::Enum,
    context_attributes: Vec<khronos_egl::Int>,
    /// Method by which the framebuffer should support srgb
    srgb_kind: SrgbFrameBufferKind,
    swap_buffers_with_damage: Option<EglSwapBuffersWithDamageFun>,
}

#[cfg(send_sync)]
unsafe impl Send for Inner {}
#[cfg(send_sync)]
unsafe impl Sync for Inner {}

// Different calls to `eglGetPlatformDisplay` may return the same `Display`, making it a global
// state of all our `EglContext`s. This forces us to track the number of such context to prevent
// terminating the display if it's currently used by another `EglContext`.
static DISPLAYS_REFERENCE_COUNT: Lazy<Mutex<HashMap<usize, usize>>> = Lazy::new(Default::default);

fn initialize_display(
    egl: &EglInstance,
    display: khronos_egl::Display,
) -> Result<(i32, i32), khronos_egl::Error> {
    let mut guard = DISPLAYS_REFERENCE_COUNT.lock();
    *guard.entry(display.as_ptr() as usize).or_default() += 1;

    // We don't need to check the reference count here since according to the `eglInitialize`
    // documentation, initializing an already initialized EGL display connection has no effect
    // besides returning the version numbers.
    egl.initialize(display)
}

fn terminate_display(
    egl: &EglInstance,
    display: khronos_egl::Display,
) -> Result<(), khronos_egl::Error> {
    let key = &(display.as_ptr() as usize);
    let mut guard = DISPLAYS_REFERENCE_COUNT.lock();
    let count_ref = guard
        .get_mut(key)
        .expect("Attempted to decref a display before incref was called");

    if *count_ref > 1 {
        *count_ref -= 1;

        Ok(())
    } else {
        guard.remove(key);

        egl.terminate(display)
    }
}

fn instance_err<E: core::error::Error + Send + Sync + 'static>(
    message: impl Into<String>,
) -> impl FnOnce(E) -> crate::InstanceError {
    move |e| crate::InstanceError::with_source(message.into(), e)
}

impl Inner {
    fn create(
        flags: wgt::InstanceFlags,
        egl: Arc<EglInstance>,
        display: khronos_egl::Display,
        force_gles_minor_version: wgt::Gles3MinorVersion,
    ) -> Result<Self, crate::InstanceError> {
        let version = {
            profiling::scope!("eglInitialize");
            initialize_display(&egl, display)
                .map_err(instance_err("failed to initialize EGL display connection"))?
        };
        let vendor = egl
            .query_string(Some(display), khronos_egl::VENDOR)
            .map_err(instance_err("failed to query EGL vendor"))?;
        let display_extensions = egl
            .query_string(Some(display), khronos_egl::EXTENSIONS)
            .map_err(instance_err("failed to query EGL display extensions"))?
            .to_string_lossy();
        log::debug!("Display vendor {vendor:?}, version {version:?}",);
        log::debug!(
            "Display extensions: {:#?}",
            display_extensions.split_whitespace().collect::<Vec<_>>()
        );

        let srgb_kind = if version >= (1, 5) {
            log::debug!("\tEGL surface: +srgb");
            SrgbFrameBufferKind::Core
        } else if display_extensions.contains("EGL_KHR_gl_colorspace") {
            log::debug!("\tEGL surface: +srgb khr");
            SrgbFrameBufferKind::Khr
        } else {
            log::debug!("\tEGL surface: -srgb");
            SrgbFrameBufferKind::None
        };

        let swap_buffers_with_damage =
            if display_extensions.contains("EGL_KHR_swap_buffers_with_damage") {
                egl.get_proc_address("eglSwapBuffersWithDamageKHR")
            } else if display_extensions.contains("EGL_EXT_swap_buffers_with_damage") {
                egl.get_proc_address("eglSwapBuffersWithDamageEXT")
            } else {
                None
            }
            .map(|address| unsafe {
                core::mem::transmute::<extern "system" fn(), EglSwapBuffersWithDamageFun>(address)
            });
        if swap_buffers_with_damage.is_some() {
            log::debug!("\tEGL surface: +swap_buffers_with_damage");
        } else {
            log::debug!("\tEGL surface: -swap_buffers_with_damage");
        }

        if log::max_level() >= log::LevelFilter::Trace {
            log::trace!("Configurations:");
            let config_count = egl
                .get_config_count(display)
                .map_err(instance_err("failed to get config count"))?;
            let mut configurations = Vec::with_capacity(config_count);
            egl.get_configs(display, &mut configurations)
                .map_err(instance_err("failed to get configs"))?;
            for &config in configurations.iter() {
                log::trace!("\tCONFORMANT=0x{:X?}, RENDERABLE=0x{:X?}, NATIVE_RENDERABLE=0x{:X?}, SURFACE_TYPE=0x{:X?}, ALPHA_SIZE={:?}",
                    egl.get_config_attrib(display, config, khronos_egl::CONFORMANT),
                    egl.get_config_attrib(display, config, khronos_egl::RENDERABLE_TYPE),
                    egl.get_config_attrib(display, config, khronos_egl::NATIVE_RENDERABLE),
                    egl.get_config_attrib(display, config, khronos_egl::SURFACE_TYPE),
                    egl.get_config_attrib(display, config, khronos_egl::ALPHA_SIZE),
                );
            }
        }

        let (config, supports_native_window) = choose_config(&egl, display, srgb_kind)?;

        let supports_opengl = if version >= (1, 4) {
            let client_apis = egl
                .query_string(Some(display), khronos_egl::CLIENT_APIS)
                .map_err(instance_err("failed to query EGL client APIs string"))?
                .to_string_lossy();
            client_apis
                .split(' ')
                .any(|client_api| client_api == "OpenGL")
        } else {
            false
        };

        let mut khr_context_flags = 0;
        let supports_khr_context = display_extensions.contains("EGL_KHR_create_context");

        let mut context_attributes = vec![];
        let mut gl_context_attributes = vec![];
        let mut gles_context_attributes = vec![];
        gl_context_attributes.push(khronos_egl::CONTEXT_MAJOR_VERSION);
        gl_context_attributes.push(3);
        gl_context_attributes.push(khronos_egl::CONTEXT_MINOR_VERSION);
        gl_context_attributes.push(3);
        if supports_opengl && force_gles_minor_version != wgt::Gles3MinorVersion::Automatic {
            log::warn!("Ignoring specified GLES minor version as OpenGL is used");
        }
        gles_context_attributes.push(khronos_egl::CONTEXT_MAJOR_VERSION);
        gles_context_attributes.push(3); // Request GLES 3.0 or higher
        if force_gles_minor_version != wgt::Gles3MinorVersion::Automatic {
            gles_context_attributes.push(khronos_egl::CONTEXT_MINOR_VERSION);
            gles_context_attributes.push(match force_gles_minor_version {
                wgt::Gles3MinorVersion::Automatic => unreachable!(),
                wgt::Gles3MinorVersion::Version0 => 0,
                wgt::Gles3MinorVersion::Version1 => 1,
                wgt::Gles3MinorVersion::Version2 => 2,
            });
        }
        if flags.contains(wgt::InstanceFlags::DEBUG) {
            if version >= (1, 5) {
                log::debug!("\tEGL context: +debug");
                context_attributes.push(khronos_egl::CONTEXT_OPENGL_DEBUG);
                context_attributes.push(khronos_egl::TRUE as _);
            } else if supports_khr_context {
                log::debug!("\tEGL context: +debug KHR");
                khr_context_flags |= EGL_CONTEXT_OPENGL_DEBUG_BIT_KHR;
            } else {
                log::debug!("\tEGL context: -debug");
            }
        }

        if khr_context_flags != 0 {
            context_attributes.push(EGL_CONTEXT_FLAGS_KHR);
            context_attributes.push(khr_context_flags);
        }

        gl_context_attributes.extend(&context_attributes);
        gles_context_attributes.extend(&context_attributes);

        let (context, api, attributes) = {
            #[derive(Copy, Clone)]
            enum Robustness {
                Core,
                Ext,
            }

            let robustness = if version >= (1, 5) {
                Some(Robustness::Core)
            } else if display_extensions.contains("EGL_EXT_create_context_robustness") {
                Some(Robustness::Ext)
            } else {
                None
            };

            let create_context = |api, base_attributes: &[khronos_egl::Int]| {
                egl.bind_api(api)?;

                let mut robustness = robustness;
                loop {
                    let robustness_attributes = match robustness {
                        Some(Robustness::Core) => {
                            vec![
                                khronos_egl::CONTEXT_OPENGL_ROBUST_ACCESS,
                                khronos_egl::TRUE as _,
                                khronos_egl::NONE,
                            ]
                        }
                        Some(Robustness::Ext) => {
                            vec![
                                EGL_CONTEXT_OPENGL_ROBUST_ACCESS_EXT,
                                khronos_egl::TRUE as _,
                                khronos_egl::NONE,
                            ]
                        }
                        None => vec![khronos_egl::NONE],
                    };

                    let mut context_attributes = base_attributes.to_vec();
                    context_attributes.extend(&robustness_attributes);

                    match egl.create_context(display, config, None, &context_attributes) {
                        Ok(context) => {
                            match robustness {
                                Some(Robustness::Core) => {
                                    log::debug!("\tEGL context: +robust access");
                                }
                                Some(Robustness::Ext) => {
                                    log::debug!("\tEGL context: +robust access EXT");
                                }
                                None => {
                                    log::debug!("\tEGL context: -robust access");
                                }
                            }
                            return Ok((context, api, context_attributes));
                        }

                        // Robust access context creation can fail with different error codes
                        // depending on the EGL path. Retry with a lower robustness level.
                        Err(
                            khronos_egl::Error::BadAttribute
                            | khronos_egl::Error::BadMatch
                            | khronos_egl::Error::BadConfig,
                        ) if robustness.is_some() => {
                            robustness = match robustness {
                                Some(Robustness::Core)
                                    if display_extensions
                                        .contains("EGL_EXT_create_context_robustness") =>
                                {
                                    Some(Robustness::Ext)
                                }
                                _ => None,
                            };
                            continue;
                        }

                        Err(e) => return Err(e),
                    }
                }
            };

            let result = if supports_opengl {
                create_context(khronos_egl::OPENGL_API, &gl_context_attributes).or_else(
                    |gl_error| {
                        log::debug!("Failed to create desktop OpenGL context: {gl_error}, falling back to OpenGL ES");
                        create_context(khronos_egl::OPENGL_ES_API, &gles_context_attributes)
                    },
                )
            } else {
                create_context(khronos_egl::OPENGL_ES_API, &gles_context_attributes)
            };

            result.map_err(|e| {
                crate::InstanceError::with_source(
                    String::from("unable to create OpenGL or GLES 3.x context"),
                    e,
                )
            })
        }?;

        // Testing if context can be binded without surface
        // and creating dummy pbuffer surface if not.
        let pbuffer = if version >= (1, 5)
            || display_extensions.contains("EGL_KHR_surfaceless_context")
            || cfg!(Emscripten)
        {
            log::debug!("\tEGL context: +surfaceless");
            None
        } else {
            let attributes = [
                khronos_egl::WIDTH,
                1,
                khronos_egl::HEIGHT,
                1,
                khronos_egl::NONE,
            ];
            egl.create_pbuffer_surface(display, config, &attributes)
                .map(Some)
                .map_err(|e| {
                    crate::InstanceError::with_source(
                        String::from("error in create_pbuffer_surface"),
                        e,
                    )
                })?
        };

        Ok(Self {
            egl: EglContext {
                instance: egl,
                display,
                raw: context,
                pbuffer,
                draw_surface: Arc::default(),
                buffer_age: display_extensions.contains("EGL_EXT_buffer_age"),
                window_wait: Arc::default(),
                version,
            },
            version,
            supports_native_window,
            config,
            api,
            context_attributes: attributes,
            srgb_kind,
            swap_buffers_with_damage,
        })
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        // ERROR: Since EglContext is erroneously Clone, these handles could be copied and
        // accidentally used elsewhere outside of Inner, despite us assuming ownership and
        // destroying the handles here.
        if let Err(e) = self
            .egl
            .instance
            .destroy_context(self.egl.display, self.egl.raw)
        {
            log::warn!("Error in destroy_context: {e:?}");
        }

        if let Err(e) = terminate_display(&self.egl.instance, self.egl.display) {
            log::warn!("Error in terminate: {e:?}");
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum WindowKind {
    Wayland,
    X11,
    AngleX11,
    Unknown,
}

#[derive(Clone, Debug)]
struct WindowSystemInterface {
    kind: WindowKind,
}

#[derive(Debug)]
pub struct Instance {
    wsi: WindowSystemInterface,
    flags: wgt::InstanceFlags,
    options: wgt::GlBackendOptions,
    inner: Mutex<Inner>,
}

impl Instance {
    pub fn raw_display(&self) -> khronos_egl::Display {
        self.inner
            .try_lock()
            .expect("Could not lock instance. This is most-likely a deadlock.")
            .egl
            .display
    }

    /// Returns the version of the EGL display.
    pub fn egl_version(&self) -> (i32, i32) {
        self.inner
            .try_lock()
            .expect("Could not lock instance. This is most-likely a deadlock.")
            .version
    }
}

#[cfg(send_sync)]
static_assertions::assert_impl_all!(Instance: Send, Sync);

impl crate::Instance for Instance {
    type A = super::Api;

    unsafe fn init(desc: &crate::InstanceDescriptor<'_>) -> Result<Self, crate::InstanceError> {
        use raw_window_handle::RawDisplayHandle as Rdh;

        profiling::scope!("Init OpenGL (EGL) Backend");
        #[cfg(Emscripten)]
        let egl_result: Result<EglInstance, khronos_egl::Error> =
            Ok(khronos_egl::Instance::new(khronos_egl::Static));

        #[cfg(not(Emscripten))]
        let egl_result = if cfg!(windows) {
            unsafe {
                khronos_egl::DynamicInstance::<khronos_egl::EGL1_4>::load_required_from_filename(
                    "libEGL.dll",
                )
            }
        } else if cfg!(target_vendor = "apple") {
            unsafe {
                khronos_egl::DynamicInstance::<khronos_egl::EGL1_4>::load_required_from_filename(
                    "libEGL.dylib",
                )
            }
        } else {
            unsafe { khronos_egl::DynamicInstance::<khronos_egl::EGL1_4>::load_required() }
        };
        let egl = egl_result
            .map(Arc::new)
            .map_err(instance_err("unable to open libEGL"))?;

        let client_extensions = egl.query_string(None, khronos_egl::EXTENSIONS);

        let client_ext_str = match client_extensions {
            Ok(ext) => ext.to_string_lossy().into_owned(),
            Err(_) => String::new(),
        };
        log::debug!(
            "Client extensions: {:#?}",
            client_ext_str.split_whitespace().collect::<Vec<_>>()
        );

        #[cfg(not(Emscripten))]
        let egl1_5 = egl.upcast::<khronos_egl::EGL1_5>();

        #[cfg(Emscripten)]
        let egl1_5: Option<&Arc<EglInstance>> = Some(&egl);

        let (display, wsi_kind) = match (desc.display.map(|d| d.as_raw()), egl1_5) {
            (Some(Rdh::Windows(_)) | None, Some(egl))
                if cfg!(windows)
                    && client_ext_str.contains("EGL_ANGLE_platform_angle")
                    && client_ext_str.contains("EGL_ANGLE_platform_angle_d3d") =>
            {
                log::debug!("Using Angle platform with D3D11");
                const EGL_PLATFORM_ANGLE_TYPE_ANGLE: u32 = 0x3203;
                const EGL_PLATFORM_ANGLE_TYPE_D3D11_ANGLE: u32 = 0x3208;
                let display_attributes = [
                    EGL_PLATFORM_ANGLE_TYPE_ANGLE as khronos_egl::Attrib,
                    EGL_PLATFORM_ANGLE_TYPE_D3D11_ANGLE as khronos_egl::Attrib,
                    EGL_PLATFORM_ANGLE_DEBUG_LAYERS_ENABLED as khronos_egl::Attrib,
                    usize::from(desc.flags.contains(wgt::InstanceFlags::VALIDATION)),
                    khronos_egl::ATTRIB_NONE,
                ];
                let display = unsafe {
                    egl.get_platform_display(
                        EGL_PLATFORM_ANGLE_ANGLE,
                        khronos_egl::DEFAULT_DISPLAY,
                        &display_attributes,
                    )
                }
                .map_err(instance_err("failed to get Angle D3D11 display"))?;
                (display, WindowKind::Unknown)
            }
            (Some(Rdh::Wayland(wayland_display_handle)), Some(egl))
                if client_ext_str.contains("EGL_EXT_platform_wayland") =>
            {
                log::debug!("Using Wayland platform");
                let display_attributes = [khronos_egl::ATTRIB_NONE];
                let display = unsafe {
                    egl.get_platform_display(
                        EGL_PLATFORM_WAYLAND_KHR,
                        wayland_display_handle.display.as_ptr(),
                        &display_attributes,
                    )
                }
                .map_err(instance_err("failed to get Wayland display"))?;
                (display, WindowKind::Wayland)
            }
            (Some(Rdh::Xlib(xlib_display_handle)), Some(egl))
                if client_ext_str.contains("EGL_EXT_platform_x11") =>
            {
                log::debug!("Using X11 platform");
                let display_attributes = [khronos_egl::ATTRIB_NONE];
                let display = unsafe {
                    egl.get_platform_display(
                        EGL_PLATFORM_X11_KHR,
                        xlib_display_handle
                            .display
                            .map_or(khronos_egl::DEFAULT_DISPLAY, ptr::NonNull::as_ptr),
                        &display_attributes,
                    )
                }
                .map_err(instance_err("failed to get X11 display"))?;
                (display, WindowKind::X11)
            }
            (Some(Rdh::Xlib(xlib_display_handle)), Some(egl))
                if client_ext_str.contains("EGL_ANGLE_platform_angle") =>
            {
                log::debug!("Using Angle platform with X11");
                let display_attributes = [
                    EGL_PLATFORM_ANGLE_NATIVE_PLATFORM_TYPE_ANGLE as khronos_egl::Attrib,
                    EGL_PLATFORM_X11_KHR as khronos_egl::Attrib,
                    EGL_PLATFORM_ANGLE_DEBUG_LAYERS_ENABLED as khronos_egl::Attrib,
                    usize::from(desc.flags.contains(wgt::InstanceFlags::VALIDATION)),
                    khronos_egl::ATTRIB_NONE,
                ];
                let display = unsafe {
                    egl.get_platform_display(
                        EGL_PLATFORM_ANGLE_ANGLE,
                        xlib_display_handle
                            .display
                            .map_or(khronos_egl::DEFAULT_DISPLAY, ptr::NonNull::as_ptr),
                        &display_attributes,
                    )
                }
                .map_err(instance_err("failed to get Angle display"))?;
                (display, WindowKind::AngleX11)
            }
            (Some(Rdh::Xcb(xcb_display_handle)), Some(egl))
                if client_ext_str.contains("EGL_EXT_platform_xcb") =>
            {
                log::debug!("Using XCB platform");
                let display_attributes = [
                    EGL_PLATFORM_XCB_SCREEN_EXT as khronos_egl::Attrib,
                    xcb_display_handle.screen as khronos_egl::Attrib,
                    khronos_egl::ATTRIB_NONE,
                ];
                let display = unsafe {
                    egl.get_platform_display(
                        EGL_PLATFORM_XCB_EXT,
                        xcb_display_handle
                            .connection
                            .map_or(khronos_egl::DEFAULT_DISPLAY, ptr::NonNull::as_ptr),
                        &display_attributes,
                    )
                }
                .map_err(instance_err("failed to get XCB display"))?;
                (display, WindowKind::X11)
            }
            x if client_ext_str.contains("EGL_MESA_platform_surfaceless") => {
                log::debug!(
                    "No (or unknown) windowing system ({x:?}) present. Using surfaceless platform"
                );
                #[allow(
                    clippy::unnecessary_literal_unwrap,
                    reason = "this is only a literal on Emscripten"
                )]
                // TODO: This extension is also supported on EGL 1.4 with EGL_EXT_platform_base: https://registry.khronos.org/EGL/extensions/MESA/EGL_MESA_platform_surfaceless.txt
                let egl = egl1_5.expect("Failed to get EGL 1.5 for surfaceless");
                let display = unsafe {
                    egl.get_platform_display(
                        EGL_PLATFORM_SURFACELESS_MESA,
                        khronos_egl::DEFAULT_DISPLAY,
                        &[khronos_egl::ATTRIB_NONE],
                    )
                }
                .map_err(instance_err("failed to get MESA surfaceless display"))?;
                (display, WindowKind::Unknown)
            }
            x => {
                log::debug!(
                    "No (or unknown) windowing system {x:?} and EGL_MESA_platform_surfaceless not available. Using default platform"
                );
                let display =
                    unsafe { egl.get_display(khronos_egl::DEFAULT_DISPLAY) }.ok_or_else(|| {
                        crate::InstanceError::new("Failed to get default display".into())
                    })?;
                (display, WindowKind::Unknown)
            }
        };

        if desc.flags.contains(wgt::InstanceFlags::VALIDATION)
            && client_ext_str.contains("EGL_KHR_debug")
        {
            log::debug!("Enabling EGL debug output");
            let function: EglDebugMessageControlFun = {
                let addr = egl
                    .get_proc_address("eglDebugMessageControlKHR")
                    .ok_or_else(|| {
                        crate::InstanceError::new(
                            "failed to get `eglDebugMessageControlKHR` proc address".into(),
                        )
                    })?;
                unsafe { core::mem::transmute(addr) }
            };
            let attributes = [
                EGL_DEBUG_MSG_CRITICAL_KHR as khronos_egl::Attrib,
                1,
                EGL_DEBUG_MSG_ERROR_KHR as khronos_egl::Attrib,
                1,
                EGL_DEBUG_MSG_WARN_KHR as khronos_egl::Attrib,
                1,
                EGL_DEBUG_MSG_INFO_KHR as khronos_egl::Attrib,
                1,
                khronos_egl::ATTRIB_NONE,
            ];
            unsafe { (function)(Some(egl_debug_proc), attributes.as_ptr()) };
        }

        let inner = Inner::create(
            desc.flags,
            egl,
            display,
            desc.backend_options.gl.gles_minor_version,
        )?;

        Ok(Instance {
            wsi: WindowSystemInterface { kind: wsi_kind },
            flags: desc.flags,
            options: desc.backend_options.gl.clone(),
            inner: Mutex::new(inner),
        })
    }

    unsafe fn create_surface(
        &self,
        display_handle: raw_window_handle::RawDisplayHandle,
        window_handle: raw_window_handle::RawWindowHandle,
    ) -> Result<Surface, crate::InstanceError> {
        use raw_window_handle::RawWindowHandle as Rwh;

        let inner = self.inner.lock();

        match (window_handle, display_handle) {
            (Rwh::Xlib(_), _) => {}
            (Rwh::Xcb(_), _) => {}
            (Rwh::Win32(_), _) => {}
            (Rwh::AppKit(_), _) => {}
            (Rwh::OhosNdk(_), _) => {}
            #[cfg(target_os = "android")]
            (Rwh::AndroidNdk(handle), _) => {
                let format = inner
                    .egl
                    .instance
                    .get_config_attrib(
                        inner.egl.display,
                        inner.config,
                        khronos_egl::NATIVE_VISUAL_ID,
                    )
                    .map_err(instance_err("failed to get config NATIVE_VISUAL_ID"))?;

                let ret = unsafe {
                    ndk_sys::ANativeWindow_setBuffersGeometry(
                        handle
                            .a_native_window
                            .as_ptr()
                            .cast::<ndk_sys::ANativeWindow>(),
                        0,
                        0,
                        format,
                    )
                };

                if ret != 0 {
                    return Err(crate::InstanceError::new(format!(
                        "error {ret} returned from ANativeWindow_setBuffersGeometry",
                    )));
                }
            }
            (Rwh::Wayland(_), _) => {}
            #[cfg(Emscripten)]
            (Rwh::Web(_), _) => {}
            other => {
                return Err(crate::InstanceError::new(format!(
                    "unsupported window: {other:?}"
                )));
            }
        };

        inner.egl.unmake_current();

        Ok(Surface {
            egl: inner.egl.clone(),
            wsi: self.wsi.clone(),
            config: inner.config,
            presentable: inner.supports_native_window,
            raw_window_handle: window_handle,
            swapchain: RwLock::new(None),
            srgb_kind: inner.srgb_kind,
            swap_buffers_with_damage: inner.swap_buffers_with_damage,
            direct_present: AtomicBool::new(false),
            flip_lost: AtomicBool::new(false),
            pacing: Mutex::new(Default::default()),
        })
    }

    unsafe fn enumerate_adapters(
        &self,
        _surface_hint: Option<&Surface>,
    ) -> Vec<crate::ExposedAdapter<super::Api>> {
        let inner = self.inner.lock();
        inner.egl.make_current();

        // glow asks for every function of desktop OpenGL 4.6. On Android each name the driver lacks
        // costs a search of every loaded library, so skip the ones an ES context can't have.
        let is_gles = inner
            .egl
            .instance
            .query_context(
                inner.egl.display,
                inner.egl.raw,
                khronos_egl::CONTEXT_CLIENT_TYPE,
            )
            .is_ok_and(|api| api == khronos_egl::OPENGL_ES_API as khronos_egl::Int);

        profiling::scope!("load GL functions");
        let mut functions = HashMap::new();
        let mut gl = unsafe {
            glow::Context::from_loader_function(|name| {
                if is_gles && !super::es_functions::contains(name) {
                    return ptr::null();
                }
                let function = inner
                    .egl
                    .instance
                    .get_proc_address(name)
                    .map_or(ptr::null(), |p| p as *const ffi::c_void);
                if !function.is_null() {
                    functions.insert(String::from(name), function as usize);
                }
                function
            })
        };

        // In contrast to OpenGL ES, OpenGL requires explicitly enabling sRGB conversions,
        // as otherwise the user has to do the sRGB conversion.
        if !matches!(inner.srgb_kind, SrgbFrameBufferKind::None) {
            unsafe { gl.enable(glow::FRAMEBUFFER_SRGB) };
        }

        if self.flags.contains(wgt::InstanceFlags::DEBUG) && gl.supports_debug() {
            log::debug!("Max label length: {}", unsafe {
                gl.get_parameter_i32(glow::MAX_LABEL_LENGTH)
            });
        }

        if self.flags.contains(wgt::InstanceFlags::VALIDATION) && gl.supports_debug() {
            log::debug!("Enabling GLES debug output");
            unsafe { gl.enable(glow::DEBUG_OUTPUT) };
            unsafe { gl.debug_message_callback(super::gl_debug_message_callback) };
        }

        // Wrap in ManuallyDrop to make it easier to "current" the GL context before dropping this
        // GLOW context, which could also happen if a panic occurs after we uncurrent the context
        // below but before AdapterContext is constructed.
        let gl = ManuallyDrop::new(gl);
        inner.egl.unmake_current();

        // Emscripten's EGL shares no objects between contexts.
        let compile = (!cfg!(Emscripten)).then(|| CompileContexts {
            instance: Arc::clone(&inner.egl.instance),
            display: inner.egl.display,
            share: inner.egl.raw,
            config: inner.config,
            api: inner.api,
            attributes: inner.context_attributes.clone(),
            surfaceless: inner.egl.pbuffer.is_none(),
            functions,
            pool: std::sync::Mutex::default(),
            freed: std::sync::Condvar::new(),
        });

        unsafe {
            super::Adapter::expose(
                AdapterContext {
                    glow: Mutex::new(gl),
                    // ERROR: Copying owned reference handles here, be careful to not drop them!
                    egl: Some(inner.egl.clone()),
                    compile,
                },
                self.options.clone(),
            )
        }
        .into_iter()
        .collect()
    }
}

impl super::Adapter {
    /// Creates a new external adapter using the specified loader function.
    ///
    /// # Safety
    ///
    /// - The underlying OpenGL ES context must be current.
    /// - The underlying OpenGL ES context must be current when interfacing with any objects returned by
    ///   wgpu-hal from this adapter.
    /// - The underlying OpenGL ES context must be current when dropping this adapter and when
    ///   dropping any objects returned from this adapter.
    pub unsafe fn new_external(
        fun: impl FnMut(&str) -> *const ffi::c_void,
        options: wgt::GlBackendOptions,
    ) -> Option<crate::ExposedAdapter<super::Api>> {
        let context = unsafe { glow::Context::from_loader_function(fun) };
        unsafe {
            Self::expose(
                AdapterContext {
                    glow: Mutex::new(ManuallyDrop::new(context)),
                    egl: None,
                    compile: None,
                },
                options,
            )
        }
    }

    pub fn adapter_context(&self) -> &AdapterContext {
        &self.shared.context
    }
}

impl super::Device {
    /// Returns the underlying EGL context.
    pub fn context(&self) -> &AdapterContext {
        &self.shared.context
    }
}

/// Creates the renderbuffer frames are drawn into before they are copied to the window, and the
/// framebuffer the copy reads it through.
unsafe fn create_offscreen(
    gl: &glow::Context,
    internal_format: u32,
    extent: wgt::Extent3d,
) -> Result<(glow::Framebuffer, glow::Renderbuffer), crate::DeviceError> {
    let renderbuffer = unsafe { gl.create_renderbuffer() }.map_err(|error| {
        log::error!("Internal swapchain renderbuffer creation failed: {error}");
        crate::DeviceError::OutOfMemory
    })?;
    unsafe { gl.bind_renderbuffer(glow::RENDERBUFFER, Some(renderbuffer)) };
    unsafe {
        gl.renderbuffer_storage(
            glow::RENDERBUFFER,
            internal_format,
            extent.width as _,
            extent.height as _,
        )
    };
    let framebuffer = unsafe { gl.create_framebuffer() }.map_err(|error| {
        log::error!("Internal swapchain framebuffer creation failed: {error}");
        crate::DeviceError::OutOfMemory
    })?;
    unsafe { gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(framebuffer)) };
    unsafe {
        gl.framebuffer_renderbuffer(
            glow::READ_FRAMEBUFFER,
            glow::COLOR_ATTACHMENT0,
            glow::RENDERBUFFER,
            Some(renderbuffer),
        )
    };
    unsafe { gl.bind_renderbuffer(glow::RENDERBUFFER, None) };
    unsafe { gl.bind_framebuffer(glow::READ_FRAMEBUFFER, None) };
    Ok((framebuffer, renderbuffer))
}

#[derive(Debug)]
pub struct Swapchain {
    surface: khronos_egl::Surface,
    wl_window: Option<*mut ffi::c_void>,
    /// The offscreen target blitted to the window. A swapchain with a `window` draws into
    /// that instead, and has one only once its window made a frame wait (see `direct_present`).
    offscreen: Option<(glow::Framebuffer, glow::Renderbuffer)>,
    /// The window frames are drawn into.
    window: Option<super::direct_present::Window>,
    /// The `ANativeWindow` whose sticky transform flips direct frames.
    flipped_window: Option<*mut ffi::c_void>,
    /// Extent because the window lies
    extent: wgt::Extent3d,
    format: wgt::TextureFormat,
    format_desc: super::TextureFormatDesc,
    #[allow(unused)]
    sample_type: wgt::TextureSampleType,
}

#[derive(Debug)]
pub struct Surface {
    egl: EglContext,
    wsi: WindowSystemInterface,
    config: khronos_egl::Config,
    pub(super) presentable: bool,
    raw_window_handle: raw_window_handle::RawWindowHandle,
    swapchain: RwLock<Option<Swapchain>>,
    srgb_kind: SrgbFrameBufferKind,
    swap_buffers_with_damage: Option<EglSwapBuffersWithDamageFun>,
    direct_present: AtomicBool,
    /// The window lost the compositor flip (see `direct_present::window_still_flipped`), so
    /// this surface keeps the blit.
    flip_lost: AtomicBool,
    pacing: Mutex<super::direct_present::Pacing>,
}

unsafe impl Send for Surface {}
unsafe impl Sync for Surface {}

impl Surface {
    /// Asks to draw frames straight into the window from the next `configure`, without the
    /// copy into it. Off by default; honoured only where the frame comes out upright, which
    /// is Android. See the `direct_present` module for the switches that override it.
    pub fn set_direct_present(&self, enabled: bool) {
        self.direct_present.store(enabled, Ordering::Relaxed);
    }

    /// Whether the last direct frame was shown without the compositor's flip, upside down. The
    /// next frame is acquired after a new `configure`, so ask for one now.
    pub fn direct_present_lost(&self) -> bool {
        self.flip_lost.load(Ordering::Relaxed)
            && self
                .swapchain
                .read()
                .as_ref()
                .is_some_and(|sc| sc.flipped_window.is_some())
    }

    pub(super) unsafe fn present(
        &self,
        suf_texture: super::Texture,
        context: &AdapterContext,
        damage_rects: &[wgt::Rect<u32>],
    ) -> Result<(), crate::SurfaceError> {
        use super::direct_present as dp;

        let gl = unsafe { context.get_without_egl_lock() };
        let swapchain = self.swapchain.read();
        let sc = swapchain.as_ref().ok_or(crate::SurfaceError::Other(
            "Surface has no swap-chain configured",
        ))?;

        // Until a pass draws into the window again: a driver may dequeue the next buffer when
        // the window is made current, which would block uploads for the next frame on it.
        // First, so a failure below does not leave the window to later locks.
        {
            let mut current = self.egl.draw_surface.lock();
            if *current == Some(sc.surface) {
                *current = None;
            }
        }
        let mut wait = self
            .egl
            .window_wait
            .lock()
            .take()
            .and_then(|(surface, wait)| (surface == sc.surface).then_some(wait));

        // As in `bind_window`, the clock includes the switch to the window, since a driver may
        // take its buffer there; submit flushed, so the switch has nothing left to flush.
        let start = std::time::Instant::now();
        self.egl
            .instance
            .make_current(
                self.egl.display,
                Some(sc.surface),
                Some(sc.surface),
                Some(self.egl.raw),
            )
            .map_err(|e| {
                log::error!("make_current(surface) failed: {e}");
                crate::SurfaceError::Lost
            })?;

        let drawn = match suf_texture.inner {
            super::TextureInner::DirectWindow(_) => dp::Target::Window,
            _ => dp::Target::Offscreen,
        };
        match (
            dp::to_window(sc.window.is_some(), drawn, sc.offscreen.is_some()),
            sc.offscreen,
        ) {
            (dp::ToWindow::FlippedCopy, Some((framebuffer, _))) => unsafe {
                self.blit_to_window(&gl, sc, framebuffer, true)
            },
            (dp::ToWindow::TimedCopy, Some((framebuffer, _))) => {
                wait = self.egl.take_window_buffer(sc.surface, start);
                unsafe { self.blit_to_window(&gl, sc, framebuffer, false) };
            }
            _ => {}
        }

        match self.swap_buffers_with_damage {
            Some(swap_with_damage) if !damage_rects.is_empty() => {
                let direct = sc.window.is_some();
                let rects = damage_rects
                    .iter()
                    .flat_map(|rect| {
                        super::direct_present::egl_damage(rect, sc.extent.height, direct)
                    })
                    .collect::<Vec<ffi::c_int>>();
                let ok = unsafe {
                    swap_with_damage(
                        self.egl.display.as_ptr(),
                        sc.surface.as_ptr(),
                        rects.as_ptr(),
                        damage_rects.len() as ffi::c_int,
                    )
                };
                if ok == khronos_egl::FALSE {
                    log::error!("swap_buffers_with_damage failed");
                    return Err(crate::SurfaceError::Lost);
                }
            }
            _ => {
                self.egl
                    .instance
                    .swap_buffers(self.egl.display, sc.surface)
                    .map_err(|e| {
                        log::error!("swap_buffers failed: {e}");
                        crate::SurfaceError::Lost
                        // TODO: should we unset the current context here?
                    })?;
            }
        }
        let mut flip_lost = false;
        if let Some(window) = sc.flipped_window {
            if !unsafe { super::direct_present::window_still_flipped(window) } {
                self.flip_lost.store(true, Ordering::Relaxed);
                flip_lost = true;
            }
        }
        let needs_offscreen = sc.window.is_some() && {
            let mut pacing = self.pacing.lock();
            if pacing.presented(wait) {
                dp::note_full_queue(wait.unwrap_or_default());
            }
            pacing.needs_target(sc.offscreen.is_some())
        };
        let (internal_format, extent) = (sc.format_desc.internal, sc.extent);
        drop(swapchain);
        if needs_offscreen {
            match unsafe { create_offscreen(&gl, internal_format, extent) } {
                Ok(offscreen) => match self.swapchain.write().as_mut() {
                    Some(sc) if sc.offscreen.is_none() => sc.offscreen = Some(offscreen),
                    _ => {
                        unsafe { gl.delete_framebuffer(offscreen.0) };
                        unsafe { gl.delete_renderbuffer(offscreen.1) };
                    }
                },
                Err(_) => log::warn!("direct present: no offscreen target, frames stay direct"),
            }
        }
        self.egl
            .instance
            .make_current(self.egl.display, None, None, None)
            .map_err(|e| {
                log::error!("make_current(null) failed: {e}");
                crate::SurfaceError::Lost
            })?;

        if flip_lost {
            // The app is told now, not only when it next draws.
            return Err(crate::SurfaceError::Outdated);
        }
        Ok(())
    }

    /// Whether this configuration draws straight into the window, and the Android window
    /// whose compositor flip was set for it.
    unsafe fn choose_direct_present(
        &self,
        config: &crate::SurfaceConfiguration,
        renderer: &str,
    ) -> (bool, Option<*mut ffi::c_void>) {
        use super::direct_present::{self as dp, Want};

        let want = dp::want(self.direct_present.load(Ordering::Relaxed));
        if want == Want::Blit {
            return (false, None);
        }
        if want != Want::Force && dp::renderer_reconnects(renderer) {
            log::info!("direct present: {renderer} reconnects to its window, keeping the blit");
            return (false, None);
        }
        if config.format.has_srgb_suffix() && !self.supports_srgb() {
            log::warn!("direct present: no sRGB window surface, keeping the blit");
            return (false, None);
        }
        let mut flipped_window = None;
        if let raw_window_handle::RawWindowHandle::AndroidNdk(handle) = self.raw_window_handle {
            let window = handle.a_native_window.as_ptr();
            if self.flip_lost.load(Ordering::Relaxed) {
                log::info!("direct present: the window lost its flip before, keeping the blit");
            } else if unsafe { dp::flip_window(window) } {
                flipped_window = Some(window);
            }
        }
        let direct = flipped_window.is_some() || want == Want::Force;
        log::info!(
            "direct present: {} (flipped by the compositor: {})",
            if direct { "on" } else { "off" },
            flipped_window.is_some()
        );
        (direct, flipped_window)
    }

    /// Copies the offscreen frame onto the window. With `flip` it is flipped: GL's presentation
    /// is not flipped, but main rendering is, as the shaders Y-flip their output positions.
    unsafe fn blit_to_window(
        &self,
        gl: &glow::Context,
        sc: &Swapchain,
        framebuffer: glow::Framebuffer,
        flip: bool,
    ) {
        let height = sc.extent.height as i32;
        let (src_y0, src_y1) = if flip { (height, 0) } else { (0, height) };
        unsafe { gl.disable(glow::SCISSOR_TEST) };
        unsafe { gl.color_mask(true, true, true, true) };

        unsafe { gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, None) };
        unsafe { gl.draw_buffers(&[glow::BACK]) };
        unsafe { gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(framebuffer)) };

        if !matches!(self.srgb_kind, SrgbFrameBufferKind::None) {
            // Disable sRGB conversions for `glBlitFramebuffer` as behavior does diverge between
            // drivers and formats otherwise and we want to ensure no sRGB conversions happen.
            unsafe { gl.disable(glow::FRAMEBUFFER_SRGB) };
        }

        unsafe {
            gl.blit_framebuffer(
                0,
                src_y0,
                sc.extent.width as i32,
                src_y1,
                0,
                0,
                sc.extent.width as i32,
                height,
                glow::COLOR_BUFFER_BIT,
                glow::NEAREST,
            )
        };

        if !matches!(self.srgb_kind, SrgbFrameBufferKind::None) {
            unsafe { gl.enable(glow::FRAMEBUFFER_SRGB) };
        }

        unsafe { gl.bind_framebuffer(glow::READ_FRAMEBUFFER, None) };
    }

    unsafe fn unconfigure_impl(
        &self,
        device: &super::Device,
    ) -> Option<(khronos_egl::Surface, Option<*mut ffi::c_void>)> {
        let gl = &device.shared.context.lock();
        match self.swapchain.write().take() {
            Some(sc) => {
                if let Some((framebuffer, renderbuffer)) = sc.offscreen {
                    unsafe { gl.delete_renderbuffer(renderbuffer) };
                    unsafe { gl.delete_framebuffer(framebuffer) };
                }
                if sc.window.is_some() {
                    let mut current = self.egl.draw_surface.lock();
                    if *current == Some(sc.surface) {
                        *current = None;
                        drop(current);
                        // Off the window before it is destroyed.
                        self.egl.make_current();
                    }
                }
                unsafe { super::direct_present::unflip_window(sc.flipped_window) };
                Some((sc.surface, sc.wl_window))
            }
            None => None,
        }
    }

    pub fn supports_srgb(&self) -> bool {
        match self.srgb_kind {
            SrgbFrameBufferKind::None => false,
            _ => true,
        }
    }
}

impl crate::Surface for Surface {
    type A = super::Api;

    unsafe fn configure(
        &self,
        device: &super::Device,
        config: &crate::SurfaceConfiguration,
    ) -> Result<(), crate::SurfaceError> {
        use raw_window_handle::RawWindowHandle as Rwh;

        let old = unsafe { self.unconfigure_impl(device) };
        *self.pacing.lock() = Default::default();
        let renderer = unsafe {
            device
                .shared
                .context
                .lock()
                .get_parameter_string(glow::RENDERER)
        };
        // Before EGL connects to a new window, so the flip keeps the window's transform hint.
        let (direct, flipped_window) = unsafe { self.choose_direct_present(config, &renderer) };
        let (surface, wl_window) = match old {
            Some((sc, wl_window)) => {
                #[cfg(unix)]
                if let Some(window) = wl_window {
                    wayland_sys::ffi_dispatch!(
                        wayland_sys::egl::wayland_egl_handle(),
                        wl_egl_window_resize,
                        window.cast(),
                        config.extent.width as i32,
                        config.extent.height as i32,
                        0,
                        0,
                    );
                }

                (sc, wl_window)
            }
            None => {
                #[cfg_attr(not(unix), expect(unused_mut))]
                let mut wl_window = None;
                let (mut temp_xlib_handle, mut temp_xcb_handle);
                let native_window_ptr = match (self.wsi.kind, self.raw_window_handle) {
                    (WindowKind::Unknown | WindowKind::X11, Rwh::Xlib(handle)) => {
                        temp_xlib_handle = handle.window;
                        ptr::from_mut(&mut temp_xlib_handle).cast::<ffi::c_void>()
                    }
                    (WindowKind::AngleX11, Rwh::Xlib(handle)) => handle.window as *mut ffi::c_void,
                    (WindowKind::Unknown | WindowKind::X11, Rwh::Xcb(handle)) => {
                        temp_xcb_handle = handle.window;
                        ptr::from_mut(&mut temp_xcb_handle).cast::<ffi::c_void>()
                    }
                    (WindowKind::AngleX11, Rwh::Xcb(handle)) => {
                        handle.window.get() as *mut ffi::c_void
                    }
                    (WindowKind::Unknown, Rwh::AndroidNdk(handle)) => {
                        handle.a_native_window.as_ptr()
                    }
                    (WindowKind::Unknown, Rwh::OhosNdk(handle)) => handle.native_window.as_ptr(),
                    #[cfg(unix)]
                    (WindowKind::Wayland, Rwh::Wayland(handle)) => {
                        let window = wayland_sys::ffi_dispatch!(
                            wayland_sys::egl::wayland_egl_handle(),
                            wl_egl_window_create,
                            handle.surface.as_ptr().cast(),
                            config.extent.width as i32,
                            config.extent.height as i32,
                        );
                        wl_window = Some(window.cast());
                        window.cast()
                    }
                    #[cfg(Emscripten)]
                    (WindowKind::Unknown, Rwh::Web(handle)) => handle.id as *mut ffi::c_void,
                    (WindowKind::Unknown, Rwh::Win32(handle)) => {
                        handle.hwnd.get() as *mut ffi::c_void
                    }
                    (WindowKind::Unknown, Rwh::AppKit(handle)) => {
                        #[cfg(not(target_os = "macos"))]
                        let window_ptr = handle.ns_view.as_ptr();
                        #[cfg(target_os = "macos")]
                        let window_ptr = {
                            use objc2::msg_send;
                            use objc2::runtime::AnyObject;
                            // ns_view always have a layer and don't need to verify that it exists.
                            let layer: *mut AnyObject =
                                msg_send![handle.ns_view.as_ptr().cast::<AnyObject>(), layer];
                            layer.cast::<ffi::c_void>()
                        };
                        window_ptr
                    }
                    _ => {
                        log::warn!(
                            "Initialized platform {:?} doesn't work with window {:?}",
                            self.wsi.kind,
                            self.raw_window_handle
                        );
                        unsafe { super::direct_present::unflip_window(flipped_window) };
                        return Err(crate::SurfaceError::Other("incompatible window kind"));
                    }
                };

                let mut attributes = vec![
                    khronos_egl::RENDER_BUFFER,
                    // We don't want any of the buffering done by the driver, because we
                    // manage a swapchain on our side.
                    // Some drivers just fail on surface creation seeing `EGL_SINGLE_BUFFER`.
                    if cfg!(any(
                        target_os = "android",
                        target_os = "macos",
                        target_env = "ohos"
                    )) || cfg!(windows)
                        || self.wsi.kind == WindowKind::AngleX11
                    {
                        khronos_egl::BACK_BUFFER
                    } else {
                        khronos_egl::SINGLE_BUFFER
                    },
                ];
                if config.format.has_srgb_suffix() {
                    match self.srgb_kind {
                        SrgbFrameBufferKind::None => {}
                        SrgbFrameBufferKind::Core => {
                            attributes.push(khronos_egl::GL_COLORSPACE);
                            attributes.push(khronos_egl::GL_COLORSPACE_SRGB);
                        }
                        SrgbFrameBufferKind::Khr => {
                            attributes.push(EGL_GL_COLORSPACE_KHR as i32);
                            attributes.push(EGL_GL_COLORSPACE_SRGB_KHR as i32);
                        }
                    }
                }
                attributes.push(khronos_egl::ATTRIB_NONE as i32);

                #[cfg(not(Emscripten))]
                let egl1_5 = self.egl.instance.upcast::<khronos_egl::EGL1_5>();

                #[cfg(Emscripten)]
                let egl1_5: Option<&Arc<EglInstance>> = Some(&self.egl.instance);

                // Careful, we can still be in 1.4 version even if `upcast` succeeds
                let raw_result = match egl1_5 {
                    Some(egl) if self.wsi.kind != WindowKind::Unknown => {
                        let attributes_usize = attributes
                            .into_iter()
                            .map(|v| v as usize)
                            .collect::<Vec<_>>();
                        unsafe {
                            egl.create_platform_window_surface(
                                self.egl.display,
                                self.config,
                                native_window_ptr,
                                &attributes_usize,
                            )
                        }
                    }
                    _ => unsafe {
                        self.egl.instance.create_window_surface(
                            self.egl.display,
                            self.config,
                            native_window_ptr,
                            Some(&attributes),
                        )
                    },
                };

                match raw_result {
                    Ok(raw) => (raw, wl_window),
                    Err(e) => {
                        log::warn!("Error in create_window_surface: {e:?}");
                        unsafe { super::direct_present::unflip_window(flipped_window) };
                        return Err(crate::SurfaceError::Lost);
                    }
                }
            }
        };

        let format_desc = device.shared.describe_texture_format(config.format);
        if direct {
            if !self.egl.buffer_age {
                log::info!(
                    "direct present: no EGL_EXT_buffer_age, so a full window queue is not seen"
                );
            }
            let window = super::direct_present::Window {
                surface,
                srgb_toggle: !device.shared.es
                    && !matches!(self.srgb_kind, SrgbFrameBufferKind::None),
                linear: !config.format.has_srgb_suffix(),
            };
            let mut swapchain = self.swapchain.write();
            *swapchain = Some(Swapchain {
                surface,
                wl_window,
                offscreen: None,
                window: Some(window),
                flipped_window,
                extent: config.extent,
                format: config.format,
                format_desc,
                sample_type: wgt::TextureSampleType::Float { filterable: false },
            });
            return Ok(());
        }

        let gl = &device.shared.context.lock();
        let (framebuffer, renderbuffer) =
            unsafe { create_offscreen(gl, format_desc.internal, config.extent) }?;

        let mut swapchain = self.swapchain.write();
        *swapchain = Some(Swapchain {
            surface,
            wl_window,
            offscreen: Some((framebuffer, renderbuffer)),
            window: None,
            flipped_window: None,
            extent: config.extent,
            format: config.format,
            format_desc,
            sample_type: wgt::TextureSampleType::Float { filterable: false },
        });

        Ok(())
    }

    unsafe fn unconfigure(&self, device: &super::Device) {
        if let Some((surface, wl_window)) = unsafe { self.unconfigure_impl(device) } {
            self.egl
                .instance
                .destroy_surface(self.egl.display, surface)
                .unwrap();
            if let Some(_window) = wl_window {
                #[cfg(unix)]
                wayland_sys::ffi_dispatch!(
                    wayland_sys::egl::wayland_egl_handle(),
                    wl_egl_window_destroy,
                    _window.cast(),
                );
            }
        }
    }

    unsafe fn acquire_texture(
        &self,
        _timeout_ms: Option<Duration>, //TODO
        _fence: &super::Fence,
    ) -> Result<crate::AcquiredSurfaceTexture<super::Api>, crate::SurfaceError> {
        let swapchain = self.swapchain.read();
        let sc = swapchain.as_ref().ok_or(crate::SurfaceError::Other(
            "Surface has no swap-chain configured",
        ))?;
        if sc.flipped_window.is_some() && self.flip_lost.load(Ordering::Relaxed) {
            // Its frames would show upside down; configuring again picks the blit.
            return Err(crate::SurfaceError::Outdated);
        }
        let target = super::direct_present::frame_target(
            sc.window.is_some(),
            sc.offscreen.is_some(),
            &self.pacing.lock(),
        );
        let inner = match (target, sc.offscreen, sc.window) {
            (super::direct_present::Target::Offscreen, Some((_, raw)), _) => {
                super::TextureInner::Renderbuffer { raw }
            }
            (_, _, Some(window)) => super::TextureInner::DirectWindow(window),
            _ => unreachable!("a swapchain draws offscreen or into its window"),
        };
        let texture = super::Texture {
            inner,
            drop_guard: None,
            array_layer_count: 1,
            mip_level_count: 1,
            format: sc.format,
            format_desc: sc.format_desc.clone(),
            copy_size: crate::CopyExtent {
                width: sc.extent.width,
                height: sc.extent.height,
                depth: 1,
            },
        };
        Ok(crate::AcquiredSurfaceTexture {
            texture,
            suboptimal: false,
        })
    }
    unsafe fn discard_texture(&self, _texture: super::Texture) {}
}
