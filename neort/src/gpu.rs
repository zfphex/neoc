//! Thin C-ABI host bindings to `noapi` for `std/gpu.neo` (`--profile=native`).

#![allow(unsafe_code)]

#[cfg(feature = "gpu")]
mod imp {
    use noapi::{
        Blend, Compare, Cull, DrawState, Format, SamplerDesc, Session, Shader, ShaderDesc, Stage,
        Surface, SurfaceConfig, TextureDesc, TextureUsage, Topology, Winding,
    };

    struct GpuHost {
        session: Session,
        frame_skipped: bool,
    }

    struct SurfaceRequest {
        handle: *mut u8,
        native_view: *mut u8,
        width: u32,
        height: u32,
        depth_fmt: i32,
        result: *mut u8,
    }

    extern "C" fn create_surface(raw: *mut u8) {
        // The caller owns the request and waits synchronously for this callback.
        let req = unsafe { &mut *raw.cast::<SurfaceRequest>() };
        let cfg = if req.depth_fmt >= 0 {
            SurfaceConfig::default().with_depth(decode_format(req.depth_fmt))
        } else {
            SurfaceConfig::default()
        };
        req.result = with_host(req.handle, std::ptr::null_mut(), |h| {
            let surface =
                h.session
                    .gpu_mut()
                    .surface(req.native_view as usize as isize, req.width, req.height, cfg);
            log_err(
                "surface create",
                std::ptr::null_mut(),
                surface.map(|s| Box::into_raw(Box::new(s)).cast()),
            )
        });
    }

    #[inline(always)]
    fn with_host<T>(handle: *mut u8, default: T, f: impl FnOnce(&mut GpuHost) -> T) -> T {
        if handle.is_null() {
            return default;
        }
        f(unsafe { &mut *handle.cast::<GpuHost>() })
    }

    #[inline(always)]
    fn with_active<T: Copy>(handle: *mut u8, default: T, f: impl FnOnce(&mut Session) -> T) -> T {
        with_host(handle, default, |h| if h.frame_skipped { default } else { f(&mut h.session) })
    }

    #[inline(always)]
    fn opt_slice<'a>(ptr: *const u8, len: u64) -> &'a [u8] {
        if ptr.is_null() || len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(ptr, len as usize) }
        }
    }

    fn log_err<T, E: std::fmt::Display>(ctx: &str, default: T, res: Result<T, E>) -> T {
        match res {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[neolang_gpu] {ctx} failed: {e}");
                default
            }
        }
    }

    fn decode_format(raw: i32) -> Format {
        match raw {
            1 => Format::Rgba8UnormSrgb,
            2 => Format::Bgra8Unorm,
            3 => Format::Bgra8UnormSrgb,
            4 => Format::Rgba16Float,
            5 => Format::Rgba32Float,
            6 => Format::R8Unorm,
            7 => Format::R16Float,
            8 => Format::R32Float,
            9 => Format::R32Uint,
            10 => Format::D32Float,
            11 => Format::D16Unorm,
            _ => Format::Rgba8Unorm,
        }
    }

    fn decode_draw_state(bits: u64) -> DrawState {
        let blend = match bits & 0x7 {
            1 => Blend::Alpha,
            2 => Blend::Premultiplied,
            3 => Blend::Additive,
            _ => Blend::Opaque,
        };
        let depth_compare = match (bits >> 4) & 0xF {
            0 => Compare::Never,
            1 => Compare::Less,
            2 => Compare::Equal,
            3 => Compare::LessEqual,
            4 => Compare::Greater,
            5 => Compare::NotEqual,
            6 => Compare::GreaterEqual,
            _ => Compare::Always,
        };
        let depth_write = ((bits >> 8) & 1) != 0;
        let cull = match (bits >> 10) & 0x3 {
            1 => Cull::Front,
            2 => Cull::Back,
            _ => Cull::None,
        };
        let winding = if ((bits >> 12) & 1) != 0 {
            Winding::Clockwise
        } else {
            Winding::CounterClockwise
        };
        let topology = match (bits >> 14) & 0x7 {
            1 => Topology::TriangleStrip,
            2 => Topology::LineList,
            3 => Topology::LineStrip,
            4 => Topology::PointList,
            _ => Topology::TriangleList,
        };
        DrawState { blend, depth_compare, depth_write, cull, winding, topology }
    }

    fn compile_shader(
        handle: *mut u8,
        entry_ptr: *const u8,
        entry_len: i64,
        msl: &str,
        spirv: &[u8],
        stage_and_wg: u64,
        label: &str,
    ) -> i32 {
        if entry_ptr.is_null() || entry_len <= 0 {
            return -1;
        }
        let stage = match ((stage_and_wg >> 48) & 0xFFFF) as i32 {
            0 => Stage::Compute,
            1 => Stage::Vertex,
            2 => Stage::Fragment,
            _ => return -1,
        };
        let entry = std::str::from_utf8(opt_slice(entry_ptr, entry_len as u64)).unwrap_or("");
        let wg = [
            ((stage_and_wg & 0xFFFF) as u32).max(1),
            (((stage_and_wg >> 16) & 0xFFFF) as u32).max(1),
            (((stage_and_wg >> 32) & 0xFFFF) as u32).max(1),
        ];
        with_host(handle, -1, |h| {
            let desc = ShaderDesc { entry, stage, msl, spirv, workgroup: wg };
            log_err(label, -1, h.session.gpu_mut().shader(desc).map(|s| s.raw() as i32))
        })
    }

    crate::export_rt! {
        resolve_gpu_symbol;

        fn neolang_gpu_f32_bits(v: f32) -> u32 {
            v.to_bits()
        }
        fn neolang_gpu_create() -> *mut u8 {
            log_err("create", std::ptr::null_mut(), Session::new().map(|session| {
                Box::into_raw(Box::new(GpuHost { session, frame_skipped: false })).cast()
            }))
        }
        fn neolang_gpu_destroy(handle: *mut u8) {
            if !handle.is_null() {
                let mut host = unsafe { Box::from_raw(handle.cast::<GpuHost>()) };
                let _ = host.session.gpu_mut().wait_idle();
            }
        }
        fn neolang_gpu_wait(handle: *mut u8, ticket: u64) {
            if ticket != 0 {
                with_host(handle, (), |h| { let _ = h.session.gpu().wait(ticket); });
            }
        }
        fn neolang_gpu_wait_idle(handle: *mut u8) {
            with_host(handle, (), |h| { let _ = h.session.gpu_mut().wait_idle(); });
        }
        fn neolang_gpu_shader_msl(
            handle: *mut u8, entry_ptr: *const u8, entry_len: i64,
            msl_ptr: *const u8, msl_len: i64, stage_and_wg: u64,
        ) -> i32 {
            if msl_ptr.is_null() || msl_len <= 0 { return -1; }
            let msl = std::str::from_utf8(opt_slice(msl_ptr, msl_len as u64)).unwrap_or("");
            compile_shader(handle, entry_ptr, entry_len, msl, &[], stage_and_wg, "shader compile")
        }
        fn neolang_gpu_shader_spirv(
            handle: *mut u8, entry_ptr: *const u8, entry_len: i64,
            spv_ptr: *const u8, spv_len: i64, stage_and_wg: u64,
        ) -> i32 {
            if spv_ptr.is_null() || spv_len <= 0 { return -1; }
            let spirv = opt_slice(spv_ptr, spv_len as u64);
            compile_shader(handle, entry_ptr, entry_len, "", spirv, stage_and_wg, "spirv shader compile")
        }
        fn neolang_gpu_buffer_alloc(handle: *mut u8, byte_len: u64, align: u64, out_meta: *mut u64) -> i32 {
            neolang_gpu_buffer_alloc_init(handle, byte_len, align, std::ptr::null(), out_meta)
        }
        fn neolang_gpu_buffer_alloc_init(
            handle: *mut u8, byte_len: u64, align: u64, init_ptr: *const u8, out_meta: *mut u64,
        ) -> i32 {
            if out_meta.is_null() { return 0; }
            let init = (!init_ptr.is_null() && byte_len > 0).then(|| opt_slice(init_ptr, byte_len));
            with_host(handle, 0, |h| {
                log_err("buffer alloc", 0, h.session.alloc_buffer_raw(byte_len as usize, align.max(16) as usize, init).map(|raw| {
                    unsafe {
                        out_meta.add(0).write(raw.block as u64);
                        out_meta.add(1).write(raw.gpu);
                        out_meta.add(2).write(raw.cpu as usize as u64);
                    }
                    1
                }))
            })
        }
        fn neolang_gpu_buffer_write(cpu_addr: u64, byte_offset: u64, src_ptr: *const u8, byte_len: u64) {
            if cpu_addr != 0 && !src_ptr.is_null() && byte_len > 0 {
                unsafe {
                    let dst = (cpu_addr as usize as *mut u8).add(byte_offset as usize);
                    std::ptr::copy_nonoverlapping(src_ptr, dst, byte_len as usize);
                }
            }
        }
        fn neolang_gpu_buffer_read(cpu_addr: u64, byte_offset: u64, dst_ptr: *mut u8, byte_len: u64) {
            if cpu_addr != 0 && !dst_ptr.is_null() && byte_len > 0 {
                unsafe {
                    let src = (cpu_addr as usize as *const u8).add(byte_offset as usize);
                    std::ptr::copy_nonoverlapping(src, dst_ptr, byte_len as usize);
                }
            }
        }
        fn neolang_gpu_buffer_free(handle: *mut u8, block: u32) {
            with_host(handle, (), |h| h.session.free_buffer_block(block));
        }
        fn neolang_gpu_texture_create(
            handle: *mut u8, width: u32, height: u32, format: i32, usage: u32, out_bindless: *mut u32,
        ) -> i32 {
            neolang_gpu_texture_create_init(handle, width, height, format, usage, std::ptr::null(), 0, out_bindless)
        }
        fn neolang_gpu_texture_create_init(
            handle: *mut u8, width: u32, height: u32, format: i32, usage: u32,
            init_ptr: *const u8, init_len: u64, out_bindless: *mut u32,
        ) -> i32 {
            let desc = TextureDesc::new(width, height, decode_format(format), TextureUsage(usage));
            let init = (!init_ptr.is_null() && init_len > 0).then(|| opt_slice(init_ptr, init_len));
            with_host(handle, -1, |h| {
                log_err("texture create", -1, h.session.create_texture_raw(desc, init).map(|(id, slot)| {
                    if !out_bindless.is_null() { unsafe { out_bindless.write(slot); } }
                    id as i32
                }))
            })
        }
        fn neolang_gpu_texture_write(handle: *mut u8, tex_id: u32, src_ptr: *const u8, src_len: u64) -> i32 {
            if src_ptr.is_null() || src_len == 0 { return 0; }
            with_host(handle, 0, |h| {
                log_err("texture write", 0, h.session.write_texture_id(tex_id, opt_slice(src_ptr, src_len)).map(|()| 1))
            })
        }
        fn neolang_gpu_texture_read(handle: *mut u8, tex_id: u32, dst_ptr: *mut u8, dst_len: u64) -> i32 {
            if dst_ptr.is_null() || dst_len == 0 { return 0; }
            with_host(handle, 0, |h| {
                log_err("texture read", 0, h.session.read_texture_id(tex_id).map(|bytes| {
                    let n = bytes.len().min(dst_len as usize);
                    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst_ptr, n); }
                    1
                }))
            })
        }
        fn neolang_gpu_texture_free(handle: *mut u8, tex_id: u32) {
            with_host(handle, (), |h| h.session.free_texture_id(tex_id));
        }
        fn neolang_gpu_sampler_create(handle: *mut u8, out_bindless: *mut u32) -> i32 {
            with_host(handle, -1, |h| {
                log_err("sampler create", -1, h.session.create_sampler_raw(SamplerDesc::default()).map(|(id, slot)| {
                    if !out_bindless.is_null() { unsafe { out_bindless.write(slot); } }
                    id as i32
                }))
            })
        }
        fn neolang_gpu_sampler_free(handle: *mut u8, samp_id: u32) {
            with_host(handle, (), |h| h.session.free_sampler_id(samp_id));
        }
        fn neolang_gpu_surface_create(handle: *mut u8, native_view: *mut u8, width: u32, height: u32, depth_fmt: i32) -> *mut u8 {
            if native_view.is_null() { return std::ptr::null_mut(); }
            let mut req = SurfaceRequest { handle, native_view, width, height, depth_fmt, result: std::ptr::null_mut() };
            let data = std::ptr::from_mut(&mut req).cast();
            // Metal attaches a CAMetalLayer to the NSView, which belongs to AppKit's main thread.
            #[cfg(target_os = "macos")]
            if crate::core::rt_host_is_offthread_active() != 0 {
                crate::core::rt_host_dispatch_main_sync(create_surface, data);
                return req.result;
            }
            create_surface(data);
            req.result
        }
        fn neolang_gpu_surface_destroy(surface: *mut u8) {
            if !surface.is_null() {
                drop(unsafe { Box::from_raw(surface.cast::<Surface>()) });
            }
        }
        fn neolang_gpu_frame_begin(handle: *mut u8, surface: *mut u8, width: u32, height: u32) -> i32 {
            if surface.is_null() { return 0; }
            with_host(handle, 0, |h| {
                let surf = unsafe { &mut *surface.cast::<Surface>() };
                match h.session.begin_frame(surf, (width, height)) {
                    Ok(true) => { h.frame_skipped = false; 1 }
                    Ok(false) => { h.frame_skipped = true; 0 }
                    Err(e) => { h.frame_skipped = true; eprintln!("[neolang_gpu] frame begin failed: {e}"); 0 }
                }
            })
        }
        fn neolang_gpu_submit_begin(handle: *mut u8) -> i32 {
            with_host(handle, 0, |h| match h.session.begin_submit() {
                Ok(()) => { h.frame_skipped = false; 1 }
                Err(e) => { h.frame_skipped = true; eprintln!("[neolang_gpu] submit begin failed: {e}"); 0 }
            })
        }
        fn neolang_gpu_frame_end(handle: *mut u8) -> u64 {
            with_host(handle, 0, |h| {
                if h.frame_skipped {
                    h.frame_skipped = false;
                    return 0;
                }
                log_err("frame end", 0, h.session.end_frame())
            })
        }
        fn neolang_gpu_dispatch(
            handle: *mut u8, shader_id: u32, root_ptr: *const u8, root_len: u64, tx: u32, ty: u32, tz: u32,
        ) {
            with_active(handle, (), |s| {
                log_err("dispatch", (), s.dispatch_bytes(Shader::from_raw(shader_id), opt_slice(root_ptr, root_len), [tx, ty, tz]));
            });
        }
        fn neolang_gpu_dispatch_ptr(
            handle: *mut u8, shader_id: u32, root_gpu: u64, tx: u32, ty: u32, tz: u32,
        ) {
            with_active(handle, (), |s| {
                log_err("dispatch_ptr", (), s.dispatch_ptr(Shader::from_raw(shader_id), root_gpu, [tx, ty, tz]));
            });
        }
        fn neolang_gpu_prewarm_compute(handle: *mut u8, shader_id: u32) -> i32 {
            with_host(handle, 0, |h| {
                log_err("prewarm_compute", 0, h.session.gpu_mut().prewarm_compute(Shader::from_raw(shader_id)).map(|()| 1))
            })
        }
        fn neolang_gpu_prewarm_render(
            handle: *mut u8, vs_id: u32, fs_id: u32, state_bits: u64, color_fmt: i32,
        ) -> i32 {
            with_host(handle, 0, |h| {
                let fmts = [decode_format(color_fmt)];
                log_err(
                    "prewarm_render",
                    0,
                    h.session
                        .gpu_mut()
                        .prewarm_render(
                            Shader::from_raw(vs_id),
                            Shader::from_raw(fs_id),
                            decode_draw_state(state_bits),
                            &fmts,
                        )
                        .map(|()| 1),
                )
            })
        }
        fn neolang_gpu_barrier(handle: *mut u8) {
            with_active(handle, (), |s| { let _ = s.barrier(); });
        }
        fn neolang_gpu_render_begin_surface(handle: *mut u8, do_clear: i32, r: f32, g: f32, b: f32, a: f32) -> i32 {
            let clear = (do_clear != 0).then_some([r, g, b, a]);
            with_active(handle, 0, |s| log_err("render_begin_surface", 0, s.begin_render_surface(clear).map(|()| 2)))
        }
        fn neolang_gpu_render_begin_texture(handle: *mut u8, tex_id: u32, do_clear: i32, r: f32, g: f32, b: f32, a: f32) -> i32 {
            let clear = (do_clear != 0).then_some([r, g, b, a]);
            with_active(handle, 0, |s| log_err("render_begin_texture", 0, s.begin_render_texture(tex_id, clear).map(|()| 2)))
        }
        fn neolang_gpu_render_end(handle: *mut u8) {
            with_active(handle, (), |s| s.end_render());
        }
        fn neolang_gpu_draw(
            handle: *mut u8, vs_id: u32, fs_id: u32, state_bits: u64,
            root_ptr: *const u8, root_len: u64, first_vertex: u32, vertex_count: u32,
        ) {
            with_active(handle, (), |s| {
                log_err("draw", (), s.draw_bytes(
                    Shader::from_raw(vs_id),
                    Shader::from_raw(fs_id),
                    decode_draw_state(state_bits),
                    opt_slice(root_ptr, root_len),
                    first_vertex,
                    vertex_count,
                    1,
                ));
            });
        }
    }
}

#[cfg(feature = "gpu")]
pub use imp::*;

#[cfg(not(feature = "gpu"))]
pub fn resolve_gpu_symbol(_name: &str) -> Option<usize> {
    None
}
