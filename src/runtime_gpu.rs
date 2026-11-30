//! Thin C-ABI host bindings to `noapi` for `std/gpu.neo` (`--profile=native`).
//!
//! All raw pointer dereferences are quarantined strictly inside this module.
//! When compiled with `--features gpu` (enabled by default), these symbols drive
//! real Metal 4 GPU execution via `noapi`. Without `gpu`, safe stubs are exported.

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

    #[inline(always)]
    unsafe fn get_host<'a>(handle: i64) -> &'a mut GpuHost {
        unsafe { &mut *(handle as usize as *mut GpuHost) }
    }

    #[inline(always)]
    unsafe fn get_session<'a>(handle: i64) -> &'a mut Session {
        unsafe { &mut get_host(handle).session }
    }

    #[inline(always)]
    unsafe fn get_surface<'a>(handle: i64) -> &'a mut Surface {
        unsafe { &mut *(handle as usize as *mut Surface) }
    }

    fn decode_format(raw: i32) -> Format {
        match raw {
            0 => Format::Rgba8Unorm,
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

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_f32_bits(v: f32) -> u32 {
        v.to_bits()
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_create() -> i64 {
        match Session::new() {
            Ok(session) => Box::into_raw(Box::new(GpuHost {
                session,
                frame_skipped: false,
            })) as usize as i64,
            Err(e) => {
                eprintln!("[neolang_gpu] create failed: {e}");
                0
            }
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_destroy(handle: i64) {
        if handle == 0 {
            return;
        }
        let mut host = unsafe { Box::from_raw(handle as usize as *mut GpuHost) };
        let _ = host.session.gpu_mut().wait_idle();
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_wait(handle: i64, ticket: u64) {
        if handle == 0 || ticket == 0 {
            return;
        }
        let session = unsafe { get_session(handle) };
        let _ = session.gpu().wait(ticket);
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_wait_idle(handle: i64) {
        if handle == 0 {
            return;
        }
        let session = unsafe { get_session(handle) };
        let _ = session.gpu_mut().wait_idle();
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_shader_msl(
        handle: i64,
        entry_ptr: *const u8,
        entry_len: i64,
        msl_ptr: *const u8,
        msl_len: i64,
        stage_and_wg: u64,
    ) -> i32 {
        if handle == 0 || entry_ptr.is_null() || msl_ptr.is_null() || entry_len <= 0 || msl_len <= 0
        {
            return -1;
        }
        let session = unsafe { get_session(handle) };
        let entry = unsafe {
            std::str::from_utf8(std::slice::from_raw_parts(entry_ptr, entry_len as usize))
                .unwrap_or("")
        };
        let msl = unsafe {
            std::str::from_utf8(std::slice::from_raw_parts(msl_ptr, msl_len as usize))
                .unwrap_or("")
        };
        let stage = ((stage_and_wg >> 48) & 0xFFFF) as i32;
        let wg_x = (stage_and_wg & 0xFFFF) as u32;
        let wg_y = ((stage_and_wg >> 16) & 0xFFFF) as u32;
        let wg_z = ((stage_and_wg >> 32) & 0xFFFF) as u32;
        let st = match stage {
            0 => Stage::Compute,
            1 => Stage::Vertex,
            2 => Stage::Fragment,
            _ => return -1,
        };
        let desc = ShaderDesc {
            entry,
            stage: st,
            msl,
            spirv: &[],
            workgroup: [wg_x.max(1), wg_y.max(1), wg_z.max(1)],
        };
        match session.gpu_mut().shader(desc) {
            Ok(sh) => sh.raw() as i32,
            Err(e) => {
                eprintln!("[neolang_gpu] shader compile failed: {e}");
                -1
            }
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_shader_spirv(
        handle: i64,
        entry_ptr: *const u8,
        entry_len: i64,
        spv_ptr: *const u8,
        spv_len: i64,
        stage_and_wg: u64,
    ) -> i32 {
        if handle == 0 || entry_ptr.is_null() || spv_ptr.is_null() || entry_len <= 0 || spv_len <= 0
        {
            return -1;
        }
        let session = unsafe { get_session(handle) };
        let entry = unsafe {
            std::str::from_utf8(std::slice::from_raw_parts(entry_ptr, entry_len as usize))
                .unwrap_or("")
        };
        let spirv = unsafe { std::slice::from_raw_parts(spv_ptr, spv_len as usize) };
        let stage = ((stage_and_wg >> 48) & 0xFFFF) as i32;
        let wg_x = (stage_and_wg & 0xFFFF) as u32;
        let wg_y = ((stage_and_wg >> 16) & 0xFFFF) as u32;
        let wg_z = ((stage_and_wg >> 32) & 0xFFFF) as u32;
        let st = match stage {
            0 => Stage::Compute,
            1 => Stage::Vertex,
            2 => Stage::Fragment,
            _ => return -1,
        };
        let desc = ShaderDesc {
            entry,
            stage: st,
            msl: "",
            spirv,
            workgroup: [wg_x.max(1), wg_y.max(1), wg_z.max(1)],
        };
        match session.gpu_mut().shader(desc) {
            Ok(sh) => sh.raw() as i32,
            Err(e) => {
                eprintln!("[neolang_gpu] spirv shader compile failed: {e}");
                -1
            }
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_buffer_alloc(
        handle: i64,
        byte_len: u64,
        align: u64,
        out_meta: *mut u64,
    ) -> i32 {
        neolang_gpu_buffer_alloc_init(handle, byte_len, align, std::ptr::null(), out_meta)
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_buffer_alloc_init(
        handle: i64,
        byte_len: u64,
        align: u64,
        init_ptr: *const u8,
        out_meta: *mut u64,
    ) -> i32 {
        if handle == 0 || out_meta.is_null() {
            return 0;
        }
        let session = unsafe { get_session(handle) };
        let init = if init_ptr.is_null() || byte_len == 0 {
            None
        } else {
            Some(unsafe { std::slice::from_raw_parts(init_ptr, byte_len as usize) })
        };
        match session.alloc_buffer_raw(byte_len as usize, align.max(16) as usize, init) {
            Ok(raw) => {
                unsafe {
                    out_meta.add(0).write(raw.block as u64);
                    out_meta.add(1).write(raw.gpu);
                    out_meta.add(2).write(raw.cpu as usize as u64);
                }
                1
            }
            Err(e) => {
                eprintln!("[neolang_gpu] buffer alloc failed: {e}");
                0
            }
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_buffer_write(
        cpu_addr: u64,
        byte_offset: u64,
        src_ptr: *const u8,
        byte_len: u64,
    ) {
        if cpu_addr == 0 || src_ptr.is_null() || byte_len == 0 {
            return;
        }
        unsafe {
            let dst = (cpu_addr as usize as *mut u8).add(byte_offset as usize);
            std::ptr::copy_nonoverlapping(src_ptr, dst, byte_len as usize);
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_buffer_read(
        cpu_addr: u64,
        byte_offset: u64,
        dst_ptr: *mut u8,
        byte_len: u64,
    ) {
        if cpu_addr == 0 || dst_ptr.is_null() || byte_len == 0 {
            return;
        }
        unsafe {
            let src = (cpu_addr as usize as *const u8).add(byte_offset as usize);
            std::ptr::copy_nonoverlapping(src, dst_ptr, byte_len as usize);
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_buffer_free(handle: i64, block: u32) {
        if handle == 0 {
            return;
        }
        let session = unsafe { get_session(handle) };
        session.free_buffer_block(block);
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_texture_create(
        handle: i64,
        width: u32,
        height: u32,
        format: i32,
        usage: u32,
        out_bindless: *mut u32,
    ) -> i32 {
        neolang_gpu_texture_create_init(
            handle,
            width,
            height,
            format,
            usage,
            std::ptr::null(),
            0,
            out_bindless,
        )
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_texture_create_init(
        handle: i64,
        width: u32,
        height: u32,
        format: i32,
        usage: u32,
        init_ptr: *const u8,
        init_len: u64,
        out_bindless: *mut u32,
    ) -> i32 {
        if handle == 0 {
            return -1;
        }
        let session = unsafe { get_session(handle) };
        let desc = TextureDesc::new(width, height, decode_format(format), TextureUsage(usage));
        let init = if init_ptr.is_null() || init_len == 0 {
            None
        } else {
            Some(unsafe { std::slice::from_raw_parts(init_ptr, init_len as usize) })
        };
        match session.create_texture_raw(desc, init) {
            Ok((id, slot)) => {
                if !out_bindless.is_null() {
                    unsafe { out_bindless.write(slot) };
                }
                id as i32
            }
            Err(e) => {
                eprintln!("[neolang_gpu] texture create failed: {e}");
                -1
            }
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_texture_read(
        handle: i64,
        tex_id: u32,
        dst_ptr: *mut u8,
        dst_len: u64,
    ) -> i32 {
        if handle == 0 || dst_ptr.is_null() || dst_len == 0 {
            return 0;
        }
        let session = unsafe { get_session(handle) };
        match session.read_texture_id(tex_id) {
            Ok(bytes) => {
                let copy_len = bytes.len().min(dst_len as usize);
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst_ptr, copy_len) };
                1
            }
            Err(e) => {
                eprintln!("[neolang_gpu] texture read failed: {e}");
                0
            }
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_texture_free(handle: i64, tex_id: u32) {
        if handle == 0 {
            return;
        }
        let session = unsafe { get_session(handle) };
        session.free_texture_id(tex_id);
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_sampler_create(handle: i64, out_bindless: *mut u32) -> i32 {
        if handle == 0 {
            return -1;
        }
        let session = unsafe { get_session(handle) };
        match session.create_sampler_raw(SamplerDesc::default()) {
            Ok((id, slot)) => {
                if !out_bindless.is_null() {
                    unsafe { out_bindless.write(slot) };
                }
                id as i32
            }
            Err(e) => {
                eprintln!("[neolang_gpu] sampler create failed: {e}");
                -1
            }
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_sampler_free(handle: i64, samp_id: u32) {
        if handle == 0 {
            return;
        }
        let session = unsafe { get_session(handle) };
        session.free_sampler_id(samp_id);
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_surface_create(
        handle: i64,
        native_view: i64,
        width: u32,
        height: u32,
        depth_fmt: i32,
    ) -> i64 {
        if handle == 0 || native_view == 0 {
            return 0;
        }
        let session = unsafe { get_session(handle) };
        let cfg = if depth_fmt >= 0 {
            SurfaceConfig::default().with_depth(decode_format(depth_fmt))
        } else {
            SurfaceConfig::default()
        };
        match session.gpu_mut().surface(native_view as isize, width, height, cfg) {
            Ok(surf) => Box::into_raw(Box::new(surf)) as usize as i64,
            Err(e) => {
                eprintln!("[neolang_gpu] surface create failed: {e}");
                0
            }
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_surface_destroy(surface: i64) {
        if surface == 0 {
            return;
        }
        let _ = unsafe { Box::from_raw(surface as usize as *mut Surface) };
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_frame_begin(
        handle: i64,
        surface: i64,
        width: u32,
        height: u32,
    ) -> i32 {
        if handle == 0 || surface == 0 {
            return 0;
        }
        let host = unsafe { get_host(handle) };
        let surf = unsafe { get_surface(surface) };
        match host.session.begin_frame(surf, (width, height)) {
            Ok(true) => {
                host.frame_skipped = false;
                1
            }
            Ok(false) => {
                host.frame_skipped = true;
                0
            }
            Err(e) => {
                host.frame_skipped = true;
                eprintln!("[neolang_gpu] frame begin failed: {e}");
                0
            }
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_submit_begin(handle: i64) -> i32 {
        if handle == 0 {
            return 0;
        }
        let host = unsafe { get_host(handle) };
        match host.session.begin_submit() {
            Ok(()) => {
                host.frame_skipped = false;
                1
            }
            Err(e) => {
                host.frame_skipped = true;
                eprintln!("[neolang_gpu] submit begin failed: {e}");
                0
            }
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_frame_end(handle: i64) -> u64 {
        if handle == 0 {
            return 0;
        }
        let host = unsafe { get_host(handle) };
        if host.frame_skipped {
            host.frame_skipped = false;
            return 0;
        }
        match host.session.end_frame() {
            Ok(ticket) => ticket,
            Err(e) => {
                eprintln!("[neolang_gpu] frame end failed: {e}");
                0
            }
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_dispatch(
        handle: i64,
        shader_id: u32,
        root_ptr: *const u8,
        root_len: u64,
        tx: u32,
        ty: u32,
        tz: u32,
    ) {
        if handle == 0 {
            return;
        }
        let host = unsafe { get_host(handle) };
        if host.frame_skipped {
            return;
        }
        let bytes = if root_ptr.is_null() || root_len == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(root_ptr, root_len as usize) }
        };
        if let Err(e) = host
            .session
            .dispatch_bytes(Shader::from_raw(shader_id), bytes, [tx, ty, tz])
        {
            eprintln!("[neolang_gpu] dispatch failed: {e}");
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_barrier(handle: i64) {
        if handle == 0 {
            return;
        }
        let host = unsafe { get_host(handle) };
        if host.frame_skipped {
            return;
        }
        let _ = host.session.barrier();
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_render_begin_surface(
        handle: i64,
        do_clear: i32,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    ) -> i32 {
        if handle == 0 {
            return 0;
        }
        let host = unsafe { get_host(handle) };
        if host.frame_skipped {
            return 0;
        }
        let clear = if do_clear != 0 { Some([r, g, b, a]) } else { None };
        match host.session.begin_render_surface(clear) {
            Ok(()) => 2,
            Err(e) => {
                eprintln!("[neolang_gpu] render_begin_surface failed: {e}");
                0
            }
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_render_begin_texture(
        handle: i64,
        tex_id: u32,
        do_clear: i32,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    ) -> i32 {
        if handle == 0 {
            return 0;
        }
        let host = unsafe { get_host(handle) };
        if host.frame_skipped {
            return 0;
        }
        let clear = if do_clear != 0 { Some([r, g, b, a]) } else { None };
        match host.session.begin_render_texture(tex_id, clear) {
            Ok(()) => 2,
            Err(e) => {
                eprintln!("[neolang_gpu] render_begin_texture failed: {e}");
                0
            }
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_render_end(handle: i64) {
        if handle == 0 {
            return;
        }
        let host = unsafe { get_host(handle) };
        if host.frame_skipped {
            return;
        }
        host.session.end_render();
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_draw(
        handle: i64,
        vs_id: u32,
        fs_id: u32,
        state_bits: u64,
        root_ptr: *const u8,
        root_len: u64,
        first_vertex: u32,
        vertex_count: u32,
    ) {
        if handle == 0 {
            return;
        }
        let host = unsafe { get_host(handle) };
        if host.frame_skipped {
            return;
        }
        let bytes = if root_ptr.is_null() || root_len == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(root_ptr, root_len as usize) }
        };
        if let Err(e) = host.session.draw_bytes(
            Shader::from_raw(vs_id),
            Shader::from_raw(fs_id),
            decode_draw_state(state_bits),
            bytes,
            first_vertex,
            vertex_count,
            1,
        ) {
            eprintln!("[neolang_gpu] draw failed: {e}");
        }
    }
}

#[cfg(not(feature = "gpu"))]
mod imp {
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_f32_bits(v: f32) -> u32 { v.to_bits() }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_create() -> i64 { 0 }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_destroy(_handle: i64) {}
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_wait(_handle: i64, _ticket: u64) {}
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_wait_idle(_handle: i64) {}
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_shader_msl(
        _handle: i64, _ep: *const u8, _el: i64, _mp: *const u8, _ml: i64, _swg: u64,
    ) -> i32 { -1 }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_shader_spirv(
        _handle: i64, _ep: *const u8, _el: i64, _sp: *const u8, _sl: i64, _swg: u64,
    ) -> i32 { -1 }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_buffer_alloc(
        _handle: i64, _len: u64, _align: u64, _out: *mut u64,
    ) -> i32 { 0 }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_buffer_alloc_init(
        _handle: i64, _len: u64, _align: u64, _init: *const u8, _out: *mut u64,
    ) -> i32 { 0 }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_buffer_write(_cpu: u64, _off: u64, _src: *const u8, _len: u64) {}
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_buffer_read(_cpu: u64, _off: u64, _dst: *mut u8, _len: u64) {}
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_buffer_free(_handle: i64, _block: u32) {}
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_texture_create(
        _handle: i64, _w: u32, _h: u32, _fmt: i32, _usage: u32, _ob: *mut u32,
    ) -> i32 { -1 }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_texture_create_init(
        _handle: i64, _w: u32, _h: u32, _fmt: i32, _usage: u32, _ip: *const u8, _il: u64, _ob: *mut u32,
    ) -> i32 { -1 }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_texture_read(_handle: i64, _tid: u32, _dst: *mut u8, _len: u64) -> i32 { 0 }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_texture_free(_handle: i64, _tid: u32) {}
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_sampler_create(_handle: i64, _ob: *mut u32) -> i32 { -1 }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_sampler_free(_handle: i64, _sid: u32) {}
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_surface_create(_h: i64, _v: i64, _w: u32, _h2: u32, _d: i32) -> i64 { 0 }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_surface_destroy(_s: i64) {}
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_frame_begin(_h: i64, _s: i64, _w: u32, _h2: u32) -> i32 { 0 }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_submit_begin(_h: i64) -> i32 { 0 }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_frame_end(_h: i64) -> u64 { 0 }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_dispatch(
        _h: i64, _sid: u32, _rp: *const u8, _rl: u64, _tx: u32, _ty: u32, _tz: u32,
    ) {}
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_barrier(_h: i64) {}
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_render_begin_surface(
        _h: i64, _c: i32, _r: f32, _g: f32, _b: f32, _a: f32,
    ) -> i32 { 0 }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_render_begin_texture(
        _h: i64, _tid: u32, _c: i32, _r: f32, _g: f32, _b: f32, _a: f32,
    ) -> i32 { 0 }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_render_end(_h: i64) {}
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_gpu_draw(
        _h: i64, _vs: u32, _fs: u32, _st: u64, _rp: *const u8, _rl: u64, _fv: u32, _vc: u32,
    ) {}
}

pub use imp::*;

/// Resolves any `neolang_gpu_*` C-ABI symbol address for JIT host FFI binding.
pub fn resolve_gpu_symbol(name: &str) -> Option<usize> {
    let addr = match name {
        "neolang_gpu_f32_bits" => neolang_gpu_f32_bits as *const () as usize,
        "neolang_gpu_create" => neolang_gpu_create as *const () as usize,
        "neolang_gpu_destroy" => neolang_gpu_destroy as *const () as usize,
        "neolang_gpu_wait" => neolang_gpu_wait as *const () as usize,
        "neolang_gpu_wait_idle" => neolang_gpu_wait_idle as *const () as usize,
        "neolang_gpu_shader_msl" => neolang_gpu_shader_msl as *const () as usize,
        "neolang_gpu_shader_spirv" => neolang_gpu_shader_spirv as *const () as usize,
        "neolang_gpu_buffer_alloc" => neolang_gpu_buffer_alloc as *const () as usize,
        "neolang_gpu_buffer_alloc_init" => neolang_gpu_buffer_alloc_init as *const () as usize,
        "neolang_gpu_buffer_write" => neolang_gpu_buffer_write as *const () as usize,
        "neolang_gpu_buffer_read" => neolang_gpu_buffer_read as *const () as usize,
        "neolang_gpu_buffer_free" => neolang_gpu_buffer_free as *const () as usize,
        "neolang_gpu_texture_create" => neolang_gpu_texture_create as *const () as usize,
        "neolang_gpu_texture_create_init" => neolang_gpu_texture_create_init as *const () as usize,
        "neolang_gpu_texture_read" => neolang_gpu_texture_read as *const () as usize,
        "neolang_gpu_texture_free" => neolang_gpu_texture_free as *const () as usize,
        "neolang_gpu_sampler_create" => neolang_gpu_sampler_create as *const () as usize,
        "neolang_gpu_sampler_free" => neolang_gpu_sampler_free as *const () as usize,
        "neolang_gpu_surface_create" => neolang_gpu_surface_create as *const () as usize,
        "neolang_gpu_surface_destroy" => neolang_gpu_surface_destroy as *const () as usize,
        "neolang_gpu_frame_begin" => neolang_gpu_frame_begin as *const () as usize,
        "neolang_gpu_submit_begin" => neolang_gpu_submit_begin as *const () as usize,
        "neolang_gpu_frame_end" => neolang_gpu_frame_end as *const () as usize,
        "neolang_gpu_dispatch" => neolang_gpu_dispatch as *const () as usize,
        "neolang_gpu_barrier" => neolang_gpu_barrier as *const () as usize,
        "neolang_gpu_render_begin_surface" => neolang_gpu_render_begin_surface as *const () as usize,
        "neolang_gpu_render_begin_texture" => neolang_gpu_render_begin_texture as *const () as usize,
        "neolang_gpu_render_end" => neolang_gpu_render_end as *const () as usize,
        "neolang_gpu_draw" => neolang_gpu_draw as *const () as usize,
        _ => return None,
    };
    Some(addr)
}
