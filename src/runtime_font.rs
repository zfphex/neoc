//! Thin C-ABI host bindings to `ttf-parser` for `std/font.neo` (`--profile=native`).
//!
//! All raw pointer dereferences are quarantined strictly inside this module.
//! When compiled with `--features font` (enabled by default), these symbols
//! parse TrueType/OpenType font files and extract flat SoA quadratic outlines
//! directly into caller-owned buffers with zero per-glyph heap allocations.
//! When compiled without `font`, safe stubs are exported.

#![allow(unsafe_code)]

#[cfg(feature = "font")]
mod imp {
    use ttf_parser::{Face, GlyphId, OutlineBuilder};

    struct FontData {
        bytes: Box<[u8]>,
        face_index: u32,
        units_per_em: i32,
        ascender: i32,
        descender: i32,
        line_gap: i32,
    }

    #[inline(always)]
    unsafe fn get_font<'a>(handle: i64) -> &'a FontData {
        unsafe { &*(handle as usize as *const FontData) }
    }

    struct FlatQuadBuilder {
        x0: *mut f32,
        y0: *mut f32,
        cx: *mut f32,
        cy: *mut f32,
        x1: *mut f32,
        y1: *mut f32,
        cap: usize,
        count: usize,
        start_x: f32,
        start_y: f32,
        cur_x: f32,
        cur_y: f32,
        in_contour: bool,
    }

    impl FlatQuadBuilder {
        #[inline(always)]
        fn push_quad(&mut self, ax: f32, ay: f32, cx: f32, cy: f32, bx: f32, by: f32) {
            if self.count < self.cap {
                let idx = self.count;
                unsafe {
                    *self.x0.add(idx) = ax;
                    *self.y0.add(idx) = ay;
                    *self.cx.add(idx) = cx;
                    *self.cy.add(idx) = cy;
                    *self.x1.add(idx) = bx;
                    *self.y1.add(idx) = by;
                }
            }
            self.count += 1;
        }
    }

    impl OutlineBuilder for FlatQuadBuilder {
        fn move_to(&mut self, x: f32, y: f32) {
            self.start_x = x;
            self.start_y = y;
            self.cur_x = x;
            self.cur_y = y;
            self.in_contour = true;
        }

        fn line_to(&mut self, x: f32, y: f32) {
            let ax = self.cur_x;
            let ay = self.cur_y;
            if ax != x || ay != y {
                self.push_quad(ax, ay, 0.5 * (ax + x), 0.5 * (ay + y), x, y);
            }
            self.cur_x = x;
            self.cur_y = y;
        }

        fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
            let ax = self.cur_x;
            let ay = self.cur_y;
            self.push_quad(ax, ay, x1, y1, x, y);
            self.cur_x = x;
            self.cur_y = y;
        }

        fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
            // Split cubic Bezier into 2 quadratics using midpoint approximation.
            let p0x = self.cur_x;
            let p0y = self.cur_y;
            let c0x = 0.25 * (p0x + 3.0 * x1);
            let c0y = 0.25 * (p0y + 3.0 * y1);
            let c1x = 0.25 * (x + 3.0 * x2);
            let c1y = 0.25 * (y + 3.0 * y2);
            let midx = 0.5 * (c0x + c1x);
            let midy = 0.5 * (c0y + c1y);
            self.push_quad(p0x, p0y, c0x, c0y, midx, midy);
            self.push_quad(midx, midy, c1x, c1y, x, y);
            self.cur_x = x;
            self.cur_y = y;
        }

        fn close(&mut self) {
            if self.in_contour && (self.cur_x != self.start_x || self.cur_y != self.start_y) {
                let ax = self.cur_x;
                let ay = self.cur_y;
                let bx = self.start_x;
                let by = self.start_y;
                self.push_quad(ax, ay, 0.5 * (ax + bx), 0.5 * (ay + by), bx, by);
            }
            self.cur_x = self.start_x;
            self.cur_y = self.start_y;
            self.in_contour = false;
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_font_load_file(path_ptr: *const u8, path_len: i64) -> i64 {
        if path_ptr.is_null() || path_len <= 0 {
            return 0;
        }
        let path_str = unsafe {
            let slice = std::slice::from_raw_parts(path_ptr, path_len as usize);
            match std::str::from_utf8(slice) {
                Ok(s) => s,
                Err(_) => return 0,
            }
        };
        let bytes = match std::fs::read(path_str) {
            Ok(b) => b.into_boxed_slice(),
            Err(_) => return 0,
        };
        let face = match Face::parse(&bytes, 0) {
            Ok(f) => f,
            Err(_) => return 0,
        };
        let units_per_em = face.units_per_em() as i32;
        let ascender = face.ascender() as i32;
        let descender = face.descender() as i32;
        let line_gap = face.line_gap() as i32;
        let data = Box::new(FontData {
            bytes,
            face_index: 0,
            units_per_em,
            ascender,
            descender,
            line_gap,
        });
        Box::into_raw(data) as usize as i64
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_font_destroy(handle: i64) {
        if handle == 0 {
            return;
        }
        unsafe {
            drop(Box::from_raw(handle as usize as *mut FontData));
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_font_metrics(handle: i64, out_metrics: *mut i32) -> i32 {
        if handle == 0 || out_metrics.is_null() {
            return 0;
        }
        let font = unsafe { get_font(handle) };
        unsafe {
            *out_metrics.add(0) = font.units_per_em;
            *out_metrics.add(1) = font.ascender;
            *out_metrics.add(2) = font.descender;
            *out_metrics.add(3) = font.line_gap;
        }
        1
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_font_glyph_id(handle: i64, codepoint: u32) -> u32 {
        if handle == 0 {
            return 0;
        }
        let ch = match char::from_u32(codepoint) {
            Some(c) => c,
            None => return 0,
        };
        let font = unsafe { get_font(handle) };
        let face = match Face::parse(&font.bytes, font.face_index) {
            Ok(f) => f,
            Err(_) => return 0,
        };
        match face.glyph_index(ch) {
            Some(gid) => gid.0 as u32,
            None => 0,
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_font_glyph_metrics(
        handle: i64,
        gid: u32,
        out_metrics: *mut i32,
    ) -> i32 {
        if handle == 0 || out_metrics.is_null() {
            return 0;
        }
        let font = unsafe { get_font(handle) };
        let face = match Face::parse(&font.bytes, font.face_index) {
            Ok(f) => f,
            Err(_) => return 0,
        };
        let glyph = GlyphId(gid as u16);
        let adv = face.glyph_hor_advance(glyph).unwrap_or(0) as i32;
        let lsb = face.glyph_hor_side_bearing(glyph).unwrap_or(0) as i32;
        let (x0, y0, x1, y1, has_outline) = match face.glyph_bounding_box(glyph) {
            Some(bb) => (
                bb.x_min as i32,
                bb.y_min as i32,
                bb.x_max as i32,
                bb.y_max as i32,
                1,
            ),
            None => (0, 0, 0, 0, 0),
        };
        unsafe {
            *out_metrics.add(0) = adv;
            *out_metrics.add(1) = lsb;
            *out_metrics.add(2) = x0;
            *out_metrics.add(3) = y0;
            *out_metrics.add(4) = x1;
            *out_metrics.add(5) = y1;
        }
        has_outline
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_font_kerning(handle: i64, left_gid: u32, right_gid: u32) -> i32 {
        if handle == 0 {
            return 0;
        }
        let font = unsafe { get_font(handle) };
        let face = match Face::parse(&font.bytes, font.face_index) {
            Ok(f) => f,
            Err(_) => return 0,
        };
        let kern = match face.tables().kern {
            Some(k) => k,
            None => return 0,
        };
        let l = GlyphId(left_gid as u16);
        let r = GlyphId(right_gid as u16);
        for subtable in kern.subtables {
            if subtable.horizontal && !subtable.variable {
                if let Some(val) = subtable.glyphs_kerning(l, r) {
                    return val as i32;
                }
            }
        }
        0
    }

    /// Populates `out_gids[0..128]` for ASCII codepoints in a single `Face::parse`.
    /// Returns 1 if the font has a horizontal non-variable `kern` table, else 0.
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_font_fill_ascii_gids(handle: i64, out_gids: *mut u32) -> i32 {
        if handle == 0 || out_gids.is_null() {
            return 0;
        }
        let font = unsafe { get_font(handle) };
        let face = match Face::parse(&font.bytes, font.face_index) {
            Ok(f) => f,
            Err(_) => return 0,
        };
        for cp in 0u32..128u32 {
            let gid = char::from_u32(cp)
                .and_then(|c| face.glyph_index(c))
                .map(|g| g.0 as u32)
                .unwrap_or(0);
            unsafe {
                *out_gids.add(cp as usize) = gid;
            }
        }
        if let Some(kern) = face.tables().kern {
            for subtable in kern.subtables {
                if subtable.horizontal && !subtable.variable {
                    return 1;
                }
            }
        }
        0
    }

    /// Populates a flat `128 * 128` `i32` kerning table for ASCII glyph IDs in one `Face::parse`.
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_font_fill_ascii_kern(
        handle: i64,
        ascii_gids: *const u32,
        out_kern: *mut i32,
    ) -> i32 {
        if handle == 0 || ascii_gids.is_null() || out_kern.is_null() {
            return 0;
        }
        let font = unsafe { get_font(handle) };
        let face = match Face::parse(&font.bytes, font.face_index) {
            Ok(f) => f,
            Err(_) => return 0,
        };
        let kern = match face.tables().kern {
            Some(k) => k,
            None => return 0,
        };
        let gids = unsafe { std::slice::from_raw_parts(ascii_gids, 128) };
        let out = unsafe { std::slice::from_raw_parts_mut(out_kern, 128 * 128) };
        out.fill(0);
        for subtable in kern.subtables {
            if subtable.horizontal && !subtable.variable {
                for l in 0..128usize {
                    let lg = gids[l];
                    if lg == 0 {
                        continue;
                    }
                    let lgid = GlyphId(lg as u16);
                    let row = l * 128;
                    for r in 0..128usize {
                        let rg = gids[r];
                        if rg == 0 {
                            continue;
                        }
                        if let Some(val) = subtable.glyphs_kerning(lgid, GlyphId(rg as u16)) {
                            out[row + r] = val as i32;
                        }
                    }
                }
                return 1;
            }
        }
        0
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_font_glyph_outline(
        handle: i64,
        gid: u32,
        x0: *mut f32,
        y0: *mut f32,
        cx: *mut f32,
        cy: *mut f32,
        x1: *mut f32,
        y1: *mut f32,
        cap: i32,
    ) -> i32 {
        if handle == 0 || cap < 0 {
            return 0;
        }
        let font = unsafe { get_font(handle) };
        let face = match Face::parse(&font.bytes, font.face_index) {
            Ok(f) => f,
            Err(_) => return 0,
        };
        let has_ptrs = !x0.is_null()
            && !y0.is_null()
            && !cx.is_null()
            && !cy.is_null()
            && !x1.is_null()
            && !y1.is_null();
        let mut builder = FlatQuadBuilder {
            x0,
            y0,
            cx,
            cy,
            x1,
            y1,
            cap: if has_ptrs { cap as usize } else { 0 },
            count: 0,
            start_x: 0.0,
            start_y: 0.0,
            cur_x: 0.0,
            cur_y: 0.0,
            in_contour: false,
        };
        if face
            .outline_glyph(GlyphId(gid as u16), &mut builder)
            .is_none()
        {
            return 0;
        }
        if builder.count > builder.cap {
            -(builder.count as i32)
        } else {
            builder.count as i32
        }
    }
}

#[cfg(not(feature = "font"))]
mod imp {
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_font_load_file(_path_ptr: *const u8, _path_len: i64) -> i64 {
        0
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_font_destroy(_handle: i64) {}
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_font_metrics(_handle: i64, _out_metrics: *mut i32) -> i32 {
        0
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_font_glyph_id(_handle: i64, _codepoint: u32) -> u32 {
        0
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_font_glyph_metrics(
        _handle: i64,
        _gid: u32,
        _out_metrics: *mut i32,
    ) -> i32 {
        0
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_font_kerning(_handle: i64, _left_gid: u32, _right_gid: u32) -> i32 {
        0
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_font_fill_ascii_gids(_handle: i64, _out_gids: *mut u32) -> i32 {
        0
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_font_fill_ascii_kern(
        _handle: i64,
        _ascii_gids: *const u32,
        _out_kern: *mut i32,
    ) -> i32 {
        0
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_font_glyph_outline(
        _handle: i64,
        _gid: u32,
        _x0: *mut f32,
        _y0: *mut f32,
        _cx: *mut f32,
        _cy: *mut f32,
        _x1: *mut f32,
        _y1: *mut f32,
        _cap: i32,
    ) -> i32 {
        0
    }
}

pub use imp::*;

/// Resolves any `neolang_font_*` C-ABI symbol address for JIT host FFI binding.
pub fn resolve_font_symbol(name: &str) -> Option<usize> {
    let addr = match name {
        "neolang_font_load_file" => neolang_font_load_file as *const () as usize,
        "neolang_font_destroy" => neolang_font_destroy as *const () as usize,
        "neolang_font_metrics" => neolang_font_metrics as *const () as usize,
        "neolang_font_glyph_id" => neolang_font_glyph_id as *const () as usize,
        "neolang_font_glyph_metrics" => neolang_font_glyph_metrics as *const () as usize,
        "neolang_font_kerning" => neolang_font_kerning as *const () as usize,
        "neolang_font_fill_ascii_gids" => neolang_font_fill_ascii_gids as *const () as usize,
        "neolang_font_fill_ascii_kern" => neolang_font_fill_ascii_kern as *const () as usize,
        "neolang_font_glyph_outline" => neolang_font_glyph_outline as *const () as usize,
        _ => return None,
    };
    Some(addr)
}
