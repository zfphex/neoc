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
    use std::mem::ManuallyDrop;
    use ttf_parser::{Face, GlyphId, OutlineBuilder};

    struct FontData {
        face: ManuallyDrop<Face<'static>>,
        bytes_ptr: *mut [u8],
        units_per_em: i32,
        ascender: i32,
        descender: i32,
        line_gap: i32,
    }

    impl Drop for FontData {
        fn drop(&mut self) {
            unsafe {
                ManuallyDrop::drop(&mut self.face);
                drop(Box::from_raw(self.bytes_ptr));
            }
        }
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

    crate::export_rt! {
        resolve_font_symbol;

        fn neolang_font_load_file(path_ptr: *const u8, path_len: i64) -> *mut u8 {
            if path_ptr.is_null() || path_len <= 0 { return std::ptr::null_mut(); }
            let Ok(path_str) = std::str::from_utf8(unsafe { std::slice::from_raw_parts(path_ptr, path_len as usize) }) else { return std::ptr::null_mut(); };
            let Ok(bytes) = std::fs::read(path_str).map(Vec::into_boxed_slice) else { return std::ptr::null_mut(); };
            let bytes_ptr = Box::into_raw(bytes);
            let slice: &'static [u8] = unsafe { &*bytes_ptr };
            let Ok(face) = Face::parse(slice, 0) else {
                unsafe { drop(Box::from_raw(bytes_ptr)); }
                return std::ptr::null_mut();
            };
            let data = Box::new(FontData {
                units_per_em: face.units_per_em() as i32,
                ascender: face.ascender() as i32,
                descender: face.descender() as i32,
                line_gap: face.line_gap() as i32,
                face: ManuallyDrop::new(face),
                bytes_ptr,
            });
            Box::into_raw(data).cast()
        }
        fn neolang_font_destroy(handle: *mut u8) {
            if !handle.is_null() {
                drop(unsafe { Box::from_raw(handle.cast::<FontData>()) });
            }
        }
        fn neolang_font_metrics(handle: *mut u8, out_metrics: *mut i32) -> i32 {
            if handle.is_null() || out_metrics.is_null() { return 0; }
            let font = unsafe { &*handle.cast::<FontData>() };
            unsafe {
                out_metrics.add(0).write(font.units_per_em);
                out_metrics.add(1).write(font.ascender);
                out_metrics.add(2).write(font.descender);
                out_metrics.add(3).write(font.line_gap);
            }
            1
        }
        fn neolang_font_glyph_id(handle: *mut u8, codepoint: u32) -> u32 {
            if handle.is_null() { return 0; }
            let Some(ch) = char::from_u32(codepoint) else { return 0; };
            let face = unsafe { &*(&*handle.cast::<FontData>()).face };
            face.glyph_index(ch).map(|g| g.0 as u32).unwrap_or(0)
        }
        fn neolang_font_glyph_metrics(handle: *mut u8, gid: u32, out_metrics: *mut i32) -> i32 {
            if handle.is_null() || out_metrics.is_null() { return 0; }
            let face = unsafe { &*(&*handle.cast::<FontData>()).face };
            let glyph = GlyphId(gid as u16);
            let adv = face.glyph_hor_advance(glyph).unwrap_or(0) as i32;
            let lsb = face.glyph_hor_side_bearing(glyph).unwrap_or(0) as i32;
            let (x0, y0, x1, y1, has_outline) = face.glyph_bounding_box(glyph)
                .map(|bb| (bb.x_min as i32, bb.y_min as i32, bb.x_max as i32, bb.y_max as i32, 1))
                .unwrap_or((0, 0, 0, 0, 0));
            unsafe {
                for (i, v) in [adv, lsb, x0, y0, x1, y1].into_iter().enumerate() {
                    out_metrics.add(i).write(v);
                }
            }
            has_outline
        }
        fn neolang_font_kerning(handle: *mut u8, left_gid: u32, right_gid: u32) -> i32 {
            if handle.is_null() { return 0; }
            let face = unsafe { &*(&*handle.cast::<FontData>()).face };
            let Some(kern) = face.tables().kern else { return 0; };
            let (l, r) = (GlyphId(left_gid as u16), GlyphId(right_gid as u16));
            kern.subtables.into_iter()
                .filter(|s| s.horizontal && !s.variable)
                .find_map(|s| s.glyphs_kerning(l, r))
                .map(|v| v as i32)
                .unwrap_or(0)
        }
        /// Populates `out_gids[0..128]` for ASCII codepoints using the cached `Face`.
        /// Returns 1 if the font has a horizontal non-variable `kern` table, else 0.
        fn neolang_font_fill_ascii_gids(handle: *mut u8, out_gids: *mut u32) -> i32 {
            if handle.is_null() || out_gids.is_null() { return 0; }
            let face = unsafe { &*(&*handle.cast::<FontData>()).face };
            for cp in 0u32..128u32 {
                let gid = char::from_u32(cp).and_then(|c| face.glyph_index(c)).map(|g| g.0 as u32).unwrap_or(0);
                unsafe { out_gids.add(cp as usize).write(gid); }
            }
            i32::from(face.tables().kern.is_some_and(|k| k.subtables.into_iter().any(|s| s.horizontal && !s.variable)))
        }
        /// Populates a flat `128 * 128` `i32` kerning table for ASCII glyph IDs using the cached `Face`.
        fn neolang_font_fill_ascii_kern(handle: *mut u8, ascii_gids: *const u32, out_kern: *mut i32) -> i32 {
            if handle.is_null() || ascii_gids.is_null() || out_kern.is_null() { return 0; }
            let face = unsafe { &*(&*handle.cast::<FontData>()).face };
            let Some(kern) = face.tables().kern else { return 0; };
            let Some(sub) = kern.subtables.into_iter().find(|s| s.horizontal && !s.variable) else { return 0; };
            let gids = unsafe { std::slice::from_raw_parts(ascii_gids, 128) };
            let out = unsafe { std::slice::from_raw_parts_mut(out_kern, 128 * 128) };
            out.fill(0);
            for (l, &lg) in gids.iter().enumerate() {
                if lg == 0 { continue; }
                let lgid = GlyphId(lg as u16);
                for (r, &rg) in gids.iter().enumerate() {
                    if rg != 0 {
                        if let Some(val) = sub.glyphs_kerning(lgid, GlyphId(rg as u16)) {
                            out[l * 128 + r] = val as i32;
                        }
                    }
                }
            }
            1
        }
        fn neolang_font_glyph_outline(
            handle: *mut u8, gid: u32,
            x0: *mut f32, y0: *mut f32, cx: *mut f32, cy: *mut f32, x1: *mut f32, y1: *mut f32,
            cap: i32,
        ) -> i32 {
            if handle.is_null() || cap < 0 { return 0; }
            let face = unsafe { &*(&*handle.cast::<FontData>()).face };
            let has_ptrs = !x0.is_null() && !y0.is_null() && !cx.is_null() && !cy.is_null() && !x1.is_null() && !y1.is_null();
            let mut builder = FlatQuadBuilder {
                x0, y0, cx, cy, x1, y1,
                cap: if has_ptrs { cap as usize } else { 0 },
                count: 0, start_x: 0.0, start_y: 0.0, cur_x: 0.0, cur_y: 0.0, in_contour: false,
            };
            if face.outline_glyph(GlyphId(gid as u16), &mut builder).is_none() {
                return 0;
            }
            if builder.count > builder.cap { -(builder.count as i32) } else { builder.count as i32 }
        }
    }
}

#[cfg(not(feature = "font"))]
mod imp {
    crate::export_rt! {
        resolve_font_symbol;

        fn neolang_font_load_file(_path_ptr: *const u8, _path_len: i64) -> *mut u8 { std::ptr::null_mut() }
        fn neolang_font_destroy(_handle: *mut u8) {}
        fn neolang_font_metrics(_handle: *mut u8, _out_metrics: *mut i32) -> i32 { 0 }
        fn neolang_font_glyph_id(_handle: *mut u8, _codepoint: u32) -> u32 { 0 }
        fn neolang_font_glyph_metrics(_handle: *mut u8, _gid: u32, _out_metrics: *mut i32) -> i32 { 0 }
        fn neolang_font_kerning(_handle: *mut u8, _left_gid: u32, _right_gid: u32) -> i32 { 0 }
        fn neolang_font_fill_ascii_gids(_handle: *mut u8, _out_gids: *mut u32) -> i32 { 0 }
        fn neolang_font_fill_ascii_kern(_handle: *mut u8, _ascii_gids: *const u32, _out_kern: *mut i32) -> i32 { 0 }
        fn neolang_font_glyph_outline(
            _handle: *mut u8, _gid: u32,
            _x0: *mut f32, _y0: *mut f32, _cx: *mut f32, _cy: *mut f32, _x1: *mut f32, _y1: *mut f32,
            _cap: i32,
        ) -> i32 { 0 }
    }
}

pub use imp::*;
