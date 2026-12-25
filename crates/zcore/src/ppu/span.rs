//! The PPU's dot loop, run a span of dots at a time.
//!
//! [`Bus::ppu_clock`] clocks one dot in any state. The CPU no longer clocks the PPU every cycle
//! (see [`Bus::ppu_sync`](crate::bus::Bus::ppu_sync)), so a catch-up covers anything from a few
//! dots to a whole frame, and nearly all of them sit in one of two steady states that this runs a
//! scanline segment at a time, taking the per-dot decisions once per span:
//!
//! - rendering a visible or pre-render line ([`Bus::render_span`]);
//! - idling: rendering off, or a post-render or vblank line ([`Bus::idle_span`]).
//!
//! A line that is not drawn is mostly not even run: whole lines whose only marks are scroll steps and sprite slots are
//! passed over at once ([`Bus::skip_lines`]).
//!
//! Each leaves exactly the state the same dots through `ppu_clock` would. A dot in any other state
//! (a $2001 enable change or a $2006 address still settling) goes through `ppu_clock`.

use crate::{
    bus::{Bus, FrameBuffer},
    memory::ConstArray,
    ppu::{Ppu, addr, cycle, is_palette, scroll::Scroll, size},
};

/// Last dot whose background fetches a headless line may skip: from dot 233 on, the last three
/// tiles' fetches set every piece of fetch state the rest of the line leaves behind.
const SKIP_FETCH_END: u16 = 232;

/// How many of the dots `from..=to` fall in `lo..=hi`.
#[inline(always)]
const fn overlap(from: u16, to: u16, lo: u16, hi: u16) -> u16 {
    let a = if from > lo { from } else { lo };
    let b = if to < hi { to } else { hi };
    b.saturating_sub(a) + (a <= b) as u16
}

/// Byte `i` of `SPREAD_BITS[b]` is bit `7 - i` of `b`: a tile row's pattern bits, one per pixel lane.
static SPREAD_BITS: [u64; 256] = {
    let mut table = [0u64; 256];
    let mut b = 0;
    while b < 256 {
        let mut i = 0;
        while i < 8 {
            table[b] |= (((b >> (7 - i)) & 1) as u64) << (8 * i);
            i += 1;
        }
        b += 1;
    }
    table
};

impl Ppu {
    /// What evaluation leaves of a line with eight sprites or more (OAMADDR 0 at its start), beyond the eight. It goes
    /// on from the eighth with the hardware's fault: after a sprite out of range it steps to the next one's next byte,
    /// and reads that as its row. The first in range raises the overflow flag, and the counter of the reads after it
    /// ends at 0 before the line does, from wherever a line cut short had left it: 96 pairs of dots, of which the
    /// eighth sprite at index `e` leaves `71 - e`, and the last find takes `63 - e` and three more.
    fn overflow_eval(&mut self, line: u16) {
        let mut sprites = self.spr_range.lines[usize::from(line)];
        for _ in 0..7 {
            sprites &= sprites - 1;
        }
        let after = sprites.trailing_zeros() as usize + 1;
        let found = (after..64).enumerate().any(|(byte, sprite)| {
            let y = u16::from(self.oamdata[sprite << 2 | byte & 3]);
            (y..y + self.ctrl_spr_height).contains(&line)
        });
        if found {
            self.status_spr_overflow = true;
            self.overflow_count = 0;
        }
    }

    /// Runs `dots` dots of a line on which nothing is fetched or drawn, of which none begins or ends the line: the
    /// background registers shift empty, and a new PPUADDR arrives. False, with nothing done, for any others.
    #[inline(always)]
    fn idle_dots(&mut self, dots: u32) -> bool {
        let from = self.cycle + 1;
        let to = u32::from(self.cycle) + dots;
        if self.cycle == 0
            || to >= u32::from(cycle::END)
            || self.mask_rendering_enabled && self.is_render_scanline
            || self.mask_pending_rendering_update
            || self.mask_prev_rendering_enabled != self.mask_rendering_enabled
        {
            return false;
        }
        let to = to as u16;
        self.shift_bg(
            overlap(from, to, cycle::VISIBLE_START, cycle::VISIBLE_END)
                + overlap(from, to, cycle::BG_PREFETCH_START, cycle::BG_PREFETCH_END),
        );
        self.scroll.delayed_update_by(dots);
        self.cycle = to;
        true
    }

    /// Shifts the background tile registers by `n` dots.
    #[inline(always)]
    const fn shift_bg(&mut self, n: u16) {
        if n >= 16 {
            self.tile_shift_lo = 0;
            self.tile_shift_hi = 0;
        } else {
            self.tile_shift_lo <<= n;
            self.tile_shift_hi <<= n;
        }
    }

    /// The colour [`Ppu::render_pixel`] gives each pixel palette index with rendering on: the
    /// backdrop for every transparent index, the palette entry otherwise. Constant over a span:
    /// palette RAM changes only through a $2007 write, which ends it.
    #[inline(always)]
    fn resolved_palette(&self) -> [u16; 32] {
        std::array::from_fn(|p| {
            let p = p as u16;
            u16::from(self.palette.peek(addr::PALETTE_START | ((p & 0x03 > 0) as u16 * p)))
        })
    }

    /// The 8 pixels of a whole tile (dots `dot..dot + 8`, `dot` ≡ 1 mod 8) on which no sprite
    /// lies, as [`Ppu::render_pixel`] draws them with rendering on, then the 8 shifts. The
    /// palette indexes are built in the 8 byte lanes of a `u64`, pixel `i` in lane `i`; lanes
    /// never carry (a lane is at most `0x1F + 3`).
    #[inline(always)]
    fn render_bg_tile(&mut self, frame: &mut FrameBuffer, dot: u16, colors: &[u16; 32]) {
        const LANES: u64 = 0x0101_0101_0101_0101;
        let fine_x = self.scroll.fine_x;
        // Pixel i takes bit 15 - fine_x - i of the shift registers: bit 7 - i of these.
        let lo = usize::from(((self.tile_shift_lo << fine_x) >> 8) as u8);
        let hi = usize::from(((self.tile_shift_hi << fine_x) >> 8) as u8);
        let mut bg = SPREAD_BITS[lo] | (SPREAD_BITS[hi] << 1);
        // Pixels at or left of `mask_min_draw_bg_cycle` draw no background.
        let clipped = (self.mask_min_draw_bg_cycle + 1).saturating_sub(dot);
        if clipped >= 8 {
            bg = 0;
        } else {
            bg &= u64::MAX << (8 * clipped);
        }
        // The first 8 - fine_x pixels still come from the previous tile's palette.
        let prev_lanes = 8 - fine_x;
        let prev_mask = if prev_lanes >= 8 { u64::MAX } else { (1u64 << (8 * prev_lanes)) - 1 };
        let prev = u64::from(self.prev_palette & 0x1F) * LANES;
        let curr = u64::from(self.curr_palette & 0x1F) * LANES;
        let index = ((prev & prev_mask) | (curr & !prev_mask)) + bg;

        let row = (usize::from(self.scanline) << 8) + usize::from(dot - 1);
        let out: &mut [u16; 8] = (&mut frame[row..row + 8]).try_into().expect("8 dots");
        for (i, pixel) in out.iter_mut().enumerate() {
            *pixel = colors[(index >> (8 * i)) as usize & 0x1F];
        }
        self.shift_bg(8);
    }

    /// Sprite evaluation over the visible-line dots `from..=to` (within 1-256), as
    /// [`Ppu::spr_eval_cycle`] runs it a dot at a time.
    #[inline]
    fn spr_eval_dots(&mut self, from: u16, to: u16) {
        let mut dot = from;
        if dot <= cycle::OAM_CLEAR_END {
            self.oam_fetch = 0xFF;
            if to >= cycle::OAM_CLEAR_END {
                self.secondary_oamdata = ConstArray::filled(0xFF);
            }
            dot = cycle::SPR_EVAL_START;
        }
        if dot > to {
            return;
        }
        if dot == cycle::SPR_EVAL_START {
            self.spr_in_range = false;
            self.spr_zero_in_range = false;
            self.secondary_oamaddr = 0x00;
            self.oam_eval_done = false;
            self.oamaddr_hi = (self.oamaddr >> 2) & 0x3F;
            self.oamaddr_lo = self.oamaddr & 0x03;
        }
        let end = to.min(cycle::SPR_EVAL_END0);
        if dot <= end {
            self.oam_eval_dots(dot, end);
        }
        if to == cycle::SPR_EVAL_END {
            self.spr_zero_visible = self.spr_zero_in_range;
            self.spr_count = self.secondary_oamaddr >> 2;
            self.oam_eval_dots(cycle::SPR_EVAL_END, cycle::SPR_EVAL_END);
        }
    }
}

/// Steps coarse X `n` times (`n` below 32), as `n` calls of [`Scroll::increment_x`] would.
#[inline(always)]
const fn increment_x_by(scroll: &mut Scroll, n: u16) {
    let x = (scroll.v & Scroll::COARSE_X_MASK) + n;
    let mut v = (scroll.v & !Scroll::COARSE_X_MASK) | (x & Scroll::COARSE_X_MASK);
    if x > Scroll::COARSE_X_MASK {
        v ^= Scroll::NT_X_MASK;
    }
    scroll.v = v;
}

impl Bus {
    /// A whole tile's four fetches (dots ≡ 1, 3, 5, 7 mod 8), after the reload on its first dot.
    #[inline(always)]
    fn fetch_tile(&mut self) {
        self.ppu.reload_bg_shifters();
        self.fetch_bg_nt_byte();
        self.fetch_bg_attr_byte();
        self.ppu.tile_lo = self.chr_read(self.ppu.tile_addr);
        self.ppu.tile_hi = self.chr_read(self.ppu.tile_addr + 8);
    }

    /// Clocks the PPU forward until it catches up to `clock` master cycles.
    #[inline]
    pub fn ppu_clock_to(&mut self, clock: u32) {
        self.ppu_catch_up(clock);
    }

    /// [`Bus::ppu_clock_to`]; false when no more came to pass than time ([`Ppu::idle_dots`]), so that the next edge of
    /// vertical blank stands where it stood.
    #[inline(always)]
    pub(crate) fn ppu_catch_up(&mut self, clock: u32) -> bool {
        let dots = clock.saturating_sub(self.ppu.master_clock) / Ppu::DIVIDER;
        self.ppu.master_clock += dots * Ppu::DIVIDER;
        let drawn = self.render && self.ppu.is_visible_scanline;
        if !drawn && self.ppu.idle_dots(dots) {
            return false;
        }
        self.ppu_run(dots);
        true
    }

    /// Runs `dots` PPU clocks.
    #[inline(never)]
    fn ppu_run(&mut self, mut dots: u32) {
        while dots > 0 {
            let ppu = &self.ppu;
            if ppu.cycle >= cycle::END {
                self.end_scanline();
                dots -= 1;
                continue;
            }
            if ppu.mask_pending_rendering_update
                || ppu.mask_prev_rendering_enabled != ppu.mask_rendering_enabled
                || ppu.scroll.delay_v_cycles != 0
            {
                self.ppu_clock();
                dots -= 1;
                continue;
            }
            let renders = ppu.mask_rendering_enabled && ppu.is_render_scanline;
            if ppu.cycle == 0 && !self.render {
                if !renders {
                    dots -= self.skip_idle_lines(dots);
                } else if ppu.is_visible_scanline {
                    dots -= self.skip_lines(dots);
                }
            }
            let span = dots.min(u32::from(cycle::END - self.ppu.cycle)) as u16;
            let ran = if renders {
                self.render_span(span)
            } else {
                self.idle_span(span)
            };
            dots -= u32::from(ran);
        }
    }

    /// Up to `span` dots of a line on which nothing is fetched (rendering off, or a line outside
    /// 0-239 and 261), stopping at dot 340. Returns how many clocks that took.
    #[inline(never)]
    fn idle_span(&mut self, span: u16) -> u16 {
        let from = self.ppu.cycle + 1;
        let to = self.ppu.cycle + span;

        // The vblank edges. Nothing else here reads what they change.
        if from == cycle::VBLANK {
            self.ppu.cycle = cycle::VBLANK;
            if self.ppu.scanline == self.ppu.vblank_scanline {
                self.ppu.start_vblank();
            } else if self.ppu.is_prerender_scanline {
                self.ppu.stop_vblank();
            }
        }

        // Pixels: with rendering off a visible line shows the backdrop, or the palette entry `v`
        // points at (`Ppu::render_pixel`). Headless, no sprite 0 hit is possible with the
        // background off.
        if self.ppu.is_visible_scanline && from <= cycle::VISIBLE_END {
            let (ppu, frame) = self.ppu_and_frame();
            if let Some(frame) = frame {
                let v = ppu.scroll.addr();
                let color = if is_palette(v) {
                    ppu.palette.peek(v)
                } else {
                    ppu.palette.peek(addr::PALETTE_START)
                };
                let row = usize::from(ppu.scanline) << 8;
                let end = to.min(cycle::VISIBLE_END);
                frame[row + usize::from(from - 1)..row + usize::from(end)].fill(u16::from(color));
            }
        }

        let shifts = overlap(from, to, cycle::VISIBLE_START, cycle::VISIBLE_END)
            + overlap(from, to, cycle::BG_PREFETCH_START, cycle::BG_PREFETCH_END);
        self.ppu.shift_bg(shifts);

        self.ppu.cycle = to;
        span
    }

    /// Up to `span` dots of a visible or pre-render line with rendering on and settled,
    /// stopping at dot 340. Returns how many clocks that took.
    #[inline(never)]
    fn render_span(&mut self, span: u16) -> u16 {
        let from = self.ppu.cycle + 1;
        let to = self.ppu.cycle + span;
        let mut dot = from;

        if dot <= cycle::VISIBLE_END {
            let end = to.min(cycle::VISIBLE_END);
            self.render_visible_dots(dot, end);
            dot = end + 1;
        }
        if dot <= to && dot <= cycle::SPR_FETCH_END {
            let end = to.min(cycle::SPR_FETCH_END);
            self.sprite_fetch_dots(dot, end);
            dot = end + 1;
        }
        while dot <= to && dot <= cycle::BG_PREFETCH_END {
            if dot & 0x07 == 1 && dot + 7 <= to {
                self.fetch_tile();
                self.ppu.shift_bg(8);
                self.ppu.scroll.increment_x();
                dot += 8;
            } else {
                self.bg_fetch_cycle(dot);
                self.ppu.shift_bg(1);
                dot += 1;
            }
            self.ppu.oam_fetch = self.ppu.secondary_oamdata[0];
        }
        while dot <= to {
            // 337..=340: the dummy nametable fetches land on 337 and 339.
            if dot & 0x01 == 1 {
                self.fetch_bg_nt_byte();
            }
            self.ppu.oam_fetch = self.ppu.secondary_oamdata[0];
            if dot == cycle::ODD_SKIP && self.ppu.is_prerender_scanline && self.ppu.frame_is_odd()
            {
                // Odd frames are a dot shorter while rendering.
                self.ppu.cycle = cycle::END;
                return dot - from + 1;
            }
            dot += 1;
        }

        self.ppu.cycle = to;
        span
    }

    /// Dots `from..=to` (within 1-256) of a rendering line: background fetches and pixels, then
    /// sprite evaluation (the two share no state but `spr_zero_visible`, which evaluation sets on
    /// dot 256, where no sprite 0 hit can land).
    #[inline(always)]
    fn render_visible_dots(&mut self, from: u16, to: u16) {
        let visible = self.ppu.is_visible_scanline;
        let mut dot = from;

        // Nothing drawn and no sprite 0 hit possible: up to the last three tiles, whose fetches
        // overwrite every bit of fetch state the line leaves (tile address and bytes, attribute
        // latches, shift registers), only `v`'s coarse X steps matter.
        let draws = visible && (self.render || self.ppu.zero_may_hit());
        if !draws && to == cycle::VISIBLE_END && dot <= SKIP_FETCH_END {
            let steps = SKIP_FETCH_END / 8 - (dot - 1) / 8;
            increment_x_by(&mut self.ppu.scroll, steps);
            dot = SKIP_FETCH_END + 1;
        }

        let mut colors = None;
        while dot <= to {
            if dot & 0x07 == 1 && dot + 7 <= to {
                // A whole tile: its fetches only feed the next tile, so they go first.
                self.fetch_tile();
                if visible {
                    let (ppu, frame) = self.ppu_and_frame();
                    match frame {
                        Some(frame) => {
                            let x = usize::from(dot - 1);
                            let cover: [u8; 8] =
                                ppu.spr_cover[x..x + 8].try_into().expect("8 dots");
                            if u64::from_ne_bytes(cover) == 0 {
                                let colors = colors.get_or_insert_with(|| ppu.resolved_palette());
                                ppu.render_bg_tile(frame, dot, colors);
                            } else {
                                for d in dot..dot + 8 {
                                    ppu.render_pixel(frame, d);
                                    ppu.shift_bg(1);
                                }
                            }
                        }
                        None if ppu.zero_may_hit() => {
                            for d in dot..dot + 8 {
                                ppu.headless_sprite_zero_hit(d);
                                ppu.shift_bg(1);
                            }
                        }
                        None => ppu.shift_bg(8),
                    }
                } else {
                    self.ppu.shift_bg(8);
                }
                self.ppu.scroll.increment_x();
                if dot + 7 == cycle::INC_Y {
                    self.ppu.scroll.increment_y();
                }
                dot += 8;
            } else {
                self.bg_fetch_cycle(dot);
                if visible {
                    let (ppu, frame) = self.ppu_and_frame();
                    match frame {
                        Some(frame) => ppu.render_pixel(frame, dot),
                        None => ppu.headless_sprite_zero_hit(dot),
                    }
                }
                self.ppu.shift_bg(1);
                dot += 1;
            }
        }

        let ppu = &mut self.ppu;
        if visible {
            ppu.spr_eval_dots(from, to);
        } else {
            // Pre-render line.
            if from <= 8 && ppu.oamaddr >= 0x08 {
                // OAMADDR at 8 or more when rendering starts copies the eight bytes at
                // OAMADDR & 0xF8 over the first eight.
                for dot in from..=to.min(8) {
                    let addr = usize::from(dot) - 1;
                    let oamindex = (usize::from(ppu.oamaddr) & 0xF8) + addr;
                    ppu.oamdata[addr] = ppu.oamdata[oamindex];
                    ppu.spr_range.valid = false;
                }
            }
            if from == cycle::VBLANK {
                ppu.stop_vblank();
            }
        }
    }

    /// Dots `from..=to` (within 257-320) of a rendering line: sprite fetches.
    #[inline(always)]
    fn sprite_fetch_dots(&mut self, from: u16, to: u16) {
        if from == cycle::SPR_FETCH_START {
            self.ppu.scroll.copy_x();
            self.ppu.spr_cover = ConstArray::new();
        }
        // OAMADDR is held at $00 throughout (an internal reset: the I/O latch is untouched).
        self.ppu.oamaddr = 0x00;
        if self.ppu.is_prerender_scanline {
            // The pre-render line reloads Y from `t` part way through (280-304).
            for dot in from..=to {
                if cycle::COPY_Y_RANGE.contains(&dot) {
                    self.ppu.scroll.copy_y();
                }
                match dot & 0x07 {
                    1 => self.fetch_bg_nt_byte(),
                    3 => self.fetch_bg_attr_byte(),
                    4 => self.load_sprites(dot),
                    _ => (),
                }
            }
            return;
        }
        // `v` holds still here, so of the garbage nametable and attribute fetches only the last
        // of each leaves anything behind; and a slot past `spr_count` loads nothing (its fetches
        // are the dummy tile $FF).
        let first = |phase: u16| from + (phase.wrapping_sub(from) & 0x07);
        let live = cycle::SPR_FETCH_START + 8 * u16::from(self.ppu.spr_count);
        let mut dot = first(4);
        while dot <= to && dot < live {
            self.load_sprites(dot);
            dot += 8;
        }
        if first(1) <= to {
            self.fetch_bg_nt_byte();
        }
        if first(3) <= to {
            self.fetch_bg_attr_byte();
        }
    }
}

/// Lines nobody looks at, passed over: a headless line that touches no flag leaves only its scroll steps and its
/// sprite slots to the lines after it.
impl Bus {
    /// At the start of a visible line with rendering on and settled, nothing being drawn and `dots` clocks to run:
    /// passes over as many whole lines as leave nothing but what is set here, and says how many clocks that was. The
    /// line it stops at is within `dots` whole, and must be played.
    ///
    /// What a line leaves behind it: `v` stepped to the next line; the fetch state (tile address and bytes, palette
    /// latches, shift registers, secondary OAM, `spr_cover`, the evaluation's own variables), all of it set again by
    /// any line played whole; the sprite slots it filled, which stay until a line with as many sprites; the
    /// `overflow_count` and the overflow flag, which only a line with eight sprites in range touches, by its evaluation
    /// alone; the hit flag. So a passed line has no chance of a hit, one with eight sprites is still evaluated, and the
    /// line in front of a line that may hit is played, for its fetches.
    fn skip_lines(&mut self, dots: u32) -> u32 {
        const LINE: u32 = cycle::END as u32 + 1;
        let start = self.ppu.scanline;
        let whole = (dots / LINE).min(u32::from(size::HEIGHT - start)) as u16;
        // Evaluation starts at OAMADDR, which every line's sprite fetches put back to 0.
        if whole < 2 || self.ppu.oamaddr != 0 {
            return 0;
        }
        self.ppu.fresh_sprite_range();
        let end = self.line_before_hit(start, start + whole - 1);
        if end <= start {
            return 0;
        }

        // In their order: the overflow logic's counter goes from one crowded line to the next. Once the flag is up and
        // the counter down, a line leaves both so ([`Ppu::overflow_eval`]).
        let mut line = self.ppu.spr_range.crowded_from(start);
        while line < end && !(self.ppu.status_spr_overflow && self.ppu.overflow_count == 0) {
            self.ppu.overflow_eval(line);
            line = self.ppu.spr_range.crowded_from(line + 1);
        }

        let scroll = &mut self.ppu.scroll;
        scroll.increment_y_by(end - start);
        scroll.copy_x();
        scroll.increment_x();
        scroll.increment_x();

        // Each of the eight slots keeps the sprite of the last line that filled it.
        let mut have = 0;
        for line in (start..end).rev() {
            let range = &self.ppu.spr_range;
            let count = range.counts[usize::from(line)].min(8);
            if count > have {
                let mut sprites = range.lines[usize::from(line)];
                for slot in 0..count {
                    let index = sprites.trailing_zeros() as usize;
                    sprites &= sprites - 1;
                    if slot >= have {
                        let entry = self.ppu.oam_entry(index);
                        self.ppu.sprites[usize::from(slot)] = self.fetch_sprite(entry, line);
                    }
                }
                have = count;
                if have == self.ppu.spr_range.most.min(8) {
                    break;
                }
            }
        }
        self.ppu.spr_zero_visible = self.ppu.spr_range.lines[usize::from(end - 1)] & 1 != 0;
        self.ppu.scanline = end;
        u32::from(end - start) * LINE
    }

    /// Master clocks from here in which sprite 0 can hardly hit: to the start of the first line that may show a pixel of
    /// it. `None`: not before a vertical blank edge. A guess for `Bus::pass_over`, which looks before it trusts it.
    pub(crate) fn clocks_without_a_hit(&self) -> Option<u32> {
        let ppu = &self.ppu;
        if ppu.status_spr_zero_hit || !ppu.mask_rendering_enabled || !(ppu.show_bg() && ppu.show_spr()) {
            return None;
        }
        // The pre-render line comes before line 0.
        let line = match ppu.scanline {
            line if line < size::HEIGHT => i32::from(line),
            line if line == ppu.prerender_scanline => -1,
            _ => return None,
        };
        if ppu.zero_may_hit() {
            return Some(0);
        }
        let entry = ppu.oam_entry(0);
        let y = u16::from(entry[0]);
        (y..(y + ppu.ctrl_spr_height).min(size::HEIGHT - 1)).filter(|&l| i32::from(l) >= line).find(|&l| {
            let sprite = self.fetch_sprite(entry, l);
            sprite.tile_lo | sprite.tile_hi != 0
        }).map(|l| {
            let dots = (i32::from(l) + 1 - line) * (i32::from(cycle::END) + 1) - i32::from(ppu.cycle);
            dots as u32 * Ppu::DIVIDER
        })
    }

    /// At the start of a line on which nothing is fetched, as [`Bus::skip_lines`]: whole lines of the same kind, which
    /// only shift the background registers empty. Not past the lines whose first dot or whose end does something
    /// (vertical blank's edges, the end of the picture).
    fn skip_idle_lines(&mut self, dots: u32) -> u32 {
        const LINE: u32 = cycle::END as u32 + 1;
        let ppu = &mut self.ppu;
        let last = match ppu.scanline {
            0..size::HEIGHT => size::HEIGHT - 1,
            line if line > ppu.vblank_scanline && line < ppu.prerender_scanline => ppu.prerender_scanline - 1,
            _ => return 0,
        };
        let lines = (dots / LINE).min(u32::from(last - ppu.scanline)) as u16;
        if lines > 0 {
            ppu.shift_bg(16);
            ppu.scanline += lines;
        }
        u32::from(lines) * LINE
    }

    /// The line in front of the first of `start..=end` on which sprite 0 could hit, else `end`.
    fn line_before_hit(&self, start: u16, end: u16) -> u16 {
        let ppu = &self.ppu;
        if ppu.status_spr_zero_hit || !(ppu.show_bg() && ppu.show_spr()) {
            return end;
        }
        // The sprites a line shows were fetched on the line before: here, by lines already played.
        if ppu.zero_may_hit() {
            return start.saturating_sub(1);
        }
        let entry = ppu.oam_entry(0);
        let first = u16::from(entry[0]).max(start);
        for line in first..end.min(u16::from(entry[0]) + ppu.ctrl_spr_height) {
            let sprite = self.fetch_sprite(entry, line);
            if sprite.tile_lo | sprite.tile_hi != 0 {
                return line;
            }
        }
        end
    }
}

#[cfg(test)]
mod tests {
    use crate::{bus::Bus, cart::Cart, common::ResetKind};

    /// A PPU on an NROM board with CHR-RAM, nametables, palette and OAM filled from `seed`.
    fn bus(seed: u64, render: bool) -> Bus {
        let mut bus = Bus::default();
        let mut cart = Cart::empty_sized(0x4000, 0);
        cart.mapper = crate::mapper::Nrom::load(&mut cart).unwrap();
        bus.load_cart(cart);
        bus.reset(ResetKind::Hard);
        bus.render = render;
        let mut rng = Lcg(seed);
        for addr in 0..0x3F20u16 {
            bus.ppu_bus_write(addr, rng.byte());
        }
        for i in 0..256 {
            bus.ppu.oamdata[i] = rng.byte();
        }
        bus
    }

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 33
        }
        fn byte(&mut self) -> u8 {
            self.next() as u8
        }
    }

    /// One register access, the same on every bus; returns what a read gave.
    fn access(bus: &mut Bus, kind: u64, val: u8) -> u8 {
        // The CPU's view: $2000-$2007 as `cpu_bus_read`/`cpu_bus_write` reach them (no NMI enable:
        // nothing here services one).
        match kind % 10 {
            0 => bus.ppu_register_write(0x2000, val & 0x7F),
            k @ 1..=7 => bus.ppu_register_write(0x2000 + k as u16, val),
            8 => return bus.ppu_register_read(0x2002),
            _ => return bus.ppu_register_read(0x2007),
        }
        0
    }

    /// span.rs's promise, checked directly: the span runner (`ppu_clock_to`, whole and randomly
    /// split) leaves exactly the state, read values and picture the per-dot loop (`ppu_clock`)
    /// leaves, with rendering on and off, under random register traffic at CPU-like spacing
    /// (multiples of 3 dots) and at any spacing.
    #[test]
    fn spans_match_the_dot_loop() {
        for seed in 1..=6u64 {
            for render in [true, false] {
                let mut dot = bus(seed, render);
                let mut span = bus(seed, render);
                let mut split = bus(seed, render);
                let mut rng = Lcg(seed * 977);
                let cpu_like = seed % 2 == 0;
                for step in 0..1500 {
                    let gap = if cpu_like { 3 * (rng.next() % 120) } else { rng.next() % 400 } as u32;
                    for _ in 0..gap {
                        let divider = u32::from(dot.ppu.clock_divider);
                        dot.ppu.master_clock += divider;
                        dot.ppu_clock();
                    }
                    let target = span.ppu.master_clock + gap * u32::from(span.ppu.clock_divider);
                    span.ppu_clock_to(target);
                    while split.ppu.master_clock < target {
                        let part = 1 + (rng.next() % 50) as u32;
                        let to = (split.ppu.master_clock + part * u32::from(split.ppu.clock_divider)).min(target);
                        split.ppu_clock_to(to);
                    }
                    let (kind, val) = (rng.next(), rng.byte());
                    let read = [access(&mut dot, kind, val), access(&mut span, kind, val), access(&mut split, kind, val)];
                    assert!(read[0] == read[1] && read[0] == read[2], "seed {seed} render {render} step {step}: reads {read:?}");
                    let state = |b: &Bus| postcard::to_allocvec(&b.state).unwrap();
                    let want = state(&dot);
                    assert!(state(&span) == want, "seed {seed} render {render} step {step}: span state");
                    assert!(state(&split) == want, "seed {seed} render {render} step {step}: split state");
                    if render {
                        assert!(dot.frame()[..] == span.frame()[..], "seed {seed} step {step}: span picture");
                        assert!(dot.frame()[..] == split.frame()[..], "seed {seed} step {step}: split picture");
                    }
                }
            }
        }
    }

    /// [`Bus::skip_lines`]' promise, checked as above over stretches of many lines and whole frames: few sprites and
    /// lines with more than eight, both sprite heights, sprite 0 with and without a pixel, OAMADDR moved, rendering
    /// switched on and off anywhere.
    #[test]
    fn lines_passed_over_match_the_dot_loop() {
        for seed in 1..=40u64 {
            let mut rng = Lcg(seed * 7919);
            let (mut dot, mut span) = (bus(seed, false), bus(seed, false));
            let mut pick = |from: &[u64]| from[(rng.next() % from.len() as u64) as usize];
            let shown = pick(&[1, 4, 12, 64]);
            // Many sprites on few lines crowd them.
            let band = pick(&[40, 240]);
            // The rows of sprite 0's tiles that show nothing: none, the first few, or all.
            let empty_rows = pick(&[0, 3, 9, 16]) as u16;
            // What rendering is switched back to: both layers, one of them, or the left column clipped.
            let shows = pick(&[0x1E, 0x1E, 0x08, 0x10, 0x18, 0x0E, 0x1C]) as u8;
            let oam: Vec<u8> = (0..256)
                .map(|i| match (i / 4 < shown, i % 4) {
                    (false, 0) => 0xF8,
                    (true, 0) => (rng.next() % band) as u8,
                    _ => rng.byte(),
                })
                .collect();
            for b in [&mut dot, &mut span] {
                b.ppu.oamdata.copy_from_slice(&oam);
                b.ppu.spr_range.valid = false;
                for table in [0u16, 0x1000] {
                    // The tile, or the two of a tall sprite, eight rows each and their second planes.
                    let tile = u16::from(oam[1] & 0xFE) << 4;
                    for row in 0..empty_rows {
                        let at = table | tile | (row & 8) << 1 | row & 7;
                        b.ppu_bus_write(at, 0);
                        b.ppu_bus_write(at | 8, 0);
                    }
                }
                b.ppu_register_write(0x2001, shows);
            }
            for step in 0..160 {
                let gap = match rng.next() % 5 {
                    0 => rng.next() % 400,
                    1 => rng.next() % 4_000,
                    // Into sprite 0's rows: what the PPU knows of them must not outlive them.
                    2 => {
                        let line = (u64::from(oam[0]) + 1 + rng.next() % 12).min(239);
                        let here = u64::from(dot.ppu.scanline) * 341 + u64::from(dot.ppu.cycle);
                        (line * 341 + rng.next() % 341 + 262 * 341 - here) % (262 * 341)
                    }
                    _ => rng.next() % 100_000,
                } as u32;
                for _ in 0..gap {
                    dot.ppu.master_clock += u32::from(dot.ppu.clock_divider);
                    dot.ppu_clock();
                }
                span.ppu_clock_to(span.ppu.master_clock + gap * u32::from(span.ppu.clock_divider));
                let same = |dot: &Bus, span: &Bus| {
                    postcard::to_allocvec(&dot.state).unwrap() == postcard::to_allocvec(&span.state).unwrap()
                };
                assert!(same(&dot, &span), "seed {seed} step {step}, {gap} dots");
                // Mostly a status read; else any register, and rendering soon on again.
                let (kind, val) = (rng.next(), rng.byte());
                let kind = if kind % 5 < 3 { 8 } else { kind };
                assert_eq!(access(&mut dot, kind, val), access(&mut span, kind, val), "seed {seed} step {step}");
                // Rendering back on, or off for a while, as in a scroll or a room's load.
                let mask = match rng.next() % 8 {
                    0..4 => Some(shows),
                    4 | 5 => Some(shows & 0xE7),
                    _ => None,
                };
                for b in [&mut dot, &mut span] {
                    mask.into_iter().for_each(|mask| b.ppu_register_write(0x2001, mask));
                }
                // An evaluation cut short by a write leaves the counter anywhere.
                if rng.next() % 8 == 0 {
                    let count = rng.byte() & 3;
                    (dot.ppu.overflow_count, span.ppu.overflow_count) = (count, count);
                }
            }
        }
    }
}
