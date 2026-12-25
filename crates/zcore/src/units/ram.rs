// Written by `cargo run -p units -- write` from the ROM and zelda-asm's labels; never edited. See `zcore::units`.
use super::*;

/// Mode_BeginUpdate
pub(super) fn u6c90(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x6C90); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6C90 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 6C92 STA $13
    m.set_w(0x13, a);
    // 6C94 INC $11
    let i = 0x11; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u6c96(m, left - 10, a, x, y, n | f & !NZ);
}

/// Mode_BeginUpdate_Return
pub(super) fn u6c96(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x6C96); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6C96 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x6C96) }; return to(m, left - 6, a, x, y, f, t);
}

/// Inv_ChangeRupees
pub(super) fn u6cc0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x6CC0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6CC0 LDA $14
    let t = m.w(0x14);
    a = t; n = t;
    // 6CC2 BNE $6C96
    if n & 0xFF != 0 { return u6c96(m, left - 6, a, x, y, n | f & !NZ); }
    // 6CC4 LDA $0302
    let t = m.w(0x302);
    a = t; n = t;
    // 6CC7 BPL $6C96
    if n & N == 0 { return u6c96(m, left - 12, a, x, y, n | f & !NZ); }
    // 6CC9 LDY #$27
    let t = 0x27;
    y = t; n = t;
    // 6CCB LDA $066D
    let t = m.w(0x66D);
    a = t; n = t;
    // 6CCE BEQ $6CD6
    if n & 0xFF == 0 { return u6cd6(m, left - 20, a, x, y, n | f & !NZ); }
    // 6CD0 LDY #$26
    let t = 0x26;
    y = t; n = t;
    // 6CD2 CMP #$FF
    let t = 0xFF;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 6CD4 BNE $6CDB
    if n & 0xFF != 0 { return u6cdb(m, left - 26, a, x, y, n | c << 16 | f & V); }
    return u6cd6(m, left - 25, a, x, y, n | c << 16 | f & V);
}

/// Inv_ChangeRupees@ResetSlot
pub(super) fn u6cd6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x6CD6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6CD6 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 6CD8 STA $0657,Y
    m.set_w(y + 0x0657, a);
    return u6cdb(m, left - 7, a, x, y, n | f & !NZ);
}

pub(super) fn u6cdb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0x6CDB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6CDB LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 6CDD LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 6CDE BCS $6C96
    if c != 0 { return u6c96(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 6CE0 LDA $067D
    let t = m.w(0x67D);
    a = t; n = t;
    // 6CE3 BEQ $6CF0
    if n & 0xFF == 0 { return u6cf0(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // 6CE5 DEC $067D
    let i = 0x67D; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 6CE8 INC $066D
    let i = 0x66D; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 6CEB LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 6CED STA $0604
    m.set_w(0x604, a);
    return u6cf0(m, left - 31, a, x, y, n | c << 16 | f & V);
}

/// Inv_ChangeRupees@CheckSubtract
pub(super) fn u6cf0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x6CF0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6CF0 LDA $067E
    let t = m.w(0x67E);
    a = t; n = t;
    // 6CF3 BEQ $6D00
    if n & 0xFF == 0 { return u6d00(m, left - 8, a, x, y, n | f & !NZ); }
    // 6CF5 DEC $067E
    let i = 0x67E; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 6CF8 DEC $066D
    let i = 0x66D; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 6CFB LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 6CFD STA $0604
    m.set_w(0x604, a);
    return u6d00(m, left - 24, a, x, y, n | f & !NZ);
}

/// StatusBar_FormatText
pub(super) fn u6d00(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x6D00); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6D00 LDY #$28
    let t = 0x28;
    y = t; n = t;
    return u6d02(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn u6d02(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 36 { return out(m, left, a, x, y, f, 0x6D02); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6D02 LDA $6C97,Y
    let t = m.s(y + 0x0C97); left -= (y + 0x97 >> 8) as i32;
    a = t; n = t;
    // 6D05 STA $0302,Y
    m.set_w(y + 0x0302, a);
    // 6D08 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 6D09 BPL $6D02
    if n & N == 0 { return u6d02(m, left - 14, a, x, y, n | f & !NZ); }
    // 6D0B LDY #$03
    let t = 0x03;
    y = t; n = t;
    // 6D0D LDA $066F
    let t = m.w(0x66F);
    a = t; n = t;
    // 6D10 STA $0E
    m.set_w(0x0E, a);
    // 6D12 LDA $0670
    let t = m.w(0x670);
    a = t; n = t;
    // 6D15 STA $0F
    m.set_w(0x0F, a);
    // 6D17 JSR $6E79
    m.push(0x6D); m.push(0x19);
    return u6e79(m, left - 35, a, x, y, n | f & !NZ);
}

pub(super) fn u6d1a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x6D1A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6D1A LDX #$02
    let t = 0x02;
    x = t; n = t;
    // 6D1C LDA $066D
    let t = m.w(0x66D);
    a = t; n = t;
    // 6D1F LDY #$1B
    let t = 0x1B;
    y = t; n = t;
    // 6D21 JSR $6D50
    m.push(0x6D); m.push(0x23);
    return u6d50(m, left - 14, a, x, y, n | f & !NZ);
}

pub(super) fn u6d24(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x6D24); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6D24 LDY #$21
    let t = 0x21;
    y = t; n = t;
    // 6D26 LDA $0664
    let t = m.w(0x664);
    a = t; n = t;
    // 6D29 BEQ $6D3E
    if n & 0xFF == 0 { return u6d3e(m, left - 9, a, x, y, n | f & !NZ); }
    // 6D2B STY $00
    m.set_w(0x00, y);
    // 6D2D LDA #$21
    let t = 0x21;
    a = t; n = t;
    // 6D2F STA $01
    m.set_w(0x01, a);
    // 6D31 LDA #$0A
    let t = 0x0A;
    a = t; n = t;
    // 6D33 JSR $6D75
    m.push(0x6D); m.push(0x35);
    return u6d75(m, left - 24, a, x, y, n | f & !NZ);
}

pub(super) fn u6d36(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x6D36); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6D36 LDX #$08
    let t = 0x08;
    x = t; n = t;
    // 6D38 JSR $6D55
    m.push(0x6D); m.push(0x3A);
    return u6d55(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u6d3b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x6D3B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6D3B JMP $6D46
    return u6d46(m, left - 3, a, x, y, f);
}

/// StatusBar_FormatText@FormatKeyCount
pub(super) fn u6d3e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x6D3E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6D3E LDX #$08
    let t = 0x08;
    x = t; n = t;
    // 6D40 LDA $066E
    let t = m.w(0x66E);
    a = t; n = t;
    // 6D43 JSR $6D50
    m.push(0x6D); m.push(0x45);
    return u6d50(m, left - 12, a, x, y, n | f & !NZ);
}

/// StatusBar_FormatText@FormatBombCount
pub(super) fn u6d46(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x6D46); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6D46 LDX #$0E
    let t = 0x0E;
    x = t; n = t;
    // 6D48 LDA $0658
    let t = m.w(0x658);
    a = t; n = t;
    // 6D4B LDY #$27
    let t = 0x27;
    y = t; n = t;
    // 6D4D JMP $6D50
    return u6d50(m, left - 11, a, x, y, n | f & !NZ);
}

/// Text_FormatDecimalCountByteInTextBuf
pub(super) fn u6d50(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x6D50); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6D50 STY $00
    m.set_w(0x00, y);
    // 6D52 JSR $6D64
    m.push(0x6D); m.push(0x54);
    return u6d64(m, left - 9, a, x, y, f);
}

/// Text_CopyTripletToTextBuf
pub(super) fn u6d55(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x6D55); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6D55 LDY #$02
    let t = 0x02;
    y = t; n = t;
    // 6D57 LDX $00
    let t = m.w(0x00);
    x = t; n = t;
    return u6d59(m, left - 5, a, x, y, n | f & !NZ);
}

pub(super) fn u6d59(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x6D59); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6D59 LDA $0001,Y
    let t = m.w(y + 0x0001); left -= (y + 0x01 >> 8) as i32;
    a = t; n = t;
    // 6D5C STA $0302,X
    m.set_w(x + 0x0302, a);
    // 6D5F DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 6D60 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 6D61 BPL $6D59
    if n & N == 0 { return u6d59(m, left - 16, a, x, y, n | f & !NZ); }
    // 6D63 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 15, a, x, y, n | f & !NZ, 0x6D63) }; return to(m, left - 21, a, x, y, n | f & !NZ, t);
}

/// Text_FormatDecimalCountByte
pub(super) fn u6d64(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x6D64); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6D64 JSR $6E55
    m.push(0x6D); m.push(0x66);
    return u6e55(m, left - 6, a, x, y, f);
}

pub(super) fn u6d67(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x6D67); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6D67 CPY #$24
    let t = 0x24;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 6D69 BNE $6D6D
    if n & 0xFF != 0 { return u6d6d(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 6D6B LDY #$21
    let t = 0x21;
    y = t; n = t;
    return u6d6d(m, left - 6, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u6d6d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x6D6D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6D6D STY $01
    m.set_w(0x01, y);
    // 6D6F CMP #$24
    let t = 0x24;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 6D71 BNE $6D7B
    if n & 0xFF != 0 { return u6d7b(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 6D73 LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    return u6d75(m, left - 10, a, x, y, n | c << 16 | f & V);
}

/// Text_FormatCharDoublet
pub(super) fn u6d75(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x6D75); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6D75 STA $02
    m.set_w(0x02, a);
    // 6D77 LDA #$24
    let t = 0x24;
    a = t; n = t;
    // 6D79 STA $03
    m.set_w(0x03, a);
    return u6d7b(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u6d7b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x6D7B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6D7B RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x6D7B) }; return to(m, left - 6, a, x, y, f, t);
}

/// Sample_Play
pub(super) fn u6d7c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x6D7C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6D7C LDY #$01
    let t = 0x01;
    y = t; n = t;
    // 6D7E BNE $6D82
    if n & 0xFF != 0 { return u6d82(m, left - 5, a, x, y, n | f & !NZ); }
    return u6d80(m, left - 4, a, x, y, n | f & !NZ);
}

/// Sfx_Play
pub(super) fn u6d80(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x6D80); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6D80 LDY #$03
    let t = 0x03;
    y = t; n = t;
    return u6d82(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn u6d82(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x6D82); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6D82 ORA $0600,Y
    let t = m.w(y + 0x0600);
    a |= t; n = a;
    // 6D85 STA $0600,Y
    m.set_w(y + 0x0600, a);
    // 6D88 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 9, a, x, y, n | f & !NZ, 0x6D88) }; return to(m, left - 15, a, x, y, n | f & !NZ, t);
}

/// ModeBCave_Init_Sub7_EnterCave
pub(super) fn u6d89(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x6D89); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6D89 LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // 6D8B PHA
    m.push(a);
    // 6D8C JSR $87C6
    m.push(0x6D); m.push(0x8E);
    return to(m, left - 12, a, x, y, n | f & !NZ, 0x87C6);
}

pub(super) fn u6d8f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x6D8F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6D8F JSR $B0B6
    m.push(0x6D); m.push(0x91);
    return to(m, left - 6, a, x, y, f, 0xB0B6);
}

pub(super) fn u6d92(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x6D92); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6D92 LDA #$70
    let t = 0x70;
    a = t; n = t;
    // 6D94 STA $70
    m.set_w(0x70, a);
    // 6D96 LDA #$DD
    let t = 0xDD;
    a = t; n = t;
    // 6D98 STA $84
    m.set_w(0x84, a);
    // 6D9A LDA #$08
    let t = 0x08;
    a = t; n = t;
    return u6d9c(m, left - 12, a, x, y, n | f & !NZ);
}

/// Save_FileBChecksums
pub(super) fn u6d9c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x6D9C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6D9C STA $98
    m.set_w(0x98, a);
    // 6D9E JSR $F23C
    m.push(0x6D); m.push(0xA0);
    return bank7::uf23c(m, left - 9, a, x, y, f);
}

pub(super) fn u6da1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x6DA1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6DA1 JSR $EACB
    m.push(0x6D); m.push(0xA3);
    return bank7::ueacb(m, left - 6, a, x, y, f);
}

pub(super) fn u6da4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0x6DA4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6DA4 PLA
    a = m.pull(); n = a;
    // 6DA5 STA $13
    m.set_w(0x13, a);
    // 6DA7 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 6DA9 STA $11
    m.set_w(0x11, a);
    // 6DAB INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 6DAD LDA #$30
    let t = 0x30;
    a = t; n = t;
    // 6DAF STA $0394
    m.set_w(0x394, a);
    // 6DB2 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 6DB4 STA $5A
    m.set_w(0x5A, a);
    // 6DB6 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 28, a, x, y, n | f & !NZ, 0x6DB6) }; return to(m, left - 34, a, x, y, n | f & !NZ, t);
}

/// Room_ResetTileObjInfo
pub(super) fn u6db7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x6DB7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6DB7 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 6DB9 STA $052B
    m.set_w(0x52B, a);
    // 6DBC STA $052C
    m.set_w(0x52C, a);
    // 6DBF STA $052D
    m.set_w(0x52D, a);
    // 6DC2 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 14, a, x, y, n | f & !NZ, 0x6DC2) }; return to(m, left - 20, a, x, y, n | f & !NZ, t);
}

/// Save_FetchFileAAddressSet
pub(super) fn u6df1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x6DF1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6DF1 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 6DF3 LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    return u6df5(m, left - 5, a, x, y, n | f & !NZ);
}

pub(super) fn u6df5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x6DF5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6DF5 CLC
    c = 0;
    // 6DF6 ADC #$0E
    let t = 0x0E;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 6DF8 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 6DF9 BPL $6DF5
    if n & N == 0 { return u6df5(m, left - 9, a, x, y, n | c << 16 | v); }
    // 6DFB TAY
    y = a; n = y;
    // 6DFC LDX #$0D
    let t = 0x0D;
    x = t; n = t;
    return u6dfe(m, left - 12, a, x, y, n | c << 16 | v);
}

pub(super) fn u6dfe(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0x6DFE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6DFE LDA $6DC7,Y
    let t = m.s(y + 0x0DC7); left -= (y + 0xC7 >> 8) as i32;
    a = t; n = t;
    // 6E01 STA $00,X
    m.set_w(x + 0x00 & 0xFF, a);
    // 6E03 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 6E04 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 6E05 BPL $6DFE
    if n & N == 0 { return u6dfe(m, left - 16, a, x, y, n | f & !NZ); }
    // 6E07 LDA #$7F
    let t = 0x7F;
    a = t; n = t;
    // 6E09 STA $0E
    m.set_w(0x0E, a);
    // 6E0B LDA #$06
    let t = 0x06;
    a = t; n = t;
    // 6E0D STA $0F
    m.set_w(0x0F, a);
    // 6E0F RTS
    let Some(t) = m.pull_return() else { return out(m, left - 24, a, x, y, n | f & !NZ, 0x6E0F) }; return to(m, left - 30, a, x, y, n | f & !NZ, t);
}

/// Boomerang_PlaySfx
pub(super) fn u6e10(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x6E10); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6E10 LDA $3B
    let t = m.w(0x3B);
    a = t; n = t;
    // 6E12 BNE $6E1C
    if n & 0xFF != 0 { return u6e1c(m, left - 6, a, x, y, n | f & !NZ); }
    // 6E14 TYA
    a = y; n = a;
    // 6E15 JSR $6D80
    m.push(0x6E); m.push(0x17);
    return u6d80(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn u6e18(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x6E18); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6E18 LDA #$0A
    let t = 0x0A;
    a = t; n = t;
    // 6E1A STA $3B
    m.set_w(0x3B, a);
    return u6e1c(m, left - 5, a, x, y, n | f & !NZ);
}

pub(super) fn u6e1c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x6E1C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6E1C RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x6E1C) }; return to(m, left - 6, a, x, y, f, t);
}

/// Sprite_HideObjectSprites
pub(super) fn u6e1d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x6E1D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6E1D LDX #$60
    let t = 0x60;
    x = t; n = t;
    // 6E1F LDA #$F8
    let t = 0xF8;
    a = t; n = t;
    return u6e21(m, left - 4, a, x, y, n | f & !NZ);
}

pub(super) fn u6e21(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x6E21); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6E21 STA $0200,X
    m.set_w(x + 0x0200, a);
    // 6E24 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 6E25 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 6E26 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 6E27 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 6E28 CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 6E2A BNE $6E21
    if n & 0xFF != 0 { return u6e21(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // 6E2C LDA $0342
    let t = m.w(0x342);
    a = t; n = t;
    // 6E2F JSR $6E39
    m.push(0x6E); m.push(0x31);
    return u6e39(m, left - 27, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u6e32(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x6E32); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6E32 STA $0342
    m.set_w(0x342, a);
    // 6E35 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, f, 0x6E35) }; return to(m, left - 10, a, x, y, f, t);
}

/// Sprite_CycleCurIndex
pub(super) fn u6e36(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x6E36); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6E36 LDA $0341
    let t = m.w(0x341);
    a = t; n = t;
    return u6e39(m, left - 4, a, x, y, n | f & !NZ);
}

/// Sprite_CycleIndexInA
pub(super) fn u6e39(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x6E39); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6E39 CLC
    c = 0;
    // 6E3A ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 6E3C CMP #$28
    let t = 0x28;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 6E3E BNE $6E42
    if n & 0xFF != 0 { return u6e42(m, left - 9, a, x, y, n | c << 16 | v); }
    return u6e40(m, left - 8, a, x, y, n | c << 16 | v);
}

/// Sprite_ResetCurIndex
pub(super) fn u6e40(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x6E40); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6E40 LDA #$00
    let t = 0x00;
    a = t; n = t;
    return u6e42(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn u6e42(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x6E42); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6E42 STA $0341
    m.set_w(0x341, a);
    return u6e45(m, left - 4, a, x, y, f);
}

pub(super) fn u6e45(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x6E45); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6E45 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x6E45) }; return to(m, left - 6, a, x, y, f, t);
}

/// Person_BlockLinkMovingUp
pub(super) fn u6e46(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x6E46); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6E46 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 6E48 CMP #$8E
    let t = 0x8E;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 6E4A BCS $6E45
    if c != 0 { return u6e45(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 6E4C LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // 6E4E AND #$08
    let t = 0x08;
    a &= t; n = a;
    // 6E50 BEQ $6E45
    if n & 0xFF == 0 { return u6e45(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 6E52 JMP $F149
    return bank7::uf149(m, left - 17, a, x, y, n | c << 16 | f & V);
}

/// Text_FormatDecimalByte
pub(super) fn u6e55(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x6E55); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6E55 JSR $6E6E
    m.push(0x6E); m.push(0x57);
    return u6e6e(m, left - 6, a, x, y, f);
}

pub(super) fn u6e58(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x6E58); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6E58 STA $03
    m.set_w(0x03, a);
    // 6E5A TYA
    a = y; n = a;
    // 6E5B JSR $6E6E
    m.push(0x6E); m.push(0x5D);
    return u6e6e(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn u6e5e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x6E5E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6E5E CPY #$00
    let t = 0x00;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 6E60 BNE $6E69
    if n & 0xFF != 0 { return u6e69(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 6E62 LDY #$24
    let t = 0x24;
    y = t; n = t;
    // 6E64 CMP #$00
    let t = 0x00;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 6E66 BNE $6E69
    if n & 0xFF != 0 { return u6e69(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 6E68 TYA
    a = y; n = a;
    return u6e69(m, left - 12, a, x, y, n | c << 16 | f & V);
}

/// Text_FormatDecimalByte@WriteHighChars
pub(super) fn u6e69(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x6E69); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6E69 STA $02
    m.set_w(0x02, a);
    // 6E6B STY $01
    m.set_w(0x01, y);
    return u6e6d(m, left - 6, a, x, y, f);
}

pub(super) fn u6e6d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x6E6D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6E6D RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x6E6D) }; return to(m, left - 6, a, x, y, f, t);
}

/// Math_DivideBy10
pub(super) fn u6e6e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x6E6E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6E6E LDY #$00
    let t = 0x00;
    y = t; n = t;
    return u6e70(m, left - 2, a, x, y, n | f & !NZ);
}

/// Math_DivideBy10@Loop
pub(super) fn u6e70(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x6E70); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6E70 CMP #$0A
    let t = 0x0A;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 6E72 BCC $6E6D
    if c == 0 { return u6e6d(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 6E74 SBC #$0A
    let t = 0x0A;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 6E76 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 6E77 BNE $6E70
    if n & 0xFF != 0 { return u6e70(m, left - 11, a, x, y, n | c << 16 | v); }
    return u6e79(m, left - 10, a, x, y, n | c << 16 | v);
}

/// Text_FormatHeartRows
pub(super) fn u6e79(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 62 { return out(m, left, a, x, y, f, 0x6E79); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6E79 STY $0D
    m.set_w(0x0D, y);
    // 6E7B LDA $0E
    let t = m.w(0x0E);
    a = t; n = t;
    // 6E7D PHA
    m.push(a);
    // 6E7E AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 6E80 STA $00
    m.set_w(0x00, a);
    // 6E82 LDA #$0F
    let t = 0x0F;
    a = t; n = t;
    // 6E84 SEC
    c = 1;
    // 6E85 SBC $00
    let t = m.w(0x00);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 6E87 STA $00
    m.set_w(0x00, a);
    // 6E89 PLA
    a = m.pull(); n = a;
    // 6E8A LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 6E8B LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 6E8C LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 6E8D LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 6E8E STA $01
    m.set_w(0x01, a);
    // 6E90 LDA #$0F
    let t = 0x0F;
    a = t; n = t;
    // 6E92 SEC
    c = 1;
    // 6E93 SBC $01
    let t = m.w(0x01);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 6E95 STA $01
    m.set_w(0x01, a);
    // 6E97 LDX #$00
    let t = 0x00;
    x = t; n = t;
    // 6E99 TYA
    a = y; n = a;
    // 6E9A CLC
    c = 0;
    // 6E9B ADC #$07
    let t = 0x07;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 6E9D STA $0B
    m.set_w(0x0B, a);
    // 6E9F LDY #$07
    let t = 0x07;
    y = t; n = t;
    return u6ea1(m, left - 62, a, x, y, n | c << 16 | v);
}

/// Text_FormatHeartRows@LoopHeartSlot
pub(super) fn u6ea1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x6EA1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6EA1 CPY #$FF
    let t = 0xFF;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 6EA3 BNE $6EAE
    if n & 0xFF != 0 { return u6eae(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 6EA5 LDA $0D
    let t = m.w(0x0D);
    a = t; n = t;
    // 6EA7 CLC
    c = 0;
    // 6EA8 ADC #$12
    let t = 0x12;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 6EAA STA $0B
    m.set_w(0x0B, a);
    // 6EAC LDY #$12
    let t = 0x12;
    y = t; n = t;
    return u6eae(m, left - 16, a, x, y, n | c << 16 | v);
}

/// Text_FormatHeartRows@ChooseTile
pub(super) fn u6eae(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x6EAE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6EAE LDA $0E
    let t = m.w(0x0E);
    a = t; n = t;
    // 6EB0 BEQ $6EB6
    if n & 0xFF == 0 { return u6eb6(m, left - 6, a, x, y, n | f & !NZ); }
    // 6EB2 CPX $01
    let t = m.w(0x01);
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 6EB4 BCS $6EBA
    if c != 0 { return u6eba(m, left - 11, a, x, y, n | c << 16 | f & V); }
    return u6eb6(m, left - 10, a, x, y, n | c << 16 | f & V);
}

/// Text_FormatHeartRows@EmitSpace
pub(super) fn u6eb6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x6EB6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6EB6 LDA #$24
    let t = 0x24;
    a = t; n = t;
    // 6EB8 BNE $6ED7
    if n & 0xFF != 0 { return u6ed7(m, left - 5, a, x, y, n | f & !NZ); }
    return u6eba(m, left - 4, a, x, y, n | f & !NZ);
}

/// Text_FormatHeartRows@CheckOccupiedSlot
pub(super) fn u6eba(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x6EBA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6EBA CPX $00
    let t = m.w(0x00);
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 6EBC BEQ $6EC4
    if n & 0xFF == 0 { return u6ec4(m, left - 6, a, x, y, n | c << 16 | f & V); }
    // 6EBE BCC $6ED5
    if c == 0 { return u6ed5(m, left - 8, a, x, y, n | c << 16 | f & V); }
    return u6ec0(m, left - 7, a, x, y, n | c << 16 | f & V);
}

/// Text_FormatHeartRows@EmitFullHeart
pub(super) fn u6ec0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x6EC0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6EC0 LDA #$F2
    let t = 0xF2;
    a = t; n = t;
    // 6EC2 BNE $6ED7
    if n & 0xFF != 0 { return u6ed7(m, left - 5, a, x, y, n | f & !NZ); }
    return u6ec4(m, left - 4, a, x, y, n | f & !NZ);
}

/// Text_FormatHeartRows@CheckPartial
pub(super) fn u6ec4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x6EC4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6EC4 LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // 6EC6 BEQ $6ED5
    if n & 0xFF == 0 { return u6ed5(m, left - 6, a, x, y, n | f & !NZ); }
    // 6EC8 CMP #$80
    let t = 0x80;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 6ECA BCS $6EC0
    if c != 0 { return u6ec0(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 6ECC LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 6ECE STA $0529
    m.set_w(0x529, a);
    // 6ED1 LDA #$65
    let t = 0x65;
    a = t; n = t;
    // 6ED3 BNE $6ED7
    if n & 0xFF != 0 { return u6ed7(m, left - 20, a, x, y, n | c << 16 | f & V); }
    return u6ed5(m, left - 19, a, x, y, n | c << 16 | f & V);
}

/// Text_FormatHeartRows@EmitEmptyHeart
pub(super) fn u6ed5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x6ED5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6ED5 LDA #$66
    let t = 0x66;
    a = t; n = t;
    return u6ed7(m, left - 2, a, x, y, n | f & !NZ);
}

/// Text_FormatHeartRows@EmitChar
pub(super) fn u6ed7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0x6ED7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6ED7 STY $0C
    m.set_w(0x0C, y);
    // 6ED9 LDY $0B
    let t = m.w(0x0B);
    y = t; n = t;
    // 6EDB STA $0302,Y
    m.set_w(y + 0x0302, a);
    // 6EDE DEC $0B
    let i = 0x0B; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 6EE0 LDY $0C
    let t = m.w(0x0C);
    y = t; n = t;
    // 6EE2 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 6EE3 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 6EE4 CPX #$10
    let t = 0x10;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 6EE6 BNE $6EA1
    if n & 0xFF != 0 { return u6ea1(m, left - 28, a, x, y, n | c << 16 | f & V); }
    // 6EE8 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 27, a, x, y, n | c << 16 | f & V, 0x6EE8) }; return to(m, left - 33, a, x, y, n | c << 16 | f & V, t);
}

/// Audio_SilenceAll
pub(super) fn u6ee9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x6EE9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6EE9 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 6EEB STA $0604
    m.set_w(0x604, a);
    // 6EEE STA $0603
    m.set_w(0x603, a);
    // 6EF1 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 6EF2 STA $0605
    m.set_w(0x605, a);
    // 6EF5 STA $0607
    m.set_w(0x607, a);
    // 6EF8 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 20, a, x, y, n | c << 16 | f & V, 0x6EF8) }; return to(m, left - 26, a, x, y, n | c << 16 | f & V, t);
}

/// Link_PutSpritesBehindSideDoorways
pub(super) fn u6efb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x6EFB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6EFB LDY #$0A
    let t = 0x0A;
    y = t; n = t;
    // 6EFD LDX #$00
    let t = 0x00;
    x = t; n = t;
    // 6EFF LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 6F01 STA $00
    m.set_w(0x00, a);
    // 6F03 LDX #$01
    let t = 0x01;
    x = t; n = t;
    return u6f05(m, left - 13, a, x, y, n | f & !NZ);
}

/// Link_PutSpritesBehindSideDoorways@LoopSprite
pub(super) fn u6f05(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x6F05); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6F05 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 6F07 CLC
    c = 0;
    // 6F08 ADC $6EF9,X
    let t = m.s(x + 0x0EF9); left -= (x + 0xF9 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 6F0B CMP #$E9
    let t = 0xE9;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 6F0D BCS $6F13
    if c != 0 { return u6f13(m, left - 14, a, x, y, n | c << 16 | v); }
    // 6F0F CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 6F11 BCS $6F1B
    if c != 0 { return u6f1b(m, left - 18, a, x, y, n | c << 16 | v); }
    return u6f13(m, left - 17, a, x, y, n | c << 16 | v);
}

/// Link_PutSpritesBehindSideDoorways@AddPriority
pub(super) fn u6f13(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x6F13); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6F13 LDA $0240,Y
    let t = m.w(y + 0x0240); left -= (y + 0x40 >> 8) as i32;
    a = t; n = t;
    // 6F16 ORA #$20
    let t = 0x20;
    a |= t; n = a;
    // 6F18 STA $0240,Y
    m.set_w(y + 0x0240, a);
    return u6f1b(m, left - 11, a, x, y, n | f & !NZ);
}

/// Link_PutSpritesBehindSideDoorways@NextSprite
pub(super) fn u6f1b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x6F1B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6F1B INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 6F1C INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 6F1D INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 6F1E INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 6F1F CPY #$00
    let t = 0x00;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 6F21 BNE $6F25
    if n & 0xFF != 0 { return u6f25(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 6F23 LDY #$20
    let t = 0x20;
    y = t; n = t;
    return u6f25(m, left - 14, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u6f25(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x6F25); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6F25 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 6F26 BPL $6F05
    if n & N == 0 { return u6f05(m, left - 5, a, x, y, n | f & !NZ); }
    // 6F28 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, n | f & !NZ, 0x6F28) }; return to(m, left - 10, a, x, y, n | f & !NZ, t);
}

/// Room_BoundDirHorizontally
pub(super) fn u6f29(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x6F29); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6F29 LDY #$02
    let t = 0x02;
    y = t; n = t;
    // 6F2B LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 6F2D STA $00
    m.set_w(0x00, a);
    // 6F2F CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 6F31 BEQ $6F45
    if n & 0xFF == 0 { return u6f45(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // 6F33 CPX #$0D
    let t = 0x0D;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 6F35 BCS $6F3E
    if c != 0 { return u6f3e(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // 6F37 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 6F3A CMP #$5C
    let t = 0x5C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 6F3C BNE $6F45
    if n & 0xFF != 0 { return u6f45(m, left - 26, a, x, y, n | c << 16 | f & V); }
    return u6f3e(m, left - 25, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u6f3e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x6F3E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6F3E LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 6F40 CLC
    c = 0;
    // 6F41 ADC #$0B
    let t = 0x0B;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 6F43 STA $00
    m.set_w(0x00, a);
    return u6f45(m, left - 10, a, x, y, n | c << 16 | v);
}

/// Room_BoundDirHorizontally@Left
pub(super) fn u6f45(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x6F45); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6F45 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 6F47 CMP $0346
    let t = m.w(0x346);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 6F4A BCC $6F6B
    if c == 0 { return u6f6b(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 6F4C CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 6F4E BEQ $6F62
    if n & 0xFF == 0 { return u6f62(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // 6F50 CPX #$0D
    let t = 0x0D;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 6F52 BCS $6F5B
    if c != 0 { return u6f5b(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // 6F54 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 6F57 CMP #$5C
    let t = 0x5C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 6F59 BNE $6F62
    if n & 0xFF != 0 { return u6f62(m, left - 26, a, x, y, n | c << 16 | f & V); }
    return u6f5b(m, left - 25, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u6f5b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x6F5B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6F5B LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 6F5D SEC
    c = 1;
    // 6F5E SBC #$17
    let t = 0x17;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 6F60 STA $00
    m.set_w(0x00, a);
    return u6f62(m, left - 10, a, x, y, n | c << 16 | v);
}

/// Room_BoundDirHorizontally@Right
pub(super) fn u6f62(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x6F62); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6F62 LDY #$01
    let t = 0x01;
    y = t; n = t;
    // 6F64 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 6F66 CMP $0347
    let t = m.w(0x347);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 6F69 BCC $6FB5
    if c == 0 { return u6fb5(m, left - 12, a, x, y, n | c << 16 | f & V); }
    return u6f6b(m, left - 11, a, x, y, n | c << 16 | f & V);
}

/// Room_BoundDir_Cancel
pub(super) fn u6f6b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x6F6B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6F6B TYA
    a = y; n = a;
    // 6F6C AND $0F
    let t = m.w(0x0F);
    a &= t; n = a;
    // 6F6E BEQ $6FB5
    if n & 0xFF == 0 { return u6fb5(m, left - 8, a, x, y, n | f & !NZ); }
    // 6F70 JMP $F149
    return bank7::uf149(m, left - 10, a, x, y, n | f & !NZ);
}

/// Room_BoundDirVertically
pub(super) fn u6f73(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x6F73); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6F73 LDY #$08
    let t = 0x08;
    y = t; n = t;
    // 6F75 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 6F77 STA $00
    m.set_w(0x00, a);
    // 6F79 CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 6F7B BEQ $6F8F
    if n & 0xFF == 0 { return u6f8f(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // 6F7D CPX #$0D
    let t = 0x0D;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 6F7F BCS $6F88
    if c != 0 { return u6f88(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // 6F81 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 6F84 CMP #$5C
    let t = 0x5C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 6F86 BNE $6F8F
    if n & 0xFF != 0 { return u6f8f(m, left - 26, a, x, y, n | c << 16 | f & V); }
    return u6f88(m, left - 25, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u6f88(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x6F88); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6F88 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 6F8A CLC
    c = 0;
    // 6F8B ADC #$0F
    let t = 0x0F;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 6F8D STA $00
    m.set_w(0x00, a);
    return u6f8f(m, left - 10, a, x, y, n | c << 16 | v);
}

/// Room_BoundDirVertically@Up
pub(super) fn u6f8f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x6F8F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6F8F LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 6F91 CMP $0348
    let t = m.w(0x348);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 6F94 BCC $6F6B
    if c == 0 { return u6f6b(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 6F96 CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 6F98 BEQ $6FAC
    if n & 0xFF == 0 { return u6fac(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // 6F9A CPX #$0D
    let t = 0x0D;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 6F9C BCS $6FA5
    if c != 0 { return u6fa5(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // 6F9E LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 6FA1 CMP #$5C
    let t = 0x5C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 6FA3 BNE $6FAC
    if n & 0xFF != 0 { return u6fac(m, left - 26, a, x, y, n | c << 16 | f & V); }
    return u6fa5(m, left - 25, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u6fa5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x6FA5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6FA5 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 6FA7 SEC
    c = 1;
    // 6FA8 SBC #$21
    let t = 0x21;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 6FAA STA $00
    m.set_w(0x00, a);
    return u6fac(m, left - 10, a, x, y, n | c << 16 | v);
}

/// Room_BoundDirVertically@Down
pub(super) fn u6fac(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x6FAC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6FAC LDY #$04
    let t = 0x04;
    y = t; n = t;
    // 6FAE LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 6FB0 CMP $0349
    let t = m.w(0x349);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 6FB3 BCS $6F6B
    if c != 0 { return u6f6b(m, left - 12, a, x, y, n | c << 16 | f & V); }
    return u6fb5(m, left - 11, a, x, y, n | c << 16 | f & V);
}

/// Room_BoundDir_Return
pub(super) fn u6fb5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x6FB5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6FB5 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x6FB5) }; return to(m, left - 6, a, x, y, f, t);
}

/// Room_BoundDirA
pub(super) fn u6fb6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x6FB6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6FB6 STA $0F
    m.set_w(0x0F, a);
    return u6fb8(m, left - 3, a, x, y, f);
}

/// Room_BoundDir
pub(super) fn u6fb8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x6FB8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6FB8 JSR $6F29
    m.push(0x6F); m.push(0xBA);
    return u6f29(m, left - 6, a, x, y, f);
}

pub(super) fn u6fbb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x6FBB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6FBB JSR $6F73
    m.push(0x6F); m.push(0xBD);
    return u6f73(m, left - 6, a, x, y, f);
}

pub(super) fn u6fbe(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x6FBE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6FBE LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // 6FC0 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 3, a, x, y, n | f & !NZ, 0x6FC0) }; return to(m, left - 9, a, x, y, n | f & !NZ, t);
}

/// Obj_AddQSpeedToPosFrac
pub(super) fn u6fc1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0x6FC1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6FC1 LDA $03A8,X
    let t = m.w(x + 0x03A8); left -= (x + 0xA8 >> 8) as i32;
    a = t; n = t;
    // 6FC4 CLC
    c = 0;
    // 6FC5 ADC $03BC,X
    let t = m.w(x + 0x03BC); left -= (x + 0xBC >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 6FC8 STA $03A8,X
    m.set_w(x + 0x03A8, a);
    // 6FCB PHP
    let t = m.status(n | c << 16 | v); m.push(t | 0x30);
    // 6FCC LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 6FCF CMP $010E
    let t = m.w(0x10E);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 6FD2 BEQ $6FD9
    if n & 0xFF == 0 { return u6fd9(m, left - 29, a, x, y, n | c << 16 | v); }
    // 6FD4 CMP $010F
    let t = m.w(0x10F);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 6FD7 BNE $6FDC
    if n & 0xFF != 0 { return u6fdc(m, left - 35, a, x, y, n | c << 16 | v); }
    return u6fd9(m, left - 34, a, x, y, n | c << 16 | v);
}

/// Obj_AddQSpeedToPosFrac@ClearCarry
pub(super) fn u6fd9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x6FD9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6FD9 PLP
    let t = m.pull(); m.set_mode(t); n = nz_of(t); c = t & 1; v = (t & 0x40) << 11;
    // 6FDA CLC
    c = 0;
    // 6FDB PHP
    let t = m.status(n | c << 16 | v); m.push(t | 0x30);
    return u6fdc(m, left - 9, a, x, y, n | c << 16 | v);
}

pub(super) fn u6fdc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0x6FDC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6FDC PLP
    let t = m.pull(); m.set_mode(t); n = nz_of(t); c = t & 1; v = (t & 0x40) << 11;
    // 6FDD PHP
    let t = m.status(n | c << 16 | v); m.push(t | 0x30);
    // 6FDE LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 6FE1 ADC #$00
    let t = 0x00;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 6FE3 STA $0394,X
    m.set_w(x + 0x0394, a);
    // 6FE6 PLP
    let t = m.pull(); m.set_mode(t); n = nz_of(t); c = t & 1; v = (t & 0x40) << 11;
    // 6FE7 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 22, a, x, y, n | c << 16 | v, 0x6FE7) }; return to(m, left - 28, a, x, y, n | c << 16 | v, t);
}

/// Obj_SubQSpeedFromPosFrac
pub(super) fn u6fe8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0x6FE8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 6FE8 LDA $03A8,X
    let t = m.w(x + 0x03A8); left -= (x + 0xA8 >> 8) as i32;
    a = t; n = t;
    // 6FEB SEC
    c = 1;
    // 6FEC SBC $03BC,X
    let t = m.w(x + 0x03BC); left -= (x + 0xBC >> 8) as i32;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 6FEF STA $03A8,X
    m.set_w(x + 0x03A8, a);
    // 6FF2 PHP
    let t = m.status(n | c << 16 | v); m.push(t | 0x30);
    // 6FF3 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 6FF6 CMP $010E
    let t = m.w(0x10E);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 6FF9 BEQ $7000
    if n & 0xFF == 0 { return u7000(m, left - 30, a, x, y, n | c << 16 | v); }
    // 6FFB CMP $010F
    let t = m.w(0x10F);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 6FFE BNE $7003
    if n & 0xFF != 0 { return u7003(m, left - 35, a, x, y, n | c << 16 | v); }
    return u7000(m, left - 34, a, x, y, n | c << 16 | v);
}

/// Obj_SubQSpeedFromPosFrac@SetCarry
pub(super) fn u7000(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x7000); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7000 PLP
    let t = m.pull(); m.set_mode(t); n = nz_of(t); c = t & 1; v = (t & 0x40) << 11;
    // 7001 SEC
    c = 1;
    // 7002 PHP
    let t = m.status(n | c << 16 | v); m.push(t | 0x30);
    return u7003(m, left - 9, a, x, y, n | c << 16 | v);
}

pub(super) fn u7003(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0x7003); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7003 PLP
    let t = m.pull(); m.set_mode(t); n = nz_of(t); c = t & 1; v = (t & 0x40) << 11;
    // 7004 PHP
    let t = m.status(n | c << 16 | v); m.push(t | 0x30);
    // 7005 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 7008 SBC #$00
    let t = 0x00;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 700A STA $0394,X
    m.set_w(x + 0x0394, a);
    // 700D PLP
    let t = m.pull(); m.set_mode(t); n = nz_of(t); c = t & 1; v = (t & 0x40) << 11;
    // 700E RTS
    let Some(t) = m.pull_return() else { return out(m, left - 22, a, x, y, n | c << 16 | v, 0x700E) }; return to(m, left - 28, a, x, y, n | c << 16 | v, t);
}

/// Dir_GetOpposite
pub(super) fn u7013(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x7013); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7013 LDY #$03
    let t = 0x03;
    y = t; n = t;
    return u7015(m, left - 2, a, x, y, n | f & !NZ);
}

/// Dir_GetOpposite@Loop
pub(super) fn u7015(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x7015); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7015 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 7016 BCS $701B
    if c != 0 { return u701b(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 7018 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 7019 BPL $7015
    if n & N == 0 { return u7015(m, left - 9, a, x, y, n | c << 16 | f & V); }
    return u701b(m, left - 8, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u701b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x701B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 701B LDA $700F,Y
    let t = m.s(y + 0x100F); left -= (y + 0x0F >> 8) as i32;
    a = t; n = t;
    // 701E RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, n | f & !NZ, 0x701E) }; return to(m, left - 10, a, x, y, n | f & !NZ, t);
}

/// Math_Abs
pub(super) fn u701f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x701F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 701F BPL $7026
    if n & N == 0 { return u7026(m, left - 3, a, x, y, f); }
    return u7021(m, left - 2, a, x, y, f);
}

/// Math_Negate
pub(super) fn u7021(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7021); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7021 EOR #$FF
    let t = 0xFF;
    a ^= t; n = a;
    // 7023 CLC
    c = 0;
    // 7024 ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return u7026(m, left - 6, a, x, y, n | c << 16 | v);
}

pub(super) fn u7026(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7026); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7026 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x7026) }; return to(m, left - 6, a, x, y, f, t);
}

/// Obj_MoveShot
pub(super) fn u7027(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7027); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7027 JSR $6FB6
    m.push(0x70); m.push(0x29);
    return u6fb6(m, left - 6, a, x, y, f);
}

pub(super) fn u702a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x702A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 702A BEQ $7045
    if n & 0xFF == 0 { return u7045(m, left - 3, a, x, y, f); }
    // 702C LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 702F PHA
    m.push(a);
    // 7030 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 7032 STA $0394,X
    m.set_w(x + 0x0394, a);
    // 7035 JSR $F08D
    m.push(0x70); m.push(0x37);
    return bank7::uf08d(m, left - 22, a, x, y, n | f & !NZ);
}

pub(super) fn u7038(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x7038); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7038 PLA
    a = m.pull(); n = a;
    // 7039 LDY $0E
    let t = m.w(0x0E);
    y = t; n = t;
    // 703B BNE $7041
    if n & 0xFF != 0 { return u7041(m, left - 10, a, x, y, n | f & !NZ); }
    // 703D CLC
    c = 0;
    // 703E ADC $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return u7041(m, left - 15, a, x, y, n | c << 16 | v);
}

pub(super) fn u7041(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x7041); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7041 STA $0394,X
    m.set_w(x + 0x0394, a);
    // 7044 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, f, 0x7044) }; return to(m, left - 11, a, x, y, f, t);
}

/// Obj_MoveShot@ReturnBlocked
pub(super) fn u7045(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x7045); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7045 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 7047 STA $0E
    m.set_w(0x0E, a);
    // 7049 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0x7049) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// Dir_GetDirsAndDistancesToTarget
pub(super) fn u704a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x704A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 704A PHA
    m.push(a);
    // 704B TAY
    y = a; n = y;
    // 704C LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 704E STA $0A
    m.set_w(0x0A, a);
    // 7050 LDA $0070,Y
    let t = m.w(y + 0x0070); left -= (y + 0x70 >> 8) as i32;
    a = t; n = t;
    // 7053 LDY $70,X
    let t = m.w(x + 0x70 & 0xFF);
    y = t; n = t;
    // 7055 JSR $70C3
    m.push(0x70); m.push(0x57);
    return u70c3(m, left - 24, a, x, y, n | f & !NZ);
}

pub(super) fn u7058(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0x7058); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7058 STA $03
    m.set_w(0x03, a);
    // 705A LDA $0A
    let t = m.w(0x0A);
    a = t; n = t;
    // 705C STA $0B
    m.set_w(0x0B, a);
    // 705E PLA
    a = m.pull(); n = a;
    // 705F TAY
    y = a; n = y;
    // 7060 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 7062 STA $0A
    m.set_w(0x0A, a);
    // 7064 LDA $0084,Y
    let t = m.w(y + 0x0084); left -= (y + 0x84 >> 8) as i32;
    a = t; n = t;
    // 7067 LDY $84,X
    let t = m.w(x + 0x84 & 0xFF);
    y = t; n = t;
    // 7069 JSR $70C3
    m.push(0x70); m.push(0x6B);
    return u70c3(m, left - 34, a, x, y, n | f & !NZ);
}

pub(super) fn u706c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x706C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 706C STA $04
    m.set_w(0x04, a);
    // 706E RTS
    let Some(t) = m.pull_return() else { return out(m, left - 3, a, x, y, f, 0x706E) }; return to(m, left - 9, a, x, y, f, t);
}

/// Dir_CalcAimSpeedIndex
pub(super) fn u706f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 37 { return out(m, left, a, x, y, f, 0x706F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 706F STY $00
    m.set_w(0x00, y);
    // 7071 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 7073 STA $01
    m.set_w(0x01, a);
    // 7075 LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // 7077 CMP $04
    let t = m.w(0x04);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7079 BCS $7087
    if c != 0 { return u7087(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // 707B PHA
    m.push(a);
    // 707C LDA $04
    let t = m.w(0x04);
    a = t; n = t;
    // 707E STA $03
    m.set_w(0x03, a);
    // 7080 PLA
    a = m.pull(); n = a;
    // 7081 STA $04
    m.set_w(0x04, a);
    // 7083 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 7085 STA $01
    m.set_w(0x01, a);
    return u7087(m, left - 37, a, x, y, n | c << 16 | f & V);
}

/// Dir_CalcAimSpeedIndex@Sorted
pub(super) fn u7087(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x7087); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7087 LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // 7089 SEC
    c = 1;
    // 708A SBC $04
    let t = m.w(0x04);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 708C CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 708E BCC $70A8
    if c == 0 { return u70a8(m, left - 13, a, x, y, n | c << 16 | v); }
    return u7090(m, left - 12, a, x, y, n | c << 16 | v);
}

/// Dir_CalcAimSpeedIndex@Turn
pub(super) fn u7090(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0x7090); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7090 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 7092 CLC
    c = 0;
    // 7093 ADC $01
    let t = m.w(0x01);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7095 STA $00
    m.set_w(0x00, a);
    // 7097 BEQ $70A8
    if n & 0xFF == 0 { return u70a8(m, left - 14, a, x, y, n | c << 16 | v); }
    // 7099 CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 709B BEQ $70A8
    if n & 0xFF == 0 { return u70a8(m, left - 18, a, x, y, n | c << 16 | v); }
    // 709D LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // 709F SEC
    c = 1;
    // 70A0 SBC $04
    let t = m.w(0x04);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 70A2 STA $03
    m.set_w(0x03, a);
    // 70A4 CMP $04
    let t = m.w(0x04);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 70A6 BCS $7090
    if c != 0 { return u7090(m, left - 34, a, x, y, n | c << 16 | v); }
    return u70a8(m, left - 33, a, x, y, n | c << 16 | v);
}

/// Dir_CalcAimSpeedIndex@Return
pub(super) fn u70a8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x70A8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 70A8 LDY $00
    let t = m.w(0x00);
    y = t; n = t;
    // 70AA RTS
    let Some(t) = m.pull_return() else { return out(m, left - 3, a, x, y, n | f & !NZ, 0x70AA) }; return to(m, left - 9, a, x, y, n | f & !NZ, t);
}

/// Boomerang_SetReturnSpeed
pub(super) fn u70ab(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 37 { return out(m, left, a, x, y, f, 0x70AB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 70AB STA $03BC,X
    m.set_w(x + 0x03BC, a);
    // 70AE LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 70B0 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 70B2 CMP #$40
    let t = 0x40;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 70B4 BNE $70C2
    if n & 0xFF != 0 { return u70c2(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // 70B6 LSR $03BC,X
    let i = x + 0x03BC; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    // 70B9 DEC $0380,X
    let i = x + 0x0380; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 70BC BNE $70C2
    if n & 0xFF != 0 { return u70c2(m, left - 32, a, x, y, n | c << 16 | f & V); }
    // 70BE LDA #$50
    let t = 0x50;
    a = t; n = t;
    // 70C0 STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    return u70c2(m, left - 37, a, x, y, n | c << 16 | f & V);
}

/// Boomerang_SetReturnSpeed@Exit
pub(super) fn u70c2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x70C2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 70C2 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x70C2) }; return to(m, left - 6, a, x, y, f, t);
}

/// Dir_GetAxisDirAndDistanceToTarget
pub(super) fn u70c3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x70C3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 70C3 STA $01
    m.set_w(0x01, a);
    // 70C5 STY $02
    m.set_w(0x02, y);
    // 70C7 CPY $01
    let t = m.w(0x01);
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 70C9 BCS $70D1
    if c != 0 { return u70d1(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 70CB STA $02
    m.set_w(0x02, a);
    // 70CD STY $01
    m.set_w(0x01, y);
    // 70CF LSR $0A
    let i = 0x0A; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    return u70d1(m, left - 22, a, x, y, n | c << 16 | f & V);
}

/// Dir_GetAxisDirAndDistanceToTarget@Subtract
pub(super) fn u70d1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x70D1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 70D1 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 70D3 SEC
    c = 1;
    // 70D4 SBC $01
    let t = m.w(0x01);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 70D6 CMP #$09
    let t = 0x09;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 70D8 BCS $70DC
    if c != 0 { return u70dc(m, left - 13, a, x, y, n | c << 16 | v); }
    // 70DA INC $00
    let i = 0x00; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u70dc(m, left - 17, a, x, y, n | c << 16 | v);
}

/// Dir_ToTarget_Return
pub(super) fn u70dc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x70DC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 70DC RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x70DC) }; return to(m, left - 6, a, x, y, f, t);
}

/// Bomb_Wield
pub(super) fn u70dd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 36 { return out(m, left, a, x, y, f, 0x70DD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 70DD LDA $0658
    let t = m.w(0x658);
    a = t; n = t;
    // 70E0 BEQ $70DC
    if n & 0xFF == 0 { return u70dc(m, left - 7, a, x, y, n | f & !NZ); }
    // 70E2 LDX #$10
    let t = 0x10;
    x = t; n = t;
    // 70E4 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 70E6 BEQ $70F9
    if n & 0xFF == 0 { return u70f9(m, left - 15, a, x, y, n | f & !NZ); }
    // 70E8 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 70EA CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 70EC BNE $70F9
    if n & 0xFF != 0 { return u70f9(m, left - 21, a, x, y, n | c << 16 | f & V); }
    // 70EE INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 70EF LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 70F1 BEQ $70F9
    if n & 0xFF == 0 { return u70f9(m, left - 29, a, x, y, n | c << 16 | f & V); }
    // 70F3 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 70F5 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 70F7 BEQ $713B
    if n & 0xFF == 0 { return u713b(m, left - 36, a, x, y, n | c << 16 | f & V); }
    return u70f9(m, left - 34, a, x, y, n | c << 16 | f & V);
}

/// Bomb_Wield@FoundSlot
pub(super) fn u70f9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x70F9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 70F9 TXA
    a = x; n = a;
    // 70FA EOR #$01
    let t = 0x01;
    a ^= t; n = a;
    // 70FC TAY
    y = a; n = y;
    // 70FD LDA $00AC,Y
    let t = m.w(y + 0x00AC); left -= (y + 0xAC >> 8) as i32;
    a = t; n = t;
    // 7100 BEQ $7106
    if n & 0xFF == 0 { return u7106(m, left - 13, a, x, y, n | f & !NZ); }
    // 7102 CMP #$13
    let t = 0x13;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7104 BCC $713B
    if c == 0 { return u713b(m, left - 17, a, x, y, n | c << 16 | f & V); }
    return u7106(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Bomb_Wield@Activate
pub(super) fn u7106(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x7106); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7106 DEC $0658
    let i = 0x658; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 7109 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 710B STA $0604
    m.set_w(0x604, a);
    // 710E LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 7110 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // 7112 LDA #$11
    let t = 0x11;
    a = t; n = t;
    return u7114(m, left - 20, a, x, y, n | f & !NZ);
}

/// Link_UseItem_SetWeaponState
pub(super) fn u7114(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x7114); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7114 STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    return u7116(m, left - 4, a, x, y, f);
}

/// Link_UseItem_SetAnimCounter1
pub(super) fn u7116(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7116); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7116 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 7118 STA $03D0
    m.set_w(0x3D0, a);
    return u711b(m, left - 6, a, x, y, n | f & !NZ);
}

/// Link_UseItem_SetState10
pub(super) fn u711b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x711B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 711B LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 711D STA $AC
    m.set_w(0xAC, a);
    return u711f(m, left - 5, a, x, y, n | f & !NZ);
}

/// Link_PlaceWeaponAhead
pub(super) fn u711f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x711F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 711F LDY #$F0
    let t = 0xF0;
    y = t; n = t;
    // 7121 STA $01
    m.set_w(0x01, a);
    // 7123 STY $02
    m.set_w(0x02, y);
    // 7125 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 7127 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 7129 JSR $713C
    m.push(0x71); m.push(0x2B);
    return u713c(m, left - 21, a, x, y, n | f & !NZ);
}

pub(super) fn u712c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x712C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 712C ADC $70
    let t = m.w(0x70);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 712E STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 7130 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 7132 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 7133 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 7134 JSR $713C
    m.push(0x71); m.push(0x36);
    return u713c(m, left - 20, a, x, y, n | c << 16 | v);
}

pub(super) fn u7137(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x7137); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7137 ADC $84
    let t = m.w(0x84);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7139 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    return u713b(m, left - 7, a, x, y, n | c << 16 | v);
}

/// Link_PlaceWeaponAhead_Return
pub(super) fn u713b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x713B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 713B RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x713B) }; return to(m, left - 6, a, x, y, f, t);
}

/// Dir_ChooseHorizontalOffset
pub(super) fn u713c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x713C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 713C LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 713E STY $00
    m.set_w(0x00, y);
    // 7140 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 7142 BEQ $714A
    if n & 0xFF == 0 { return u714a(m, left - 10, a, x, y, n | f & !NZ); }
    // 7144 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 7145 AND #$01
    let t = 0x01;
    a &= t; n = a;
    // 7147 BNE $714A
    if n & 0xFF != 0 { return u714a(m, left - 16, a, x, y, n | f & !NZ); }
    // 7149 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return u714a(m, left - 17, a, x, y, n | f & !NZ);
}

/// Dir_ChooseHorizontalOffset@GetValue
pub(super) fn u714a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x714A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 714A LDA $0000,Y
    let t = m.w(y + 0x0000);
    a = t; n = t;
    // 714D CLC
    c = 0;
    return u714e(m, left - 6, a, x, y, n | c << 16 | f & V);
}

/// Dir_ChooseHorizontalOffset_Return
pub(super) fn u714e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x714E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 714E RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x714E) }; return to(m, left - 6, a, x, y, f, t);
}

/// Candle_Wield
pub(super) fn u714f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x714F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 714F LDX #$10
    let t = 0x10;
    x = t; n = t;
    // 7151 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 7153 BEQ $715A
    if n & 0xFF == 0 { return u715a(m, left - 9, a, x, y, n | f & !NZ); }
    // 7155 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 7156 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 7158 BNE $714E
    if n & 0xFF != 0 { return u714e(m, left - 17, a, x, y, n | f & !NZ); }
    return u715a(m, left - 16, a, x, y, n | f & !NZ);
}

/// Candle_Wield@NotInUse
pub(super) fn u715a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x715A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 715A LDA $065B
    let t = m.w(0x65B);
    a = t; n = t;
    // 715D CMP #$01
    let t = 0x01;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 715F BNE $7166
    if n & 0xFF != 0 { return u7166(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 7161 LDA $0513
    let t = m.w(0x513);
    a = t; n = t;
    // 7164 BNE $714E
    if n & 0xFF != 0 { return u714e(m, left - 15, a, x, y, n | c << 16 | f & V); }
    return u7166(m, left - 14, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u7166(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 39 { return out(m, left, a, x, y, f, 0x7166); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7166 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 7168 STA $0513
    m.set_w(0x513, a);
    // 716B LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 716D STA $0394,X
    m.set_w(x + 0x0394, a);
    // 7170 STA $03A8,X
    m.set_w(x + 0x03A8, a);
    // 7173 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 7175 STA $03BC,X
    m.set_w(x + 0x03BC, a);
    // 7178 LDA #$21
    let t = 0x21;
    a = t; n = t;
    // 717A STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // 717C LDA #$04
    let t = 0x04;
    a = t; n = t;
    // 717E JSR $6D80
    m.push(0x71); m.push(0x80);
    return u6d80(m, left - 39, a, x, y, n | f & !NZ);
}

pub(super) fn u7181(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x7181); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7181 LDA #$04
    let t = 0x04;
    a = t; n = t;
    // 7183 STA $03D0,X
    m.set_w(x + 0x03D0, a);
    // 7186 JSR $711B
    m.push(0x71); m.push(0x88);
    return u711b(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn u7189(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7189); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7189 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x7189) }; return to(m, left - 6, a, x, y, f, t);
}

/// Room_GetShortcutOrItemXY
pub(super) fn u718a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x718A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 718A LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    return u718c(m, left - 3, a, x, y, n | f & !NZ);
}

/// Room_GetShortcutOrItemXYForRoomId
pub(super) fn u718c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 49 { return out(m, left, a, x, y, f, 0x718C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 718C LDA $6AFE,Y
    let t = m.s(y + 0x0AFE); left -= (y + 0xFE >> 8) as i32;
    a = t; n = t;
    // 718F AND #$30
    let t = 0x30;
    a &= t; n = a;
    // 7191 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 7192 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 7193 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 7194 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 7195 TAY
    y = a; n = y;
    // 7196 LDA $6BA7,Y
    let t = m.s(y + 0x0BA7); left -= (y + 0xA7 >> 8) as i32;
    a = t; n = t;
    // 7199 PHA
    m.push(a);
    // 719A AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 719C ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 719D ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 719E ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 719F ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 71A0 TAY
    y = a; n = y;
    // 71A1 PLA
    a = m.pull(); n = a;
    // 71A2 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 71A4 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 41, a, x, y, n | c << 16 | f & V, 0x71A4) }; return to(m, left - 47, a, x, y, n | c << 16 | f & V, t);
}

/// Obj_ResetSlotFields
pub(super) fn u71a5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 41 { return out(m, left, a, x, y, f, 0x71A5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 71A5 STA $C0,X
    m.set_w(x + 0xC0 & 0xFF, a);
    // 71A7 STA $D3,X
    m.set_w(x + 0xD3 & 0xFF, a);
    // 71A9 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // 71AB STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // 71AD STA $04F0,X
    m.set_w(x + 0x04F0, a);
    // 71B0 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 71B2 STA $0492,X
    m.set_w(x + 0x0492, a);
    // 71B5 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 71B7 STA $0405,X
    m.set_w(x + 0x0405, a);
    // 71BA RTS
    let Some(t) = m.pull_return() else { return out(m, left - 35, a, x, y, n | f & !NZ, 0x71BA) }; return to(m, left - 41, a, x, y, n | f & !NZ, t);
}

/// Bomb_UpdateFlashEffect
pub(super) fn u71bb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x71BB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 71BB LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 71BD CMP #$13
    let t = 0x13;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 71BF BNE $71DD
    if n & 0xFF != 0 { return u71dd(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 71C1 LDA $FE
    let t = m.w(0xFE);
    a = t; n = t;
    // 71C3 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 71C4 LDY $28,X
    let t = m.w(x + 0x28 & 0xFF);
    y = t; n = t;
    // 71C6 CPY #$16
    let t = 0x16;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 71C8 BEQ $71CE
    if n & 0xFF == 0 { return u71ce(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // 71CA CPY #$11
    let t = 0x11;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 71CC BNE $71D2
    if n & 0xFF != 0 { return u71d2(m, left - 26, a, x, y, n | c << 16 | f & V); }
    return u71ce(m, left - 25, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u71ce(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x71CE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 71CE ROL A
    let t = a; let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; a = t; n = t;
    // 71CF JMP $71DB
    return u71db(m, left - 5, a, x, y, n | c << 16 | f & V);
}

/// Bomb_UpdateFlashEffect@Clear
pub(super) fn u71d2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x71D2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 71D2 CPY #$12
    let t = 0x12;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 71D4 BEQ $71DA
    if n & 0xFF == 0 { return u71da(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 71D6 CPY #$0D
    let t = 0x0D;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 71D8 BNE $71DD
    if n & 0xFF != 0 { return u71dd(m, left - 9, a, x, y, n | c << 16 | f & V); }
    return u71da(m, left - 8, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u71da(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x71DA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 71DA ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    return u71db(m, left - 2, a, x, y, n | c << 16 | f & V);
}

/// Bomb_UpdateFlashEffect@SetMask
pub(super) fn u71db(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x71DB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 71DB STA $FE
    m.set_w(0xFE, a);
    return u71dd(m, left - 3, a, x, y, f);
}

/// Bomb_UpdateFlashEffect@Exit
pub(super) fn u71dd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x71DD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 71DD RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x71DD) }; return to(m, left - 6, a, x, y, f, t);
}

/// StatusBar_UpdateLinkPositionMarker
pub(super) fn u71de(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x71DE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 71DE LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // 71E0 CMP #$09
    let t = 0x09;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 71E2 BEQ $723F
    if n & 0xFF == 0 { return u723f(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 71E4 LDX $0522
    let t = m.w(0x522);
    x = t; n = t;
    // 71E7 BNE $723F
    if n & 0xFF != 0 { return u723f(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 71E9 LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    // 71EB LDX #$00
    let t = 0x00;
    x = t; n = t;
    return u71ed(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// StatusBar_UpdatePositionMarker
pub(super) fn u71ed(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x71ED); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 71ED PHA
    m.push(a);
    // 71EE AND #$70
    let t = 0x70;
    a &= t; n = a;
    // 71F0 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 71F1 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 71F2 ADC #$17
    let t = 0x17;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 71F4 STA $0254,X
    m.set_w(x + 0x0254, a);
    // 71F7 LDA #$11
    let t = 0x11;
    a = t; n = t;
    // 71F9 LDY $10
    let t = m.w(0x10);
    y = t; n = t;
    // 71FB BEQ $71FF
    if n & 0xFF == 0 { return u71ff(m, left - 24, a, x, y, n | c << 16 | v); }
    // 71FD LDA #$12
    let t = 0x12;
    a = t; n = t;
    return u71ff(m, left - 25, a, x, y, n | c << 16 | v);
}

pub(super) fn u71ff(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x71FF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 71FF STA $00
    m.set_w(0x00, a);
    // 7201 PLA
    a = m.pull(); n = a;
    // 7202 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 7204 CPY #$00
    let t = 0x00;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 7206 BEQ $7209
    if n & 0xFF == 0 { return u7209(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // 7208 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    return u7209(m, left - 15, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u7209(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 53 { return out(m, left, a, x, y, f, 0x7209); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7209 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 720A ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 720B ADC $00
    let t = m.w(0x00);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 720D ADC $6BAC
    let t = m.s(0x0BAC);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7210 STA $0257,X
    m.set_w(x + 0x0257, a);
    // 7213 LDA #$3E
    let t = 0x3E;
    a = t; n = t;
    // 7215 STA $0255,X
    m.set_w(x + 0x0255, a);
    // 7218 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 721A CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 721C BEQ $723C
    if n & 0xFF == 0 { return u723c(m, left - 30, a, x, y, n | c << 16 | v); }
    // 721E LDA #$03
    let t = 0x03;
    a = t; n = t;
    // 7220 PHA
    m.push(a);
    // 7221 LDY $10
    let t = m.w(0x10);
    y = t; n = t;
    // 7223 CPY #$09
    let t = 0x09;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 7225 BEQ $722F
    if n & 0xFF == 0 { return u722f(m, left - 42, a, x, y, n | c << 16 | v); }
    // 7227 LDA $0671
    let t = m.w(0x671);
    a = t; n = t;
    // 722A AND $E6BD,Y
    let t = m.p(y + 0x1E6BD); left -= (y + 0xBD >> 8) as i32;
    a &= t; n = a;
    // 722D BNE $723B
    if n & 0xFF != 0 { return u723b(m, left - 52, a, x, y, n | c << 16 | v); }
    return u722f(m, left - 51, a, x, y, n | c << 16 | v);
}

pub(super) fn u722f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x722F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 722F LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 7231 AND #$1F
    let t = 0x1F;
    a &= t; n = a;
    // 7233 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7235 BCS $723B
    if c != 0 { return u723b(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 7237 PLA
    a = m.pull(); n = a;
    // 7238 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 723A PHA
    m.push(a);
    return u723b(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// StatusBar_UpdatePositionMarker@PopSetAttr
pub(super) fn u723b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x723B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 723B PLA
    a = m.pull(); n = a;
    return u723c(m, left - 4, a, x, y, n | f & !NZ);
}

/// StatusBar_UpdatePositionMarker@SetAttr
pub(super) fn u723c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x723C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 723C STA $0256,X
    m.set_w(x + 0x0256, a);
    return u723f(m, left - 5, a, x, y, f);
}

/// StatusBar_UpdatePositionMarker_Return
pub(super) fn u723f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x723F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 723F RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x723F) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode_UpdateCurtainEffect_ReturnToBank2
pub(super) fn u7240(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7240); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7240 JSR $7248
    m.push(0x72); m.push(0x42);
    return u7248(m, left - 6, a, x, y, f);
}

pub(super) fn u7243(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x7243); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7243 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 7245 JMP $BFAC
    return to(m, left - 5, a, x, y, n | f & !NZ, 0xBFAC);
}

/// Mode_UpdateCurtainEffect
pub(super) fn u7248(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x7248); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7248 LDA $28
    let t = m.w(0x28);
    a = t; n = t;
    // 724A BNE $7273
    if n & 0xFF != 0 { return u7273(m, left - 6, a, x, y, n | f & !NZ); }
    // 724C LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 724E STA $0A
    m.set_w(0x0A, a);
    return u7250(m, left - 10, a, x, y, n | f & !NZ);
}

/// Mode_UpdateCurtainEffect@LoopColumn
pub(super) fn u7250(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x7250); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7250 LDX $0A
    let t = m.w(0x0A);
    x = t; n = t;
    // 7252 LDA $7C,X
    let t = m.w(x + 0x7C & 0xFF);
    a = t; n = t;
    // 7254 STA $E8
    m.set_w(0xE8, a);
    // 7256 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // 7258 JSR $BFAC
    m.push(0x72); m.push(0x5A);
    return to(m, left - 18, a, x, y, n | f & !NZ, 0xBFAC);
}

pub(super) fn u725b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x725B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 725B LDA #$0E
    let t = 0x0E;
    a = t; n = t;
    // 725D JSR $BF98
    m.push(0x72); m.push(0x5F);
    return to(m, left - 8, a, x, y, n | f & !NZ, 0xBF98);
}

pub(super) fn u7260(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7260); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7260 JSR $A8DE
    m.push(0x72); m.push(0x62);
    return to(m, left - 6, a, x, y, f, 0xA8DE);
}

pub(super) fn u7263(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x7263); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7263 DEC $0A
    let i = 0x0A; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 7265 BPL $7250
    if n & N == 0 { return u7250(m, left - 8, a, x, y, n | f & !NZ); }
    // 7267 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 7269 STA $E8
    m.set_w(0xE8, a);
    // 726B LDA #$05
    let t = 0x05;
    a = t; n = t;
    // 726D STA $28
    m.set_w(0x28, a);
    // 726F DEC $7C
    let i = 0x7C; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 7271 INC $7D
    let i = 0x7D; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u7273(m, left - 27, a, x, y, n | f & !NZ);
}

/// Mode_UpdateCurtainEffect@Exit
pub(super) fn u7273(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7273); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7273 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x7273) }; return to(m, left - 6, a, x, y, f, t);
}

/// Math_Add1ToInt16At0
pub(super) fn u7274(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x7274); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7274 LDA #$01
    let t = 0x01;
    a = t; n = t;
    return u7276(m, left - 2, a, x, y, n | f & !NZ);
}

/// Math_AddToInt16At0
pub(super) fn u7276(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x7276); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7276 CLC
    c = 0;
    // 7277 ADC $00
    let t = m.w(0x00);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7279 STA $00
    m.set_w(0x00, a);
    // 727B BCC $727F
    if c == 0 { return u727f(m, left - 11, a, x, y, n | c << 16 | v); }
    // 727D INC $01
    let i = 0x01; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u727f(m, left - 15, a, x, y, n | c << 16 | v);
}

pub(super) fn u727f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x727F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 727F RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x727F) }; return to(m, left - 6, a, x, y, f, t);
}

/// Math_Add1ToInt16At2
pub(super) fn u7280(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x7280); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7280 LDA #$01
    let t = 0x01;
    a = t; n = t;
    return u7282(m, left - 2, a, x, y, n | f & !NZ);
}

/// Math_AddToInt16At2
pub(super) fn u7282(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x7282); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7282 CLC
    c = 0;
    // 7283 ADC $02
    let t = m.w(0x02);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7285 STA $02
    m.set_w(0x02, a);
    // 7287 BCC $728B
    if c == 0 { return u728b(m, left - 11, a, x, y, n | c << 16 | v); }
    // 7289 INC $03
    let i = 0x03; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u728b(m, left - 15, a, x, y, n | c << 16 | v);
}

pub(super) fn u728b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x728B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 728B RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x728B) }; return to(m, left - 6, a, x, y, f, t);
}

/// Math_Add1ToInt16At4
pub(super) fn u728c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x728C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 728C LDA #$01
    let t = 0x01;
    a = t; n = t;
    return u728e(m, left - 2, a, x, y, n | f & !NZ);
}

/// Math_AddToInt16At4
pub(super) fn u728e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x728E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 728E CLC
    c = 0;
    // 728F ADC $04
    let t = m.w(0x04);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7291 STA $04
    m.set_w(0x04, a);
    // 7293 BCC $7297
    if c == 0 { return u7297(m, left - 11, a, x, y, n | c << 16 | v); }
    // 7295 INC $05
    let i = 0x05; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u7297(m, left - 15, a, x, y, n | c << 16 | v);
}

pub(super) fn u7297(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7297); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7297 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x7297) }; return to(m, left - 6, a, x, y, f, t);
}

/// Math_Sub1FromInt16At4
pub(super) fn u7298(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x7298); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7298 LDA $04
    let t = m.w(0x04);
    a = t; n = t;
    // 729A SEC
    c = 1;
    // 729B SBC #$01
    let t = 0x01;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 729D STA $04
    m.set_w(0x04, a);
    // 729F BCS $72A3
    if c != 0 { return u72a3(m, left - 13, a, x, y, n | c << 16 | v); }
    // 72A1 DEC $05
    let i = 0x05; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return u72a3(m, left - 17, a, x, y, n | c << 16 | v);
}

pub(super) fn u72a3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x72A3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 72A3 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x72A3) }; return to(m, left - 6, a, x, y, f, t);
}

/// RoomFlags_SetItemTaken
pub(super) fn u730c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x730C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 730C JSR $E6CE
    m.push(0x73); m.push(0x0E);
    return bank7::ue6ce(m, left - 6, a, x, y, f);
}

pub(super) fn u730f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x730F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 730F ORA #$10
    let t = 0x10;
    a |= t; n = a;
    // 7311 STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 2, a, x, y, n | f & !NZ, 0x7311) }
    // 7313 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 8, a, x, y, n | f & !NZ, 0x7313) }; return to(m, left - 14, a, x, y, n | f & !NZ, t);
}

/// RoomFlags_GetItemTaken
pub(super) fn u7314(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x7314); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7314 LDA $6BAF
    let t = m.s(0x0BAF);
    a = t; n = t;
    // 7317 STA $08
    m.set_w(0x08, a);
    // 7319 LDA $6BB0
    let t = m.s(0x0BB0);
    a = t; n = t;
    // 731C STA $09
    m.set_w(0x09, a);
    // 731E LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // 7320 LDA ($08),Y
    let p = m.pointer(0x08); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 17, a, x, y, n | f & !NZ, 0x7320) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 7322 AND #$10
    let t = 0x10;
    a &= t; n = a;
    return u7324(m, left - 24, a, x, y, n | f & !NZ);
}

pub(super) fn u7324(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7324); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7324 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x7324) }; return to(m, left - 6, a, x, y, f, t);
}

/// Item_TryTakeRoomItem
pub(super) fn u7328(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x7328); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7328 LDA $AC
    let t = m.w(0xAC);
    a = t; n = t;
    // 732A AND #$C0
    let t = 0xC0;
    a &= t; n = a;
    // 732C CMP #$40
    let t = 0x40;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 732E BEQ $7324
    if n & 0xFF == 0 { return u7324(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 7330 JSR $7314
    m.push(0x73); m.push(0x32);
    return u7314(m, left - 15, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u7333(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x7333); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7333 BNE $7324
    if n & 0xFF != 0 { return u7324(m, left - 3, a, x, y, f); }
    // 7335 LDX #$13
    let t = 0x13;
    x = t; n = t;
    // 7337 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 7339 BMI $7324
    if n & N != 0 { return u7324(m, left - 11, a, x, y, n | f & !NZ); }
    // 733B LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 733D STA $04
    m.set_w(0x04, a);
    return u733f(m, left - 17, a, x, y, n | f & !NZ);
}

/// Item_TryTake
pub(super) fn u733f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x733F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 733F LDA $03A8,X
    let t = m.w(x + 0x03A8); left -= (x + 0xA8 >> 8) as i32;
    a = t; n = t;
    // 7342 CMP #$F0
    let t = 0xF0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7344 BCS $73B8
    if c != 0 { return u73b8(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 7346 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 7348 CLC
    c = 0;
    // 7349 ADC #$03
    let t = 0x03;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 734B SEC
    c = 1;
    // 734C SBC $84,X
    let t = m.w(x + 0x84 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 734E JSR $701F
    m.push(0x73); m.push(0x50);
    return u701f(m, left - 27, a, x, y, n | c << 16 | v);
}

pub(super) fn u7351(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x7351); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7351 CMP #$09
    let t = 0x09;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7353 BCS $73B8
    if c != 0 { return u73b8(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 7355 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 7357 SEC
    c = 1;
    // 7358 SBC $70,X
    let t = m.w(x + 0x70 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 735A JSR $701F
    m.push(0x73); m.push(0x5C);
    return u701f(m, left - 19, a, x, y, n | c << 16 | v);
}

pub(super) fn u735d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x735D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 735D CMP #$09
    let t = 0x09;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 735F BCS $73B8
    if c != 0 { return u73b8(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 7361 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 7363 STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // 7365 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 7367 CPX #$13
    let t = 0x13;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 7369 BNE $736E
    if n & 0xFF != 0 { return u736e(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // 736B JSR $730C
    m.push(0x73); m.push(0x6D);
    return u730c(m, left - 24, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u736e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x736E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 736E LDA $04
    let t = m.w(0x04);
    a = t; n = t;
    return u7370(m, left - 3, a, x, y, n | f & !NZ);
}

/// Item_Take
pub(super) fn u7370(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x7370); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7370 LDX #$08
    let t = 0x08;
    x = t; n = t;
    // 7372 STX $0602
    m.set_w(0x602, x);
    // 7375 CMP #$0E
    let t = 0x0E;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7377 BNE $737E
    if n & 0xFF != 0 { return u737e(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 7379 LDX #$02
    let t = 0x02;
    x = t; n = t;
    // 737B STX $0602
    m.set_w(0x602, x);
    return u737e(m, left - 16, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u737e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x737E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 737E LDX $12
    let t = m.w(0x12);
    x = t; n = t;
    // 7380 CPX #$05
    let t = 0x05;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 7382 BEQ $7391
    if n & 0xFF == 0 { return u7391(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 7384 LDX #$80
    let t = 0x80;
    x = t; n = t;
    // 7386 STX $0506
    m.set_w(0x506, x);
    // 7389 LDX #$08
    let t = 0x08;
    x = t; n = t;
    // 738B STX $0600
    m.set_w(0x600, x);
    // 738E STA $0505
    m.set_w(0x505, a);
    return u7391(m, left - 23, a, x, y, n | c << 16 | f & V);
}

/// Item_Take@SkipLift
pub(super) fn u7391(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 49 { return out(m, left, a, x, y, f, 0x7391); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7391 TAX
    x = a; n = x;
    // 7392 LDA $72A4,X
    let t = m.s(x + 0x12A4); left -= (x + 0xA4 >> 8) as i32;
    a = t; n = t;
    // 7395 TAY
    y = a; n = y;
    // 7396 LDA $72C8,X
    let t = m.s(x + 0x12C8); left -= (x + 0xC8 >> 8) as i32;
    a = t; n = t;
    // 7399 PHA
    m.push(a);
    // 739A AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 739C STA $0A
    m.set_w(0x0A, a);
    // 739E PLA
    a = m.pull(); n = a;
    // 739F AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 73A1 BNE $73C2
    if n & 0xFF != 0 { return u73c2(m, left - 29, a, x, y, n | f & !NZ); }
    // 73A3 CPY #$11
    let t = 0x11;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 73A5 BEQ $7419
    if n & 0xFF == 0 { return u7419(m, left - 34, a, x, y, n | c << 16 | f & V); }
    // 73A7 CPY #$10
    let t = 0x10;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 73A9 BEQ $7419
    if n & 0xFF == 0 { return u7419(m, left - 38, a, x, y, n | c << 16 | f & V); }
    // 73AB CPY #$1A
    let t = 0x1A;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 73AD BEQ $7419
    if n & 0xFF == 0 { return u7419(m, left - 42, a, x, y, n | c << 16 | f & V); }
    // 73AF CPY #$1B
    let t = 0x1B;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 73B1 BEQ $7419
    if n & 0xFF == 0 { return u7419(m, left - 46, a, x, y, n | c << 16 | f & V); }
    // 73B3 LDA $0A
    let t = m.w(0x0A);
    a = t; n = t;
    return u73b5(m, left - 47, a, x, y, n | c << 16 | f & V);
}

/// Item_Take_SetValue
pub(super) fn u73b5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x73B5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 73B5 STA $0657,Y
    m.set_w(y + 0x0657, a);
    return u73b8(m, left - 5, a, x, y, f);
}

/// Item_Take_Return
pub(super) fn u73b8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x73B8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 73B8 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x73B8) }; return to(m, left - 6, a, x, y, f, t);
}

/// Item_Take5Rupees
pub(super) fn u73b9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x73B9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 73B9 LDY #$04
    let t = 0x04;
    y = t; n = t;
    return u73bb(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn u73bb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x73BB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 73BB JSR $74A3
    m.push(0x73); m.push(0xBD);
    return u74a3(m, left - 6, a, x, y, f);
}

pub(super) fn u73be(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x73BE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 73BE DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 73BF BPL $73BB
    if n & N == 0 { return u73bb(m, left - 5, a, x, y, n | f & !NZ); }
    // 73C1 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, n | f & !NZ, 0x73C1) }; return to(m, left - 10, a, x, y, n | f & !NZ, t);
}

/// Item_Take_CheckClass1
pub(super) fn u73c2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0x73C2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 73C2 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 73C4 BNE $7413
    if n & 0xFF != 0 { return u7413(m, left - 6, a, x, y, n | c << 16 | f & V); }
    // 73C6 CPY #$18
    let t = 0x18;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 73C8 BEQ $7404
    if n & 0xFF == 0 { return u7404(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 73CA CPY #$1C
    let t = 0x1C;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 73CC BEQ $73B9
    if n & 0xFF == 0 { return u73b9(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 73CE CPY #$16
    let t = 0x16;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 73D0 BEQ $7410
    if n & 0xFF == 0 { return u7410(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // 73D2 CPY #$19
    let t = 0x19;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 73D4 BEQ $744B
    if n & 0xFF == 0 { return u744b(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // 73D6 CPY #$17
    let t = 0x17;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 73D8 BNE $73DD
    if n & 0xFF != 0 { return u73dd(m, left - 25, a, x, y, n | c << 16 | f & V); }
    // 73DA JSR $74AC
    m.push(0x73); m.push(0xDC);
    return u74ac(m, left - 30, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u73dd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x73DD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 73DD CPY #$14
    let t = 0x14;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 73DF BEQ $744E
    if n & 0xFF == 0 { return u744e(m, left - 6, a, x, y, n | c << 16 | f & V); }
    // 73E1 LDA $0A
    let t = m.w(0x0A);
    a = t; n = t;
    // 73E3 CLC
    c = 0;
    // 73E4 ADC $0657,Y
    let t = m.w(y + 0x0657); left -= (y + 0x57 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 73E7 BCC $73EB
    if c == 0 { return u73eb(m, left - 16, a, x, y, n | c << 16 | v); }
    return u73e9(m, left - 15, a, x, y, n | c << 16 | v);
}

/// Item_Take_CheckClass1@SetItemValueFF
pub(super) fn u73e9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x73E9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 73E9 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    return u73eb(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn u73eb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x73EB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 73EB CPY #$07
    let t = 0x07;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 73ED BNE $73F5
    if n & 0xFF != 0 { return u73f5(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 73EF CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 73F1 BCC $73F5
    if c == 0 { return u73f5(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 73F3 LDA #$02
    let t = 0x02;
    a = t; n = t;
    return u73f5(m, left - 10, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u73f5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x73F5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 73F5 CPY #$01
    let t = 0x01;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 73F7 BNE $7401
    if n & 0xFF != 0 { return u7401(m, left - 6, a, x, y, n | c << 16 | f & V); }
    // 73F9 CMP $067C
    let t = m.w(0x67C);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 73FC BCC $7401
    if c == 0 { return u7401(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 73FE LDA $067C
    let t = m.w(0x67C);
    a = t; n = t;
    return u7401(m, left - 14, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u7401(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x7401); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7401 JMP $73B5
    return u73b5(m, left - 3, a, x, y, f);
}

/// Item_Take_CheckClass1@TakeHeartContainer
pub(super) fn u7404(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x7404); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7404 LDA $0657,Y
    let t = m.w(y + 0x0657); left -= (y + 0x57 >> 8) as i32;
    a = t; n = t;
    // 7407 CMP #$F0
    let t = 0xF0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7409 BCS $73B8
    if c != 0 { return u73b8(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 740B ADC #$11
    let t = 0x11;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 740D JMP $73B5
    return u73b5(m, left - 13, a, x, y, n | c << 16 | v);
}

/// Item_Take_CheckClass1@TakeRupee
pub(super) fn u7410(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x7410); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7410 JMP $74A3
    return u74a3(m, left - 3, a, x, y, f);
}

/// Item_Take_CheckClass1@CheckClass2
pub(super) fn u7413(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x7413); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7413 CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7415 BNE $73E9
    if n & 0xFF != 0 { return u73e9(m, left - 6, a, x, y, n | c << 16 | f & V); }
    // 7417 BEQ $7484
    if n & 0xFF == 0 { return u7484(m, left - 7, a, x, y, n | c << 16 | f & V); }
    return u7419(m, left - 6, a, x, y, n | c << 16 | f & V);
}

/// Item_TakeClass0PerLevel
pub(super) fn u7419(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x7419); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7419 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // 741B BEQ $744A
    if n & 0xFF == 0 { return u744a(m, left - 6, a, x, y, n | f & !NZ); }
    // 741D CPY #$1B
    let t = 0x1B;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 741F BEQ $747C
    if n & 0xFF == 0 { return u747c(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 7421 CPY #$11
    let t = 0x11;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 7423 BNE $742A
    if n & 0xFF != 0 { return u742a(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // 7425 LDX #$01
    let t = 0x01;
    x = t; n = t;
    // 7427 STX $04E5
    m.set_w(0x4E5, x);
    return u742a(m, left - 19, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u742a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x742A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 742A SEC
    c = 1;
    // 742B SBC #$01
    let t = 0x01;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 742D CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 742F BCC $7433
    if c == 0 { return u7433(m, left - 9, a, x, y, n | c << 16 | v); }
    // 7431 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 7432 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return u7433(m, left - 12, a, x, y, n | c << 16 | v);
}

pub(super) fn u7433(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0x7433); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7433 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // 7435 TAX
    x = a; n = x;
    // 7436 LDA $0657,Y
    let t = m.w(y + 0x0657); left -= (y + 0x57 >> 8) as i32;
    a = t; n = t;
    // 7439 ORA $E6BE,X
    let t = m.p(x + 0x1E6BE); left -= (x + 0xBE >> 8) as i32;
    a |= t; n = a;
    // 743C STA $0657,Y
    m.set_w(y + 0x0657, a);
    // 743F CPY #$1A
    let t = 0x1A;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 7441 BNE $744A
    if n & 0xFF != 0 { return u744a(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // 7443 JSR $EBA3
    m.push(0x74); m.push(0x45);
    return bank7::ueba3(m, left - 27, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u7446(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x7446); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7446 LDA #$12
    let t = 0x12;
    a = t; n = t;
    // 7448 STA $12
    m.set_w(0x12, a);
    return u744a(m, left - 5, a, x, y, n | f & !NZ);
}

/// Item_TakeClass0PerLevel@Exit
pub(super) fn u744a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x744A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 744A RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x744A) }; return to(m, left - 6, a, x, y, f, t);
}

/// Item_TakeHearts
pub(super) fn u744b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x744B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 744B JSR $74AC
    m.push(0x74); m.push(0x4D);
    return u74ac(m, left - 6, a, x, y, f);
}

/// Item_TakeHeartsNoSound
pub(super) fn u744e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x744E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 744E LDA $0A
    let t = m.w(0x0A);
    a = t; n = t;
    // 7450 STA $01
    m.set_w(0x01, a);
    return u7452(m, left - 6, a, x, y, n | f & !NZ);
}

/// Item_TakeHeartsNoSound@CompareHearts
pub(super) fn u7452(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7452); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7452 JSR $746C
    m.push(0x74); m.push(0x54);
    return u746c(m, left - 6, a, x, y, f);
}

pub(super) fn u7455(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x7455); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7455 BNE $745E
    if n & 0xFF != 0 { return u745e(m, left - 3, a, x, y, f); }
    // 7457 LDX $0670
    let t = m.w(0x670);
    x = t; n = t;
    // 745A INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 745B BNE $7466
    if n & 0xFF != 0 { return u7466(m, left - 11, a, x, y, n | f & !NZ); }
    // 745D RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | f & !NZ, 0x745D) }; return to(m, left - 16, a, x, y, n | f & !NZ, t);
}

/// Item_TakeHeartsNoSound@AddWholeHeart
pub(super) fn u745e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x745E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 745E INC $066F
    let i = 0x66F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 7461 DEC $01
    let i = 0x01; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 7463 BPL $7452
    if n & N == 0 { return u7452(m, left - 14, a, x, y, n | f & !NZ); }
    // 7465 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 13, a, x, y, n | f & !NZ, 0x7465) }; return to(m, left - 19, a, x, y, n | f & !NZ, t);
}

/// Item_TakeHeartsNoSound@FillHeartPartial
pub(super) fn u7466(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x7466); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7466 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 7468 STA $0670
    m.set_w(0x670, a);
    // 746B RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | f & !NZ, 0x746B) }; return to(m, left - 12, a, x, y, n | f & !NZ, t);
}

/// Inv_CompareHeartsToContainers
pub(super) fn u746c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0x746C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 746C LDA $066F
    let t = m.w(0x66F);
    a = t; n = t;
    // 746F PHA
    m.push(a);
    // 7470 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 7472 STA $00
    m.set_w(0x00, a);
    // 7474 PLA
    a = m.pull(); n = a;
    // 7475 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 7476 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 7477 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 7478 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 7479 CMP $00
    let t = m.w(0x00);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 747B RTS
    let Some(t) = m.pull_return() else { return out(m, left - 27, a, x, y, n | c << 16 | f & V, 0x747B) }; return to(m, left - 33, a, x, y, n | c << 16 | f & V, t);
}

/// Item_Take_GoPowerTriforce
pub(super) fn u747c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x747C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 747C LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 747E JSR $BFAC
    m.push(0x74); m.push(0x80);
    return to(m, left - 8, a, x, y, n | f & !NZ, 0xBFAC);
}

pub(super) fn u7481(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x7481); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7481 JMP $A1B1
    return to(m, left - 3, a, x, y, f, 0xA1B1);
}

/// Item_TakeClass2Grade
pub(super) fn u7484(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 44 { return out(m, left, a, x, y, f, 0x7484); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7484 LDA $0A
    let t = m.w(0x0A);
    a = t; n = t;
    // 7486 CMP $0657,Y
    let t = m.w(y + 0x0657); left -= (y + 0x57 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7489 BCC $74AB
    if c == 0 { return u74ab(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 748B STA $0657,Y
    m.set_w(y + 0x0657, a);
    // 748E CPY #$0B
    let t = 0x0B;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 7490 BNE $74AB
    if n & 0xFF != 0 { return u74ab(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // 7492 LDX $16
    let t = m.w(0x16);
    x = t; n = t;
    // 7494 LDY $0662
    let t = m.w(0x662);
    y = t; n = t;
    // 7497 LDA $7325,Y
    let t = m.s(y + 0x1325); left -= (y + 0x25 >> 8) as i32;
    a = t; n = t;
    // 749A LDY $EA0E,X
    let t = m.p(x + 0x1EA0E); left -= (x + 0x0E >> 8) as i32;
    y = t; n = t;
    // 749D STA $6804,Y
    m.set_s(y + 0x0804, a);
    // 74A0 JMP $EA2B
    return bank7::uea2b(m, left - 41, a, x, y, n | c << 16 | f & V);
}

/// Item_TakeOneRupee
pub(super) fn u74a3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x74A3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 74A3 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 74A5 STA $0602
    m.set_w(0x602, a);
    // 74A8 INC $067D
    let i = 0x67D; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u74ab(m, left - 12, a, x, y, n | f & !NZ);
}

/// Item_TakeOneRupee_Return
pub(super) fn u74ab(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x74AB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 74AB RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x74AB) }; return to(m, left - 6, a, x, y, f, t);
}

/// Sfx_PlayKeyTakenTune
pub(super) fn u74ac(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x74AC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 74AC LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 74AE STA $0602
    m.set_w(0x602, a);
    // 74B1 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 74B3 STA $0604
    m.set_w(0x604, a);
    // 74B6 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 12, a, x, y, n | f & !NZ, 0x74B6) }; return to(m, left - 18, a, x, y, n | f & !NZ, t);
}

/// Palette_AnimateFade
pub(super) fn u74b7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x74B7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 74B7 LDA $34
    let t = m.w(0x34);
    a = t; n = t;
    // 74B9 BNE $7506
    if n & 0xFF != 0 { return u7506(m, left - 7, a, x, y, n | f & !NZ); }
    // 74BB LDA $051C
    let t = m.w(0x51C);
    a = t; n = t;
    // 74BE BPL $74C2
    if n & N == 0 { return u74c2(m, left - 12, a, x, y, n | f & !NZ); }
    // 74C0 EOR #$83
    let t = 0x83;
    a ^= t; n = a;
    return u74c2(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn u74c2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 50 { return out(m, left, a, x, y, f, 0x74C2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 74C2 STA $00
    m.set_w(0x00, a);
    // 74C4 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 74C5 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 74C6 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 74C7 CLC
    c = 0;
    // 74C8 ADC $00
    let t = m.w(0x00);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 74CA AND #$FC
    let t = 0xFC;
    a &= t; n = a;
    // 74CC TAY
    y = a; n = y;
    // 74CD LDX $0301
    let t = m.w(0x301);
    x = t; n = t;
    // 74D0 LDA #$3F
    let t = 0x3F;
    a = t; n = t;
    // 74D2 STA $0302,X
    m.set_w(x + 0x0302, a);
    // 74D5 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 74D6 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 74D8 STA $0302,X
    m.set_w(x + 0x0302, a);
    // 74DB INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 74DC STA $0302,X
    m.set_w(x + 0x0302, a);
    // 74DF STA $00
    m.set_w(0x00, a);
    // 74E1 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    return u74e2(m, left - 50, a, x, y, n | c << 16 | v);
}

/// Palette_AnimateFade@CopyPalette
pub(super) fn u74e2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 53 { return out(m, left, a, x, y, f, 0x74E2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 74E2 LDA $6BFA,Y
    let t = m.s(y + 0x0BFA); left -= (y + 0xFA >> 8) as i32;
    a = t; n = t;
    // 74E5 STA $0302,X
    m.set_w(x + 0x0302, a);
    // 74E8 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 74E9 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 74EA DEC $00
    let i = 0x00; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 74EC BNE $74E2
    if n & 0xFF != 0 { return u74e2(m, left - 21, a, x, y, n | f & !NZ); }
    // 74EE LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 74F0 STA $0302,X
    m.set_w(x + 0x0302, a);
    // 74F3 STX $0301
    m.set_w(0x301, x);
    // 74F6 INC $051C
    let i = 0x51C; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 74F9 LDA $051C
    let t = m.w(0x51C);
    a = t; n = t;
    // 74FC AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 74FE CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7500 BEQ $7507
    if n & 0xFF == 0 { return u7507(m, left - 48, a, x, y, n | c << 16 | f & V); }
    // 7502 LDA #$0A
    let t = 0x0A;
    a = t; n = t;
    // 7504 STA $34
    m.set_w(0x34, a);
    return u7506(m, left - 52, a, x, y, n | c << 16 | f & V);
}

/// Palette_AnimateFade@Exit
pub(super) fn u7506(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7506); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7506 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x7506) }; return to(m, left - 6, a, x, y, f, t);
}

/// Palette_AnimateFade@ReturnDone
pub(super) fn u7507(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x7507); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7507 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 7509 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 2, a, x, y, n | f & !NZ, 0x7509) }; return to(m, left - 8, a, x, y, n | f & !NZ, t);
}

/// Sprite_WriteBlankPrioritySprites
pub(super) fn u7512(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x7512); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7512 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 7514 LDX #$00
    let t = 0x00;
    x = t; n = t;
    return u7516(m, left - 4, a, x, y, n | f & !NZ);
}

/// Sprite_WriteBlankPrioritySprites@Loop
pub(super) fn u7516(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0x7516); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7516 LDA $750A,X
    let t = m.s(x + 0x150A); left -= (x + 0x0A >> 8) as i32;
    a = t; n = t;
    // 7519 STA $0200,Y
    m.set_w(y + 0x0200, a);
    // 751C INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 751D TXA
    a = x; n = a;
    // 751E AND #$07
    let t = 0x07;
    a &= t; n = a;
    // 7520 TAX
    x = a; n = x;
    // 7521 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 7522 CPY #$40
    let t = 0x40;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 7524 BNE $7516
    if n & 0xFF != 0 { return u7516(m, left - 24, a, x, y, n | c << 16 | f & V); }
    // 7526 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 23, a, x, y, n | c << 16 | f & V, 0x7526) }; return to(m, left - 29, a, x, y, n | c << 16 | f & V, t);
}

/// Maze_CheckStep
pub(super) fn u752f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x752F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 752F LDX $052F
    let t = m.w(0x52F);
    x = t; n = t;
    // 7532 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 7534 LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // 7536 CPY #$61
    let t = 0x61;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 7538 BNE $7558
    if n & 0xFF != 0 { return u7558(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 753A CMP $7527,X
    let t = m.s(x + 0x1527); left -= (x + 0x27 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 753D BNE $754F
    if n & 0xFF != 0 { return u754f(m, left - 21, a, x, y, n | c << 16 | f & V); }
    // 753F CPX #$03
    let t = 0x03;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 7541 BEQ $756A
    if n & 0xFF == 0 { return u756a(m, left - 25, a, x, y, n | c << 16 | f & V); }
    return u7543(m, left - 24, a, x, y, n | c << 16 | f & V);
}

/// Maze_CheckStep@AdvanceMaze
pub(super) fn u7543(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7543); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7543 INC $052F
    let i = 0x52F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u7546(m, left - 6, a, x, y, n | f & !NZ);
}

/// Maze_CheckStep@SetNextRoom
pub(super) fn u7546(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x7546); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7546 STY $EC
    m.set_w(0xEC, y);
    return u7548(m, left - 3, a, x, y, f);
}

/// Maze_CheckStep@Exit
pub(super) fn u7548(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7548); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7548 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x7548) }; return to(m, left - 6, a, x, y, f, t);
}

/// Maze_CheckStep@ResetMazeStep
pub(super) fn u7549(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x7549); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7549 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 754B STA $052F
    m.set_w(0x52F, a);
    // 754E RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | f & !NZ, 0x754E) }; return to(m, left - 12, a, x, y, n | f & !NZ, t);
}

/// Maze_CheckStep@Mismatch
pub(super) fn u754f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x754F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 754F CMP #$01
    let t = 0x01;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7551 BEQ $7548
    if n & 0xFF == 0 { return u7548(m, left - 5, a, x, y, n | c << 16 | f & V); }
    return u7553(m, left - 4, a, x, y, n | c << 16 | f & V);
}

/// Maze_CheckStep@Reset
pub(super) fn u7553(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7553); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7553 JSR $7549
    m.push(0x75); m.push(0x55);
    return u7549(m, left - 6, a, x, y, f);
}

pub(super) fn u7556(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x7556); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7556 BEQ $7546
    if n & 0xFF == 0 { return u7546(m, left - 3, a, x, y, f); }
    return u7558(m, left - 2, a, x, y, f);
}

/// Maze_CheckStep@CheckMountainMaze
pub(super) fn u7558(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x7558); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7558 CPY #$1B
    let t = 0x1B;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 755A BNE $7549
    if n & 0xFF != 0 { return u7549(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 755C CMP $752B,X
    let t = m.s(x + 0x152B); left -= (x + 0x2B >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 755F BEQ $7566
    if n & 0xFF == 0 { return u7566(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 7561 CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7563 BNE $7553
    if n & 0xFF != 0 { return u7553(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 7565 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 14, a, x, y, n | c << 16 | f & V, 0x7565) }; return to(m, left - 20, a, x, y, n | c << 16 | f & V, t);
}

/// Maze_CheckStep@Match
pub(super) fn u7566(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x7566); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7566 CPX #$03
    let t = 0x03;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 7568 BNE $7543
    if n & 0xFF != 0 { return u7543(m, left - 5, a, x, y, n | c << 16 | f & V); }
    return u756a(m, left - 4, a, x, y, n | c << 16 | f & V);
}

/// Maze_CheckStep@PlaySecretTune
pub(super) fn u756a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x756A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 756A LDA #$04
    let t = 0x04;
    a = t; n = t;
    // 756C STA $0602
    m.set_w(0x602, a);
    // 756F RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | f & !NZ, 0x756F) }; return to(m, left - 12, a, x, y, n | f & !NZ, t);
}

/// Ppu_MapScreenPosToAddr
pub(super) fn u7570(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 48 { return out(m, left, a, x, y, f, 0x7570); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7570 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 7572 STA $00
    m.set_w(0x00, a);
    // 7574 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 7576 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 7577 ROL $00
    let i = 0x00; let t = m.w(i); let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; m.set_w(i, t); n = t;
    // 7579 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 757A ROL $00
    let i = 0x00; let t = m.w(i); let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; m.set_w(i, t); n = t;
    // 757C AND #$E0
    let t = 0xE0;
    a &= t; n = a;
    // 757E STA $01
    m.set_w(0x01, a);
    // 7580 LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // 7582 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 7583 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 7584 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 7585 ORA $01
    let t = m.w(0x01);
    a |= t; n = a;
    // 7587 STA $01
    m.set_w(0x01, a);
    // 7589 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 42, a, x, y, n | c << 16 | f & V, 0x7589) }; return to(m, left - 48, a, x, y, n | c << 16 | f & V, t);
}

/// Anim_AnimateAndDrawObjectWalking
pub(super) fn u77d4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x77D4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 77D4 JSR $FA4F
    m.push(0x77); m.push(0xD6);
    return bank7::ufa4f(m, left - 6, a, x, y, f);
}

pub(super) fn u77d7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x77D7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 77D7 TYA
    a = y; n = a;
    // 77D8 JMP $77DF
    return u77df(m, left - 5, a, x, y, n | f & !NZ);
}

/// Anim_DrawObjectMirrored
pub(super) fn u77db(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x77DB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 77DB LDY #$01
    let t = 0x01;
    y = t; n = t;
    // 77DD BNE $77E1
    if n & 0xFF != 0 { return u77e1(m, left - 5, a, x, y, n | f & !NZ); }
    return u77df(m, left - 4, a, x, y, n | f & !NZ);
}

/// Anim_DrawObjectNotMirrored
pub(super) fn u77df(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x77DF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 77DF LDY #$00
    let t = 0x00;
    y = t; n = t;
    return u77e1(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn u77e1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x77E1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 77E1 STY $0C
    m.set_w(0x0C, y);
    // 77E3 LDY $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    y = t; n = t;
    return u77e6(m, left - 7, a, x, y, n | f & !NZ);
}

/// Anim_DrawObjectWithType
pub(super) fn u77e6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x77E6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 77E6 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return u77e7(m, left - 2, a, x, y, n | f & !NZ);
}

/// Anim_DrawObjectWithAnim
pub(super) fn u77e7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 39 { return out(m, left, a, x, y, f, 0x77E7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 77E7 STA $0D
    m.set_w(0x0D, a);
    // 77E9 STY $0E
    m.set_w(0x0E, y);
    // 77EB STX $08
    m.set_w(0x08, x);
    // 77ED LDY $0341
    let t = m.w(0x341);
    y = t; n = t;
    // 77F0 LDA $77AB,Y
    let t = m.s(y + 0x17AB); left -= (y + 0xAB >> 8) as i32;
    a = t; n = t;
    // 77F3 STA $0343
    m.set_w(0x343, a);
    // 77F6 LDA $77AC,Y
    let t = m.s(y + 0x17AC); left -= (y + 0xAC >> 8) as i32;
    a = t; n = t;
    // 77F9 CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 77FB BNE $7804
    if n & 0xFF != 0 { return u7804(m, left - 31, a, x, y, n | c << 16 | f & V); }
    // 77FD LDA #$48
    let t = 0x48;
    a = t; n = t;
    // 77FF STA $0343
    m.set_w(0x343, a);
    // 7802 LDA #$4C
    let t = 0x4C;
    a = t; n = t;
    return u7804(m, left - 37, a, x, y, n | c << 16 | f & V);
}

/// Anim_DrawObjectWithAnimAndSpecificSprites
pub(super) fn u7804(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 71 { return out(m, left, a, x, y, f, 0x7804); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7804 STA $0344
    m.set_w(0x344, a);
    // 7807 LDY $0E
    let t = m.w(0x0E);
    y = t; n = t;
    // 7809 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 780B STA $07
    m.set_w(0x07, a);
    // 780D LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 780F STA $0A
    m.set_w(0x0A, a);
    // 7811 LDA $7594,Y
    let t = m.s(y + 0x1594); left -= (y + 0x94 >> 8) as i32;
    a = t; n = t;
    // 7814 CLC
    c = 0;
    // 7815 ADC $0D
    let t = m.w(0x0D);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7817 TAY
    y = a; n = y;
    // 7818 LDA $7613,Y
    let t = m.s(y + 0x1613); left -= (y + 0x13 >> 8) as i32;
    a = t; n = t;
    // 781B STA $02
    m.set_w(0x02, a);
    // 781D CLC
    c = 0;
    // 781E ADC #$02
    let t = 0x02;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7820 STA $03
    m.set_w(0x03, a);
    // 7822 CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 7824 BEQ $7838
    if n & 0xFF == 0 { return u7838(m, left - 47, a, x, y, n | c << 16 | v); }
    // 7826 CPX #$0D
    let t = 0x0D;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 7828 BCS $7838
    if c != 0 { return u7838(m, left - 51, a, x, y, n | c << 16 | v); }
    // 782A LDA $04BF,X
    let t = m.w(x + 0x04BF); left -= (x + 0xBF >> 8) as i32;
    a = t; n = t;
    // 782D AND #$02
    let t = 0x02;
    a &= t; n = a;
    // 782F BNE $7849
    if n & 0xFF != 0 { return u7849(m, left - 59, a, x, y, n | c << 16 | v); }
    // 7831 LDA $04BF,X
    let t = m.w(x + 0x04BF); left -= (x + 0xBF >> 8) as i32;
    a = t; n = t;
    // 7834 AND #$08
    let t = 0x08;
    a &= t; n = a;
    // 7836 BNE $783E
    if n & 0xFF != 0 { return u783e(m, left - 67, a, x, y, n | c << 16 | v); }
    return u7838(m, left - 66, a, x, y, n | c << 16 | v);
}

/// Anim_DrawObjectWithAnimAndSpecificSprites@UseTableAttr
pub(super) fn u7838(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x7838); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7838 LDA $76DF,Y
    let t = m.s(y + 0x16DF); left -= (y + 0xDF >> 8) as i32;
    a = t; n = t;
    // 783B JSR $7988
    m.push(0x78); m.push(0x3D);
    return u7988(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn u783e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x783E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 783E CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 7840 BEQ $784E
    if n & 0xFF == 0 { return u784e(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 7842 LDY $0C
    let t = m.w(0x0C);
    y = t; n = t;
    // 7844 BEQ $784E
    if n & 0xFF == 0 { return u784e(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 7846 JMP $7979
    return u7979(m, left - 12, a, x, y, n | c << 16 | f & V);
}

/// Anim_DrawObjectWithAnimAndSpecificSprites@DrawHalfWidth
pub(super) fn u7849(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x7849); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7849 DEC $07
    let i = 0x07; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 784B JMP $7868
    return u7868(m, left - 8, a, x, y, n | f & !NZ);
}

/// Anim_WriteHorizontallyFlippableSpritePair
pub(super) fn u784e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 40 { return out(m, left, a, x, y, f, 0x784E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 784E LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // 7850 BEQ $7868
    if n & 0xFF == 0 { return u7868(m, left - 6, a, x, y, n | f & !NZ); }
    // 7852 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 7854 PHA
    m.push(a);
    // 7855 LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // 7857 STA $02
    m.set_w(0x02, a);
    // 7859 PLA
    a = m.pull(); n = a;
    // 785A STA $03
    m.set_w(0x03, a);
    // 785C LDA $04
    let t = m.w(0x04);
    a = t; n = t;
    // 785E EOR #$40
    let t = 0x40;
    a ^= t; n = a;
    // 7860 STA $04
    m.set_w(0x04, a);
    // 7862 LDA $05
    let t = m.w(0x05);
    a = t; n = t;
    // 7864 EOR #$40
    let t = 0x40;
    a ^= t; n = a;
    // 7866 STA $05
    m.set_w(0x05, a);
    return u7868(m, left - 40, a, x, y, n | f & !NZ);
}

/// Anim_WriteSpritePair
pub(super) fn u7868(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x7868); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7868 LDY $04F0,X
    let t = m.w(x + 0x04F0); left -= (x + 0xF0 >> 8) as i32;
    y = t; n = t;
    // 786B BEQ $7885
    if n & 0xFF == 0 { return u7885(m, left - 7, a, x, y, n | f & !NZ); }
    // 786D LDY #$01
    let t = 0x01;
    y = t; n = t;
    return u786f(m, left - 8, a, x, y, n | f & !NZ);
}

/// Anim_WriteSpritePair@LoopSide
pub(super) fn u786f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0x786F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 786F LDA $0004,Y
    let t = m.w(y + 0x0004); left -= (y + 0x04 >> 8) as i32;
    a = t; n = t;
    // 7872 AND #$FC
    let t = 0xFC;
    a &= t; n = a;
    // 7874 STA $0004,Y
    m.set_w(y + 0x0004, a);
    // 7877 LDA $04F0,X
    let t = m.w(x + 0x04F0); left -= (x + 0xF0 >> 8) as i32;
    a = t; n = t;
    // 787A AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 787C ORA $0004,Y
    let t = m.w(y + 0x0004); left -= (y + 0x04 >> 8) as i32;
    a |= t; n = a;
    // 787F STA $0004,Y
    m.set_w(y + 0x0004, a);
    // 7882 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 7883 BPL $786F
    if n & N == 0 { return u786f(m, left - 31, a, x, y, n | f & !NZ); }
    return u7885(m, left - 30, a, x, y, n | f & !NZ);
}

/// Anim_WriteSpritePairNotFlashing
pub(super) fn u7885(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7885); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7885 LDX $0343
    let t = m.w(0x343);
    x = t; n = t;
    // 7888 LDY #$00
    let t = 0x00;
    y = t; n = t;
    return u788a(m, left - 6, a, x, y, n | f & !NZ);
}

/// Anim_WriteSpritePairNotFlashing@LoopSprite
pub(super) fn u788a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 59 { return out(m, left, a, x, y, f, 0x788A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 788A LDA $0002,Y
    let t = m.w(y + 0x0002); left -= (y + 0x02 >> 8) as i32;
    a = t; n = t;
    // 788D STA $0201,X
    m.set_w(x + 0x0201, a);
    // 7890 LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // 7892 STA $0200,X
    m.set_w(x + 0x0200, a);
    // 7895 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 7897 STA $0203,X
    m.set_w(x + 0x0203, a);
    // 789A CLC
    c = 0;
    // 789B ADC $0A
    let t = m.w(0x0A);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 789D STA $00
    m.set_w(0x00, a);
    // 789F LDA $0004,Y
    let t = m.w(y + 0x0004); left -= (y + 0x04 >> 8) as i32;
    a = t; n = t;
    // 78A2 STA $0202,X
    m.set_w(x + 0x0202, a);
    // 78A5 LDX $0344
    let t = m.w(0x344);
    x = t; n = t;
    // 78A8 LDA $08
    let t = m.w(0x08);
    a = t; n = t;
    // 78AA BEQ $78AF
    if n & 0xFF == 0 { return u78af(m, left - 52, a, x, y, n | c << 16 | v); }
    // 78AC JSR $6E36
    m.push(0x78); m.push(0xAE);
    return u6e36(m, left - 57, a, x, y, n | c << 16 | v);
}

pub(super) fn u78af(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x78AF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 78AF INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 78B0 DEC $07
    let i = 0x07; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 78B2 BPL $788A
    if n & N == 0 { return u788a(m, left - 10, a, x, y, n | f & !NZ); }
    // 78B4 LDX $08
    let t = m.w(0x08);
    x = t; n = t;
    // 78B6 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 12, a, x, y, n | f & !NZ, 0x78B6) }; return to(m, left - 18, a, x, y, n | f & !NZ, t);
}

/// Anim_WriteStaticItemSpritesWithAttributes
pub(super) fn u790c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x790C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 790C JSR $7988
    m.push(0x79); m.push(0x0E);
    return u7988(m, left - 6, a, x, y, f);
}

pub(super) fn u790f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x790F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 790F LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 7911 STA $0F
    m.set_w(0x0F, a);
    // 7913 STA $0C
    m.set_w(0x0C, a);
    return u7915(m, left - 8, a, x, y, n | f & !NZ);
}

/// Anim_WriteItemSprites
pub(super) fn u7915(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0x7915); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7915 TYA
    a = y; n = a;
    // 7916 PHA
    m.push(a);
    // 7917 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 7919 STA $52
    m.set_w(0x52, a);
    // 791B LDY $0341
    let t = m.w(0x341);
    y = t; n = t;
    // 791E LDA $77AB,Y
    let t = m.s(y + 0x17AB); left -= (y + 0xAB >> 8) as i32;
    a = t; n = t;
    // 7921 STA $0343
    m.set_w(0x343, a);
    // 7924 LDA $77AC,Y
    let t = m.s(y + 0x17AC); left -= (y + 0xAC >> 8) as i32;
    a = t; n = t;
    // 7927 STA $0344
    m.set_w(0x344, a);
    // 792A PLA
    a = m.pull(); n = a;
    // 792B TAY
    y = a; n = y;
    return u792c(m, left - 36, a, x, y, n | f & !NZ);
}

/// Anim_WriteSpecificItemSprites
pub(super) fn u792c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 56 { return out(m, left, a, x, y, f, 0x792C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 792C STX $08
    m.set_w(0x08, x);
    // 792E LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 7930 STA $07
    m.set_w(0x07, a);
    // 7932 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 7934 STA $0A
    m.set_w(0x0A, a);
    // 7936 LDA $78B7,Y
    let t = m.s(y + 0x18B7); left -= (y + 0xB7 >> 8) as i32;
    a = t; n = t;
    // 7939 CLC
    c = 0;
    // 793A ADC $0C
    let t = m.w(0x0C);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 793C TAY
    y = a; n = y;
    // 793D LDA $78DC,Y
    let t = m.s(y + 0x18DC); left -= (y + 0xDC >> 8) as i32;
    a = t; n = t;
    // 7940 STA $02
    m.set_w(0x02, a);
    // 7942 CLC
    c = 0;
    // 7943 ADC #$02
    let t = 0x02;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7945 STA $03
    m.set_w(0x03, a);
    // 7947 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 7949 CMP #$F3
    let t = 0xF3;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 794B BEQ $7955
    if n & 0xFF == 0 { return u7955(m, left - 46, a, x, y, n | c << 16 | v); }
    // 794D CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 794F BCC $796A
    if c == 0 { return u796a(m, left - 50, a, x, y, n | c << 16 | v); }
    // 7951 CMP #$62
    let t = 0x62;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7953 BCS $796A
    if c != 0 { return u796a(m, left - 54, a, x, y, n | c << 16 | v); }
    return u7955(m, left - 53, a, x, y, n | c << 16 | v);
}

/// Anim_WriteSpecificItemSprites@Narrow
pub(super) fn u7955(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x7955); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7955 LDA $0504
    let t = m.w(0x504);
    a = t; n = t;
    // 7958 BNE $7961
    if n & 0xFF != 0 { return u7961(m, left - 7, a, x, y, n | f & !NZ); }
    // 795A LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 795C CLC
    c = 0;
    // 795D ADC #$04
    let t = 0x04;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 795F STA $00
    m.set_w(0x00, a);
    return u7961(m, left - 16, a, x, y, n | c << 16 | v);
}

pub(super) fn u7961(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x7961); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7961 INC $52
    let i = 0x52; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 7963 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 7965 STA $07
    m.set_w(0x07, a);
    // 7967 JMP $7868
    return u7868(m, left - 13, a, x, y, n | f & !NZ);
}

/// Anim_WriteSpecificItemSprites@Wide
pub(super) fn u796a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x796A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 796A CMP #$6C
    let t = 0x6C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 796C BCC $7975
    if c == 0 { return u7975(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 796E CMP #$7C
    let t = 0x7C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7970 BCC $7979
    if c == 0 { return u7979(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 7972 JMP $784E
    return u784e(m, left - 11, a, x, y, n | c << 16 | f & V);
}

/// Anim_WriteSpecificItemSprites@Slim
pub(super) fn u7975(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x7975); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7975 LDA #$07
    let t = 0x07;
    a = t; n = t;
    // 7977 STA $0A
    m.set_w(0x0A, a);
    return u7979(m, left - 5, a, x, y, n | f & !NZ);
}

/// Anim_WriteMirroredSpritePair
pub(super) fn u7979(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x7979); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7979 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 797B STA $03
    m.set_w(0x03, a);
    // 797D LDA $05
    let t = m.w(0x05);
    a = t; n = t;
    // 797F EOR #$40
    let t = 0x40;
    a ^= t; n = a;
    // 7981 STA $05
    m.set_w(0x05, a);
    // 7983 JMP $7868
    return u7868(m, left - 17, a, x, y, n | f & !NZ);
}

/// Anim_SetSpriteDescriptorRedPaletteRow
pub(super) fn u7986(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x7986); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7986 LDA #$02
    let t = 0x02;
    a = t; n = t;
    return u7988(m, left - 2, a, x, y, n | f & !NZ);
}

/// Anim_SetSpriteDescriptorAttributes
pub(super) fn u7988(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x7988); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7988 STA $04
    m.set_w(0x04, a);
    // 798A STA $05
    m.set_w(0x05, a);
    // 798C RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, f, 0x798C) }; return to(m, left - 12, a, x, y, f, t);
}

/// Anim_WriteLevelPaletteSprite
pub(super) fn u798d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x798D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 798D LDY #$03
    let t = 0x03;
    y = t; n = t;
    // 798F STY $03
    m.set_w(0x03, y);
    return u7991(m, left - 5, a, x, y, n | f & !NZ);
}

/// Anim_WriteSprite
pub(super) fn u7991(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x7991); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7991 PHA
    m.push(a);
    // 7992 LDA $04F0,X
    let t = m.w(x + 0x04F0); left -= (x + 0xF0 >> 8) as i32;
    a = t; n = t;
    // 7995 BEQ $799D
    if n & 0xFF == 0 { return u799d(m, left - 10, a, x, y, n | f & !NZ); }
    // 7997 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 7999 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 799B STA $03
    m.set_w(0x03, a);
    return u799d(m, left - 17, a, x, y, n | f & !NZ);
}

pub(super) fn u799d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x799D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 799D LDY $0341
    let t = m.w(0x341);
    y = t; n = t;
    // 79A0 LDA $77AB,Y
    let t = m.s(y + 0x17AB); left -= (y + 0xAB >> 8) as i32;
    a = t; n = t;
    // 79A3 TAY
    y = a; n = y;
    // 79A4 PLA
    a = m.pull(); n = a;
    return u79a5(m, left - 14, a, x, y, n | f & !NZ);
}

/// Anim_WriteSpecificSprite
pub(super) fn u79a5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x79A5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 79A5 STA $0201,Y
    m.set_w(y + 0x0201, a);
    // 79A8 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 79AA STA $0203,Y
    m.set_w(y + 0x0203, a);
    // 79AD LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    return u79af(m, left - 18, a, x, y, n | f & !NZ);
}

/// Anim_EndWriteSprite
pub(super) fn u79af(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x79AF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 79AF STA $0200,Y
    m.set_w(y + 0x0200, a);
    // 79B2 LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // 79B4 STA $0202,Y
    m.set_w(y + 0x0202, a);
    // 79B7 JMP $6E36
    return u6e36(m, left - 16, a, x, y, n | f & !NZ);
}

/// Person_DrawAndCheckCollisions_Common
pub(super) fn u79ba(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x79BA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 79BA JSR $79D0
    m.push(0x79); m.push(0xBC);
    return u79d0(m, left - 6, a, x, y, f);
}

pub(super) fn u79bd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x79BD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 79BD LDA $0406
    let t = m.w(0x406);
    a = t; n = t;
    // 79C0 BEQ $79CA
    if n & 0xFF == 0 { return u79ca(m, left - 7, a, x, y, n | f & !NZ); }
    // 79C2 STA $04CC
    m.set_w(0x4CC, a);
    // 79C5 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 79C7 STA $0406
    m.set_w(0x406, a);
    return u79ca(m, left - 16, a, x, y, n | f & !NZ);
}

/// Person_Draw
pub(super) fn u79ca(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x79CA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 79CA JSR $FA93
    m.push(0x79); m.push(0xCC);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn u79cd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x79CD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 79CD JMP $77DB
    return u77db(m, left - 3, a, x, y, f);
}

/// Collision_CheckMonsterVsWeaponsAndLink
pub(super) fn u79d0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x79D0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 79D0 JSR $7A2D
    m.push(0x79); m.push(0xD2);
    return u7a2d(m, left - 6, a, x, y, f);
}

pub(super) fn u79d3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x79D3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 79D3 LDA $04BF,X
    let t = m.w(x + 0x04BF); left -= (x + 0xBF >> 8) as i32;
    a = t; n = t;
    // 79D6 AND #$20
    let t = 0x20;
    a &= t; n = a;
    // 79D8 BNE $79FD
    if n & 0xFF != 0 { return u79fd(m, left - 9, a, x, y, n | f & !NZ); }
    // 79DA LDA $04F0,X
    let t = m.w(x + 0x04F0); left -= (x + 0xF0 >> 8) as i32;
    a = t; n = t;
    // 79DD BNE $7A1C
    if n & 0xFF != 0 { return u7a1c(m, left - 16, a, x, y, n | f & !NZ); }
    // 79DF LDY #$0F
    let t = 0x0F;
    y = t; n = t;
    // 79E1 JSR $7BC2
    m.push(0x79); m.push(0xE3);
    return u7bc2(m, left - 22, a, x, y, n | f & !NZ);
}

pub(super) fn u79e4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x79E4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 79E4 LDY #$0E
    let t = 0x0E;
    y = t; n = t;
    // 79E6 JSR $7C9D
    m.push(0x79); m.push(0xE8);
    return u7c9d(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u79e9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x79E9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 79E9 LDY #$10
    let t = 0x10;
    y = t; n = t;
    // 79EB JSR $7CDC
    m.push(0x79); m.push(0xED);
    return u7cdc(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u79ee(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x79EE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 79EE LDY #$11
    let t = 0x11;
    y = t; n = t;
    // 79F0 JSR $7CDC
    m.push(0x79); m.push(0xF2);
    return u7cdc(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u79f3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x79F3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 79F3 LDY #$0D
    let t = 0x0D;
    y = t; n = t;
    // 79F5 JSR $7D29
    m.push(0x79); m.push(0xF7);
    return u7d29(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u79f8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x79F8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 79F8 LDY #$12
    let t = 0x12;
    y = t; n = t;
    // 79FA JSR $7D5F
    m.push(0x79); m.push(0xFC);
    return u7d5f(m, left - 8, a, x, y, n | f & !NZ);
}

/// Collision_CheckMonsterVsWeaponsAndLink@CheckLink
pub(super) fn u79fd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x79FD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 79FD JSR $7AA7
    m.push(0x79); m.push(0xFF);
    return u7aa7(m, left - 6, a, x, y, f);
}

pub(super) fn u7a00(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x7A00); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7A00 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 7A03 LDY $0405,X
    let t = m.w(x + 0x0405); left -= (x + 0x05 >> 8) as i32;
    y = t; n = t;
    // 7A06 BEQ $7A1D
    if n & 0xFF == 0 { return u7a1d(m, left - 11, a, x, y, n | f & !NZ); }
    // 7A08 CMP #$05
    let t = 0x05;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7A0A BEQ $7A10
    if n & 0xFF == 0 { return u7a10(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 7A0C CMP #$06
    let t = 0x06;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7A0E BNE $7A1C
    if n & 0xFF != 0 { return u7a1c(m, left - 19, a, x, y, n | c << 16 | f & V); }
    return u7a10(m, left - 18, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u7a10(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x7A10); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7A10 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 7A12 BPL $7A1C
    if n & N == 0 { return u7a1c(m, left - 7, a, x, y, n | f & !NZ); }
    // 7A14 LDY $042C,X
    let t = m.w(x + 0x042C); left -= (x + 0x2C >> 8) as i32;
    y = t; n = t;
    // 7A17 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 7A19 STA $034F,Y
    m.set_w(y + 0x034F, a);
    return u7a1c(m, left - 17, a, x, y, n | f & !NZ);
}

/// Collision_CheckMonsterVsWeaponsAndLink@Exit
pub(super) fn u7a1c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7A1C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7A1C RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x7A1C) }; return to(m, left - 6, a, x, y, f, t);
}

/// Collision_CheckMonsterVsWeaponsAndLink@CheckCaptors
pub(super) fn u7a1d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x7A1D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7A1D CMP #$27
    let t = 0x27;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7A1F BEQ $7A25
    if n & 0xFF == 0 { return u7a25(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 7A21 CMP #$17
    let t = 0x17;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7A23 BNE $7A2C
    if n & 0xFF != 0 { return u7a2c(m, left - 9, a, x, y, n | c << 16 | f & V); }
    return u7a25(m, left - 8, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u7a25(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x7A25); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7A25 LDA $0C
    let t = m.w(0x0C);
    a = t; n = t;
    // 7A27 BEQ $7A2C
    if n & 0xFF == 0 { return u7a2c(m, left - 6, a, x, y, n | f & !NZ); }
    // 7A29 INC $042C,X
    let i = x + 0x042C; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u7a2c(m, left - 12, a, x, y, n | f & !NZ);
}

/// Collision_CheckMonsterVsWeaponsAndLink@Exit2
pub(super) fn u7a2c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7A2C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7A2C RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x7A2C) }; return to(m, left - 6, a, x, y, f, t);
}

/// Obj_GetMiddle
pub(super) fn u7a2d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x7A2D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7A2D LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 7A2F STA $02
    m.set_w(0x02, a);
    // 7A31 STA $03
    m.set_w(0x03, a);
    // 7A33 LDA $04BF,X
    let t = m.w(x + 0x04BF); left -= (x + 0xBF >> 8) as i32;
    a = t; n = t;
    // 7A36 AND #$40
    let t = 0x40;
    a &= t; n = a;
    // 7A38 BEQ $7A3C
    if n & 0xFF == 0 { return u7a3c(m, left - 17, a, x, y, n | f & !NZ); }
    // 7A3A LSR $02
    let i = 0x02; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    return u7a3c(m, left - 21, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u7a3c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0x7A3C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7A3C LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 7A3E CLC
    c = 0;
    // 7A3F ADC $02
    let t = m.w(0x02);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7A41 STA $02
    m.set_w(0x02, a);
    // 7A43 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 7A45 CLC
    c = 0;
    // 7A46 ADC $03
    let t = m.w(0x03);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7A48 STA $03
    m.set_w(0x03, a);
    // 7A4A RTS
    let Some(t) = m.pull_return() else { return out(m, left - 24, a, x, y, n | c << 16 | v, 0x7A4A) }; return to(m, left - 30, a, x, y, n | c << 16 | v, t);
}

/// Link_CheckMonsterTouch
pub(super) fn u7aa7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7AA7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7AA7 JSR $7A2D
    m.push(0x7A); m.push(0xA9);
    return u7a2d(m, left - 6, a, x, y, f);
}

pub(super) fn u7aaa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 39 { return out(m, left, a, x, y, f, 0x7AAA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7AAA LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 7AAC STA $034B
    m.set_w(0x34B, a);
    // 7AAF STA $06
    m.set_w(0x06, a);
    // 7AB1 STA $09
    m.set_w(0x09, a);
    // 7AB3 STA $0C
    m.set_w(0x0C, a);
    // 7AB5 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 7AB7 STY $00
    m.set_w(0x00, y);
    // 7AB9 LDA $04F0
    let t = m.w(0x4F0);
    a = t; n = t;
    // 7ABC ORA $066C
    let t = m.w(0x66C);
    a |= t; n = a;
    // 7ABF ORA $3D
    let t = m.w(0x3D);
    a |= t; n = a;
    // 7AC1 ORA $3D,X
    let t = m.w(x + 0x3D & 0xFF);
    a |= t; n = a;
    // 7AC3 BNE $7B39
    if n & 0xFF != 0 { return u7b39(m, left - 39, a, x, y, n | f & !NZ); }
    return u7ac5(m, left - 37, a, x, y, n | f & !NZ);
}

/// Link_CheckMonsterTouch_NoReset
pub(super) fn u7ac5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0x7AC5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7AC5 LDA $AC
    let t = m.w(0xAC);
    a = t; n = t;
    // 7AC7 CMP #$40
    let t = 0x40;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7AC9 BEQ $7B39
    if n & 0xFF == 0 { return u7b39(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 7ACB LDA $0512
    let t = m.w(0x512);
    a = t; n = t;
    // 7ACE BNE $7B39
    if n & 0xFF != 0 { return u7b39(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 7AD0 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 7AD3 CMP #$53
    let t = 0x53;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7AD5 BCC $7ADF
    if c == 0 { return u7adf(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // 7AD7 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 7AD9 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 7ADB CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7ADD BNE $7B39
    if n & 0xFF != 0 { return u7b39(m, left - 33, a, x, y, n | c << 16 | f & V); }
    return u7adf(m, left - 31, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u7adf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x7ADF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7ADF LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 7AE1 CLC
    c = 0;
    // 7AE2 ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7AE4 STA $04
    m.set_w(0x04, a);
    // 7AE6 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 7AE8 CLC
    c = 0;
    // 7AE9 ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7AEB STA $05
    m.set_w(0x05, a);
    // 7AED LDA #$09
    let t = 0x09;
    a = t; n = t;
    // 7AEF JSR $7DFB
    m.push(0x7A); m.push(0xF1);
    return u7dfb(m, left - 28, a, x, y, n | c << 16 | v);
}

pub(super) fn u7af2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 59 { return out(m, left, a, x, y, f, 0x7AF2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7AF2 BEQ $7B39
    if n & 0xFF == 0 { return u7b39(m, left - 4, a, x, y, f); }
    // 7AF4 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 7AF7 CMP #$53
    let t = 0x53;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7AF9 BCC $7B3A
    if c == 0 { return u7b3a(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 7AFB INC $034B
    let i = 0x34B; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 7AFE CMP #$56
    let t = 0x56;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7B00 BEQ $7B3A
    if n & 0xFF == 0 { return u7b3a(m, left - 21, a, x, y, n | c << 16 | f & V); }
    // 7B02 CMP #$5A
    let t = 0x5A;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7B04 BEQ $7B3A
    if n & 0xFF == 0 { return u7b3a(m, left - 25, a, x, y, n | c << 16 | f & V); }
    // 7B06 LDA $AC
    let t = m.w(0xAC);
    a = t; n = t;
    // 7B08 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 7B0A BNE $7B3A
    if n & 0xFF != 0 { return u7b3a(m, left - 32, a, x, y, n | c << 16 | f & V); }
    // 7B0C LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 7B0E ORA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a |= t; n = a;
    // 7B10 AND #$0C
    let t = 0x0C;
    a &= t; n = a;
    // 7B12 CMP #$0C
    let t = 0x0C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7B14 BEQ $7B20
    if n & 0xFF == 0 { return u7b20(m, left - 45, a, x, y, n | c << 16 | f & V); }
    // 7B16 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 7B18 ORA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a |= t; n = a;
    // 7B1A AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 7B1C CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7B1E BNE $7B3A
    if n & 0xFF != 0 { return u7b3a(m, left - 58, a, x, y, n | c << 16 | f & V); }
    return u7b20(m, left - 57, a, x, y, n | c << 16 | f & V);
}

/// Link_CheckMonsterTouch_NoReset@FacingOpposite
pub(super) fn u7b20(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x7B20); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7B20 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 7B23 CMP #$55
    let t = 0x55;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7B25 BCC $7B30
    if c == 0 { return u7b30(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 7B27 CMP #$5B
    let t = 0x5B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7B29 BCS $7B30
    if c != 0 { return u7b30(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 7B2B LDA $0676
    let t = m.w(0x676);
    a = t; n = t;
    // 7B2E BEQ $7B3A
    if n & 0xFF == 0 { return u7b3a(m, left - 19, a, x, y, n | c << 16 | f & V); }
    return u7b30(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Link_CheckMonsterTouch_NoReset@Parry
pub(super) fn u7b30(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x7B30); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7B30 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 7B32 STA $0604
    m.set_w(0x604, a);
    // 7B35 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 7B37 STA $06
    m.set_w(0x06, a);
    return u7b39(m, left - 11, a, x, y, n | f & !NZ);
}

/// Link_CheckMonsterTouch_Return
pub(super) fn u7b39(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7B39); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7B39 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x7B39) }; return to(m, left - 6, a, x, y, f, t);
}

/// Link_HarmByObjType
pub(super) fn u7b3a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7B3A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7B3A JSR $7E26
    m.push(0x7B); m.push(0x3C);
    return u7e26(m, left - 6, a, x, y, f);
}

pub(super) fn u7b3d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 32 { return out(m, left, a, x, y, f, 0x7B3D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7B3D INC $0C
    let i = 0x0C; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 7B3F LDY $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    y = t; n = t;
    // 7B42 LDA $7A4A,Y
    let t = m.s(y + 0x1A4A); left -= (y + 0x4A >> 8) as i32;
    a = t; n = t;
    // 7B45 PHA
    m.push(a);
    // 7B46 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 7B48 STA $0D
    m.set_w(0x0D, a);
    // 7B4A PLA
    a = m.pull(); n = a;
    // 7B4B AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 7B4D STA $0E
    m.set_w(0x0E, a);
    return u7b4f(m, left - 30, a, x, y, n | f & !NZ);
}

/// Link_BeHarmed
pub(super) fn u7b4f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x7B4F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7B4F LDY $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    y = t; n = t;
    // 7B52 CPY #$2E
    let t = 0x2E;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 7B54 BEQ $7B5B
    if n & 0xFF == 0 { return u7b5b(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 7B56 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 7B58 JSR $6D7C
    m.push(0x7B); m.push(0x5A);
    return u6d7c(m, left - 16, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u7b5b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x7B5B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7B5B LDY $0662
    let t = m.w(0x662);
    y = t; n = t;
    // 7B5E BEQ $7B67
    if n & 0xFF == 0 { return u7b67(m, left - 7, a, x, y, n | f & !NZ); }
    return u7b60(m, left - 6, a, x, y, n | f & !NZ);
}

pub(super) fn u7b60(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x7B60); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7B60 LSR $0D
    let i = 0x0D; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    // 7B62 ROR $0E
    let i = 0x0E; let t = m.w(i); let k = c; c = t & 1; let t = t >> 1 | k << 7; m.set_w(i, t); n = t;
    // 7B64 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 7B65 BNE $7B60
    if n & 0xFF != 0 { return u7b60(m, left - 15, a, x, y, n | c << 16 | f & V); }
    return u7b67(m, left - 14, a, x, y, n | c << 16 | f & V);
}

/// Link_BeHarmed@ResetHelp
pub(super) fn u7b67(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 60 { return out(m, left, a, x, y, f, 0x7B67); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7B67 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 7B69 STA $0627
    m.set_w(0x627, a);
    // 7B6C STA $50
    m.set_w(0x50, a);
    // 7B6E STA $51
    m.set_w(0x51, a);
    // 7B70 LDA $0670
    let t = m.w(0x670);
    a = t; n = t;
    // 7B73 CMP $0E
    let t = m.w(0x0E);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7B75 BCC $7B90
    if c == 0 { return u7b90(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // 7B77 SEC
    c = 1;
    // 7B78 SBC $0E
    let t = m.w(0x0E);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7B7A STA $0670
    m.set_w(0x670, a);
    // 7B7D LDA $066F
    let t = m.w(0x66F);
    a = t; n = t;
    // 7B80 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 7B82 CMP $0D
    let t = m.w(0x0D);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7B84 BCC $7BA9
    if c == 0 { return u7ba9(m, left - 42, a, x, y, n | c << 16 | v); }
    // 7B86 LDA $066F
    let t = m.w(0x66F);
    a = t; n = t;
    // 7B89 SEC
    c = 1;
    // 7B8A SBC $0D
    let t = m.w(0x0D);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7B8C STA $066F
    m.set_w(0x66F, a);
    // 7B8F RTS
    let Some(t) = m.pull_return() else { return out(m, left - 54, a, x, y, n | c << 16 | v, 0x7B8F) }; return to(m, left - 60, a, x, y, n | c << 16 | v, t);
}

/// Link_BeHarmed@BorrowHeart
pub(super) fn u7b90(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0x7B90); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7B90 LDA $0E
    let t = m.w(0x0E);
    a = t; n = t;
    // 7B92 SEC
    c = 1;
    // 7B93 SBC $0670
    let t = m.w(0x670);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7B96 STA $0E
    m.set_w(0x0E, a);
    // 7B98 LDA $066F
    let t = m.w(0x66F);
    a = t; n = t;
    // 7B9B AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 7B9D BEQ $7BA9
    if n & 0xFF == 0 { return u7ba9(m, left - 21, a, x, y, n | c << 16 | v); }
    // 7B9F DEC $066F
    let i = 0x66F; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 7BA2 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 7BA4 STA $0670
    m.set_w(0x670, a);
    // 7BA7 BNE $7B67
    if n & 0xFF != 0 { return u7b67(m, left - 35, a, x, y, n | c << 16 | v); }
    return u7ba9(m, left - 34, a, x, y, n | c << 16 | v);
}

/// Link_BeHarmed@HandleDied
pub(super) fn u7ba9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x7BA9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7BA9 LDA $066F
    let t = m.w(0x66F);
    a = t; n = t;
    // 7BAC AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 7BAE STA $066F
    m.set_w(0x66F, a);
    // 7BB1 JSR $EBA3
    m.push(0x7B); m.push(0xB3);
    return bank7::ueba3(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn u7bb4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x7BB4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7BB4 STA $0670
    m.set_w(0x670, a);
    // 7BB7 STA $AC
    m.set_w(0xAC, a);
    // 7BB9 LDA #$11
    let t = 0x11;
    a = t; n = t;
    // 7BBB STA $12
    m.set_w(0x12, a);
    // 7BBD LDA #$04
    let t = 0x04;
    a = t; n = t;
    // 7BBF STA $98
    m.set_w(0x98, a);
    return u7bc1(m, left - 17, a, x, y, n | f & !NZ);
}

/// Link_BeHarmed_Return
pub(super) fn u7bc1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7BC1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7BC1 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x7BC1) }; return to(m, left - 6, a, x, y, f, t);
}

/// Boomerang_CheckMonsterCollision
pub(super) fn u7bc2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 46 { return out(m, left, a, x, y, f, 0x7BC2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7BC2 LDA $00AC,Y
    let t = m.w(y + 0x00AC); left -= (y + 0xAC >> 8) as i32;
    a = t; n = t;
    // 7BC5 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 7BC6 BCS $7BC1
    if c != 0 { return u7bc1(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 7BC8 STY $00
    m.set_w(0x00, y);
    // 7BCA LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 7BCC STA $09
    m.set_w(0x09, a);
    // 7BCE LDA #$0A
    let t = 0x0A;
    a = t; n = t;
    // 7BD0 STA $0D
    m.set_w(0x0D, a);
    // 7BD2 STA $0E
    m.set_w(0x0E, a);
    // 7BD4 LDA $0070,Y
    let t = m.w(y + 0x0070); left -= (y + 0x70 >> 8) as i32;
    a = t; n = t;
    // 7BD7 CLC
    c = 0;
    // 7BD8 ADC #$04
    let t = 0x04;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7BDA STA $04
    m.set_w(0x04, a);
    // 7BDC LDA $0084,Y
    let t = m.w(y + 0x0084); left -= (y + 0x84 >> 8) as i32;
    a = t; n = t;
    // 7BDF CLC
    c = 0;
    // 7BE0 ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return u7be2(m, left - 43, a, x, y, n | c << 16 | v);
}

/// Collision_CheckWeaponPointVsMonster
pub(super) fn u7be2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x7BE2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7BE2 STA $05
    m.set_w(0x05, a);
    // 7BE4 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 7BE6 STA $06
    m.set_w(0x06, a);
    // 7BE8 LDY $00
    let t = m.w(0x00);
    y = t; n = t;
    // 7BEA LDA $00AC,Y
    let t = m.w(y + 0x00AC); left -= (y + 0xAC >> 8) as i32;
    a = t; n = t;
    // 7BED BEQ $7C68
    if n & 0xFF == 0 { return u7c68(m, left - 19, a, x, y, n | f & !NZ); }
    // 7BEF JSR $7DFF
    m.push(0x7B); m.push(0xF1);
    return u7dff(m, left - 23, a, x, y, n | f & !NZ);
}

pub(super) fn u7bf2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x7BF2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7BF2 BEQ $7C68
    if n & 0xFF == 0 { return u7c68(m, left - 4, a, x, y, f); }
    // 7BF4 CPY #$0F
    let t = 0x0F;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 7BF6 BNE $7C16
    if n & 0xFF != 0 { return u7c16(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 7BF8 LDA $04B2,X
    let t = m.w(x + 0x04B2); left -= (x + 0xB2 >> 8) as i32;
    a = t; n = t;
    // 7BFB AND $09
    let t = m.w(0x09);
    a &= t; n = a;
    // 7BFD BEQ $7C02
    if n & 0xFF == 0 { return u7c02(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // 7BFF JSR $7DC5
    m.push(0x7C); m.push(0x01);
    return u7dc5(m, left - 21, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u7c02(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x7C02); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7C02 LDA #$50
    let t = 0x50;
    a = t; n = t;
    // 7C04 STA $00AC,Y
    m.set_w(y + 0x00AC, a);
    // 7C07 LDA $04B2,X
    let t = m.w(x + 0x04B2); left -= (x + 0xB2 >> 8) as i32;
    a = t; n = t;
    // 7C0A AND $09
    let t = m.w(0x09);
    a &= t; n = a;
    // 7C0C BNE $7C68
    if n & 0xFF != 0 { return u7c68(m, left - 17, a, x, y, n | f & !NZ); }
    // 7C0E LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 7C10 STA $07
    m.set_w(0x07, a);
    // 7C12 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 7C14 STA $3D,X
    m.set_w(x + 0x3D & 0xFF, a);
    return u7c16(m, left - 27, a, x, y, n | f & !NZ);
}

/// Damage_HandleWeaponHit
pub(super) fn u7c16(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x7C16); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7C16 LDA $04B2,X
    let t = m.w(x + 0x04B2); left -= (x + 0xB2 >> 8) as i32;
    a = t; n = t;
    // 7C19 AND $09
    let t = m.w(0x09);
    a &= t; n = a;
    // 7C1B BNE $7C69
    if n & 0xFF != 0 { return u7c69(m, left - 10, a, x, y, n | f & !NZ); }
    // 7C1D LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 7C20 CMP #$33
    let t = 0x33;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7C22 BEQ $7C28
    if n & 0xFF == 0 { return u7c28(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // 7C24 CMP #$34
    let t = 0x34;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7C26 BNE $7C2B
    if n & 0xFF != 0 { return u7c2b(m, left - 22, a, x, y, n | c << 16 | f & V); }
    return u7c28(m, left - 21, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u7c28(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x7C28); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7C28 JMP $A440
    return to(m, left - 3, a, x, y, f, 0xA440);
}

/// Damage_HandleWeaponHit@CheckZolVire
pub(super) fn u7c2b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x7C2B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7C2B CMP #$13
    let t = 0x13;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7C2D BEQ $7C33
    if n & 0xFF == 0 { return u7c33(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 7C2F CMP #$12
    let t = 0x12;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7C31 BNE $7C3F
    if n & 0xFF != 0 { return u7c3f(m, left - 9, a, x, y, n | c << 16 | f & V); }
    return u7c33(m, left - 8, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u7c33(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x7C33); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7C33 CPY #$0F
    let t = 0x0F;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 7C35 BEQ $7C54
    if n & 0xFF == 0 { return u7c54(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 7C37 LDA $0098,Y
    let t = m.w(y + 0x0098); left -= (y + 0x98 >> 8) as i32;
    a = t; n = t;
    // 7C3A STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 7C3C JMP $7C54
    return u7c54(m, left - 15, a, x, y, n | c << 16 | f & V);
}

/// Damage_HandleWeaponHit@CheckDarknut
pub(super) fn u7c3f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x7C3F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7C3F CMP #$0B
    let t = 0x0B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7C41 BEQ $7C47
    if n & 0xFF == 0 { return u7c47(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 7C43 CMP #$0C
    let t = 0x0C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7C45 BNE $7C54
    if n & 0xFF != 0 { return u7c54(m, left - 9, a, x, y, n | c << 16 | f & V); }
    return u7c47(m, left - 8, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u7c47(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x7C47); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7C47 LDA $0098,Y
    let t = m.w(y + 0x0098); left -= (y + 0x98 >> 8) as i32;
    a = t; n = t;
    // 7C4A ORA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a |= t; n = a;
    // 7C4C CMP #$0C
    let t = 0x0C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7C4E BEQ $7C69
    if n & 0xFF == 0 { return u7c69(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 7C50 CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7C52 BEQ $7C69
    if n & 0xFF == 0 { return u7c69(m, left - 17, a, x, y, n | c << 16 | f & V); }
    return u7c54(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Damage_DealToMonster
pub(super) fn u7c54(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0x7C54); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7C54 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 7C56 STA $0604
    m.set_w(0x604, a);
    // 7C59 LDA $0485,X
    let t = m.w(x + 0x0485); left -= (x + 0x85 >> 8) as i32;
    a = t; n = t;
    // 7C5C CMP $07
    let t = m.w(0x07);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7C5E BCC $7C76
    if c == 0 { return u7c76(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // 7C60 SEC
    c = 1;
    // 7C61 SBC $07
    let t = m.w(0x07);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7C63 STA $0485,X
    m.set_w(x + 0x0485, a);
    // 7C66 BEQ $7C76
    if n & 0xFF == 0 { return u7c76(m, left - 28, a, x, y, n | c << 16 | v); }
    return u7c68(m, left - 27, a, x, y, n | c << 16 | v);
}

/// Collision_CheckWeaponPointVsMonster_Return
pub(super) fn u7c68(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7C68); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7C68 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x7C68) }; return to(m, left - 6, a, x, y, f, t);
}

/// Damage_PlayParryTuneUnlessBombOrFire
pub(super) fn u7c69(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x7C69); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7C69 LDA $09
    let t = m.w(0x09);
    a = t; n = t;
    // 7C6B CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7C6D BEQ $7C68
    if n & 0xFF == 0 { return u7c68(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 7C6F CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7C71 BEQ $7C68
    if n & 0xFF == 0 { return u7c68(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 7C73 JMP $7DC5
    return u7dc5(m, left - 14, a, x, y, n | c << 16 | f & V);
}

/// Damage_KillMonster
pub(super) fn u7c76(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 37 { return out(m, left, a, x, y, f, 0x7C76); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7C76 INC $0627
    let i = 0x627; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 7C79 LDA $50
    let t = m.w(0x50);
    a = t; n = t;
    // 7C7B CMP #$0A
    let t = 0x0A;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7C7D BCS $7C8F
    if c != 0 { return u7c8f(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // 7C7F INC $50
    let i = 0x50; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 7C81 LDA $50
    let t = m.w(0x50);
    a = t; n = t;
    // 7C83 CMP #$0A
    let t = 0x0A;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7C85 BNE $7C8F
    if n & 0xFF != 0 { return u7c8f(m, left - 26, a, x, y, n | c << 16 | f & V); }
    // 7C87 LDA $09
    let t = m.w(0x09);
    a = t; n = t;
    // 7C89 CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7C8B BNE $7C8F
    if n & 0xFF != 0 { return u7c8f(m, left - 33, a, x, y, n | c << 16 | f & V); }
    // 7C8D INC $51
    let i = 0x51; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u7c8f(m, left - 37, a, x, y, n | c << 16 | f & V);
}

/// Damage_KillMonster@SetDyingMetastate
pub(super) fn u7c8f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7C8F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7C8F JSR $FEA6
    m.push(0x7C); m.push(0x91);
    return bank7::ufea6(m, left - 6, a, x, y, f);
}

pub(super) fn u7c92(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7C92); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7C92 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 7C94 STA $3D,X
    m.set_w(x + 0x3D & 0xFF, a);
    return u7c96(m, left - 6, a, x, y, n | f & !NZ);
}

/// Shove_ResetAndClearInvincibility
pub(super) fn u7c96(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7C96); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7C96 JSR $EEE6
    m.push(0x7C); m.push(0x98);
    return bank7::ueee6(m, left - 6, a, x, y, f);
}

pub(super) fn u7c99(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x7C99); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7C99 STA $04F0,X
    m.set_w(x + 0x04F0, a);
    // 7C9C RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, f, 0x7C9C) }; return to(m, left - 11, a, x, y, f, t);
}

/// SwordShot_CheckMonsterCollision
pub(super) fn u7c9d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 56 { return out(m, left, a, x, y, f, 0x7C9D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7C9D STY $00
    m.set_w(0x00, y);
    // 7C9F LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 7CA1 STA $09
    m.set_w(0x09, a);
    // 7CA3 LDA $00AC,Y
    let t = m.w(y + 0x00AC); left -= (y + 0xAC >> 8) as i32;
    a = t; n = t;
    // 7CA6 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 7CA7 BCS $7CDB
    if c != 0 { return u7cdb(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // 7CA9 LDA #$0C
    let t = 0x0C;
    a = t; n = t;
    // 7CAB STA $0D
    m.set_w(0x0D, a);
    // 7CAD LDA $00AC,Y
    let t = m.w(y + 0x00AC); left -= (y + 0xAC >> 8) as i32;
    a = t; n = t;
    // 7CB0 LDY #$20
    let t = 0x20;
    y = t; n = t;
    // 7CB2 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 7CB3 BCS $7CCA
    if c != 0 { return u7cca(m, left - 32, a, x, y, n | c << 16 | f & V); }
    // 7CB5 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 7CB7 STA $09
    m.set_w(0x09, a);
    // 7CB9 LDY #$40
    let t = 0x40;
    y = t; n = t;
    // 7CBB LDA $0657
    let t = m.w(0x657);
    a = t; n = t;
    // 7CBE CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7CC0 BEQ $7CCA
    if n & 0xFF == 0 { return u7cca(m, left - 47, a, x, y, n | c << 16 | f & V); }
    // 7CC2 LDY #$20
    let t = 0x20;
    y = t; n = t;
    // 7CC4 CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7CC6 BEQ $7CCA
    if n & 0xFF == 0 { return u7cca(m, left - 53, a, x, y, n | c << 16 | f & V); }
    // 7CC8 LDY #$10
    let t = 0x10;
    y = t; n = t;
    return u7cca(m, left - 54, a, x, y, n | c << 16 | f & V);
}

/// SwordShot_CheckMonsterCollision@CheckCollision
pub(super) fn u7cca(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x7CCA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7CCA TYA
    a = y; n = a;
    // 7CCB JSR $7D86
    m.push(0x7C); m.push(0xCD);
    return u7d86(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u7cce(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x7CCE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7CCE LDA $06
    let t = m.w(0x06);
    a = t; n = t;
    // 7CD0 BEQ $7CDB
    if n & 0xFF == 0 { return u7cdb(m, left - 6, a, x, y, n | f & !NZ); }
    // 7CD2 TXA
    a = x; n = a;
    // 7CD3 PHA
    m.push(a);
    // 7CD4 LDX #$0E
    let t = 0x0E;
    x = t; n = t;
    // 7CD6 JSR $F3D4
    m.push(0x7C); m.push(0xD8);
    return bank7::uf3d4(m, left - 18, a, x, y, n | f & !NZ);
}

pub(super) fn u7cd9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7CD9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7CD9 PLA
    a = m.pull(); n = a;
    // 7CDA TAX
    x = a; n = x;
    return u7cdb(m, left - 6, a, x, y, n | f & !NZ);
}

/// SwordShot_CheckMonsterCollision@Exit
pub(super) fn u7cdb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7CDB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7CDB RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x7CDB) }; return to(m, left - 6, a, x, y, f, t);
}

/// Bomb_CheckBombOrFireVsMonster
pub(super) fn u7cdc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 46 { return out(m, left, a, x, y, f, 0x7CDC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7CDC STY $00
    m.set_w(0x00, y);
    // 7CDE LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 7CE0 STA $09
    m.set_w(0x09, a);
    // 7CE2 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 7CE4 STA $07
    m.set_w(0x07, a);
    // 7CE6 LDA #$0E
    let t = 0x0E;
    a = t; n = t;
    // 7CE8 STA $0D
    m.set_w(0x0D, a);
    // 7CEA LDA $00AC,Y
    let t = m.w(y + 0x00AC); left -= (y + 0xAC >> 8) as i32;
    a = t; n = t;
    // 7CED CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7CEF BCS $7D01
    if c != 0 { return u7d01(m, left - 28, a, x, y, n | c << 16 | f & V); }
    // 7CF1 CMP #$13
    let t = 0x13;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7CF3 BNE $7D25
    if n & 0xFF != 0 { return u7d25(m, left - 32, a, x, y, n | c << 16 | f & V); }
    // 7CF5 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 7CF7 STA $09
    m.set_w(0x09, a);
    // 7CF9 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // 7CFB STA $07
    m.set_w(0x07, a);
    // 7CFD LDA #$18
    let t = 0x18;
    a = t; n = t;
    // 7CFF STA $0D
    m.set_w(0x0D, a);
    return u7d01(m, left - 45, a, x, y, n | c << 16 | f & V);
}

/// Bomb_CheckBombOrFireVsMonster@SetHotspot
pub(super) fn u7d01(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0x7D01); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7D01 LDA $0070,Y
    let t = m.w(y + 0x0070); left -= (y + 0x70 >> 8) as i32;
    a = t; n = t;
    // 7D04 CLC
    c = 0;
    // 7D05 ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7D07 STA $04
    m.set_w(0x04, a);
    // 7D09 LDA $0084,Y
    let t = m.w(y + 0x0084); left -= (y + 0x84 >> 8) as i32;
    a = t; n = t;
    // 7D0C CLC
    c = 0;
    // 7D0D ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7D0F STA $05
    m.set_w(0x05, a);
    // 7D11 LDA $0D
    let t = m.w(0x0D);
    a = t; n = t;
    // 7D13 JSR $7DFB
    m.push(0x7D); m.push(0x15);
    return u7dfb(m, left - 31, a, x, y, n | c << 16 | v);
}

pub(super) fn u7d16(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x7D16); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7D16 BEQ $7D25
    if n & 0xFF == 0 { return u7d25(m, left - 3, a, x, y, f); }
    // 7D18 JSR $7C16
    m.push(0x7D); m.push(0x1A);
    return u7c16(m, left - 8, a, x, y, f);
}

pub(super) fn u7d1b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x7D1B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7D1B LDA $04B2,X
    let t = m.w(x + 0x04B2); left -= (x + 0xB2 >> 8) as i32;
    a = t; n = t;
    // 7D1E AND $09
    let t = m.w(0x09);
    a &= t; n = a;
    // 7D20 BNE $7D25
    if n & 0xFF != 0 { return u7d25(m, left - 10, a, x, y, n | f & !NZ); }
    // 7D22 JSR $7E26
    m.push(0x7D); m.push(0x24);
    return u7e26(m, left - 15, a, x, y, n | f & !NZ);
}

/// Bomb_CheckBombOrFireVsMonster_Return
pub(super) fn u7d25(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7D25); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7D25 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x7D25) }; return to(m, left - 6, a, x, y, f, t);
}

/// Sword_CheckMonsterCollision
pub(super) fn u7d29(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x7D29); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7D29 STY $00
    m.set_w(0x00, y);
    // 7D2B LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 7D2D STA $09
    m.set_w(0x09, a);
    // 7D2F LDA $00AC,Y
    let t = m.w(y + 0x00AC); left -= (y + 0xAC >> 8) as i32;
    a = t; n = t;
    // 7D32 CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7D34 BNE $7D25
    if n & 0xFF != 0 { return u7d25(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // 7D36 LDY $0657
    let t = m.w(0x657);
    y = t; n = t;
    // 7D39 LDA $7D25,Y
    let t = m.s(y + 0x1D25); left -= (y + 0x25 >> 8) as i32;
    a = t; n = t;
    return u7d3c(m, left - 24, a, x, y, n | c << 16 | f & V);
}

/// Collision_CheckStabVsMonster
pub(super) fn u7d3c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x7D3C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7D3C STA $07
    m.set_w(0x07, a);
    // 7D3E LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 7D40 AND #$0C
    let t = 0x0C;
    a &= t; n = a;
    // 7D42 BEQ $7D4D
    if n & 0xFF == 0 { return u7d4d(m, left - 11, a, x, y, n | f & !NZ); }
    // 7D44 LDA #$0C
    let t = 0x0C;
    a = t; n = t;
    // 7D46 STA $0D
    m.set_w(0x0D, a);
    // 7D48 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 7D4A JMP $7D53
    return u7d53(m, left - 20, a, x, y, n | f & !NZ);
}

/// Collision_CheckStabVsMonster@Horizontal
pub(super) fn u7d4d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x7D4D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7D4D LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 7D4F STA $0D
    m.set_w(0x0D, a);
    // 7D51 LDA #$0C
    let t = 0x0C;
    a = t; n = t;
    return u7d53(m, left - 7, a, x, y, n | f & !NZ);
}

/// Collision_CheckStabVsMonster@SetVerticalThreshold
pub(super) fn u7d53(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x7D53); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7D53 STA $0E
    m.set_w(0x0E, a);
    // 7D55 JSR $7DD1
    m.push(0x7D); m.push(0x57);
    return u7dd1(m, left - 9, a, x, y, f);
}

pub(super) fn u7d58(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x7D58); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7D58 LDA $06
    let t = m.w(0x06);
    a = t; n = t;
    // 7D5A BEQ $7D25
    if n & 0xFF == 0 { return u7d25(m, left - 6, a, x, y, n | f & !NZ); }
    // 7D5C JMP $7DAA
    return u7daa(m, left - 8, a, x, y, n | f & !NZ);
}

/// Arrow_CheckArrowOrRodVsMonster
pub(super) fn u7d5f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x7D5F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7D5F STY $00
    m.set_w(0x00, y);
    // 7D61 LDA $00AC,Y
    let t = m.w(y + 0x00AC); left -= (y + 0xAC >> 8) as i32;
    a = t; n = t;
    // 7D64 CMP #$30
    let t = 0x30;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7D66 BCC $7D70
    if c == 0 { return u7d70(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 7D68 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 7D6A STA $09
    m.set_w(0x09, a);
    // 7D6C LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 7D6E BNE $7D3C
    if n & 0xFF != 0 { return u7d3c(m, left - 21, a, x, y, n | c << 16 | f & V); }
    return u7d70(m, left - 20, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u7d70(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x7D70); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7D70 CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7D72 BCS $7DCA
    if c != 0 { return u7dca(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 7D74 LDA #$04
    let t = 0x04;
    a = t; n = t;
    // 7D76 STA $09
    m.set_w(0x09, a);
    // 7D78 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 7D7A LDY $0659
    let t = m.w(0x659);
    y = t; n = t;
    // 7D7D CPY #$01
    let t = 0x01;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 7D7F BEQ $7D82
    if n & 0xFF == 0 { return u7d82(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // 7D81 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    return u7d82(m, left - 21, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u7d82(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x7D82); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7D82 LDY #$0B
    let t = 0x0B;
    y = t; n = t;
    // 7D84 STY $0D
    m.set_w(0x0D, y);
    return u7d86(m, left - 5, a, x, y, n | f & !NZ);
}

/// Collision_CheckShotVsMonster
pub(super) fn u7d86(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7D86); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7D86 JSR $7DCB
    m.push(0x7D); m.push(0x88);
    return u7dcb(m, left - 6, a, x, y, f);
}

pub(super) fn u7d89(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x7D89); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7D89 LDA $06
    let t = m.w(0x06);
    a = t; n = t;
    // 7D8B BEQ $7DCA
    if n & 0xFF == 0 { return u7dca(m, left - 6, a, x, y, n | f & !NZ); }
    // 7D8D CPY #$12
    let t = 0x12;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 7D8F BNE $7DAA
    if n & 0xFF != 0 { return u7daa(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 7D91 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 7D94 CMP #$16
    let t = 0x16;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7D96 BNE $7DA0
    if n & 0xFF != 0 { return u7da0(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // 7D98 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 7D9A STA $0485,X
    m.set_w(x + 0x0485, a);
    // 7D9D JMP $7C54
    return u7c54(m, left - 27, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u7da0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x7DA0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7DA0 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 7DA2 STA $00AC,Y
    m.set_w(y + 0x00AC, a);
    // 7DA5 LDA #$03
    let t = 0x03;
    a = t; n = t;
    // 7DA7 STA $03D0,Y
    m.set_w(y + 0x03D0, a);
    return u7daa(m, left - 14, a, x, y, n | f & !NZ);
}

/// Damage_ParryOrShove
pub(super) fn u7daa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x7DAA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7DAA LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 7DAD CMP #$0B
    let t = 0x0B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7DAF BEQ $7DB5
    if n & 0xFF == 0 { return u7db5(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 7DB1 CMP #$0C
    let t = 0x0C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7DB3 BNE $7DC2
    if n & 0xFF != 0 { return u7dc2(m, left - 13, a, x, y, n | c << 16 | f & V); }
    return u7db5(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u7db5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x7DB5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7DB5 LDA $0098,Y
    let t = m.w(y + 0x0098); left -= (y + 0x98 >> 8) as i32;
    a = t; n = t;
    // 7DB8 ORA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a |= t; n = a;
    // 7DBA CMP #$0C
    let t = 0x0C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7DBC BEQ $7DC5
    if n & 0xFF == 0 { return u7dc5(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 7DBE CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7DC0 BEQ $7DC5
    if n & 0xFF == 0 { return u7dc5(m, left - 17, a, x, y, n | c << 16 | f & V); }
    return u7dc2(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Damage_ParryOrShove@Shove
pub(super) fn u7dc2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x7DC2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7DC2 JMP $7E26
    return u7e26(m, left - 3, a, x, y, f);
}

/// Damage_PlayParryTune
pub(super) fn u7dc5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7DC5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7DC5 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 7DC7 STA $0604
    m.set_w(0x604, a);
    return u7dca(m, left - 6, a, x, y, n | f & !NZ);
}

/// Collision_CheckShotVsMonster_Return
pub(super) fn u7dca(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7DCA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7DCA RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x7DCA) }; return to(m, left - 6, a, x, y, f, t);
}

/// Collision_CheckThinWeaponVsMonster
pub(super) fn u7dcb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x7DCB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7DCB STA $07
    m.set_w(0x07, a);
    // 7DCD LDA $0D
    let t = m.w(0x0D);
    a = t; n = t;
    // 7DCF STA $0E
    m.set_w(0x0E, a);
    return u7dd1(m, left - 9, a, x, y, n | f & !NZ);
}

/// Collision_CheckThinWeaponVsMonster_Thresholds
pub(super) fn u7dd1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0x7DD1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7DD1 LDY $00
    let t = m.w(0x00);
    y = t; n = t;
    // 7DD3 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 7DD5 AND #$0C
    let t = 0x0C;
    a &= t; n = a;
    // 7DD7 BEQ $7DEA
    if n & 0xFF == 0 { return u7dea(m, left - 11, a, x, y, n | f & !NZ); }
    // 7DD9 LDA $0070,Y
    let t = m.w(y + 0x0070); left -= (y + 0x70 >> 8) as i32;
    a = t; n = t;
    // 7DDC CLC
    c = 0;
    // 7DDD ADC #$06
    let t = 0x06;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7DDF STA $04
    m.set_w(0x04, a);
    // 7DE1 LDA $0084,Y
    let t = m.w(y + 0x0084); left -= (y + 0x84 >> 8) as i32;
    a = t; n = t;
    // 7DE4 CLC
    c = 0;
    // 7DE5 ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7DE7 JMP $7DF8
    return u7df8(m, left - 32, a, x, y, n | c << 16 | v);
}

/// Collision_CheckThinWeaponVsMonster_Thresholds@CheckHorizontal
pub(super) fn u7dea(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x7DEA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7DEA LDA $0070,Y
    let t = m.w(y + 0x0070); left -= (y + 0x70 >> 8) as i32;
    a = t; n = t;
    // 7DED CLC
    c = 0;
    // 7DEE ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7DF0 STA $04
    m.set_w(0x04, a);
    // 7DF2 LDA $0084,Y
    let t = m.w(y + 0x0084); left -= (y + 0x84 >> 8) as i32;
    a = t; n = t;
    // 7DF5 CLC
    c = 0;
    // 7DF6 ADC #$06
    let t = 0x06;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return u7df8(m, left - 19, a, x, y, n | c << 16 | v);
}

/// Collision_CheckThinWeaponVsMonster_Thresholds@Test
pub(super) fn u7df8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x7DF8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7DF8 JMP $7BE2
    return u7be2(m, left - 3, a, x, y, f);
}

/// Collision_TestPoints
pub(super) fn u7dfb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7DFB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7DFB STA $0D
    m.set_w(0x0D, a);
    // 7DFD STA $0E
    m.set_w(0x0E, a);
    return u7dff(m, left - 6, a, x, y, f);
}

/// Collision_TestPointsWithThresholds
pub(super) fn u7dff(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x7DFF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7DFF LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 7E01 STA $06
    m.set_w(0x06, a);
    // 7E03 LDY $00
    let t = m.w(0x00);
    y = t; n = t;
    // 7E05 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 7E07 SEC
    c = 1;
    // 7E08 SBC $04
    let t = m.w(0x04);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7E0A JSR $701F
    m.push(0x7E); m.push(0x0C);
    return u701f(m, left - 22, a, x, y, n | c << 16 | v);
}

pub(super) fn u7e0d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x7E0D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7E0D STA $0A
    m.set_w(0x0A, a);
    // 7E0F CMP $0D
    let t = m.w(0x0D);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7E11 BCS $7E23
    if c != 0 { return u7e23(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 7E13 LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // 7E15 SEC
    c = 1;
    // 7E16 SBC $05
    let t = m.w(0x05);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 7E18 JSR $701F
    m.push(0x7E); m.push(0x1A);
    return u701f(m, left - 22, a, x, y, n | c << 16 | v);
}

pub(super) fn u7e1b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x7E1B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7E1B STA $0B
    m.set_w(0x0B, a);
    // 7E1D CMP $0E
    let t = m.w(0x0E);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7E1F BCS $7E23
    if c != 0 { return u7e23(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 7E21 INC $06
    let i = 0x06; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u7e23(m, left - 13, a, x, y, n | c << 16 | f & V);
}

/// Collision_TestPointsWithThresholds@ReturnValue
pub(super) fn u7e23(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x7E23); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7E23 LDA $06
    let t = m.w(0x06);
    a = t; n = t;
    // 7E25 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 3, a, x, y, n | f & !NZ, 0x7E25) }; return to(m, left - 9, a, x, y, n | f & !NZ, t);
}

/// Shove_Begin
pub(super) fn u7e26(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x7E26); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7E26 LDY $00
    let t = m.w(0x00);
    y = t; n = t;
    // 7E28 CPX #$0D
    let t = 0x0D;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 7E2A BCS $7E33
    if c != 0 { return u7e33(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 7E2C LDA $04B2,X
    let t = m.w(x + 0x04B2); left -= (x + 0xB2 >> 8) as i32;
    a = t; n = t;
    // 7E2F AND $09
    let t = m.w(0x09);
    a &= t; n = a;
    // 7E31 BNE $7E9D
    if n & 0xFF != 0 { return u7e9d(m, left - 17, a, x, y, n | c << 16 | f & V); }
    return u7e33(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Shove_Begin@CalcDir
pub(super) fn u7e33(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 40 { return out(m, left, a, x, y, f, 0x7E33); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7E33 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 7E35 STA $08
    m.set_w(0x08, a);
    // 7E37 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 7E39 STA $04
    m.set_w(0x04, a);
    // 7E3B LDA $0084,Y
    let t = m.w(y + 0x0084); left -= (y + 0x84 >> 8) as i32;
    a = t; n = t;
    // 7E3E STA $05
    m.set_w(0x05, a);
    // 7E40 CPY #$00
    let t = 0x00;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 7E42 BNE $7E51
    if n & 0xFF != 0 { return u7e51(m, left - 24, a, x, y, n | c << 16 | f & V); }
    // 7E44 LDA $0394
    let t = m.w(0x394);
    a = t; n = t;
    // 7E47 BEQ $7E51
    if n & 0xFF == 0 { return u7e51(m, left - 30, a, x, y, n | c << 16 | f & V); }
    // 7E49 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 7E4B AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 7E4D BNE $7E57
    if n & 0xFF != 0 { return u7e57(m, left - 37, a, x, y, n | c << 16 | f & V); }
    // 7E4F BEQ $7E64
    if n & 0xFF == 0 { return u7e64(m, left - 39, a, x, y, n | c << 16 | f & V); }
    return u7e51(m, left - 38, a, x, y, n | c << 16 | f & V);
}

/// Shove_Begin@UseDistance
pub(super) fn u7e51(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x7E51); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7E51 LDA $0B
    let t = m.w(0x0B);
    a = t; n = t;
    // 7E53 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7E55 BCS $7E64
    if c != 0 { return u7e64(m, left - 8, a, x, y, n | c << 16 | f & V); }
    return u7e57(m, left - 7, a, x, y, n | c << 16 | f & V);
}

/// Shove_Begin@CheckHorizontal
pub(super) fn u7e57(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x7E57); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7E57 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 7E59 STA $08
    m.set_w(0x08, a);
    // 7E5B LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 7E5D STA $04
    m.set_w(0x04, a);
    // 7E5F LDA $0070,Y
    let t = m.w(y + 0x0070); left -= (y + 0x70 >> 8) as i32;
    a = t; n = t;
    // 7E62 STA $05
    m.set_w(0x05, a);
    return u7e64(m, left - 19, a, x, y, n | f & !NZ);
}

/// Shove_Begin@CheckVertical
pub(super) fn u7e64(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x7E64); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7E64 LDA $04
    let t = m.w(0x04);
    a = t; n = t;
    // 7E66 CMP $05
    let t = m.w(0x05);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7E68 BCS $7E6C
    if c != 0 { return u7e6c(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 7E6A LSR $08
    let i = 0x08; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    return u7e6c(m, left - 13, a, x, y, n | c << 16 | f & V);
}

/// Shove_Begin@CheckDefender
pub(super) fn u7e6c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 61 { return out(m, left, a, x, y, f, 0x7E6C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7E6C CPY #$00
    let t = 0x00;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 7E6E BNE $7E9E
    if n & 0xFF != 0 { return u7e9e(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 7E70 LDA $04F0
    let t = m.w(0x4F0);
    a = t; n = t;
    // 7E73 BNE $7E9D
    if n & 0xFF != 0 { return u7e9d(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 7E75 LDA $08
    let t = m.w(0x08);
    a = t; n = t;
    // 7E77 ORA #$80
    let t = 0x80;
    a |= t; n = a;
    // 7E79 STA $C0
    m.set_w(0xC0, a);
    // 7E7B LDA #$18
    let t = 0x18;
    a = t; n = t;
    // 7E7D STA $04F0
    m.set_w(0x4F0, a);
    // 7E80 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 7E82 STA $D3
    m.set_w(0xD3, a);
    // 7E84 CPX #$0D
    let t = 0x0D;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 7E86 BCS $7E9D
    if c != 0 { return u7e9d(m, left - 34, a, x, y, n | c << 16 | f & V); }
    // 7E88 LDA $04BF,X
    let t = m.w(x + 0x04BF); left -= (x + 0xBF >> 8) as i32;
    a = t; n = t;
    // 7E8B AND #$80
    let t = 0x80;
    a &= t; n = a;
    // 7E8D BNE $7E9D
    if n & 0xFF != 0 { return u7e9d(m, left - 42, a, x, y, n | c << 16 | f & V); }
    // 7E8F LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 7E92 CMP #$12
    let t = 0x12;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7E94 BEQ $7E9D
    if n & 0xFF == 0 { return u7e9d(m, left - 50, a, x, y, n | c << 16 | f & V); }
    // 7E96 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 7E98 JSR $7013
    m.push(0x7E); m.push(0x9A);
    return u7013(m, left - 59, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u7e9b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x7E9B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7E9B STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    return u7e9d(m, left - 4, a, x, y, f);
}

/// Shove_Begin@Exit
pub(super) fn u7e9d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7E9D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7E9D RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x7E9D) }; return to(m, left - 6, a, x, y, f, t);
}

/// Shove_Begin@MonsterDefender
pub(super) fn u7e9e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x7E9E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7E9E LDA $0098,Y
    let t = m.w(y + 0x0098); left -= (y + 0x98 >> 8) as i32;
    a = t; n = t;
    // 7EA1 STA $08
    m.set_w(0x08, a);
    // 7EA3 LDA $04BF,X
    let t = m.w(x + 0x04BF); left -= (x + 0xBF >> 8) as i32;
    a = t; n = t;
    // 7EA6 AND #$80
    let t = 0x80;
    a &= t; n = a;
    // 7EA8 BEQ $7EB0
    if n & 0xFF == 0 { return u7eb0(m, left - 16, a, x, y, n | f & !NZ); }
    // 7EAA LDA $08
    let t = m.w(0x08);
    a = t; n = t;
    // 7EAC ORA #$40
    let t = 0x40;
    a |= t; n = a;
    // 7EAE STA $08
    m.set_w(0x08, a);
    return u7eb0(m, left - 23, a, x, y, n | f & !NZ);
}

/// Shove_Begin@CheckInvincible
pub(super) fn u7eb0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x7EB0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7EB0 LDA $04F0,X
    let t = m.w(x + 0x04F0); left -= (x + 0xF0 >> 8) as i32;
    a = t; n = t;
    // 7EB3 BNE $7EE0
    if n & 0xFF != 0 { return u7ee0(m, left - 7, a, x, y, n | f & !NZ); }
    // 7EB5 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 7EB8 CMP #$33
    let t = 0x33;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7EBA BEQ $7EC0
    if n & 0xFF == 0 { return u7ec0(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 7EBC CMP #$34
    let t = 0x34;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7EBE BNE $7ED1
    if n & 0xFF != 0 { return u7ed1(m, left - 19, a, x, y, n | c << 16 | f & V); }
    return u7ec0(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Shove_Begin@Gohma
pub(super) fn u7ec0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x7EC0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7EC0 LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // 7EC2 CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7EC4 BEQ $7ECA
    if n & 0xFF == 0 { return u7eca(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 7EC6 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7EC8 BNE $7EE0
    if n & 0xFF != 0 { return u7ee0(m, left - 12, a, x, y, n | c << 16 | f & V); }
    return u7eca(m, left - 11, a, x, y, n | c << 16 | f & V);
}

/// Shove_Begin@CheckEyeOpen
pub(super) fn u7eca(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x7ECA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7ECA LDA $046B,X
    let t = m.w(x + 0x046B); left -= (x + 0x6B >> 8) as i32;
    a = t; n = t;
    // 7ECD CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 7ECF BNE $7EE0
    if n & 0xFF != 0 { return u7ee0(m, left - 9, a, x, y, n | c << 16 | f & V); }
    return u7ed1(m, left - 8, a, x, y, n | c << 16 | f & V);
}

/// Shove_Begin@SetShoveDir
pub(super) fn u7ed1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x7ED1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7ED1 LDA $08
    let t = m.w(0x08);
    a = t; n = t;
    // 7ED3 ORA #$80
    let t = 0x80;
    a |= t; n = a;
    // 7ED5 STA $C0,X
    m.set_w(x + 0xC0 & 0xFF, a);
    // 7ED7 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // 7ED9 STA $D3,X
    m.set_w(x + 0xD3 & 0xFF, a);
    // 7EDB LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 7EDD STA $04F0,X
    m.set_w(x + 0x04F0, a);
    return u7ee0(m, left - 22, a, x, y, n | f & !NZ);
}

/// Shove_Begin@ExitMonster
pub(super) fn u7ee0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x7EE0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 7EE0 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x7EE0) }; return to(m, left - 6, a, x, y, f, t);
}
