// Written by `cargo run -p units -- write` from the ROM and zelda-asm's labels; never edited. See `zcore::units`.
use super::*;

/// Reset_RunGame
pub(super) fn ue440(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xE440); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E440 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // E442 STA $F4
    m.set_w(0xF4, a);
    // E444 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // E446 JSR $FFAC
    m.push(0xE4); m.push(0x48);
    return uffac(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn ue449(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE449); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E449 JSR $B4AC
    m.push(0xE4); m.push(0x4B);
    return to(m, left - 6, a, x, y, f, 0xB4AC);
}

pub(super) fn ue44c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE44C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E44C JSR $B4E8
    m.push(0xE4); m.push(0x4E);
    return to(m, left - 6, a, x, y, f, 0xB4E8);
}

pub(super) fn ue44f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE44F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E44F JSR $E45E
    m.push(0xE4); m.push(0x51);
    return ue45e(m, left - 6, a, x, y, f);
}

pub(super) fn ue452(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xE452); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E452 LDA $FF
    let t = m.w(0xFF);
    a = t; n = t;
    // E454 ORA #$A0
    let t = 0xA0;
    a |= t; n = a;
    // E456 STA $2000
    left = m.chip_write(left - 8, 0x2000, a);
    return ue459(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue459(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xE459); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E459 STA $FF
    m.set_w(0xFF, a);
    return out(m, left - 3, a, x, y, f, 0xE45B);
}

/// Reset_ClearAudioAndVideo
pub(super) fn ue45e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE45E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E45E LDA #$00
    let t = 0x00;
    a = t; n = t;
    // E460 STA $4011
    left = m.chip_write(left - 5, 0x4011, a);
    return ue463(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue463(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE463); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E463 LDA #$0F
    let t = 0x0F;
    a = t; n = t;
    // E465 STA $4015
    left = m.chip_write(left - 5, 0x4015, a);
    return ue468(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue468(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE468); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E468 LDA #$06
    let t = 0x06;
    a = t; n = t;
    // E46A STA $2001
    left = m.chip_write(left - 5, 0x2001, a);
    return ue46d(m, left, a, x, y, n | f & !NZ);
}

/// Ppu_TurnOffVideoAndClearNameTables
pub(super) fn ue46d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE46D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E46D JSR $E5F7
    m.push(0xE4); m.push(0x6F);
    return ue5f7(m, left - 6, a, x, y, f);
}

pub(super) fn ue470(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE470); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E470 JSR $E580
    m.push(0xE4); m.push(0x72);
    return ue580(m, left - 6, a, x, y, f);
}

pub(super) fn ue473(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE473); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E473 JSR $E625
    m.push(0xE4); m.push(0x75);
    return ue625(m, left - 6, a, x, y, f);
}

pub(super) fn ue476(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xE476); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E476 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // E478 JSR $E47D
    m.push(0xE4); m.push(0x7A);
    return ue47d(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ue47b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xE47B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E47B LDA #$28
    let t = 0x28;
    a = t; n = t;
    return ue47d(m, left - 2, a, x, y, n | f & !NZ);
}

/// Ppu_ClearNameTableAtHiAddr
pub(super) fn ue47d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xE47D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E47D LDX #$24
    let t = 0x24;
    x = t; n = t;
    // E47F LDY #$00
    let t = 0x00;
    y = t; n = t;
    // E481 JMP $E594
    return ue594(m, left - 7, a, x, y, n | f & !NZ);
}

/// Nmi_Isr
pub(super) fn ue484(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xE484); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E484 LDA $FF
    let t = m.w(0xFF);
    a = t; n = t;
    // E486 LDX $5C
    let t = m.w(0x5C);
    x = t; n = t;
    // E488 BEQ $E48C
    if n & 0xFF == 0 { return ue48c(m, left - 9, a, x, y, n | f & !NZ); }
    // E48A EOR #$02
    let t = 0x02;
    a ^= t; n = a;
    return ue48c(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn ue48c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xE48C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E48C AND #$7F
    let t = 0x7F;
    a &= t; n = a;
    // E48E STA $FF
    m.set_w(0xFF, a);
    // E490 AND #$7E
    let t = 0x7E;
    a &= t; n = a;
    // E492 STA $2000
    left = m.chip_write(left - 10, 0x2000, a);
    return ue495(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue495(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xE495); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E495 LDA $FE
    let t = m.w(0xFE);
    a = t; n = t;
    // E497 LDY $E3
    let t = m.w(0xE3);
    y = t; n = t;
    // E499 BNE $E4A3
    if n & 0xFF != 0 { return ue4a3(m, left - 9, a, x, y, n | f & !NZ); }
    // E49B LDY $14
    let t = m.w(0x14);
    y = t; n = t;
    // E49D BNE $E4A5
    if n & 0xFF != 0 { return ue4a5(m, left - 14, a, x, y, n | f & !NZ); }
    // E49F LDY $17
    let t = m.w(0x17);
    y = t; n = t;
    // E4A1 BNE $E4A5
    if n & 0xFF != 0 { return ue4a5(m, left - 19, a, x, y, n | f & !NZ); }
    return ue4a3(m, left - 18, a, x, y, n | f & !NZ);
}

/// Nmi_Isr@EnableAllVideo
pub(super) fn ue4a3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xE4A3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E4A3 ORA #$1E
    let t = 0x1E;
    a |= t; n = a;
    return ue4a5(m, left - 2, a, x, y, n | f & !NZ);
}

/// Nmi_Isr@SetPpuMask
pub(super) fn ue4a5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xE4A5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E4A5 STA $2001
    left = m.chip_write(left - 3, 0x2001, a);
    return ue4a8(m, left, a, x, y, f);
}

pub(super) fn ue4a8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xE4A8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E4A8 STA $FE
    m.set_w(0xFE, a);
    // E4AA LDA #$00
    let t = 0x00;
    a = t; n = t;
    // E4AC STA $2003
    left = m.chip_write(left - 8, 0x2003, a);
    return ue4af(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue4af(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE4AF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E4AF LDA #$02
    let t = 0x02;
    a = t; n = t;
    // E4B1 STA $4014
    left = m.chip_write(left - 5, 0x4014, a);
    return ue4b4(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue4b4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE4B4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E4B4 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // E4B6 STA $2005
    left = m.chip_write(left - 5, 0x2005, a);
    return ue4b9(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue4b9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xE4B9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E4B9 STA $2005
    left = m.chip_write(left - 3, 0x2005, a);
    return ue4bc(m, left, a, x, y, f);
}

pub(super) fn ue4bc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xE4BC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E4BC LDA #$06
    let t = 0x06;
    a = t; n = t;
    // E4BE JSR $FFAC
    m.push(0xE4); m.push(0xC0);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ue4c1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE4C1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E4C1 JSR $A080
    m.push(0xE4); m.push(0xC3);
    return to(m, left - 6, a, x, y, f, 0xA080);
}

pub(super) fn ue4c4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE4C4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E4C4 LDA #$3F
    let t = 0x3F;
    a = t; n = t;
    // E4C6 STA $2006
    left = m.chip_write(left - 5, 0x2006, a);
    return ue4c9(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue4c9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE4C9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E4C9 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // E4CB STA $2006
    left = m.chip_write(left - 5, 0x2006, a);
    return ue4ce(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue4ce(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xE4CE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E4CE STA $2006
    left = m.chip_write(left - 3, 0x2006, a);
    return ue4d1(m, left, a, x, y, f);
}

pub(super) fn ue4d1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xE4D1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E4D1 STA $2006
    left = m.chip_write(left - 3, 0x2006, a);
    return ue4d4(m, left, a, x, y, f);
}

/// Nmi_Isr@WaitVBlankEnd
pub(super) fn ue4d4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xE4D4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E4D4 LDA $2002
    let t; (left, t) = m.chip_read(left - 3, 0x2002);
    a = t; n = t;
    return ue4d7(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue4d7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xE4D7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E4D7 AND #$40
    let t = 0x40;
    a &= t; n = a;
    // E4D9 BNE $E4D4
    if n & 0xFF != 0 { left = m.pass_over(left - 5, 9, 0x40, a); return ue4d4(m, left, a, x, y, n | f & !NZ); }
    // E4DB LDA $2002
    let t; (left, t) = m.chip_read(left - 7, 0x2002);
    a = t; n = t;
    return ue4de(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue4de(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xE4DE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E4DE LDA $E3
    let t = m.w(0xE3);
    a = t; n = t;
    // E4E0 BEQ $E4EA
    if n & 0xFF == 0 { return ue4ea(m, left - 6, a, x, y, n | f & !NZ); }
    // E4E2 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // E4E4 JSR $FFAC
    m.push(0xE4); m.push(0xE6);
    return uffac(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn ue4e7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE4E7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E4E7 JSR $8521
    m.push(0xE4); m.push(0xE9);
    return to(m, left - 6, a, x, y, f, 0x8521);
}

/// Nmi_Isr@CheckScroll
pub(super) fn ue4ea(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0xE4EA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E4EA LDA $11
    let t = m.w(0x11);
    a = t; n = t;
    // E4EC BEQ $E518
    if n & 0xFF == 0 { return ue518(m, left - 7, a, x, y, n | f & !NZ); }
    // E4EE LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // E4F0 BEQ $E506
    if n & 0xFF == 0 { return ue506(m, left - 12, a, x, y, n | f & !NZ); }
    // E4F2 CMP #$05
    let t = 0x05;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // E4F4 BEQ $E506
    if n & 0xFF == 0 { return ue506(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // E4F6 CMP #$09
    let t = 0x09;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // E4F8 BEQ $E506
    if n & 0xFF == 0 { return ue506(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // E4FA CMP #$0B
    let t = 0x0B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // E4FC BEQ $E506
    if n & 0xFF == 0 { return ue506(m, left - 24, a, x, y, n | c << 16 | f & V); }
    // E4FE CMP #$0C
    let t = 0x0C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // E500 BEQ $E506
    if n & 0xFF == 0 { return ue506(m, left - 27, a, x, y, n | c << 16 | f & V); }
    // E502 CMP #$13
    let t = 0x13;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // E504 BNE $E518
    if n & 0xFF != 0 { return ue518(m, left - 31, a, x, y, n | c << 16 | f & V); }
    return ue506(m, left - 30, a, x, y, n | c << 16 | f & V);
}

/// Nmi_Isr@SetScroll
pub(super) fn ue506(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xE506); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E506 LDA $2002
    let t; (left, t) = m.chip_read(left - 3, 0x2002);
    a = t; n = t;
    return ue509(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue509(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xE509); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E509 LDA $FD
    let t = m.w(0xFD);
    a = t; n = t;
    // E50B STA $2005
    left = m.chip_write(left - 6, 0x2005, a);
    return ue50e(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue50e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xE50E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E50E LDA $FC
    let t = m.w(0xFC);
    a = t; n = t;
    // E510 STA $2005
    left = m.chip_write(left - 6, 0x2005, a);
    return ue513(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue513(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xE513); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E513 LDA $FF
    let t = m.w(0xFF);
    a = t; n = t;
    // E515 STA $2000
    left = m.chip_write(left - 6, 0x2000, a);
    return ue518(m, left, a, x, y, n | f & !NZ);
}

/// Nmi_Isr@UpdateTimers
pub(super) fn ue518(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0xE518); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E518 LDA $E1
    let t = m.w(0xE1);
    a = t; n = t;
    // E51A ORA $E0
    let t = m.w(0xE0);
    a |= t; n = a;
    // E51C BNE $E53B
    if n & 0xFF != 0 { return ue53b(m, left - 9, a, x, y, n | f & !NZ); }
    // E51E LDX #$26
    let t = 0x26;
    x = t; n = t;
    // E520 LDA #$3C
    let t = 0x3C;
    a = t; n = t;
    // E522 LDY #$4E
    let t = 0x4E;
    y = t; n = t;
    // E524 STX $00
    m.set_w(0x00, x);
    // E526 DEC $00,X
    let i = x + 0x00 & 0xFF; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // E528 BPL $E52F
    if n & N == 0 { return ue52f(m, left - 26, a, x, y, n | f & !NZ); }
    // E52A LDA #$09
    let t = 0x09;
    a = t; n = t;
    // E52C STA $00,X
    m.set_w(x + 0x00 & 0xFF, a);
    // E52E TYA
    a = y; n = a;
    return ue52f(m, left - 33, a, x, y, n | f & !NZ);
}

/// Nmi_Isr@DecTimers
pub(super) fn ue52f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xE52F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E52F TAX
    x = a; n = x;
    return ue530(m, left - 2, a, x, y, n | f & !NZ);
}

/// Nmi_Isr@LoopTimer
pub(super) fn ue530(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xE530); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E530 LDA $00,X
    let t = m.w(x + 0x00 & 0xFF);
    a = t; n = t;
    // E532 BEQ $E536
    if n & 0xFF == 0 { return ue536(m, left - 7, a, x, y, n | f & !NZ); }
    // E534 DEC $00,X
    let i = x + 0x00 & 0xFF; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return ue536(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn ue536(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xE536); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E536 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // E537 CPX $00
    let t = m.w(0x00);
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // E539 BNE $E530
    if n & 0xFF != 0 { return ue530(m, left - 8, a, x, y, n | c << 16 | f & V); }
    return ue53b(m, left - 7, a, x, y, n | c << 16 | f & V);
}

/// Nmi_Isr@CheckInput
pub(super) fn ue53b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xE53B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E53B LDA $E3
    let t = m.w(0xE3);
    a = t; n = t;
    // E53D BNE $E542
    if n & 0xFF != 0 { return ue542(m, left - 6, a, x, y, n | f & !NZ); }
    // E53F JSR $E62D
    m.push(0xE5); m.push(0x41);
    return ue62d(m, left - 11, a, x, y, n | f & !NZ);
}

/// Nmi_Isr@ScrambleRandom
pub(super) fn ue542(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0xE542); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E542 LDX #$18
    let t = 0x18;
    x = t; n = t;
    // E544 LDY #$0D
    let t = 0x0D;
    y = t; n = t;
    // E546 LDA $00,X
    let t = m.w(x + 0x00 & 0xFF);
    a = t; n = t;
    // E548 AND #$02
    let t = 0x02;
    a &= t; n = a;
    // E54A STA $00
    m.set_w(0x00, a);
    // E54C LDA $01,X
    let t = m.w(x + 0x01 & 0xFF);
    a = t; n = t;
    // E54E AND #$02
    let t = 0x02;
    a &= t; n = a;
    // E550 EOR $00
    let t = m.w(0x00);
    a ^= t; n = a;
    // E552 CLC
    c = 0;
    // E553 BEQ $E556
    if n & 0xFF == 0 { return ue556(m, left - 27, a, x, y, n | c << 16 | f & V); }
    // E555 SEC
    c = 1;
    return ue556(m, left - 28, a, x, y, n | c << 16 | f & V);
}

/// Nmi_Isr@LoopRandom
pub(super) fn ue556(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xE556); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E556 ROR $00,X
    let i = x + 0x00 & 0xFF; let t = m.w(i); let k = c; c = t & 1; let t = t >> 1 | k << 7; m.set_w(i, t); n = t;
    // E558 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // E559 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // E55A BNE $E556
    if n & 0xFF != 0 { return ue556(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // E55C LDA #$00
    let t = 0x00;
    a = t; n = t;
    // E55E JSR $FFAC
    m.push(0xE5); m.push(0x60);
    return uffac(m, left - 20, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ue561(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE561); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E561 JSR $9825
    m.push(0xE5); m.push(0x63);
    return to(m, left - 6, a, x, y, f, 0x9825);
}

pub(super) fn ue564(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xE564); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E564 INC $15
    let i = 0x15; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // E566 LDA $11
    let t = m.w(0x11);
    a = t; n = t;
    // E568 BNE $E570
    if n & 0xFF != 0 { return ue570(m, left - 11, a, x, y, n | f & !NZ); }
    // E56A JSR $E8F8
    m.push(0xE5); m.push(0x6C);
    return ue8f8(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn ue56d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xE56D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E56D JMP $E573
    return ue573(m, left - 3, a, x, y, f);
}

/// Nmi_Isr@Update
pub(super) fn ue570(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE570); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E570 JSR $EB30
    m.push(0xE5); m.push(0x72);
    return ueb30(m, left - 6, a, x, y, f);
}

/// Nmi_Isr@EnableNMI
pub(super) fn ue573(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xE573); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E573 LDA $2002
    let t; (left, t) = m.chip_read(left - 3, 0x2002);
    a = t; n = t;
    return ue576(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue576(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xE576); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E576 LDA $FF
    let t = m.w(0xFF);
    a = t; n = t;
    // E578 ORA #$80
    let t = 0x80;
    a |= t; n = a;
    // E57A STA $2000
    left = m.chip_write(left - 8, 0x2000, a);
    return ue57d(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue57d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xE57D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E57D STA $FF
    m.set_w(0xFF, a);
    return out(m, left - 3, a, x, y, f, 0xE57F);
}

/// Ppu_ResetRegisters
pub(super) fn ue580(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE580); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E580 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // E582 STA $2005
    left = m.chip_write(left - 5, 0x2005, a);
    return ue585(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue585(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xE585); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E585 STA $FD
    m.set_w(0xFD, a);
    // E587 STA $2005
    left = m.chip_write(left - 6, 0x2005, a);
    return ue58a(m, left, a, x, y, f);
}

pub(super) fn ue58a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xE58A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E58A STA $FC
    m.set_w(0xFC, a);
    // E58C LDA #$30
    let t = 0x30;
    a = t; n = t;
    // E58E STA $2000
    left = m.chip_write(left - 8, 0x2000, a);
    return ue591(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue591(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xE591); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E591 STA $FF
    m.set_w(0xFF, a);
    // E593 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 3, a, x, y, f, 0xE593) }; return to(m, left - 9, a, x, y, f, t);
}

/// Ppu_ClearNameTable
pub(super) fn ue594(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xE594); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E594 STA $00
    m.set_w(0x00, a);
    // E596 STX $01
    m.set_w(0x01, x);
    // E598 STY $02
    m.set_w(0x02, y);
    // E59A LDA $2002
    let t; (left, t) = m.chip_read(left - 12, 0x2002);
    a = t; n = t;
    return ue59d(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue59d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xE59D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E59D LDA $FF
    let t = m.w(0xFF);
    a = t; n = t;
    // E59F AND #$FB
    let t = 0xFB;
    a &= t; n = a;
    // E5A1 STA $2000
    left = m.chip_write(left - 8, 0x2000, a);
    return ue5a4(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue5a4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xE5A4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E5A4 STA $FF
    m.set_w(0xFF, a);
    // E5A6 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // E5A8 STA $2006
    left = m.chip_write(left - 9, 0x2006, a);
    return ue5ab(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue5ab(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE5AB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E5AB LDY #$00
    let t = 0x00;
    y = t; n = t;
    // E5AD STY $2006
    left = m.chip_write(left - 5, 0x2006, y);
    return ue5b0(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue5b0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xE5B0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E5B0 LDX #$04
    let t = 0x04;
    x = t; n = t;
    // E5B2 CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // E5B4 BCS $E5B8
    if c != 0 { return ue5b8(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // E5B6 LDX $02
    let t = m.w(0x02);
    x = t; n = t;
    return ue5b8(m, left - 9, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ue5b8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xE5B8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E5B8 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // E5BA LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    return ue5bc(m, left - 5, a, x, y, n | f & !NZ);
}

/// Ppu_ClearNameTable@LoopTile
pub(super) fn ue5bc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xE5BC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E5BC STA $2007
    left = m.chip_write(left - 3, 0x2007, a);
    return ue5bf(m, left, a, x, y, f);
}

pub(super) fn ue5bf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xE5BF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E5BF DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // E5C0 BNE $E5BC
    if n & 0xFF != 0 { return ue5bc(m, left - 5, a, x, y, n | f & !NZ); }
    // E5C2 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // E5C3 BNE $E5BC
    if n & 0xFF != 0 { return ue5bc(m, left - 9, a, x, y, n | f & !NZ); }
    // E5C5 LDY $02
    let t = m.w(0x02);
    y = t; n = t;
    // E5C7 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // E5C9 CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // E5CB BCC $E5DF
    if c == 0 { return ue5df(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // E5CD ADC #$02
    let t = 0x02;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // E5CF STA $2006
    left = m.chip_write(left - 23, 0x2006, a);
    return ue5d2(m, left, a, x, y, n | c << 16 | v);
}

pub(super) fn ue5d2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE5D2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E5D2 LDA #$C0
    let t = 0xC0;
    a = t; n = t;
    // E5D4 STA $2006
    left = m.chip_write(left - 5, 0x2006, a);
    return ue5d7(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue5d7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xE5D7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E5D7 LDX #$40
    let t = 0x40;
    x = t; n = t;
    return ue5d9(m, left - 2, a, x, y, n | f & !NZ);
}

/// Ppu_ClearNameTable@LoopAttr
pub(super) fn ue5d9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xE5D9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E5D9 STY $2007
    left = m.chip_write(left - 3, 0x2007, y);
    return ue5dc(m, left, a, x, y, f);
}

pub(super) fn ue5dc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xE5DC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E5DC DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // E5DD BNE $E5D9
    if n & 0xFF != 0 { return ue5d9(m, left - 5, a, x, y, n | f & !NZ); }
    return ue5df(m, left - 4, a, x, y, n | f & !NZ);
}

/// Ppu_ClearNameTable@RestoreX
pub(super) fn ue5df(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xE5DF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E5DF LDX $01
    let t = m.w(0x01);
    x = t; n = t;
    // E5E1 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 3, a, x, y, n | f & !NZ, 0xE5E1) }; return to(m, left - 9, a, x, y, n | f & !NZ, t);
}

/// Util_TableJump
pub(super) fn ue5e2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 45 { return out(m, left, a, x, y, f, 0xE5E2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E5E2 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // E5E3 TAY
    y = a; n = y;
    // E5E4 PLA
    a = m.pull(); n = a;
    // E5E5 STA $00
    m.set_w(0x00, a);
    // E5E7 PLA
    a = m.pull(); n = a;
    // E5E8 STA $01
    m.set_w(0x01, a);
    // E5EA INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // E5EB LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 20, a, x, y, n | c << 16 | f & V, 0xE5EB) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // E5ED STA $02
    m.set_w(0x02, a);
    // E5EF INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // E5F0 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 30, a, x, y, n | c << 16 | f & V, 0xE5F0) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // E5F2 STA $03
    m.set_w(0x03, a);
    // E5F4 JMP ($0002)
    let Some(t) = code_at(m.w(0x002) | m.w(0x003) << 8) else { return out(m, left - 38, a, x, y, n | c << 16 | f & V, 0xE5F4) }; return to(m, left - 43, a, x, y, n | c << 16 | f & V, t);
}

/// Sprite_HideAll
pub(super) fn ue5f7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xE5F7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E5F7 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // E5F9 LDX #$40
    let t = 0x40;
    x = t; n = t;
    return ue5fb(m, left - 4, a, x, y, n | f & !NZ);
}

/// Sprite_HideAll@Loop
pub(super) fn ue5fb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0xE5FB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E5FB LDA #$F8
    let t = 0xF8;
    a = t; n = t;
    // E5FD STA $0200,Y
    m.set_w(y + 0x0200, a);
    // E600 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // E601 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // E602 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // E603 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // E604 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // E605 BNE $E5FB
    if n & 0xFF != 0 { return ue5fb(m, left - 21, a, x, y, n | f & !NZ); }
    // E607 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 19, a, x, y, n | f & !NZ, 0xE607) }; return to(m, left - 25, a, x, y, n | f & !NZ, t);
}

/// Util_ClearRam0300UpTo
pub(super) fn ue608(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xE608); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E608 STA $01
    m.set_w(0x01, a);
    // E60A LDA #$00
    let t = 0x00;
    a = t; n = t;
    // E60C STA $00
    m.set_w(0x00, a);
    return ue60e(m, left - 8, a, x, y, n | f & !NZ);
}

/// Util_ClearRam0300UpTo@Loop
pub(super) fn ue60e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0xE60E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E60E LDA #$00
    let t = 0x00;
    a = t; n = t;
    // E610 STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 2, a, x, y, n | f & !NZ, 0xE610) }
    // E612 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // E613 CPY #$FF
    let t = 0xFF;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // E615 BNE $E60E
    if n & 0xFF != 0 { return ue60e(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // E617 DEC $01
    let i = 0x01; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // E619 LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // E61B CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // E61D BCS $E60E
    if c != 0 { return ue60e(m, left - 27, a, x, y, n | c << 16 | f & V); }
    // E61F LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // E621 STA $0302
    m.set_w(0x302, a);
    // E624 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 32, a, x, y, n | c << 16 | f & V, 0xE624) }; return to(m, left - 38, a, x, y, n | c << 16 | f & V, t);
}

/// Ppu_TurnOffAllVideo
pub(super) fn ue625(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE625); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E625 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // E627 STA $2001
    left = m.chip_write(left - 5, 0x2001, a);
    return ue62a(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue62a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xE62A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E62A STA $FE
    m.set_w(0xFE, a);
    // E62C RTS
    let Some(t) = m.pull_return() else { return out(m, left - 3, a, x, y, f, 0xE62C) }; return to(m, left - 9, a, x, y, f, t);
}

/// Input_ReadControllers
pub(super) fn ue62d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE62D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E62D LDA #$01
    let t = 0x01;
    a = t; n = t;
    // E62F STA $4016
    left = m.chip_write(left - 5, 0x4016, a);
    return ue632(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue632(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE632); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E632 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // E634 STA $4016
    left = m.chip_write(left - 5, 0x4016, a);
    return ue637(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue637(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xE637); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E637 STA $03
    m.set_w(0x03, a);
    // E639 STA $04
    m.set_w(0x04, a);
    // E63B TAX
    x = a; n = x;
    // E63C JSR $E640
    m.push(0xE6); m.push(0x3E);
    return ue640(m, left - 14, a, x, y, n | f & !NZ);
}

pub(super) fn ue63f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xE63F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E63F INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    return ue640(m, left - 2, a, x, y, n | f & !NZ);
}

/// Input_ReadOneController
pub(super) fn ue640(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xE640); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E640 STA $02
    m.set_w(0x02, a);
    // E642 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // E644 STA $4016
    left = m.chip_write(left - 8, 0x4016, a);
    return ue647(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue647(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE647); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E647 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // E649 STA $4016
    left = m.chip_write(left - 5, 0x4016, a);
    return ue64c(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue64c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xE64C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E64C LDY #$08
    let t = 0x08;
    y = t; n = t;
    return ue64e(m, left - 2, a, x, y, n | f & !NZ);
}

/// Input_ReadOneController@Read
pub(super) fn ue64e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xE64E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E64E LDA $4016,X
    if x + 0x16 > 0xFF { return out(m, left, a, x, y, f, 0xE64E); }
    let t; (left, t) = m.chip_read(left - 3, x + 0x4016);
    a = t; n = t;
    return ue651(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ue651(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 82 { return out(m, left, a, x, y, f, 0xE651); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E651 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // E652 ROL $F8,X
    let i = x + 0xF8 & 0xFF; let t = m.w(i); let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; m.set_w(i, t); n = t;
    // E654 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // E655 ROL $00
    let i = 0x00; let t = m.w(i); let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; m.set_w(i, t); n = t;
    // E657 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // E658 BNE $E64E
    if n & 0xFF != 0 { return ue64e(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // E65A LDA $F8,X
    let t = m.w(x + 0xF8 & 0xFF);
    a = t; n = t;
    // E65C CMP $02
    let t = m.w(0x02);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // E65E BNE $E640
    if n & 0xFF != 0 { return ue640(m, left - 29, a, x, y, n | c << 16 | f & V); }
    // E660 INC $03,X
    let i = x + 0x03 & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // E662 LDY $03,X
    let t = m.w(x + 0x03 & 0xFF);
    y = t; n = t;
    // E664 CPY #$02
    let t = 0x02;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // E666 BCC $E640
    if c == 0 { return ue640(m, left - 43, a, x, y, n | c << 16 | f & V); }
    // E668 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // E66A ORA $F8,X
    let t = m.w(x + 0xF8 & 0xFF);
    a |= t; n = a;
    // E66C STA $F8,X
    m.set_w(x + 0xF8 & 0xFF, a);
    // E66E PHA
    m.push(a);
    // E66F EOR $FA,X
    let t = m.w(x + 0xFA & 0xFF);
    a ^= t; n = a;
    // E671 AND $F8,X
    let t = m.w(x + 0xF8 & 0xFF);
    a &= t; n = a;
    // E673 STA $F8,X
    m.set_w(x + 0xF8 & 0xFF, a);
    // E675 PLA
    a = m.pull(); n = a;
    // E676 STA $FA,X
    m.set_w(x + 0xFA & 0xFF, a);
    // E678 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 76, a, x, y, n | c << 16 | f & V, 0xE678) }; return to(m, left - 82, a, x, y, n | c << 16 | f & V, t);
}

/// StatusBar_UpdateTriforceMarker
pub(super) fn ue679(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xE679); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E679 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // E67B BEQ $E6CD
    if n & 0xFF == 0 { return ue6cd(m, left - 6, a, x, y, n | f & !NZ); }
    // E67D LDA #$05
    let t = 0x05;
    a = t; n = t;
    // E67F JSR $FFAC
    m.push(0xE6); m.push(0x81);
    return uffac(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn ue682(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE682); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E682 JSR $B5EB
    m.push(0xE6); m.push(0x84);
    return to(m, left - 6, a, x, y, f, 0xB5EB);
}

pub(super) fn ue685(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xE685); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E685 BEQ $E6CD
    if n & 0xFF == 0 { return ue6cd(m, left - 3, a, x, y, f); }
    // E687 LDA $6BAE
    let t = m.s(0x0BAE);
    a = t; n = t;
    // E68A LDX #$04
    let t = 0x04;
    x = t; n = t;
    // E68C JMP $71ED
    return to(m, left - 11, a, x, y, n | f & !NZ, 0x71ED);
}

/// Room_CalcNext
pub(super) fn ue68f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xE68F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E68F LDY $10
    let t = m.w(0x10);
    y = t; n = t;
    // E691 BEQ $E6B8
    if n & 0xFF == 0 { return ue6b8(m, left - 6, a, x, y, n | f & !NZ); }
    // E693 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // E695 STA $02
    m.set_w(0x02, a);
    // E697 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // E699 JSR $FFAC
    m.push(0xE6); m.push(0x9B);
    return uffac(m, left - 19, a, x, y, n | f & !NZ);
}

pub(super) fn ue69c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE69C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E69C JSR $A3F6
    m.push(0xE6); m.push(0x9E);
    return to(m, left - 6, a, x, y, f, 0xA3F6);
}

pub(super) fn ue69f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xE69F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E69F LDY $01
    let t = m.w(0x01);
    y = t; n = t;
    return ue6a1(m, left - 3, a, x, y, n | f & !NZ);
}

/// Room_CalcNext_Dispatch
pub(super) fn ue6a1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xE6A1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E6A1 STY $E7
    m.set_w(0xE7, y);
    // E6A3 JSR $E5E2
    m.push(0xE6); m.push(0xA5);
    return ue5e2(m, left - 9, a, x, y, f);
}

/// Room_CalcNext_OW
pub(super) fn ue6b8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xE6B8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E6B8 LDY $98
    let t = m.w(0x98);
    y = t; n = t;
    // E6BA LDA #$00
    let t = 0x00;
    a = t; n = t;
    // E6BC BEQ $E6A1
    if n & 0xFF == 0 { return ue6a1(m, left - 8, a, x, y, n | f & !NZ); }
    // E6BE ORA ($02,X)
    let Some(t) = m.read_at(m.pointer(x + 0x02 & 0xFF)) else { return out(m, left - 7, a, x, y, n | f & !NZ, 0xE6BE) };
    a |= t; n = a;
    return out(m, left - 13, a, x, y, n | f & !NZ, 0xE6C0);
}

/// RoomFlags_MarkVisited
pub(super) fn ue6c6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE6C6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E6C6 JSR $E6CE
    m.push(0xE6); m.push(0xC8);
    return ue6ce(m, left - 6, a, x, y, f);
}

pub(super) fn ue6c9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xE6C9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E6C9 ORA #$20
    let t = 0x20;
    a |= t; n = a;
    // E6CB STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 2, a, x, y, n | f & !NZ, 0xE6CB) }
    return ue6cd(m, left - 8, a, x, y, n | f & !NZ);
}

/// RoomFlags_MarkVisited_Return
pub(super) fn ue6cd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE6CD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E6CD RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xE6CD) }; return to(m, left - 6, a, x, y, f, t);
}

/// RoomFlags_Get
pub(super) fn ue6ce(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0xE6CE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E6CE LDA $6BAF
    let t = m.s(0x0BAF);
    a = t; n = t;
    // E6D1 STA $00
    m.set_w(0x00, a);
    // E6D3 LDA $6BB0
    let t = m.s(0x0BB0);
    a = t; n = t;
    // E6D6 STA $01
    m.set_w(0x01, a);
    // E6D8 LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // E6DA LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 17, a, x, y, n | f & !NZ, 0xE6DA) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // E6DC RTS
    let Some(t) = m.pull_return() else { return out(m, left - 22, a, x, y, n | f & !NZ, 0xE6DC) }; return to(m, left - 28, a, x, y, n | f & !NZ, t);
}

/// Item_DrawRoomItemOnMonster
pub(super) fn ue6dd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xE6DD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E6DD LDA $71
    let t = m.w(0x71);
    a = t; n = t;
    // E6DF STA $83
    m.set_w(0x83, a);
    // E6E1 LDA $85
    let t = m.w(0x85);
    a = t; n = t;
    // E6E3 STA $97
    m.set_w(0x97, a);
    // E6E5 JMP $E70C
    return ue70c(m, left - 15, a, x, y, n | f & !NZ);
}

/// Item_DrawObject_PopAndReturn
pub(super) fn ue6e8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xE6E8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E6E8 PLA
    a = m.pull(); n = a;
    return ue6e9(m, left - 4, a, x, y, n | f & !NZ);
}

pub(super) fn ue6e9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE6E9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E6E9 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xE6E9) }; return to(m, left - 6, a, x, y, f, t);
}

/// Item_MoveAndDrawRoomItem
pub(super) fn ue6ea(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE6EA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E6EA JSR $7314
    m.push(0xE6); m.push(0xEC);
    return to(m, left - 6, a, x, y, f, 0x7314);
}

pub(super) fn ue6ed(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0xE6ED); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E6ED BNE $E6E9
    if n & 0xFF != 0 { return ue6e9(m, left - 3, a, x, y, f); }
    // E6EF LDA $BF
    let t = m.w(0xBF);
    a = t; n = t;
    // E6F1 BMI $E6E9
    if n & N != 0 { return ue6e9(m, left - 8, a, x, y, n | f & !NZ); }
    // E6F3 LDA $AB
    let t = m.w(0xAB);
    a = t; n = t;
    // E6F5 CMP #$3F
    let t = 0x3F;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // E6F7 BEQ $E6E9
    if n & 0xFF == 0 { return ue6e9(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // E6F9 LDX #$01
    let t = 0x01;
    x = t; n = t;
    // E6FB LDA $0350
    let t = m.w(0x350);
    a = t; n = t;
    // E6FE CMP #$17
    let t = 0x17;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // E700 BEQ $E6DD
    if n & 0xFF == 0 { return ue6dd(m, left - 26, a, x, y, n | c << 16 | f & V); }
    // E702 CMP #$2A
    let t = 0x2A;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // E704 BEQ $E6DD
    if n & 0xFF == 0 { return ue6dd(m, left - 30, a, x, y, n | c << 16 | f & V); }
    // E706 CMP #$30
    let t = 0x30;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // E708 BEQ $E6DD
    if n & 0xFF == 0 { return ue6dd(m, left - 34, a, x, y, n | c << 16 | f & V); }
    // E70A LDX #$13
    let t = 0x13;
    x = t; n = t;
    return ue70c(m, left - 34, a, x, y, n | c << 16 | f & V);
}

/// Item_DrawRoomItemAtSlot
pub(super) fn ue70c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xE70C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E70C LDA $AB
    let t = m.w(0xAB);
    a = t; n = t;
    return ue70e(m, left - 3, a, x, y, n | f & !NZ);
}

/// Item_DrawObject
pub(super) fn ue70e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xE70E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E70E PHA
    m.push(a);
    // E70F LDA $03A8,X
    let t = m.w(x + 0x03A8); left -= (x + 0xA8 >> 8) as i32;
    a = t; n = t;
    // E712 CMP #$F0
    let t = 0xF0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // E714 BCC $E719
    if c == 0 { return ue719(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // E716 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // E717 BCC $E6E8
    if c == 0 { return ue6e8(m, left - 17, a, x, y, n | c << 16 | f & V); }
    return ue719(m, left - 15, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ue719(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE719); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E719 JSR $FA93
    m.push(0xE7); m.push(0x1B);
    return ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn ue71c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xE71C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E71C PLA
    a = m.pull(); n = a;
    // E71D TAX
    x = a; n = x;
    // E71E LDA $72C8,X
    let t = m.s(x + 0x12C8); left -= (x + 0xC8 >> 8) as i32;
    a = t; n = t;
    // E721 CMP #$30
    let t = 0x30;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // E723 BEQ $E731
    if n & 0xFF == 0 { return ue731(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // E725 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    return ue727(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Item_DrawObject@SetItemValue
pub(super) fn ue727(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xE727); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E727 STA $04
    m.set_w(0x04, a);
    // E729 LDA $72A4,X
    let t = m.s(x + 0x12A4); left -= (x + 0xA4 >> 8) as i32;
    a = t; n = t;
    // E72C TAX
    x = a; n = x;
    // E72D TAY
    y = a; n = y;
    // E72E JMP $E73A
    return ue73a(m, left - 14, a, x, y, n | f & !NZ);
}

/// Item_DrawObject@SetItemValueFF
pub(super) fn ue731(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xE731); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E731 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // E733 BNE $E727
    if n & 0xFF != 0 { return ue727(m, left - 5, a, x, y, n | f & !NZ); }
    return ue735(m, left - 4, a, x, y, n | f & !NZ);
}

/// Item_DrawInInventory
pub(super) fn ue735(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xE735); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E735 LDA $0657,X
    let t = m.w(x + 0x0657); left -= (x + 0x57 >> 8) as i32;
    a = t; n = t;
    // E738 STA $04
    m.set_w(0x04, a);
    return ue73a(m, left - 7, a, x, y, n | f & !NZ);
}

/// Item_DrawBySlot
pub(super) fn ue73a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xE73A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E73A LDA $72EC,X
    let t = m.s(x + 0x12EC); left -= (x + 0xEC >> 8) as i32;
    a = t; n = t;
    // E73D CPX #$16
    let t = 0x16;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // E73F BEQ $E74D
    if n & 0xFF == 0 { return ue74d(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // E741 CPX #$1A
    let t = 0x1A;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // E743 BEQ $E74D
    if n & 0xFF == 0 { return ue74d(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // E745 CPX #$1B
    let t = 0x1B;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // E747 BEQ $E74D
    if n & 0xFF == 0 { return ue74d(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // E749 CPX #$19
    let t = 0x19;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // E74B BNE $E756
    if n & 0xFF != 0 { return ue756(m, left - 21, a, x, y, n | c << 16 | f & V); }
    return ue74d(m, left - 20, a, x, y, n | c << 16 | f & V);
}

/// Item_DrawBySlot@Flash
pub(super) fn ue74d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xE74D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E74D LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // E74F AND #$08
    let t = 0x08;
    a &= t; n = a;
    // E751 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // E752 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // E753 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // E754 ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return ue756(m, left - 13, a, x, y, n | c << 16 | v);
}

/// Item_DrawBySlot@VariesByColor
pub(super) fn ue756(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xE756); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E756 CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // E758 BEQ $E773
    if n & 0xFF == 0 { return ue773(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // E75A CPX #$04
    let t = 0x04;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // E75C BEQ $E773
    if n & 0xFF == 0 { return ue773(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // E75E CPX #$02
    let t = 0x02;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // E760 BEQ $E773
    if n & 0xFF == 0 { return ue773(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // E762 CPX #$07
    let t = 0x07;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // E764 BEQ $E773
    if n & 0xFF == 0 { return ue773(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // E766 CPX #$0B
    let t = 0x0B;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // E768 BEQ $E773
    if n & 0xFF == 0 { return ue773(m, left - 21, a, x, y, n | c << 16 | f & V); }
    return ue76a(m, left - 20, a, x, y, n | c << 16 | f & V);
}

/// Item_DrawBySlot@WriteSprites
pub(super) fn ue76a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xE76A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E76A LDX #$00
    let t = 0x00;
    x = t; n = t;
    // E76C STX $0C
    m.set_w(0x0C, x);
    // E76E LDX #$0F
    let t = 0x0F;
    x = t; n = t;
    // E770 JMP $790C
    return to(m, left - 10, a, x, y, n | f & !NZ, 0x790C);
}

/// Item_DrawBySlot@AddItemAndTableValue
pub(super) fn ue773(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xE773); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E773 CLC
    c = 0;
    // E774 ADC $04
    let t = m.w(0x04);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // E776 CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // E778 BNE $E76A
    if n & 0xFF != 0 { return ue76a(m, left - 10, a, x, y, n | c << 16 | v); }
    // E77A CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // E77C BNE $E76A
    if n & 0xFF != 0 { return ue76a(m, left - 14, a, x, y, n | c << 16 | v); }
    // E77E LDY #$20
    let t = 0x20;
    y = t; n = t;
    // E780 JMP $E76A
    return ue76a(m, left - 18, a, x, y, n | c << 16 | v);
}

/// StatusBar_SelectAndDrawPotion
pub(super) fn ue783(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xE783); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E783 LDX #$07
    let t = 0x07;
    x = t; n = t;
    // E785 STX $0656
    m.set_w(0x656, x);
    // E788 BNE $E7A0
    if n & 0xFF != 0 { return ue7a0(m, left - 9, a, x, y, n | f & !NZ); }
    return ue78a(m, left - 8, a, x, y, n | f & !NZ);
}

/// StatusBar_DrawItemsAndEnsureSelection
pub(super) fn ue78a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0xE78A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E78A LDX $0656
    let t = m.w(0x656);
    x = t; n = t;
    // E78D BEQ $E7B5
    if n & 0xFF == 0 { return ue7b5(m, left - 7, a, x, y, n | f & !NZ); }
    // E78F LDA $0657,X
    let t = m.w(x + 0x0657); left -= (x + 0x57 >> 8) as i32;
    a = t; n = t;
    // E792 BEQ $E7EE
    if n & 0xFF == 0 { return ue7ee(m, left - 13, a, x, y, n | f & !NZ); }
    // E794 CPX #$0F
    let t = 0x0F;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // E796 BNE $E7A0
    if n & 0xFF != 0 { return ue7a0(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // E798 LDY $065E
    let t = m.w(0x65E);
    y = t; n = t;
    // E79B BNE $E783
    if n & 0xFF != 0 { return ue783(m, left - 23, a, x, y, n | c << 16 | f & V); }
    // E79D LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // E79E ORA #$01
    let t = 0x01;
    a |= t; n = a;
    return ue7a0(m, left - 26, a, x, y, n | c << 16 | f & V);
}

/// StatusBar_DrawItemB
pub(super) fn ue7a0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xE7A0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E7A0 STA $04
    m.set_w(0x04, a);
    // E7A2 LDA #$1F
    let t = 0x1F;
    a = t; n = t;
    // E7A4 STA $01
    m.set_w(0x01, a);
    // E7A6 LDA #$7C
    let t = 0x7C;
    a = t; n = t;
    // E7A8 STA $00
    m.set_w(0x00, a);
    // E7AA LDA #$05
    let t = 0x05;
    a = t; n = t;
    // E7AC JSR $FFAC
    m.push(0xE7); m.push(0xAE);
    return uffac(m, left - 21, a, x, y, n | f & !NZ);
}

pub(super) fn ue7af(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE7AF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E7AF JSR $B81C
    m.push(0xE7); m.push(0xB1);
    return to(m, left - 6, a, x, y, f, 0xB81C);
}

pub(super) fn ue7b2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xE7B2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E7B2 JMP $E7D7
    return ue7d7(m, left - 3, a, x, y, f);
}

/// StatusBar_DrawBoomerang
pub(super) fn ue7b5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xE7B5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E7B5 LDX #$1E
    let t = 0x1E;
    x = t; n = t;
    return ue7b7(m, left - 2, a, x, y, n | f & !NZ);
}

/// StatusBar_DrawBoomerang@LoopBoomerang
pub(super) fn ue7b7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xE7B7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E7B7 LDA $0657,X
    let t = m.w(x + 0x0657); left -= (x + 0x57 >> 8) as i32;
    a = t; n = t;
    // E7BA BNE $E7A0
    if n & 0xFF != 0 { return ue7a0(m, left - 7, a, x, y, n | f & !NZ); }
    // E7BC DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // E7BD CPX #$1C
    let t = 0x1C;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // E7BF BNE $E7B7
    if n & 0xFF != 0 { return ue7b7(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // E7C1 LDX #$00
    let t = 0x00;
    x = t; n = t;
    // E7C3 JMP $E7CB
    return ue7cb(m, left - 17, a, x, y, n | c << 16 | f & V);
}

/// StatusBar_FindItemOrDrawSword
pub(super) fn ue7c6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xE7C6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E7C6 LDA $0657,X
    let t = m.w(x + 0x0657); left -= (x + 0x57 >> 8) as i32;
    a = t; n = t;
    // E7C9 BNE $E7D7
    if n & 0xFF != 0 { return ue7d7(m, left - 7, a, x, y, n | f & !NZ); }
    return ue7cb(m, left - 6, a, x, y, n | f & !NZ);
}

/// StatusBar_EnsureSelectedItem
pub(super) fn ue7cb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xE7CB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E7CB TXA
    a = x; n = a;
    // E7CC TAY
    y = a; n = y;
    // E7CD LDA #$05
    let t = 0x05;
    a = t; n = t;
    // E7CF JSR $FFAC
    m.push(0xE7); m.push(0xD1);
    return uffac(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn ue7d2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xE7D2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E7D2 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // E7D4 JSR $B7C8
    m.push(0xE7); m.push(0xD6);
    return to(m, left - 8, a, x, y, n | f & !NZ, 0xB7C8);
}

/// StatusBar_DrawSword
pub(super) fn ue7d7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0xE7D7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E7D7 LDX #$00
    let t = 0x00;
    x = t; n = t;
    // E7D9 LDA $0657,X
    let t = m.w(x + 0x0657); left -= (x + 0x57 >> 8) as i32;
    a = t; n = t;
    // E7DC BEQ $E847
    if n & 0xFF == 0 { return ue847(m, left - 10, a, x, y, n | f & !NZ); }
    // E7DE LDA #$1F
    let t = 0x1F;
    a = t; n = t;
    // E7E0 STA $01
    m.set_w(0x01, a);
    // E7E2 LDA #$94
    let t = 0x94;
    a = t; n = t;
    // E7E4 STA $00
    m.set_w(0x00, a);
    // E7E6 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // E7E8 JSR $FFAC
    m.push(0xE7); m.push(0xEA);
    return uffac(m, left - 26, a, x, y, n | f & !NZ);
}

pub(super) fn ue7eb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xE7EB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E7EB JMP $B81C
    return to(m, left - 3, a, x, y, f, 0xB81C);
}

/// StatusBar_CheckMissingItem
pub(super) fn ue7ee(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xE7EE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E7EE CPX #$07
    let t = 0x07;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // E7F0 BNE $E7C6
    if n & 0xFF != 0 { return ue7c6(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // E7F2 LDA $0666
    let t = m.w(0x666);
    a = t; n = t;
    // E7F5 BEQ $E7CB
    if n & 0xFF == 0 { return ue7cb(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // E7F7 LDX #$0F
    let t = 0x0F;
    x = t; n = t;
    // E7F9 STX $0656
    m.set_w(0x656, x);
    // E7FC BNE $E7C6
    if n & 0xFF != 0 { return ue7c6(m, left - 19, a, x, y, n | c << 16 | f & V); }
    return ue7fe(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Link_CheckLiftItem
pub(super) fn ue7fe(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xE7FE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E7FE LDA $0505
    let t = m.w(0x505);
    a = t; n = t;
    // E801 BEQ $E859
    if n & 0xFF == 0 { return ue859(m, left - 7, a, x, y, n | f & !NZ); }
    // E803 DEC $0506
    let i = 0x506; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // E806 BEQ $E848
    if n & 0xFF == 0 { return ue848(m, left - 15, a, x, y, n | f & !NZ); }
    // E808 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // E80A STA $AC
    m.set_w(0xAC, a);
    return ue80c(m, left - 19, a, x, y, n | f & !NZ);
}

/// Link_SetUpAndDrawLiftingItem
pub(super) fn ue80c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xE80C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E80C LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // E80E STA $83
    m.set_w(0x83, a);
    // E810 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // E812 SEC
    c = 1;
    // E813 SBC #$10
    let t = 0x10;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // E815 STA $97
    m.set_w(0x97, a);
    return ue817(m, left - 16, a, x, y, n | c << 16 | v);
}

/// Link_DrawLiftingItem
pub(super) fn ue817(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xE817); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E817 LDX #$00
    let t = 0x00;
    x = t; n = t;
    // E819 JSR $FA93
    m.push(0xE8); m.push(0x1B);
    return ufa93(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ue81c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE81C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E81C JSR $7988
    m.push(0xE8); m.push(0x1E);
    return to(m, left - 6, a, x, y, f, 0x7988);
}

pub(super) fn ue81f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xE81F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E81F STA $0C
    m.set_w(0x0C, a);
    // E821 LDA #$48
    let t = 0x48;
    a = t; n = t;
    // E823 STA $0343
    m.set_w(0x343, a);
    // E826 LDA #$4C
    let t = 0x4C;
    a = t; n = t;
    // E828 STA $0344
    m.set_w(0x344, a);
    // E82B LDY #$21
    let t = 0x21;
    y = t; n = t;
    // E82D JSR $792C
    m.push(0xE8); m.push(0x2F);
    return to(m, left - 23, a, x, y, n | f & !NZ, 0x792C);
}

pub(super) fn ue830(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xE830); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E830 INC $0504
    let i = 0x504; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // E833 LDA $0505
    let t = m.w(0x505);
    a = t; n = t;
    // E836 LDX #$13
    let t = 0x13;
    x = t; n = t;
    // E838 JSR $E70E
    m.push(0xE8); m.push(0x3A);
    return ue70e(m, left - 18, a, x, y, n | f & !NZ);
}

pub(super) fn ue83b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xE83B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E83B DEC $0504
    let i = 0x504; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // E83E LDA $52
    let t = m.w(0x52);
    a = t; n = t;
    // E840 BEQ $E847
    if n & 0xFF == 0 { return ue847(m, left - 12, a, x, y, n | f & !NZ); }
    // E842 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // E844 STA $024D
    m.set_w(0x24D, a);
    return ue847(m, left - 17, a, x, y, n | f & !NZ);
}

/// Link_DrawLiftingItem_Return
pub(super) fn ue847(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE847); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E847 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xE847) }; return to(m, left - 6, a, x, y, f, t);
}

/// Link_EndLiftingItem
pub(super) fn ue848(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xE848); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E848 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // E84A STA $AC
    m.set_w(0xAC, a);
    // E84C STA $0505
    m.set_w(0x505, a);
    // E84F LDY $10
    let t = m.w(0x10);
    y = t; n = t;
    // E851 BEQ $E859
    if n & 0xFF == 0 { return ue859(m, left - 15, a, x, y, n | f & !NZ); }
    // E853 LDA $EBE0,Y
    let t = m.p(y + 0x1EBE0); left -= (y + 0xE0 >> 8) as i32;
    a = t; n = t;
    // E856 STA $0600
    m.set_w(0x600, a);
    return ue859(m, left - 22, a, x, y, n | f & !NZ);
}

/// Link_EndLiftingItem_Return
pub(super) fn ue859(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE859); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E859 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xE859) }; return to(m, left - 6, a, x, y, f, t);
}

/// Room_GetUniqueRoomId
pub(super) fn ue85a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xE85A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E85A LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // E85C LDA $69FE,Y
    let t = m.s(y + 0x09FE); left -= (y + 0xFE >> 8) as i32;
    a = t; n = t;
    // E85F AND #$3F
    let t = 0x3F;
    a &= t; n = a;
    // E861 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 9, a, x, y, n | f & !NZ, 0xE861) }; return to(m, left - 15, a, x, y, n | f & !NZ, t);
}

/// Tile_ChangeTileObjTiles
pub(super) fn ue862(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0xE862); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E862 STA $05
    m.set_w(0x05, a);
    // E864 TXA
    a = x; n = a;
    // E865 PHA
    m.push(a);
    // E866 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // E868 STA $03
    m.set_w(0x03, a);
    // E86A LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // E86C STA $02
    m.set_w(0x02, a);
    // E86E JSR $7570
    m.push(0xE8); m.push(0x70);
    return to(m, left - 28, a, x, y, n | f & !NZ, 0x7570);
}

pub(super) fn ue871(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 96 { return out(m, left, a, x, y, f, 0xE871); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E871 LDX $0301
    let t = m.w(0x301);
    x = t; n = t;
    // E874 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // E876 STA $0302,X
    m.set_w(x + 0x0302, a);
    // E879 STA $0307,X
    m.set_w(x + 0x0307, a);
    // E87C LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // E87E STA $0303,X
    m.set_w(x + 0x0303, a);
    // E881 STA $0308,X
    m.set_w(x + 0x0308, a);
    // E884 INC $0308,X
    let i = x + 0x0308; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // E887 LDA $05
    let t = m.w(0x05);
    a = t; n = t;
    // E889 STA $0305,X
    m.set_w(x + 0x0305, a);
    // E88C STA $0306,X
    m.set_w(x + 0x0306, a);
    // E88F STA $030A,X
    m.set_w(x + 0x030A, a);
    // E892 STA $030B,X
    m.set_w(x + 0x030B, a);
    // E895 CMP #$46
    let t = 0x46;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // E897 BCC $E8AC
    if c == 0 { return ue8ac(m, left - 65, a, x, y, n | c << 16 | f & V); }
    // E899 CMP #$F3
    let t = 0xF3;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // E89B BCS $E8AC
    if c != 0 { return ue8ac(m, left - 69, a, x, y, n | c << 16 | f & V); }
    // E89D CLC
    c = 0;
    // E89E ADC #$02
    let t = 0x02;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // E8A0 STA $030A,X
    m.set_w(x + 0x030A, a);
    // E8A3 STA $030B,X
    m.set_w(x + 0x030B, a);
    // E8A6 INC $0306,X
    let i = x + 0x0306; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // E8A9 INC $030B,X
    let i = x + 0x030B; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ue8ac(m, left - 96, a, x, y, n | c << 16 | v);
}

/// Tile_ChangeTileObjTiles@SetCountBytes
pub(super) fn ue8ac(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 43 { return out(m, left, a, x, y, f, 0xE8AC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E8AC LDA #$82
    let t = 0x82;
    a = t; n = t;
    // E8AE STA $0304,X
    m.set_w(x + 0x0304, a);
    // E8B1 STA $0309,X
    m.set_w(x + 0x0309, a);
    // E8B4 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // E8B6 STA $030C,X
    m.set_w(x + 0x030C, a);
    // E8B9 TXA
    a = x; n = a;
    // E8BA CLC
    c = 0;
    // E8BB ADC #$0A
    let t = 0x0A;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // E8BD STA $0301
    m.set_w(0x301, a);
    // E8C0 PLA
    a = m.pull(); n = a;
    // E8C1 TAX
    x = a; n = x;
    // E8C2 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // E8C4 JSR $FFAC
    m.push(0xE8); m.push(0xC6);
    return uffac(m, left - 43, a, x, y, n | c << 16 | v);
}

pub(super) fn ue8c7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE8C7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E8C7 JSR $ABC4
    m.push(0xE8); m.push(0xC9);
    return to(m, left - 6, a, x, y, f, 0xABC4);
}

pub(super) fn ue8ca(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xE8CA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E8CA LDA $F7
    let t = m.w(0xF7);
    a = t; n = t;
    // E8CC BEQ $E8D3
    if n & 0xFF == 0 { return ue8d3(m, left - 6, a, x, y, n | f & !NZ); }
    // E8CE LDA #$04
    let t = 0x04;
    a = t; n = t;
    // E8D0 JSR $FFAC
    m.push(0xE8); m.push(0xD2);
    return uffac(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn ue8d3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xE8D3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E8D3 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // E8D5 STA $F7
    m.set_w(0xF7, a);
    // E8D7 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0xE8D7) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// Tile_FillTileMap
pub(super) fn ue8d8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xE8D8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E8D8 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // E8DA JSR $FFAC
    m.push(0xE8); m.push(0xDC);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ue8dd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE8DD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E8DD JSR $AC07
    m.push(0xE8); m.push(0xDF);
    return to(m, left - 6, a, x, y, f, 0xAC07);
}

pub(super) fn ue8e0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xE8E0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E8E0 LDY #$00
    let t = 0x00;
    y = t; n = t;
    return ue8e2(m, left - 2, a, x, y, n | f & !NZ);
}

/// Tile_FillTileMap@Loop
pub(super) fn ue8e2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xE8E2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E8E2 LDA $0A
    let t = m.w(0x0A);
    a = t; n = t;
    // E8E4 STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 3, a, x, y, n | f & !NZ, 0xE8E4) }
    // E8E6 JSR $7274
    m.push(0xE8); m.push(0xE8);
    return to(m, left - 15, a, x, y, n | f & !NZ, 0x7274);
}

pub(super) fn ue8e9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xE8E9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E8E9 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // E8EB CMP #$F0
    let t = 0xF0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // E8ED BNE $E8E2
    if n & 0xFF != 0 { return ue8e2(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // E8EF LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // E8F1 CMP #$67
    let t = 0x67;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // E8F3 BNE $E8E2
    if n & 0xFF != 0 { return ue8e2(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // E8F5 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 14, a, x, y, n | c << 16 | f & V, 0xE8F5) }; return to(m, left - 20, a, x, y, n | c << 16 | f & V, t);
}

/// Mode_InitGameOrMode
pub(super) fn ue8f8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xE8F8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E8F8 LDA $F4
    let t = m.w(0xF4);
    a = t; n = t;
    // E8FA BNE $E919
    if n & 0xFF != 0 { return ue919(m, left - 7, a, x, y, n | f & !NZ); }
    // E8FC LDA #$01
    let t = 0x01;
    a = t; n = t;
    // E8FE JSR $FFAC
    m.push(0xE9); m.push(0x00);
    return uffac(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn ue901(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE901); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E901 JSR $8D00
    m.push(0xE9); m.push(0x03);
    return to(m, left - 6, a, x, y, f, 0x8D00);
}

pub(super) fn ue904(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xE904); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E904 LDA #$06
    let t = 0x06;
    a = t; n = t;
    // E906 JSR $FFAC
    m.push(0xE9); m.push(0x08);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ue909(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE909); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E909 JSR $808C
    m.push(0xE9); m.push(0x0B);
    return to(m, left - 6, a, x, y, f, 0x808C);
}

pub(super) fn ue90c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xE90C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E90C LDA #$5A
    let t = 0x5A;
    a = t; n = t;
    // E90E STA $6001
    m.set_s(0x0001, a);
    // E911 LDA #$A5
    let t = 0xA5;
    a = t; n = t;
    // E913 STA $7FFF
    m.set_s(0x1FFF, a);
    // E916 INC $F4
    let i = 0xF4; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // E918 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 17, a, x, y, n | f & !NZ, 0xE918) }; return to(m, left - 23, a, x, y, n | f & !NZ, t);
}

/// Mode_Init
pub(super) fn ue919(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xE919); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E919 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // E91B JSR $FFAC
    m.push(0xE9); m.push(0x1D);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ue91e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xE91E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E91E LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // E920 JSR $E5E2
    m.push(0xE9); m.push(0x22);
    return ue5e2(m, left - 9, a, x, y, n | f & !NZ);
}

/// Mode0Demo_InitPatternsOrDemo
pub(super) fn ue94b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xE94B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E94B LDA $F5
    let t = m.w(0xF5);
    a = t; n = t;
    // E94D CMP #$5A
    let t = 0x5A;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // E94F BEQ $E959
    if n & 0xFF == 0 { return ue959(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // E951 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // E953 JSR $FFAC
    m.push(0xE9); m.push(0x55);
    return uffac(m, left - 15, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ue956(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xE956); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E956 JMP $8012
    return to(m, left - 3, a, x, y, f, 0x8012);
}

pub(super) fn ue959(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xE959); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E959 LDA $F6
    let t = m.w(0xF6);
    a = t; n = t;
    // E95B CMP #$A5
    let t = 0xA5;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // E95D BEQ $E967
    if n & 0xFF == 0 { return ue967(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // E95F LDA #$01
    let t = 0x01;
    a = t; n = t;
    // E961 JSR $FFAC
    m.push(0xE9); m.push(0x63);
    return uffac(m, left - 15, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ue964(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xE964); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E964 JMP $8D47
    return to(m, left - 3, a, x, y, f, 0x8D47);
}

pub(super) fn ue967(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xE967); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E967 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // E969 JSR $FFAC
    m.push(0xE9); m.push(0x6B);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ue96c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xE96C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E96C JMP $9000
    return to(m, left - 3, a, x, y, f, 0x9000);
}

/// Mode1Menu_Init
pub(super) fn ue96f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xE96F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E96F LDA #$02
    let t = 0x02;
    a = t; n = t;
    // E971 JSR $FFAC
    m.push(0xE9); m.push(0x73);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ue974(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xE974); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E974 JMP $A28A
    return to(m, left - 3, a, x, y, f, 0xA28A);
}

/// Mode2Load_Init
pub(super) fn ue977(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE977); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E977 JSR $E625
    m.push(0xE9); m.push(0x79);
    return ue625(m, left - 6, a, x, y, f);
}

pub(super) fn ue97a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xE97A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E97A LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // E97C BNE $E999
    if n & 0xFF != 0 { return ue999(m, left - 6, a, x, y, n | f & !NZ); }
    // E97E JSR $EA00
    m.push(0xE9); m.push(0x80);
    return uea00(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ue981(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xE981); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E981 LDY #$7F
    let t = 0x7F;
    y = t; n = t;
    return ue983(m, left - 2, a, x, y, n | f & !NZ);
}

/// Mode2Load_Init@ClearCounts
pub(super) fn ue983(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xE983); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E983 STA $0560,Y
    m.set_w(y + 0x0560, a);
    // E986 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // E987 BPL $E983
    if n & N == 0 { return ue983(m, left - 10, a, x, y, n | f & !NZ); }
    // E989 LDA #$03
    let t = 0x03;
    a = t; n = t;
    // E98B JSR $FFAC
    m.push(0xE9); m.push(0x8D);
    return uffac(m, left - 17, a, x, y, n | f & !NZ);
}

pub(super) fn ue98e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE98E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E98E JSR $8044
    m.push(0xE9); m.push(0x90);
    return to(m, left - 6, a, x, y, f, 0x8044);
}

pub(super) fn ue991(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xE991); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E991 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // E993 JSR $FFAC
    m.push(0xE9); m.push(0x95);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ue996(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE996); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E996 JSR $8D00
    m.push(0xE9); m.push(0x98);
    return to(m, left - 6, a, x, y, f, 0x8D00);
}

/// Mode2Load_Init@InitSubmodes
pub(super) fn ue999(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xE999); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E999 LDA #$06
    let t = 0x06;
    a = t; n = t;
    // E99B JSR $FFAC
    m.push(0xE9); m.push(0x9D);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ue99e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xE99E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E99E JMP $803E
    return to(m, left - 3, a, x, y, f, 0x803E);
}

/// Mode7Scroll_Init
pub(super) fn ue9a1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xE9A1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E9A1 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // E9A3 JSR $FFAC
    m.push(0xE9); m.push(0xA5);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ue9a6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE9A6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E9A6 JSR $82A8
    m.push(0xE9); m.push(0xA8);
    return to(m, left - 6, a, x, y, f, 0x82A8);
}

pub(super) fn ue9a9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0xE9A9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E9A9 LDA $E3
    let t = m.w(0xE3);
    a = t; n = t;
    // E9AB BEQ $E9C2
    if n & 0xFF == 0 { return ue9c2(m, left - 6, a, x, y, n | f & !NZ); }
    // E9AD LDA $F3
    let t = m.w(0xF3);
    a = t; n = t;
    // E9AF BNE $E9C2
    if n & 0xFF != 0 { return ue9c2(m, left - 11, a, x, y, n | f & !NZ); }
    // E9B1 INC $F3
    let i = 0xF3; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // E9B3 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // E9B5 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // E9B7 BCC $E9BD
    if c == 0 { return ue9bd(m, left - 23, a, x, y, n | c << 16 | f & V); }
    // E9B9 LDA #$0F
    let t = 0x0F;
    a = t; n = t;
    // E9BB BNE $E9BF
    if n & 0xFF != 0 { return ue9bf(m, left - 27, a, x, y, n | c << 16 | f & V); }
    return ue9bd(m, left - 26, a, x, y, n | c << 16 | f & V);
}

/// Mode7Scroll_Init@SetVertical
pub(super) fn ue9bd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xE9BD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E9BD LDA #$0E
    let t = 0x0E;
    a = t; n = t;
    return ue9bf(m, left - 2, a, x, y, n | f & !NZ);
}

/// Mode7Scroll_Init@SetMirroring
pub(super) fn ue9bf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE9BF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E9BF JSR $FF98
    m.push(0xE9); m.push(0xC1);
    return out(m, left - 6, a, x, y, f, 0xFF98);
}

/// Mode7Scroll_Init@Exit
pub(super) fn ue9c2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE9C2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E9C2 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xE9C2) }; return to(m, left - 6, a, x, y, f, t);
}

/// ModeERegister_Init
pub(super) fn ue9c3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xE9C3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E9C3 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // E9C5 JSR $FFAC
    m.push(0xE9); m.push(0xC7);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ue9c8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xE9C8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E9C8 JMP $9E11
    return to(m, left - 3, a, x, y, f, 0x9E11);
}

/// Mode13WinGame_Init
pub(super) fn ue9cb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xE9CB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E9CB LDA #$0F
    let t = 0x0F;
    a = t; n = t;
    // E9CD JSR $FF98
    m.push(0xE9); m.push(0xCF);
    return out(m, left - 8, a, x, y, n | f & !NZ, 0xFF98);
}

pub(super) fn ue9d0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xE9D0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E9D0 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // E9D2 JSR $FFAC
    m.push(0xE9); m.push(0xD4);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ue9d5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xE9D5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E9D5 JMP $A900
    return to(m, left - 3, a, x, y, f, 0xA900);
}

/// Mode3Unfurl_Init
pub(super) fn ue9d8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xE9D8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E9D8 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // E9DA JSR $FFAC
    m.push(0xE9); m.push(0xDC);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ue9dd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xE9DD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E9DD JSR $E625
    m.push(0xE9); m.push(0xDF);
    return ue625(m, left - 6, a, x, y, f);
}

pub(super) fn ue9e0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xE9E0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E9E0 LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // E9E2 JSR $E5E2
    m.push(0xE9); m.push(0xE4);
    return ue5e2(m, left - 9, a, x, y, n | f & !NZ);
}

/// Mode3Unfurl_Init_Sub0
pub(super) fn ue9f7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xE9F7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // E9F7 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // E9F9 STA $17
    m.set_w(0x17, a);
    // E9FB INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // E9FD JSR $E46D
    m.push(0xE9); m.push(0xFF);
    return ue46d(m, left - 16, a, x, y, n | f & !NZ);
}

/// RoomHistory_Clear
pub(super) fn uea00(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xEA00); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EA00 LDY #$05
    let t = 0x05;
    y = t; n = t;
    // EA02 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // EA04 STA $0529
    m.set_w(0x529, a);
    return uea07(m, left - 8, a, x, y, n | f & !NZ);
}

/// RoomHistory_Clear@Loop
pub(super) fn uea07(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xEA07); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EA07 STA $0621,Y
    m.set_w(y + 0x0621, a);
    // EA0A DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // EA0B BPL $EA07
    if n & N == 0 { return uea07(m, left - 10, a, x, y, n | f & !NZ); }
    // EA0D RTS
    let Some(t) = m.pull_return() else { return out(m, left - 9, a, x, y, n | f & !NZ, 0xEA0D) }; return to(m, left - 15, a, x, y, n | f & !NZ, t);
}

/// Mode3Unfurl_Init_Sub1
pub(super) fn uea11(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xEA11); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EA11 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // EA13 BNE $EA1C
    if n & 0xFF != 0 { return uea1c(m, left - 6, a, x, y, n | f & !NZ); }
    // EA15 LDA $0526
    let t = m.w(0x526);
    a = t; n = t;
    // EA18 CMP #$FF
    let t = 0xFF;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EA1A BNE $EA1F
    if n & 0xFF != 0 { return uea1f(m, left - 14, a, x, y, n | c << 16 | f & V); }
    return uea1c(m, left - 13, a, x, y, n | c << 16 | f & V);
}

/// Mode3Unfurl_Init_Sub1@UseStartRoomId
pub(super) fn uea1c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xEA1C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EA1C LDA $6BAD
    let t = m.s(0x0BAD);
    a = t; n = t;
    return uea1f(m, left - 4, a, x, y, n | f & !NZ);
}

/// Mode3Unfurl_Init_Sub1@SetRoomId
pub(super) fn uea1f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xEA1F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EA1F STA $EB
    m.set_w(0xEB, a);
    // EA21 CMP $0526
    let t = m.w(0x526);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EA24 BNE $EA2B
    if n & 0xFF != 0 { return uea2b(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // EA26 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // EA28 STA $0526
    m.set_w(0x526, a);
    return uea2b(m, left - 15, a, x, y, n | c << 16 | f & V);
}

/// Palette_PatchLinkColorAndCueLevelPalettes
pub(super) fn uea2b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0xEA2B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EA2B LDX $16
    let t = m.w(0x16);
    x = t; n = t;
    // EA2D LDY $EA0E,X
    let t = m.p(x + 0x1EA0E); left -= (x + 0x0E >> 8) as i32;
    y = t; n = t;
    // EA30 LDA $6804,Y
    let t = m.s(y + 0x0804); left -= (y + 0x04 >> 8) as i32;
    a = t; n = t;
    // EA33 STA $6B92
    m.set_s(0x0B92, a);
    // EA36 LDA #$18
    let t = 0x18;
    a = t; n = t;
    // EA38 STA $14
    m.set_w(0x14, a);
    // EA3A INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // EA3C RTS
    let Some(t) = m.pull_return() else { return out(m, left - 25, a, x, y, n | f & !NZ, 0xEA3C) }; return to(m, left - 31, a, x, y, n | f & !NZ, t);
}

/// Sprite_DrawBetweenRooms
pub(super) fn uea3d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEA3D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EA3D JSR $E5F7
    m.push(0xEA); m.push(0x3F);
    return ue5f7(m, left - 6, a, x, y, f);
}

pub(super) fn uea40(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEA40); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EA40 JSR $71DE
    m.push(0xEA); m.push(0x42);
    return to(m, left - 6, a, x, y, f, 0x71DE);
}

pub(super) fn uea43(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEA43); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EA43 JSR $E679
    m.push(0xEA); m.push(0x45);
    return ue679(m, left - 6, a, x, y, f);
}

pub(super) fn uea46(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xEA46); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EA46 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // EA48 JSR $FFAC
    m.push(0xEA); m.push(0x4A);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn uea4b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEA4B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EA4B JSR $8929
    m.push(0xEA); m.push(0x4D);
    return to(m, left - 6, a, x, y, f, 0x8929);
}

pub(super) fn uea4e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xEA4E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EA4E JMP $E78A
    return ue78a(m, left - 3, a, x, y, f);
}

/// Link_ResetStateAndClock
pub(super) fn uea51(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xEA51); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EA51 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // EA53 STA $AC
    m.set_w(0xAC, a);
    // EA55 STA $066C
    m.set_w(0x66C, a);
    // EA58 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 9, a, x, y, n | f & !NZ, 0xEA58) }; return to(m, left - 15, a, x, y, n | f & !NZ, t);
}

/// Mode5Play_Init
pub(super) fn uea6b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEA6B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EA6B JSR $EA3D
    m.push(0xEA); m.push(0x6D);
    return uea3d(m, left - 6, a, x, y, f);
}

pub(super) fn uea6e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEA6E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EA6E JSR $F23C
    m.push(0xEA); m.push(0x70);
    return uf23c(m, left - 6, a, x, y, f);
}

pub(super) fn uea71(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xEA71); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EA71 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // EA73 BEQ $EA89
    if n & 0xFF == 0 { return uea89(m, left - 6, a, x, y, n | f & !NZ); }
    // EA75 LDY #$08
    let t = 0x08;
    y = t; n = t;
    // EA77 LDA $0350
    let t = m.w(0x350);
    a = t; n = t;
    return uea7a(m, left - 11, a, x, y, n | f & !NZ);
}

/// Mode5Play_Init@FindSpecialBoss
pub(super) fn uea7a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xEA7A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EA7A CMP $EA62,Y
    let t = m.p(y + 0x1EA62); left -= (y + 0x62 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EA7D BNE $EA84
    if n & 0xFF != 0 { return uea84(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // EA7F LDX $EA59,Y
    let t = m.p(y + 0x1EA59); left -= (y + 0x59 >> 8) as i32;
    x = t; n = t;
    // EA82 BNE $EAC9
    if n & 0xFF != 0 { return ueac9(m, left - 13, a, x, y, n | c << 16 | f & V); }
    return uea84(m, left - 12, a, x, y, n | c << 16 | f & V);
}

/// Mode5Play_Init@NextSpecialBoss
pub(super) fn uea84(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xEA84); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EA84 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // EA85 BPL $EA7A
    if n & N == 0 { return uea7a(m, left - 5, a, x, y, n | f & !NZ); }
    // EA87 BMI $EABC
    if n & N != 0 { return ueabc(m, left - 7, a, x, y, n | f & !NZ); }
    return uea89(m, left - 6, a, x, y, n | f & !NZ);
}

/// Mode5Play_Init@InOW
pub(super) fn uea89(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xEA89); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EA89 LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    // EA8B CMP #$0F
    let t = 0x0F;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EA8D BNE $EA98
    if n & 0xFF != 0 { return uea98(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // EA8F LDA $5A
    let t = m.w(0x5A);
    a = t; n = t;
    // EA91 BNE $EA98
    if n & 0xFF != 0 { return uea98(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // EA93 LDA #$04
    let t = 0x04;
    a = t; n = t;
    // EA95 STA $0602
    m.set_w(0x602, a);
    return uea98(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Mode5Play_Init@ChooseTileObjPalette
pub(super) fn uea98(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xEA98); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EA98 LDX #$20
    let t = 0x20;
    x = t; n = t;
    // EA9A LDA $035A
    let t = m.w(0x35A);
    a = t; n = t;
    // EA9D CMP #$65
    let t = 0x65;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EA9F BEQ $EAC9
    if n & 0xFF == 0 { return ueac9(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // EAA1 CMP #$66
    let t = 0x66;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EAA3 BEQ $EAAB
    if n & 0xFF == 0 { return ueaab(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // EAA5 CMP #$62
    let t = 0x62;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EAA7 BNE $EAB8
    if n & 0xFF != 0 { return ueab8(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // EAA9 LDX #$24
    let t = 0x24;
    x = t; n = t;
    return ueaab(m, left - 20, a, x, y, n | c << 16 | f & V);
}

/// Mode5Play_Init@UseChosenOrGreenPalette
pub(super) fn ueaab(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xEAAB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EAAB LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // EAAD LDA $68FE,Y
    let t = m.s(y + 0x08FE); left -= (y + 0xFE >> 8) as i32;
    a = t; n = t;
    // EAB0 AND #$01
    let t = 0x01;
    a &= t; n = a;
    // EAB2 BNE $EAC9
    if n & 0xFF != 0 { return ueac9(m, left - 12, a, x, y, n | f & !NZ); }
    // EAB4 LDX #$22
    let t = 0x22;
    x = t; n = t;
    // EAB6 BNE $EAC9
    if n & 0xFF != 0 { return ueac9(m, left - 16, a, x, y, n | f & !NZ); }
    return ueab8(m, left - 15, a, x, y, n | f & !NZ);
}

/// Mode5Play_Init@UseRedArmosPalette
pub(super) fn ueab8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xEAB8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EAB8 LDX #$7A
    let t = 0x7A;
    x = t; n = t;
    // EABA BNE $EAC9
    if n & 0xFF != 0 { return ueac9(m, left - 5, a, x, y, n | f & !NZ); }
    return ueabc(m, left - 4, a, x, y, n | f & !NZ);
}

/// Mode5Play_Init@UseLevelPalette
pub(super) fn ueabc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xEABC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EABC LDY #$03
    let t = 0x03;
    y = t; n = t;
    return ueabe(m, left - 2, a, x, y, n | f & !NZ);
}

/// Mode5Play_Init@PatchColors
pub(super) fn ueabe(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xEABE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EABE LDA $6B9D,Y
    let t = m.s(y + 0x0B9D); left -= (y + 0x9D >> 8) as i32;
    a = t; n = t;
    // EAC1 STA $6817,Y
    m.set_s(y + 0x0817, a);
    // EAC4 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // EAC5 BPL $EABE
    if n & N == 0 { return ueabe(m, left - 14, a, x, y, n | f & !NZ); }
    // EAC7 LDX #$06
    let t = 0x06;
    x = t; n = t;
    return ueac9(m, left - 15, a, x, y, n | f & !NZ);
}

/// Mode5Play_Init@SelectTransferBufAndFinishInitPlay
pub(super) fn ueac9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xEAC9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EAC9 STX $14
    m.set_w(0x14, x);
    return ueacb(m, left - 3, a, x, y, f);
}

/// Room_RunEntryTasks_SetBounds
pub(super) fn ueacb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xEACB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EACB LDA #$05
    let t = 0x05;
    a = t; n = t;
    // EACD JSR $FFAC
    m.push(0xEA); m.push(0xCF);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn uead0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEAD0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EAD0 JSR $B05E
    m.push(0xEA); m.push(0xD2);
    return to(m, left - 6, a, x, y, f, 0xB05E);
}

/// Room_RunEntryTasks_MarkVisited
pub(super) fn uead3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xEAD3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EAD3 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // EAD5 BEQ $EADD
    if n & 0xFF == 0 { return ueadd(m, left - 6, a, x, y, n | f & !NZ); }
    // EAD7 JSR $E6C6
    m.push(0xEA); m.push(0xD9);
    return ue6c6(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ueada(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEADA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EADA JSR $7512
    m.push(0xEA); m.push(0xDC);
    return to(m, left - 6, a, x, y, f, 0x7512);
}

/// Room_RunEntryTasks
pub(super) fn ueadd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xEADD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EADD LDA #$05
    let t = 0x05;
    a = t; n = t;
    // EADF JSR $FFAC
    m.push(0xEA); m.push(0xE1);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ueae2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEAE2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EAE2 JSR $B83A
    m.push(0xEA); m.push(0xE4);
    return to(m, left - 6, a, x, y, f, 0xB83A);
}

pub(super) fn ueae5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xEAE5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EAE5 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // EAE7 LDX #$05
    let t = 0x05;
    x = t; n = t;
    // EAE9 LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    return ueaeb(m, left - 7, a, x, y, n | f & !NZ);
}

/// Room_RunEntryTasks@LoopHistory
pub(super) fn ueaeb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xEAEB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EAEB CMP $0621,X
    let t = m.w(x + 0x0621); left -= (x + 0x21 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EAEE BNE $EAF1
    if n & 0xFF != 0 { return ueaf1(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // EAF0 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return ueaf1(m, left - 8, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ueaf1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 37 { return out(m, left, a, x, y, f, 0xEAF1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EAF1 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // EAF2 BPL $EAEB
    if n & N == 0 { return ueaeb(m, left - 5, a, x, y, n | f & !NZ); }
    // EAF4 CPY #$00
    let t = 0x00;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // EAF6 BNE $EB0D
    if n & 0xFF != 0 { return ueb0d(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // EAF8 LDX $0620
    let t = m.w(0x620);
    x = t; n = t;
    // EAFB STA $0621,X
    m.set_w(x + 0x0621, a);
    // EAFE INC $0620
    let i = 0x620; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // EB01 LDA $0620
    let t = m.w(0x620);
    a = t; n = t;
    // EB04 CMP #$06
    let t = 0x06;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EB06 BCC $EB0D
    if c == 0 { return ueb0d(m, left - 32, a, x, y, n | c << 16 | f & V); }
    // EB08 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // EB0A STA $0620
    m.set_w(0x620, a);
    return ueb0d(m, left - 37, a, x, y, n | c << 16 | f & V);
}

/// Room_RunEntryTasks@RunTasksMode5
pub(super) fn ueb0d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xEB0D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EB0D LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // EB0F CMP #$05
    let t = 0x05;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EB11 BNE $EB1F
    if n & 0xFF != 0 { return ueb1f(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // EB13 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // EB15 BEQ $EB22
    if n & 0xFF == 0 { return ueb22(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // EB17 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // EB19 JSR $FFAC
    m.push(0xEB); m.push(0x1B);
    return uffac(m, left - 20, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ueb1c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEB1C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EB1C JSR $9328
    m.push(0xEB); m.push(0x1E);
    return to(m, left - 6, a, x, y, f, 0x9328);
}

/// Room_RunEntryTasks@BeginUpdate
pub(super) fn ueb1f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xEB1F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EB1F JMP $6C90
    return to(m, left - 3, a, x, y, f, 0x6C90);
}

/// Room_RunEntryTasks@CheckWhirlwind
pub(super) fn ueb22(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xEB22); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EB22 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // EB24 JSR $FFAC
    m.push(0xEB); m.push(0x26);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ueb27(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xEB27); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EB27 JMP $A121
    return to(m, left - 3, a, x, y, f, 0xA121);
}

/// Mode_Update
pub(super) fn ueb30(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xEB30); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EB30 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // EB32 JSR $FFAC
    m.push(0xEB); m.push(0x34);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ueb35(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xEB35); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EB35 LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // EB37 JSR $E5E2
    m.push(0xEB); m.push(0x39);
    return ue5e2(m, left - 9, a, x, y, n | f & !NZ);
}

/// Mode7Scroll_Update
pub(super) fn ueb62(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xEB62); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EB62 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // EB64 JSR $FFAC
    m.push(0xEB); m.push(0x66);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ueb67(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEB67); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EB67 JSR $841E
    m.push(0xEB); m.push(0x69);
    return to(m, left - 6, a, x, y, f, 0x841E);
}

pub(super) fn ueb6a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xEB6A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EB6A LDA $E3
    let t = m.w(0xE3);
    a = t; n = t;
    // EB6C BNE $EB75
    if n & 0xFF != 0 { return ueb75(m, left - 6, a, x, y, n | f & !NZ); }
    // EB6E STA $F3
    m.set_w(0xF3, a);
    // EB70 LDA #$0F
    let t = 0x0F;
    a = t; n = t;
    // EB72 JSR $FF98
    m.push(0xEB); m.push(0x74);
    return out(m, left - 16, a, x, y, n | f & !NZ, 0xFF98);
}

/// Mode7Scroll_Update@Exit
pub(super) fn ueb75(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEB75); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EB75 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xEB75) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode8Continue_Update
pub(super) fn ueb76(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xEB76); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EB76 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // EB78 JSR $FFAC
    m.push(0xEB); m.push(0x7A);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ueb7b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xEB7B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EB7B JMP $8AF4
    return to(m, left - 3, a, x, y, f, 0x8AF4);
}

/// Mode10Stairs_Update
pub(super) fn ueb7e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xEB7E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EB7E LDA #$05
    let t = 0x05;
    a = t; n = t;
    // EB80 JSR $FFAC
    m.push(0xEB); m.push(0x82);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ueb83(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xEB83); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EB83 JMP $8B8B
    return to(m, left - 3, a, x, y, f, 0x8B8B);
}

/// Mode11Death_Update
pub(super) fn ueb86(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xEB86); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EB86 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // EB88 JSR $FFAC
    m.push(0xEB); m.push(0x8A);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ueb8b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xEB8B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EB8B JMP $8C7D
    return to(m, left - 3, a, x, y, f, 0x8C7D);
}

/// Mode12EndLevel_Update
pub(super) fn ueb8e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xEB8E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EB8E LDA #$05
    let t = 0x05;
    a = t; n = t;
    // EB90 JSR $FFAC
    m.push(0xEB); m.push(0x92);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ueb93(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xEB93); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EB93 JMP $A858
    return to(m, left - 3, a, x, y, f, 0xA858);
}

/// Mode2Load_Update
pub(super) fn ueb96(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEB96); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EB96 JSR $E625
    m.push(0xEB); m.push(0x98);
    return ue625(m, left - 6, a, x, y, f);
}

pub(super) fn ueb99(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xEB99); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EB99 LDA #$06
    let t = 0x06;
    a = t; n = t;
    // EB9B JSR $FFAC
    m.push(0xEB); m.push(0x9D);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ueb9e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEB9E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EB9E JSR $8109
    m.push(0xEB); m.push(0xA0);
    return to(m, left - 6, a, x, y, f, 0x8109);
}

/// Mode_GoToNext
pub(super) fn ueba1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xEBA1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EBA1 INC $12
    let i = 0x12; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ueba3(m, left - 5, a, x, y, n | f & !NZ);
}

/// Mode_End
pub(super) fn ueba3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xEBA3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EBA3 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // EBA5 STA $11
    m.set_w(0x11, a);
    // EBA7 STA $13
    m.set_w(0x13, a);
    // EBA9 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 8, a, x, y, n | f & !NZ, 0xEBA9) }; return to(m, left - 14, a, x, y, n | f & !NZ, t);
}

/// Mode3Unfurl_Update
pub(super) fn uebaa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEBAA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EBAA JSR $7248
    m.push(0xEB); m.push(0xAC);
    return to(m, left - 6, a, x, y, f, 0x7248);
}

pub(super) fn uebad(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xEBAD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EBAD LDA $7C
    let t = m.w(0x7C);
    a = t; n = t;
    // EBAF BNE $EBF8
    if n & 0xFF != 0 { return uebf8(m, left - 6, a, x, y, n | f & !NZ); }
    // EBB1 LDA #$0F
    let t = 0x0F;
    a = t; n = t;
    // EBB3 JSR $FF98
    m.push(0xEB); m.push(0xB5);
    return out(m, left - 13, a, x, y, n | f & !NZ, 0xFF98);
}

pub(super) fn uebb6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xEBB6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EBB6 LDA $5A
    let t = m.w(0x5A);
    a = t; n = t;
    // EBB8 BEQ $EBBD
    if n & 0xFF == 0 { return uebbd(m, left - 6, a, x, y, n | f & !NZ); }
    // EBBA JMP $EBF2
    return uebf2(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn uebbd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xEBBD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EBBD JMP $EBEA
    return uebea(m, left - 3, a, x, y, f);
}

/// Mode4Enter_UpdateEnterOrLeave
pub(super) fn uebc0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 37 { return out(m, left, a, x, y, f, 0xEBC0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EBC0 LDA $5A
    let t = m.w(0x5A);
    a = t; n = t;
    // EBC2 BNE $EBF9
    if n & 0xFF != 0 { return uebf9(m, left - 6, a, x, y, n | f & !NZ); }
    // EBC4 LDA $0394
    let t = m.w(0x394);
    a = t; n = t;
    // EBC7 BEQ $EBF2
    if n & 0xFF == 0 { return uebf2(m, left - 12, a, x, y, n | f & !NZ); }
    // EBC9 CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EBCB BEQ $EBF2
    if n & 0xFF == 0 { return uebf2(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // EBCD CMP #$F8
    let t = 0xF8;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EBCF BEQ $EBF2
    if n & 0xFF == 0 { return uebf2(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // EBD1 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // EBD3 STA $03F8
    m.set_w(0x3F8, a);
    // EBD6 STA $0F
    m.set_w(0x0F, a);
    // EBD8 LDX #$00
    let t = 0x00;
    x = t; n = t;
    // EBDA JSR $F08D
    m.push(0xEB); m.push(0xDC);
    return uf08d(m, left - 37, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uebdd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xEBDD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EBDD JMP $EDC5
    return uedc5(m, left - 3, a, x, y, f);
}

/// Mode_GoToNext_PlayLevelSong
pub(super) fn uebea(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xEBEA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EBEA LDY $10
    let t = m.w(0x10);
    y = t; n = t;
    // EBEC LDA $EBE0,Y
    let t = m.p(y + 0x1EBE0); left -= (y + 0xE0 >> 8) as i32;
    a = t; n = t;
    // EBEF STA $0600
    m.set_w(0x600, a);
    return uebf2(m, left - 11, a, x, y, n | f & !NZ);
}

/// Mode_GoToNext_ResetGridOffset
pub(super) fn uebf2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEBF2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EBF2 JSR $EBA1
    m.push(0xEB); m.push(0xF4);
    return ueba1(m, left - 6, a, x, y, f);
}

pub(super) fn uebf5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xEBF5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EBF5 STA $0394
    m.set_w(0x394, a);
    return uebf8(m, left - 4, a, x, y, f);
}

/// Mode_GoToNext_Return
pub(super) fn uebf8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEBF8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EBF8 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xEBF8) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode4Enter_StepOutside
pub(super) fn uebf9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xEBF9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EBF9 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // EBFB BNE $EBEA
    if n & 0xFF != 0 { return uebea(m, left - 6, a, x, y, n | f & !NZ); }
    // EBFD LDA $65
    let t = m.w(0x65);
    a = t; n = t;
    // EBFF CMP #$24
    let t = 0x24;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EC01 BNE $EBEA
    if n & 0xFF != 0 { return uebea(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // EC03 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // EC05 JSR $FFAC
    m.push(0xEC); m.push(0x07);
    return uffac(m, left - 20, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uec08(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEC08); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EC08 JSR $8BA8
    m.push(0xEC); m.push(0x0A);
    return to(m, left - 6, a, x, y, f, 0x8BA8);
}

pub(super) fn uec0b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xEC0B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EC0B LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // EC0D AND #$03
    let t = 0x03;
    a &= t; n = a;
    // EC0F BNE $EC1A
    if n & 0xFF != 0 { return uec1a(m, left - 8, a, x, y, n | f & !NZ); }
    // EC11 DEC $84
    let i = 0x84; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // EC13 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // EC15 CMP $0412
    let t = m.w(0x412);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EC18 BEQ $EBEA
    if n & 0xFF == 0 { return uebea(m, left - 23, a, x, y, n | c << 16 | f & V); }
    return uec1a(m, left - 21, a, x, y, n | c << 16 | f & V);
}

/// Mode4Enter_StepOutside@Exit
pub(super) fn uec1a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEC1A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EC1A RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xEC1A) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode5Play_Update
pub(super) fn uec1b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xEC1B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EC1B LDA $3C
    let t = m.w(0x3C);
    a = t; n = t;
    // EC1D BNE $EBF8
    if n & 0xFF != 0 { return uebf8(m, left - 7, a, x, y, n | f & !NZ); }
    // EC1F LDA $051E
    let t = m.w(0x51E);
    a = t; n = t;
    // EC22 BEQ $EC2C
    if n & 0xFF == 0 { return uec2c(m, left - 12, a, x, y, n | f & !NZ); }
    // EC24 LDA #$04
    let t = 0x04;
    a = t; n = t;
    // EC26 JSR $FFAC
    m.push(0xEC); m.push(0x28);
    return uffac(m, left - 19, a, x, y, n | f & !NZ);
}

pub(super) fn uec29(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xEC29); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EC29 JMP $B1BE
    return to(m, left - 3, a, x, y, f, 0xB1BE);
}

/// Mode5Play_Update@CheckMenuAndPause
pub(super) fn uec2c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0xEC2C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EC2C LDA $E1
    let t = m.w(0xE1);
    a = t; n = t;
    // EC2E BNE $EC58
    if n & 0xFF != 0 { return uec58(m, left - 6, a, x, y, n | f & !NZ); }
    // EC30 LDA $E0
    let t = m.w(0xE0);
    a = t; n = t;
    // EC32 CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EC34 BEQ $EC49
    if n & 0xFF == 0 { return uec49(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // EC36 LDA $F8
    let t = m.w(0xF8);
    a = t; n = t;
    // EC38 AND #$20
    let t = 0x20;
    a &= t; n = a;
    // EC3A BEQ $EC49
    if n & 0xFF == 0 { return uec49(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // EC3C LDA $E0
    let t = m.w(0xE0);
    a = t; n = t;
    // EC3E EOR #$01
    let t = 0x01;
    a ^= t; n = a;
    // EC40 STA $E0
    m.set_w(0xE0, a);
    // EC42 BNE $EC49
    if n & 0xFF != 0 { return uec49(m, left - 30, a, x, y, n | c << 16 | f & V); }
    // EC44 LDA #$0F
    let t = 0x0F;
    a = t; n = t;
    // EC46 STA $4015
    left = m.chip_write(left - 34, 0x4015, a);
    return uec49(m, left, a, x, y, n | c << 16 | f & V);
}

/// Mode5Play_Update@CheckPaused
pub(super) fn uec49(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xEC49); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EC49 LDA $E0
    let t = m.w(0xE0);
    a = t; n = t;
    // EC4B BEQ $EC58
    if n & 0xFF == 0 { return uec58(m, left - 6, a, x, y, n | f & !NZ); }
    // EC4D LDA #$05
    let t = 0x05;
    a = t; n = t;
    // EC4F JSR $FFAC
    m.push(0xEC); m.push(0x51);
    return uffac(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn uec52(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEC52); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EC52 JSR $B559
    m.push(0xEC); m.push(0x54);
    return to(m, left - 6, a, x, y, f, 0xB559);
}

pub(super) fn uec55(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xEC55); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EC55 JMP $ED89
    return ued89(m, left - 3, a, x, y, f);
}

/// Mode5Play_Update@CheckMenu
pub(super) fn uec58(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEC58); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EC58 JSR $6E1D
    m.push(0xEC); m.push(0x5A);
    return to(m, left - 6, a, x, y, f, 0x6E1D);
}

pub(super) fn uec5b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xEC5B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EC5B LDA $FA
    let t = m.w(0xFA);
    a = t; n = t;
    // EC5D AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // EC5F STA $03F8
    m.set_w(0x3F8, a);
    // EC62 LDA $E1
    let t = m.w(0xE1);
    a = t; n = t;
    // EC64 BEQ $EC71
    if n & 0xFF == 0 { return uec71(m, left - 15, a, x, y, n | f & !NZ); }
    // EC66 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // EC68 JSR $FFAC
    m.push(0xEC); m.push(0x6A);
    return uffac(m, left - 22, a, x, y, n | f & !NZ);
}

pub(super) fn uec6b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEC6B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EC6B JSR $B559
    m.push(0xEC); m.push(0x6D);
    return to(m, left - 6, a, x, y, f, 0xB559);
}

pub(super) fn uec6e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xEC6E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EC6E JMP $8000
    return to(m, left - 3, a, x, y, f, 0x8000);
}

/// Mode5Play_Update@NotInMenu
pub(super) fn uec71(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xEC71); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EC71 LDA $F8
    let t = m.w(0xF8);
    a = t; n = t;
    // EC73 AND #$10
    let t = 0x10;
    a &= t; n = a;
    // EC75 BEQ $EC7A
    if n & 0xFF == 0 { return uec7a(m, left - 8, a, x, y, n | f & !NZ); }
    // EC77 INC $E1
    let i = 0xE1; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // EC79 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 12, a, x, y, n | f & !NZ, 0xEC79) }; return to(m, left - 18, a, x, y, n | f & !NZ, t);
}

/// Mode5Play_UpdateWorld
pub(super) fn uec7a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xEC7A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EC7A LDA $066C
    let t = m.w(0x66C);
    a = t; n = t;
    // EC7D BEQ $EC88
    if n & 0xFF == 0 { return uec88(m, left - 7, a, x, y, n | f & !NZ); }
    // EC7F LDA $04F0
    let t = m.w(0x4F0);
    a = t; n = t;
    // EC82 CLC
    c = 0;
    // EC83 ADC #$10
    let t = 0x10;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // EC85 STA $04F0
    m.set_w(0x4F0, a);
    return uec88(m, left - 18, a, x, y, n | c << 16 | v);
}

/// Mode5Play_UpdateWorld@NotInvincible
pub(super) fn uec88(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEC88); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EC88 JSR $EDA0
    m.push(0xEC); m.push(0x8A);
    return ueda0(m, left - 6, a, x, y, f);
}

pub(super) fn uec8b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xEC8B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EC8B LDA $11
    let t = m.w(0x11);
    a = t; n = t;
    // EC8D BNE $EC92
    if n & 0xFF != 0 { return uec92(m, left - 6, a, x, y, n | f & !NZ); }
    // EC8F JMP $ED7D
    return ued7d(m, left - 8, a, x, y, n | f & !NZ);
}

/// Mode5Play_UpdateWorld@CheckChaseTarget
pub(super) fn uec92(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xEC92); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EC92 LDA $60
    let t = m.w(0x60);
    a = t; n = t;
    // EC94 BNE $EC9E
    if n & 0xFF != 0 { return uec9e(m, left - 6, a, x, y, n | f & !NZ); }
    // EC96 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // EC98 STA $61
    m.set_w(0x61, a);
    // EC9A LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // EC9C STA $62
    m.set_w(0x62, a);
    return uec9e(m, left - 17, a, x, y, n | f & !NZ);
}

/// Mode5Play_UpdateWorld@UpdateWeapons
pub(super) fn uec9e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xEC9E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EC9E LDX #$0D
    let t = 0x0D;
    x = t; n = t;
    // ECA0 JSR $F769
    m.push(0xEC); m.push(0xA2);
    return uf769(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ueca3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xECA3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ECA3 LDX #$0E
    let t = 0x0E;
    x = t; n = t;
    // ECA5 JSR $F36F
    m.push(0xEC); m.push(0xA7);
    return uf36f(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ueca8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xECA8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ECA8 LDX #$0F
    let t = 0x0F;
    x = t; n = t;
    // ECAA JSR $F4A0
    m.push(0xEC); m.push(0xAC);
    return uf4a0(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn uecad(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xECAD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ECAD LDX #$10
    let t = 0x10;
    x = t; n = t;
    // ECAF JSR $F92A
    m.push(0xEC); m.push(0xB1);
    return uf92a(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn uecb2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xECB2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ECB2 LDX #$11
    let t = 0x11;
    x = t; n = t;
    // ECB4 JSR $F92A
    m.push(0xEC); m.push(0xB6);
    return uf92a(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn uecb7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xECB7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ECB7 LDX #$12
    let t = 0x12;
    x = t; n = t;
    // ECB9 JSR $F73E
    m.push(0xEC); m.push(0xBB);
    return uf73e(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn uecbc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 44 { return out(m, left, a, x, y, f, 0xECBC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ECBC LDA $4A
    let t = m.w(0x4A);
    a = t; n = t;
    // ECBE BNE $ECDE
    if n & 0xFF != 0 { return uecde(m, left - 6, a, x, y, n | f & !NZ); }
    // ECC0 LDA $19
    let t = m.w(0x19);
    a = t; n = t;
    // ECC2 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // ECC4 STA $4A
    m.set_w(0x4A, a);
    // ECC6 LDA $60
    let t = m.w(0x60);
    a = t; n = t;
    // ECC8 EOR #$01
    let t = 0x01;
    a ^= t; n = a;
    // ECCA STA $60
    m.set_w(0x60, a);
    // ECCC BEQ $ECDE
    if n & 0xFF == 0 { return uecde(m, left - 24, a, x, y, n | f & !NZ); }
    // ECCE LDA $61
    let t = m.w(0x61);
    a = t; n = t;
    // ECD0 CMP $70
    let t = m.w(0x70);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // ECD2 BNE $ECDE
    if n & 0xFF != 0 { return uecde(m, left - 32, a, x, y, n | c << 16 | f & V); }
    // ECD4 EOR #$FF
    let t = 0xFF;
    a ^= t; n = a;
    // ECD6 STA $61
    m.set_w(0x61, a);
    // ECD8 LDA $62
    let t = m.w(0x62);
    a = t; n = t;
    // ECDA EOR #$FF
    let t = 0xFF;
    a ^= t; n = a;
    // ECDC STA $62
    m.set_w(0x62, a);
    return uecde(m, left - 44, a, x, y, n | c << 16 | f & V);
}

/// Mode5Play_UpdateWorld@LoopObject
pub(super) fn uecde(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xECDE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ECDE LDX $0340
    let t = m.w(0x340);
    x = t; n = t;
    // ECE1 JSR $FE98
    m.push(0xEC); m.push(0xE3);
    return ufe98(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn uece4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xECE4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ECE4 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // ECE7 BEQ $ED0E
    if n & 0xFF == 0 { return ued0e(m, left - 8, a, x, y, n | f & !NZ); }
    // ECE9 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // ECEC JSR $FB74
    m.push(0xEC); m.push(0xEE);
    return ufb74(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn uecef(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0xECEF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ECEF LDX $0340
    let t = m.w(0x340);
    x = t; n = t;
    // ECF2 LDA $0405,X
    let t = m.w(x + 0x0405); left -= (x + 0x05 >> 8) as i32;
    a = t; n = t;
    // ECF5 BNE $ED0E
    if n & 0xFF != 0 { return ued0e(m, left - 12, a, x, y, n | f & !NZ); }
    // ECF7 LDA $04BF,X
    let t = m.w(x + 0x04BF); left -= (x + 0xBF >> 8) as i32;
    a = t; n = t;
    // ECFA AND #$01
    let t = 0x01;
    a &= t; n = a;
    // ECFC BNE $ED0E
    if n & 0xFF != 0 { return ued0e(m, left - 20, a, x, y, n | f & !NZ); }
    // ECFE LDA $04BF,X
    let t = m.w(x + 0x04BF); left -= (x + 0xBF >> 8) as i32;
    a = t; n = t;
    // ED01 AND #$04
    let t = 0x04;
    a &= t; n = a;
    // ED03 BNE $ED08
    if n & 0xFF != 0 { return ued08(m, left - 27, a, x, y, n | f & !NZ); }
    // ED05 JSR $77D4
    m.push(0xED); m.push(0x07);
    return to(m, left - 32, a, x, y, n | f & !NZ, 0x77D4);
}

pub(super) fn ued08(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xED08); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ED08 LDX $0340
    let t = m.w(0x340);
    x = t; n = t;
    // ED0B JSR $79D0
    m.push(0xED); m.push(0x0D);
    return to(m, left - 10, a, x, y, n | f & !NZ, 0x79D0);
}

/// Mode5Play_UpdateWorld@NextObject
pub(super) fn ued0e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 32 { return out(m, left, a, x, y, f, 0xED0E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ED0E DEC $0340
    let i = 0x340; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // ED11 BNE $ECDE
    if n & 0xFF != 0 { return uecde(m, left - 10, a, x, y, n | f & !NZ); }
    // ED13 LDA #$0B
    let t = 0x0B;
    a = t; n = t;
    // ED15 STA $0340
    m.set_w(0x340, a);
    // ED18 LDA $066F
    let t = m.w(0x66F);
    a = t; n = t;
    // ED1B AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // ED1D BNE $ED27
    if n & 0xFF != 0 { return ued27(m, left - 23, a, x, y, n | f & !NZ); }
    // ED1F LDA $0604
    let t = m.w(0x604);
    a = t; n = t;
    // ED22 ORA #$40
    let t = 0x40;
    a |= t; n = a;
    // ED24 STA $0604
    m.set_w(0x604, a);
    return ued27(m, left - 32, a, x, y, n | f & !NZ);
}

/// Mode5Play_UpdateWorld@CheckUW
pub(super) fn ued27(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xED27); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ED27 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // ED29 BEQ $ED4F
    if n & 0xFF == 0 { return ued4f(m, left - 6, a, x, y, n | f & !NZ); }
    // ED2B LDA #$04
    let t = 0x04;
    a = t; n = t;
    // ED2D JSR $FFAC
    m.push(0xED); m.push(0x2F);
    return uffac(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn ued30(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xED30); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ED30 JSR $8650
    m.push(0xED); m.push(0x32);
    return to(m, left - 6, a, x, y, f, 0x8650);
}

pub(super) fn ued33(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xED33); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ED33 JSR $E679
    m.push(0xED); m.push(0x35);
    return ue679(m, left - 6, a, x, y, f);
}

pub(super) fn ued36(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xED36); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ED36 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // ED38 JSR $FFAC
    m.push(0xED); m.push(0x3A);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ued3b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xED3B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ED3B JSR $8BBC
    m.push(0xED); m.push(0x3D);
    return to(m, left - 6, a, x, y, f, 0x8BBC);
}

pub(super) fn ued3e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xED3E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ED3E JSR $8AAD
    m.push(0xED); m.push(0x40);
    return to(m, left - 6, a, x, y, f, 0x8AAD);
}

pub(super) fn ued41(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xED41); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ED41 JSR $A5F3
    m.push(0xED); m.push(0x43);
    return to(m, left - 6, a, x, y, f, 0xA5F3);
}

pub(super) fn ued44(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xED44); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ED44 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // ED46 JSR $FFAC
    m.push(0xED); m.push(0x48);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ued49(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xED49); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ED49 JSR $A17C
    m.push(0xED); m.push(0x4B);
    return to(m, left - 6, a, x, y, f, 0xA17C);
}

pub(super) fn ued4c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xED4C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ED4C JMP $ED6A
    return ued6a(m, left - 3, a, x, y, f);
}

/// Mode5Play_UpdateWorld@CheckOW
pub(super) fn ued4f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0xED4F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ED4F LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // ED51 CMP #$05
    let t = 0x05;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // ED53 BNE $ED62
    if n & 0xFF != 0 { return ued62(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // ED55 LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // ED57 LDA $687E,Y
    let t = m.s(y + 0x087E); left -= (y + 0x7E >> 8) as i32;
    a = t; n = t;
    // ED5A AND #$04
    let t = 0x04;
    a &= t; n = a;
    // ED5C ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // ED5D ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // ED5E ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // ED5F JSR $6D80
    m.push(0xED); m.push(0x61);
    return to(m, left - 28, a, x, y, n | c << 16 | f & V, 0x6D80);
}

/// Mode5Play_UpdateWorld@CheckZora
pub(super) fn ued62(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xED62); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ED62 LDA #$04
    let t = 0x04;
    a = t; n = t;
    // ED64 JSR $FFAC
    m.push(0xED); m.push(0x66);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ued67(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xED67); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ED67 JSR $86E0
    m.push(0xED); m.push(0x69);
    return to(m, left - 6, a, x, y, f, 0x86E0);
}

/// Mode5Play_UpdateWorld@TransferStatusBarMap
pub(super) fn ued6a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xED6A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ED6A LDA $0301
    let t = m.w(0x301);
    a = t; n = t;
    // ED6D BNE $ED7D
    if n & 0xFF != 0 { return ued7d(m, left - 7, a, x, y, n | f & !NZ); }
    // ED6F LDA $04E5
    let t = m.w(0x4E5);
    a = t; n = t;
    // ED72 BEQ $ED7D
    if n & 0xFF == 0 { return ued7d(m, left - 13, a, x, y, n | f & !NZ); }
    // ED74 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // ED76 STA $04E5
    m.set_w(0x4E5, a);
    // ED79 LDA #$44
    let t = 0x44;
    a = t; n = t;
    // ED7B STA $14
    m.set_w(0x14, a);
    return ued7d(m, left - 23, a, x, y, n | f & !NZ);
}

/// Mode5Play_UpdateWorld@FinishUpdatePlay
pub(super) fn ued7d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xED7D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ED7D JSR $E7FE
    m.push(0xED); m.push(0x7F);
    return ue7fe(m, left - 6, a, x, y, f);
}

pub(super) fn ued80(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xED80); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ED80 JSR $E6EA
    m.push(0xED); m.push(0x82);
    return ue6ea(m, left - 6, a, x, y, f);
}

pub(super) fn ued83(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xED83); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ED83 JSR $7328
    m.push(0xED); m.push(0x85);
    return to(m, left - 6, a, x, y, f, 0x7328);
}

pub(super) fn ued86(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xED86); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ED86 JSR $E78A
    m.push(0xED); m.push(0x88);
    return ue78a(m, left - 6, a, x, y, f);
}

/// World_UpdateHeartsAndRupees
pub(super) fn ued89(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xED89); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ED89 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // ED8B JSR $FFAC
    m.push(0xED); m.push(0x8D);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ued8e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xED8E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ED8E JSR $B1E6
    m.push(0xED); m.push(0x90);
    return to(m, left - 6, a, x, y, f, 0xB1E6);
}

pub(super) fn ued91(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xED91); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ED91 JMP $6CC0
    return to(m, left - 3, a, x, y, f, 0x6CC0);
}

/// Link_Update
pub(super) fn ueda0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xEDA0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EDA0 LDX #$00
    let t = 0x00;
    x = t; n = t;
    // EDA2 JSR $FE98
    m.push(0xED); m.push(0xA4);
    return ufe98(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ueda5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0xEDA5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EDA5 LDA $AC
    let t = m.w(0xAC);
    a = t; n = t;
    // EDA7 AND #$C0
    let t = 0xC0;
    a &= t; n = a;
    // EDA9 CMP #$40
    let t = 0x40;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EDAB BEQ $EDEA
    if n & 0xFF == 0 { return uedea(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // EDAD LDA $0512
    let t = m.w(0x512);
    a = t; n = t;
    // EDB0 BEQ $EDBA
    if n & 0xFF == 0 { return uedba(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // EDB2 LDA $03F8
    let t = m.w(0x3F8);
    a = t; n = t;
    // EDB5 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // EDB7 STA $03F8
    m.set_w(0x3F8, a);
    return uedba(m, left - 25, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uedba(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xEDBA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EDBA LDA #$05
    let t = 0x05;
    a = t; n = t;
    // EDBC JSR $FFAC
    m.push(0xED); m.push(0xBE);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn uedbf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEDBF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EDBF JSR $B29A
    m.push(0xED); m.push(0xC1);
    return to(m, left - 6, a, x, y, f, 0xB29A);
}

pub(super) fn uedc2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEDC2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EDC2 JSR $EFD0
    m.push(0xED); m.push(0xC4);
    return uefd0(m, left - 6, a, x, y, f);
}

/// Link_EndMoveAndAnimateInRoom
pub(super) fn uedc5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xEDC5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EDC5 LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // EDC7 CMP #$0A
    let t = 0x0A;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EDC9 BEQ $EDEA
    if n & 0xFF == 0 { return uedea(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // EDCB JSR $F23C
    m.push(0xED); m.push(0xCD);
    return uf23c(m, left - 13, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uedce(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xEDCE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EDCE LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // EDD0 BEQ $EDD5
    if n & 0xFF == 0 { return uedd5(m, left - 6, a, x, y, n | f & !NZ); }
    // EDD2 JSR $6EFB
    m.push(0xED); m.push(0xD4);
    return to(m, left - 11, a, x, y, n | f & !NZ, 0x6EFB);
}

/// Link_EndMoveAndAnimateInRoom@Exit
pub(super) fn uedd5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xEDD5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EDD5 LDX #$00
    let t = 0x00;
    x = t; n = t;
    return uedd7(m, left - 2, a, x, y, n | f & !NZ);
}

/// Obj_SnapToGrid
pub(super) fn uedd7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0xEDD7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EDD7 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // EDDA BNE $EDEA
    if n & 0xFF != 0 { return uedea(m, left - 7, a, x, y, n | f & !NZ); }
    // EDDC LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // EDDE AND #$F8
    let t = 0xF8;
    a &= t; n = a;
    // EDE0 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // EDE2 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // EDE4 AND #$F8
    let t = 0xF8;
    a &= t; n = a;
    // EDE6 ORA #$05
    let t = 0x05;
    a |= t; n = a;
    // EDE8 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    return uedea(m, left - 28, a, x, y, n | f & !NZ);
}

/// Obj_SnapToGrid_Return
pub(super) fn uedea(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEDEA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EDEA RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xEDEA) }; return to(m, left - 6, a, x, y, f, t);
}

/// Tile_GetUnderObj
pub(super) fn uedf4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xEDF4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EDF4 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // EDF6 STY $0F
    m.set_w(0x0F, y);
    // EDF8 BEQ $EE10
    if n & 0xFF == 0 { return uee10(m, left - 9, a, x, y, n | f & !NZ); }
    return uedfa(m, left - 7, a, x, y, n | f & !NZ);
}

/// Tile_GetAheadOfObj
pub(super) fn uedfa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xEDFA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EDFA LDY #$F8
    let t = 0xF8;
    y = t; n = t;
    // EDFC CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // EDFE BEQ $EE02
    if n & 0xFF == 0 { return uee02(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // EE00 LDY #$F0
    let t = 0xF0;
    y = t; n = t;
    return uee02(m, left - 8, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uee02(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xEE02); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EE02 LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // EE04 AND #$05
    let t = 0x05;
    a &= t; n = a;
    // EE06 BEQ $EE10
    if n & 0xFF == 0 { return uee10(m, left - 8, a, x, y, n | f & !NZ); }
    // EE08 LDY #$08
    let t = 0x08;
    y = t; n = t;
    // EE0A AND #$04
    let t = 0x04;
    a &= t; n = a;
    // EE0C BNE $EE10
    if n & 0xFF != 0 { return uee10(m, left - 14, a, x, y, n | f & !NZ); }
    // EE0E LDY #$10
    let t = 0x10;
    y = t; n = t;
    return uee10(m, left - 15, a, x, y, n | f & !NZ);
}

/// Tile_GetAtObjOffset
pub(super) fn uee10(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 32 { return out(m, left, a, x, y, f, 0xEE10); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EE10 STY $04
    m.set_w(0x04, y);
    // EE12 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // EE14 CLC
    c = 0;
    // EE15 ADC #$0B
    let t = 0x0B;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // EE17 TAY
    y = a; n = y;
    // EE18 PHA
    m.push(a);
    // EE19 LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // EE1B AND #$0C
    let t = 0x0C;
    a &= t; n = a;
    // EE1D BEQ $EE31
    if n & 0xFF == 0 { return uee31(m, left - 24, a, x, y, n | c << 16 | v); }
    // EE1F AND #$04
    let t = 0x04;
    a &= t; n = a;
    // EE21 BEQ $EE27
    if n & 0xFF == 0 { return uee27(m, left - 28, a, x, y, n | c << 16 | v); }
    // EE23 CPY #$DD
    let t = 0xDD;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // EE25 BCS $EE2C
    if c != 0 { return uee2c(m, left - 32, a, x, y, n | c << 16 | v); }
    return uee27(m, left - 31, a, x, y, n | c << 16 | v);
}

/// Tile_GetAtObjOffset@AdjustY
pub(super) fn uee27(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xEE27); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EE27 PLA
    a = m.pull(); n = a;
    // EE28 CLC
    c = 0;
    // EE29 ADC $04
    let t = m.w(0x04);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // EE2B PHA
    m.push(a);
    return uee2c(m, left - 12, a, x, y, n | c << 16 | v);
}

/// Tile_GetAtObjOffset@AsIsX
pub(super) fn uee2c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xEE2C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EE2C LDY $70,X
    let t = m.w(x + 0x70 & 0xFF);
    y = t; n = t;
    // EE2E JMP $EE48
    return uee48(m, left - 7, a, x, y, n | f & !NZ);
}

/// Tile_GetAtObjOffset@AdjustX
pub(super) fn uee31(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xEE31); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EE31 LDY $70,X
    let t = m.w(x + 0x70 & 0xFF);
    y = t; n = t;
    // EE33 LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // EE35 AND #$01
    let t = 0x01;
    a &= t; n = a;
    // EE37 BEQ $EE3F
    if n & 0xFF == 0 { return uee3f(m, left - 12, a, x, y, n | f & !NZ); }
    // EE39 CPY #$F0
    let t = 0xF0;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // EE3B BCS $EE48
    if c != 0 { return uee48(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // EE3D BCC $EE43
    if c == 0 { return uee43(m, left - 18, a, x, y, n | c << 16 | f & V); }
    return uee3f(m, left - 17, a, x, y, n | c << 16 | f & V);
}

/// Tile_GetAtObjOffset@CheckLeftBoundary
pub(super) fn uee3f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xEE3F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EE3F CPY #$10
    let t = 0x10;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // EE41 BCC $EE48
    if c == 0 { return uee48(m, left - 5, a, x, y, n | c << 16 | f & V); }
    return uee43(m, left - 4, a, x, y, n | c << 16 | f & V);
}

/// Tile_GetAtObjOffset@AddHotspotOffset
pub(super) fn uee43(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xEE43); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EE43 TYA
    a = y; n = a;
    // EE44 CLC
    c = 0;
    // EE45 ADC $04
    let t = m.w(0x04);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // EE47 TAY
    y = a; n = y;
    return uee48(m, left - 9, a, x, y, n | c << 16 | v);
}

/// Tile_GetAtObjOffset@FetchTile
pub(super) fn uee48(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 85 { return out(m, left, a, x, y, f, 0xEE48); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EE48 TYA
    a = y; n = a;
    // EE49 AND #$F8
    let t = 0xF8;
    a &= t; n = a;
    // EE4B LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // EE4C LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // EE4D TAY
    y = a; n = y;
    // EE4E LDA $E400,Y
    let t = m.p(y + 0x1E400);
    a = t; n = t;
    // EE51 STA $00
    m.set_w(0x00, a);
    // EE53 LDA $E401,Y
    let t = m.p(y + 0x1E401); left -= (y + 0x01 >> 8) as i32;
    a = t; n = t;
    // EE56 STA $01
    m.set_w(0x01, a);
    // EE58 PLA
    a = m.pull(); n = a;
    // EE59 SEC
    c = 1;
    // EE5A SBC #$40
    let t = 0x40;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // EE5C LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // EE5D LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // EE5E LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // EE5F TAY
    y = a; n = y;
    // EE60 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 40, a, x, y, n | c << 16 | v, 0xEE60) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // EE62 STA $049E,X
    m.set_w(x + 0x049E, a);
    // EE65 LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // EE67 AND #$0C
    let t = 0x0C;
    a &= t; n = a;
    // EE69 BEQ $EE7A
    if n & 0xFF == 0 { return uee7a(m, left - 58, a, x, y, n | c << 16 | v); }
    // EE6B TYA
    a = y; n = a;
    // EE6C CLC
    c = 0;
    // EE6D ADC #$16
    let t = 0x16;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // EE6F TAY
    y = a; n = y;
    // EE70 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 65, a, x, y, n | c << 16 | v, 0xEE70) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // EE72 CMP $049E,X
    let t = m.w(x + 0x049E); left -= (x + 0x9E >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EE75 BCC $EE7A
    if c == 0 { return uee7a(m, left - 77, a, x, y, n | c << 16 | v); }
    // EE77 STA $049E,X
    m.set_w(x + 0x049E, a);
    return uee7a(m, left - 81, a, x, y, n | c << 16 | v);
}

/// Tile_GetAtObjOffset@CheckWalkable
pub(super) fn uee7a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xEE7A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EE7A LDA $049E,X
    let t = m.w(x + 0x049E); left -= (x + 0x9E >> 8) as i32;
    a = t; n = t;
    // EE7D LDY $10
    let t = m.w(0x10);
    y = t; n = t;
    // EE7F BNE $EEB7
    if n & 0xFF != 0 { return ueeb7(m, left - 10, a, x, y, n | f & !NZ); }
    // EE81 LDA $049E,X
    let t = m.w(x + 0x049E); left -= (x + 0x9E >> 8) as i32;
    a = t; n = t;
    // EE84 LDY #$09
    let t = 0x09;
    y = t; n = t;
    return uee86(m, left - 15, a, x, y, n | f & !NZ);
}

/// Tile_GetAtObjOffset@MatchWalkableTile
pub(super) fn uee86(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xEE86); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EE86 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // EE87 BMI $EE90
    if n & N != 0 { return uee90(m, left - 5, a, x, y, n | f & !NZ); }
    // EE89 CMP $EDEB,Y
    let t = m.p(y + 0x1EDEB); left -= (y + 0xEB >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EE8C BNE $EE86
    if n & 0xFF != 0 { return uee86(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // EE8E LDA #$26
    let t = 0x26;
    a = t; n = t;
    return uee90(m, left - 12, a, x, y, n | c << 16 | f & V);
}

/// Tile_GetAtObjOffset@SetTile
pub(super) fn uee90(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 43 { return out(m, left, a, x, y, f, 0xEE90); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EE90 STA $049E,X
    m.set_w(x + 0x049E, a);
    // EE93 CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // EE95 BNE $EEB4
    if n & 0xFF != 0 { return ueeb4(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // EE97 LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    // EE99 CMP #$1F
    let t = 0x1F;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EE9B BNE $EEB4
    if n & 0xFF != 0 { return ueeb4(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // EE9D LDA #$0C
    let t = 0x0C;
    a = t; n = t;
    // EE9F AND $0F
    let t = m.w(0x0F);
    a &= t; n = a;
    // EEA1 BEQ $EEB4
    if n & 0xFF == 0 { return ueeb4(m, left - 24, a, x, y, n | c << 16 | f & V); }
    // EEA3 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // EEA5 CMP #$80
    let t = 0x80;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EEA7 BNE $EEB4
    if n & 0xFF != 0 { return ueeb4(m, left - 31, a, x, y, n | c << 16 | f & V); }
    // EEA9 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // EEAB CMP #$56
    let t = 0x56;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EEAD BCS $EEB4
    if c != 0 { return ueeb4(m, left - 38, a, x, y, n | c << 16 | f & V); }
    // EEAF LDA #$26
    let t = 0x26;
    a = t; n = t;
    // EEB1 STA $049E
    m.set_w(0x49E, a);
    return ueeb4(m, left - 43, a, x, y, n | c << 16 | f & V);
}

/// Tile_GetAtObjOffset@ReturnTile
pub(super) fn ueeb4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xEEB4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EEB4 LDA $049E,X
    let t = m.w(x + 0x049E); left -= (x + 0x9E >> 8) as i32;
    a = t; n = t;
    return ueeb7(m, left - 4, a, x, y, n | f & !NZ);
}

/// Tile_GetAtObjOffset@Exit
pub(super) fn ueeb7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEEB7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EEB7 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xEEB7) }; return to(m, left - 6, a, x, y, f, t);
}

/// Shove_Update
pub(super) fn ueeb8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0xEEB8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EEB8 LDA $C0,X
    let t = m.w(x + 0xC0 & 0xFF);
    a = t; n = t;
    // EEBA ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // EEBB BCC $EEE0
    if c == 0 { return ueee0(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // EEBD LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // EEBE STA $C0,X
    m.set_w(x + 0xC0 & 0xFF, a);
    // EEC0 LDY $98,X
    let t = m.w(x + 0x98 & 0xFF);
    y = t; n = t;
    // EEC2 CPY #$03
    let t = 0x03;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // EEC4 BCC $EEDB
    if c == 0 { return ueedb(m, left - 23, a, x, y, n | c << 16 | f & V); }
    // EEC6 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // EEC8 BEQ $EEDA
    if n & 0xFF == 0 { return ueeda(m, left - 27, a, x, y, n | c << 16 | f & V); }
    return ueeca(m, left - 26, a, x, y, n | c << 16 | f & V);
}

/// Shove_Update@CheckPerpendicularShove
pub(super) fn ueeca(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xEECA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EECA LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // EECD BEQ $EEDA
    if n & 0xFF == 0 { return ueeda(m, left - 7, a, x, y, n | f & !NZ); }
    // EECF CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // EED1 BNE $EEE4
    if n & 0xFF != 0 { return ueee4(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // EED3 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // EED5 JSR $7013
    m.push(0xEE); m.push(0xD7);
    return to(m, left - 19, a, x, y, n | c << 16 | f & V, 0x7013);
}

pub(super) fn ueed8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xEED8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EED8 STA $C0
    m.set_w(0xC0, a);
    return ueeda(m, left - 3, a, x, y, f);
}

/// Shove_Update@Exit
pub(super) fn ueeda(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEEDA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EEDA RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xEEDA) }; return to(m, left - 6, a, x, y, f, t);
}

/// Shove_Update@FacingHorizontally
pub(super) fn ueedb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xEEDB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EEDB AND #$0C
    let t = 0x0C;
    a &= t; n = a;
    // EEDD BNE $EECA
    if n & 0xFF != 0 { return ueeca(m, left - 5, a, x, y, n | f & !NZ); }
    // EEDF RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, n | f & !NZ, 0xEEDF) }; return to(m, left - 10, a, x, y, n | f & !NZ, t);
}

/// Shove_Update@MoveIfNotDone
pub(super) fn ueee0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xEEE0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EEE0 LDA $D3,X
    let t = m.w(x + 0xD3 & 0xFF);
    a = t; n = t;
    // EEE2 BNE $EEEB
    if n & 0xFF != 0 { return ueeeb(m, left - 7, a, x, y, n | f & !NZ); }
    return ueee4(m, left - 6, a, x, y, n | f & !NZ);
}

/// Shove_Reset
pub(super) fn ueee4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xEEE4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EEE4 LDA #$00
    let t = 0x00;
    a = t; n = t;
    return ueee6(m, left - 2, a, x, y, n | f & !NZ);
}

/// Shove_SetDirAndDistance
pub(super) fn ueee6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xEEE6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EEE6 STA $C0,X
    m.set_w(x + 0xC0 & 0xFF, a);
    // EEE8 STA $D3,X
    m.set_w(x + 0xD3 & 0xFF, a);
    // EEEA RTS
    let Some(t) = m.pull_return() else { return out(m, left - 8, a, x, y, f, 0xEEEA) }; return to(m, left - 14, a, x, y, f, t);
}

/// Shove_MovePixels
pub(super) fn ueeeb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xEEEB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EEEB LDA #$04
    let t = 0x04;
    a = t; n = t;
    // EEED STA $03
    m.set_w(0x03, a);
    return ueeef(m, left - 5, a, x, y, n | f & !NZ);
}

/// Shove_MovePixels@LoopShovePixel
pub(super) fn ueeef(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xEEEF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EEEF LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // EEF2 BNE $EF05
    if n & 0xFF != 0 { return uef05(m, left - 8, a, x, y, n | f & !NZ); }
    // EEF4 JSR $EDD7
    m.push(0xEE); m.push(0xF6);
    return uedd7(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn ueef7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xEEF7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EEF7 LDA $C0,X
    let t = m.w(x + 0xC0 & 0xFF);
    a = t; n = t;
    // EEF9 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // EEFB STA $0F
    m.set_w(0x0F, a);
    // EEFD JSR $EDFA
    m.push(0xEE); m.push(0xFF);
    return uedfa(m, left - 15, a, x, y, n | f & !NZ);
}

pub(super) fn uef00(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xEF00); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EF00 CMP $034A
    let t = m.w(0x34A);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EF03 BCS $EEE4
    if c != 0 { return ueee4(m, left - 8, a, x, y, n | c << 16 | f & V); }
    return uef05(m, left - 6, a, x, y, n | c << 16 | f & V);
}

/// Shove_MovePixels@CheckBoundary
pub(super) fn uef05(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xEF05); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EF05 LDA $C0,X
    let t = m.w(x + 0xC0 & 0xFF);
    a = t; n = t;
    // EF07 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // EF09 JSR $6FB6
    m.push(0xEF); m.push(0x0B);
    return to(m, left - 12, a, x, y, n | f & !NZ, 0x6FB6);
}

pub(super) fn uef0c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xEF0C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EF0C BEQ $EEE4
    if n & 0xFF == 0 { return ueee4(m, left - 4, a, x, y, f); }
    // EF0E LDA $0350
    let t = m.w(0x350);
    a = t; n = t;
    // EF11 CMP #$36
    let t = 0x36;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EF13 BEQ $EF1D
    if n & 0xFF == 0 { return uef1d(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // EF15 CMP #$4B
    let t = 0x4B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EF17 BCC $EF24
    if c == 0 { return uef24(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // EF19 CMP #$53
    let t = 0x53;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EF1B BCS $EF24
    if c != 0 { return uef24(m, left - 19, a, x, y, n | c << 16 | f & V); }
    return uef1d(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Shove_MovePixels@CheckBlocked
pub(super) fn uef1d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEF1D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EF1D JSR $6E46
    m.push(0xEF); m.push(0x1F);
    return to(m, left - 6, a, x, y, f, 0x6E46);
}

pub(super) fn uef20(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xEF20); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EF20 LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // EF22 BEQ $EEE4
    if n & 0xFF == 0 { return ueee4(m, left - 7, a, x, y, n | f & !NZ); }
    return uef24(m, left - 5, a, x, y, n | f & !NZ);
}

/// Shove_MovePixels@ChooseSpeed
pub(super) fn uef24(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xEF24); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EF24 LDY #$01
    let t = 0x01;
    y = t; n = t;
    // EF26 LDA $C0,X
    let t = m.w(x + 0xC0 & 0xFF);
    a = t; n = t;
    // EF28 AND #$05
    let t = 0x05;
    a &= t; n = a;
    // EF2A BNE $EF2E
    if n & 0xFF != 0 { return uef2e(m, left - 11, a, x, y, n | f & !NZ); }
    // EF2C LDY #$FF
    let t = 0xFF;
    y = t; n = t;
    return uef2e(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn uef2e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 37 { return out(m, left, a, x, y, f, 0xEF2E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EF2E STY $02
    m.set_w(0x02, y);
    // EF30 DEC $D3,X
    let i = x + 0xD3 & 0xFF; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // EF32 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // EF35 CLC
    c = 0;
    // EF36 ADC $02
    let t = m.w(0x02);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // EF38 STA $0394,X
    m.set_w(x + 0x0394, a);
    // EF3B AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // EF3D BEQ $EF47
    if n & 0xFF == 0 { return uef47(m, left - 28, a, x, y, n | c << 16 | v); }
    // EF3F CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // EF41 BNE $EF4A
    if n & 0xFF != 0 { return uef4a(m, left - 32, a, x, y, n | c << 16 | v); }
    // EF43 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // EF45 BNE $EF4A
    if n & 0xFF != 0 { return uef4a(m, left - 36, a, x, y, n | c << 16 | v); }
    return uef47(m, left - 35, a, x, y, n | c << 16 | v);
}

/// Shove_MovePixels@SetGridOffset
pub(super) fn uef47(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xEF47); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EF47 STA $0394,X
    m.set_w(x + 0x0394, a);
    return uef4a(m, left - 5, a, x, y, f);
}

/// Shove_MovePixels@ApplySpeed
pub(super) fn uef4a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xEF4A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EF4A LDA $C0,X
    let t = m.w(x + 0xC0 & 0xFF);
    a = t; n = t;
    // EF4C AND #$03
    let t = 0x03;
    a &= t; n = a;
    // EF4E BEQ $EF5A
    if n & 0xFF == 0 { return uef5a(m, left - 9, a, x, y, n | f & !NZ); }
    // EF50 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // EF52 CLC
    c = 0;
    // EF53 ADC $02
    let t = m.w(0x02);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // EF55 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // EF57 JMP $EF61
    return uef61(m, left - 24, a, x, y, n | c << 16 | v);
}

/// Shove_MovePixels@AddToY
pub(super) fn uef5a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xEF5A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EF5A LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // EF5C CLC
    c = 0;
    // EF5D ADC $02
    let t = m.w(0x02);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // EF5F STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    return uef61(m, left - 13, a, x, y, n | c << 16 | v);
}

/// Shove_MovePixels@NextShovePixel
pub(super) fn uef61(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xEF61); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EF61 DEC $03
    let i = 0x03; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // EF63 BNE $EEEF
    if n & 0xFF != 0 { return ueeef(m, left - 9, a, x, y, n | f & !NZ); }
    // EF65 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 7, a, x, y, n | f & !NZ, 0xEF65) }; return to(m, left - 13, a, x, y, n | f & !NZ, t);
}

/// Flute_Wield
pub(super) fn uef71(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 39 { return out(m, left, a, x, y, f, 0xEF71); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EF71 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // EF73 STA $0602
    m.set_w(0x602, a);
    // EF76 LDA #$98
    let t = 0x98;
    a = t; n = t;
    // EF78 STA $3C
    m.set_w(0x3C, a);
    // EF7A LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // EF7C BNE $EFC7
    if n & 0xFF != 0 { return uefc7(m, left - 17, a, x, y, n | f & !NZ); }
    // EF7E LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // EF80 CMP #$05
    let t = 0x05;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EF82 BNE $EFB8
    if n & 0xFF != 0 { return uefb8(m, left - 24, a, x, y, n | c << 16 | f & V); }
    // EF84 LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // EF86 LDA $062D,Y
    let t = m.w(y + 0x062D); left -= (y + 0x2D >> 8) as i32;
    a = t; n = t;
    // EF89 PHA
    m.push(a);
    // EF8A LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    // EF8C LDY #$0A
    let t = 0x0A;
    y = t; n = t;
    return uef8e(m, left - 38, a, x, y, n | c << 16 | f & V);
}

/// Flute_Wield@FindSecretRoom
pub(super) fn uef8e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xEF8E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EF8E CMP $EF66,Y
    let t = m.p(y + 0x1EF66); left -= (y + 0x66 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // EF91 BEQ $EF98
    if n & 0xFF == 0 { return uef98(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // EF93 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // EF94 BPL $EF8E
    if n & N == 0 { return uef8e(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // EF96 BMI $EFB9
    if n & N != 0 { return uefb9(m, left - 13, a, x, y, n | c << 16 | f & V); }
    return uef98(m, left - 12, a, x, y, n | c << 16 | f & V);
}

/// Flute_Wield@Found
pub(super) fn uef98(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xEF98); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EF98 CPY #$00
    let t = 0x00;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // EF9A BNE $EFA1
    if n & 0xFF != 0 { return uefa1(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // EF9C PLA
    a = m.pull(); n = a;
    // EF9D BNE $EFBA
    if n & 0xFF != 0 { return uefba(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // EF9F BEQ $EFA4
    if n & 0xFF == 0 { return uefa4(m, left - 13, a, x, y, n | c << 16 | f & V); }
    return uefa1(m, left - 12, a, x, y, n | c << 16 | f & V);
}

/// Flute_Wield@Normal
pub(super) fn uefa1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xEFA1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EFA1 PLA
    a = m.pull(); n = a;
    // EFA2 BEQ $EFBA
    if n & 0xFF == 0 { return uefba(m, left - 7, a, x, y, n | f & !NZ); }
    return uefa4(m, left - 6, a, x, y, n | f & !NZ);
}

/// Flute_Wield@RevealSecret
pub(super) fn uefa4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xEFA4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EFA4 LDA $051A
    let t = m.w(0x51A);
    a = t; n = t;
    // EFA7 BNE $EFB8
    if n & 0xFF != 0 { return uefb8(m, left - 7, a, x, y, n | f & !NZ); }
    // EFA9 LDY #$09
    let t = 0x09;
    y = t; n = t;
    return uefab(m, left - 8, a, x, y, n | f & !NZ);
}

/// Flute_Wield@FindEmptySlot
pub(super) fn uefab(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xEFAB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EFAB DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // EFAC BMI $EFB8
    if n & N != 0 { return uefb8(m, left - 5, a, x, y, n | f & !NZ); }
    // EFAE LDA $0350,Y
    let t = m.w(y + 0x0350); left -= (y + 0x50 >> 8) as i32;
    a = t; n = t;
    // EFB1 BNE $EFAB
    if n & 0xFF != 0 { return uefab(m, left - 11, a, x, y, n | f & !NZ); }
    // EFB3 LDA #$5E
    let t = 0x5E;
    a = t; n = t;
    // EFB5 STA $0350,Y
    m.set_w(y + 0x0350, a);
    return uefb8(m, left - 17, a, x, y, n | f & !NZ);
}

/// Flute_Wield@Exit
pub(super) fn uefb8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEFB8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EFB8 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xEFB8) }; return to(m, left - 6, a, x, y, f, t);
}

/// Flute_Wield@FluteSecretNotFound
pub(super) fn uefb9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xEFB9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EFB9 PLA
    a = m.pull(); n = a;
    return uefba(m, left - 4, a, x, y, n | f & !NZ);
}

/// Flute_Wield@SummonWhirlwind
pub(super) fn uefba(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xEFBA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EFBA LDA #$01
    let t = 0x01;
    a = t; n = t;
    // EFBC JSR $FFAC
    m.push(0xEF); m.push(0xBE);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn uefbf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEFBF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EFBF JSR $A0A8
    m.push(0xEF); m.push(0xC1);
    return to(m, left - 6, a, x, y, f, 0xA0A8);
}

pub(super) fn uefc2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xEFC2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EFC2 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // EFC4 JMP $FFAC
    return uffac(m, left - 5, a, x, y, n | f & !NZ);
}

/// Flute_Wield@FlagFluteUsed
pub(super) fn uefc7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xEFC7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EFC7 LDA $051B
    let t = m.w(0x51B);
    a = t; n = t;
    // EFCA BNE $EFCF
    if n & 0xFF != 0 { return uefcf(m, left - 7, a, x, y, n | f & !NZ); }
    // EFCC INC $051B
    let i = 0x51B; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return uefcf(m, left - 12, a, x, y, n | f & !NZ);
}

/// Flute_Wield_Return
pub(super) fn uefcf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xEFCF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EFCF RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xEFCF) }; return to(m, left - 6, a, x, y, f, t);
}

/// Walker_Move
pub(super) fn uefd0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xEFD0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EFD0 LDA $C0,X
    let t = m.w(x + 0xC0 & 0xFF);
    a = t; n = t;
    // EFD2 BEQ $EFD7
    if n & 0xFF == 0 { return uefd7(m, left - 7, a, x, y, n | f & !NZ); }
    // EFD4 JMP $EEB8
    return ueeb8(m, left - 9, a, x, y, n | f & !NZ);
}

/// Walker_Move@ChooseObjDirOrInputDir
pub(super) fn uefd7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xEFD7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EFD7 CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // EFD9 BNE $EFE9
    if n & 0xFF != 0 { return uefe9(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // EFDB LDA $0394
    let t = m.w(0x394);
    a = t; n = t;
    // EFDE BEQ $EFE9
    if n & 0xFF == 0 { return uefe9(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // EFE0 LDA $03F8
    let t = m.w(0x3F8);
    a = t; n = t;
    // EFE3 BEQ $F001
    if n & 0xFF == 0 { return uf001(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // EFE5 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // EFE7 BNE $F003
    if n & 0xFF != 0 { return uf003(m, left - 23, a, x, y, n | c << 16 | f & V); }
    return uefe9(m, left - 21, a, x, y, n | c << 16 | f & V);
}

/// Walker_Move@CheckStunned
pub(super) fn uefe9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xEFE9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EFE9 CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // EFEB BEQ $EFF4
    if n & 0xFF == 0 { return ueff4(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // EFED LDA $066C
    let t = m.w(0x66C);
    a = t; n = t;
    // EFF0 ORA $3D,X
    let t = m.w(x + 0x3D & 0xFF);
    a |= t; n = a;
    // EFF2 BNE $EFCF
    if n & 0xFF != 0 { return uefcf(m, left - 15, a, x, y, n | c << 16 | f & V); }
    return ueff4(m, left - 14, a, x, y, n | c << 16 | f & V);
}

/// Walker_Move@TakeSingleInputDir
pub(super) fn ueff4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xEFF4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EFF4 LDA $03F8,X
    let t = m.w(x + 0x03F8); left -= (x + 0xF8 >> 8) as i32;
    a = t; n = t;
    // EFF7 BEQ $F001
    if n & 0xFF == 0 { return uf001(m, left - 8, a, x, y, n | f & !NZ); }
    // EFF9 JSR $7013
    m.push(0xEF); m.push(0xFB);
    return to(m, left - 12, a, x, y, n | f & !NZ, 0x7013);
}

pub(super) fn ueffc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xEFFC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // EFFC LDA $6DC3,Y
    let t = m.s(y + 0x0DC3); left -= (y + 0xC3 >> 8) as i32;
    a = t; n = t;
    // EFFF BNE $F003
    if n & 0xFF != 0 { return uf003(m, left - 7, a, x, y, n | f & !NZ); }
    return uf001(m, left - 6, a, x, y, n | f & !NZ);
}

/// Walker_Move@ZeroMovingDir
pub(super) fn uf001(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xF001); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F001 LDA #$00
    let t = 0x00;
    a = t; n = t;
    return uf003(m, left - 2, a, x, y, n | f & !NZ);
}

/// Walker_Move@SetMovingDir
pub(super) fn uf003(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0xF003); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F003 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // F005 STA $0F
    m.set_w(0x0F, a);
    // F007 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F009 STA $0E
    m.set_w(0x0E, a);
    // F00B CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F00D BNE $F01D
    if n & 0xFF != 0 { return uf01d(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // F00F LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F011 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // F013 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F015 BEQ $F01B
    if n & 0xFF == 0 { return uf01b(m, left - 25, a, x, y, n | c << 16 | f & V); }
    // F017 CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F019 BNE $F01D
    if n & 0xFF != 0 { return uf01d(m, left - 29, a, x, y, n | c << 16 | f & V); }
    return uf01b(m, left - 28, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uf01b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xF01B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F01B STX $0F
    m.set_w(0x0F, x);
    return uf01d(m, left - 3, a, x, y, f);
}

/// Walker_Move@LinkOnlyChecks
pub(super) fn uf01d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xF01D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F01D CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F01F BNE $F063
    if n & 0xFF != 0 { return uf063(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // F021 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // F023 JSR $FFAC
    m.push(0xF0); m.push(0x25);
    return uffac(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uf026(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF026); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F026 JSR $A13E
    m.push(0xF0); m.push(0x28);
    return to(m, left - 6, a, x, y, f, 0xA13E);
}

pub(super) fn uf029(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xF029); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F029 LDA $0350
    let t = m.w(0x350);
    a = t; n = t;
    // F02C CMP #$36
    let t = 0x36;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F02E BEQ $F038
    if n & 0xFF == 0 { return uf038(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // F030 CMP #$4B
    let t = 0x4B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F032 BCC $F03B
    if c == 0 { return uf03b(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // F034 CMP #$53
    let t = 0x53;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F036 BCS $F03B
    if c != 0 { return uf03b(m, left - 17, a, x, y, n | c << 16 | f & V); }
    return uf038(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Walker_Move@CheckPersonBlocking
pub(super) fn uf038(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF038); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F038 JSR $6E46
    m.push(0xF0); m.push(0x3A);
    return to(m, left - 6, a, x, y, f, 0x6E46);
}

/// Walker_Move@CheckSubroomOrDoorways
pub(super) fn uf03b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xF03B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F03B LDA $53
    let t = m.w(0x53);
    a = t; n = t;
    // F03D BNE $F066
    if n & 0xFF != 0 { return uf066(m, left - 6, a, x, y, n | f & !NZ); }
    // F03F LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // F041 CMP #$09
    let t = 0x09;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F043 BEQ $F04D
    if n & 0xFF == 0 { return uf04d(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // F045 CMP #$0B
    let t = 0x0B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F047 BEQ $F04D
    if n & 0xFF == 0 { return uf04d(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // F049 CMP #$0C
    let t = 0x0C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F04B BNE $F05B
    if n & 0xFF != 0 { return uf05b(m, left - 21, a, x, y, n | c << 16 | f & V); }
    return uf04d(m, left - 20, a, x, y, n | c << 16 | f & V);
}

/// Walker_Move@InSubroom
pub(super) fn uf04d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xF04D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F04D LDA #$05
    let t = 0x05;
    a = t; n = t;
    // F04F JSR $FFAC
    m.push(0xF0); m.push(0x51);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn uf052(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF052); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F052 JSR $8ED7
    m.push(0xF0); m.push(0x54);
    return to(m, left - 6, a, x, y, f, 0x8ED7);
}

pub(super) fn uf055(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xF055); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F055 LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // F057 CMP #$09
    let t = 0x09;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F059 BEQ $F066
    if n & 0xFF == 0 { return uf066(m, left - 8, a, x, y, n | c << 16 | f & V); }
    return uf05b(m, left - 7, a, x, y, n | c << 16 | f & V);
}

/// Walker_Move@SkipSubroom
pub(super) fn uf05b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xF05B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F05B LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // F05D BEQ $F066
    if n & 0xFF == 0 { return uf066(m, left - 6, a, x, y, n | f & !NZ); }
    // F05F LDA $53
    let t = m.w(0x53);
    a = t; n = t;
    // F061 BNE $F066
    if n & 0xFF != 0 { return uf066(m, left - 11, a, x, y, n | f & !NZ); }
    return uf063(m, left - 10, a, x, y, n | f & !NZ);
}

/// Walker_Move@CheckBoundary
pub(super) fn uf063(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF063); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F063 JSR $6FB8
    m.push(0xF0); m.push(0x65);
    return to(m, left - 6, a, x, y, f, 0x6FB8);
}

/// Walker_Move@CheckDoorways
pub(super) fn uf066(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xF066); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F066 CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F068 BNE $F07E
    if n & 0xFF != 0 { return uf07e(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // F06A LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // F06C BEQ $F07E
    if n & 0xFF == 0 { return uf07e(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // F06E LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // F070 CMP #$09
    let t = 0x09;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F072 BEQ $F07E
    if n & 0xFF == 0 { return uf07e(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // F074 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // F076 JSR $FFAC
    m.push(0xF0); m.push(0x78);
    return uffac(m, left - 24, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uf079(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF079); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F079 JSR $917C
    m.push(0xF0); m.push(0x7B);
    return to(m, left - 6, a, x, y, f, 0x917C);
}

pub(super) fn uf07c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xF07C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F07C LDX #$00
    let t = 0x00;
    x = t; n = t;
    return uf07e(m, left - 2, a, x, y, n | f & !NZ);
}

/// Walker_Move@CheckTiles
pub(super) fn uf07e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF07E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F07E JSR $F0E3
    m.push(0xF0); m.push(0x80);
    return uf0e3(m, left - 6, a, x, y, f);
}

pub(super) fn uf081(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xF081); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F081 CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F083 BNE $F08D
    if n & 0xFF != 0 { return uf08d(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // F085 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // F087 JSR $FFAC
    m.push(0xF0); m.push(0x89);
    return uffac(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uf08a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF08A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F08A JSR $8F7B
    m.push(0xF0); m.push(0x8C);
    return to(m, left - 6, a, x, y, f, 0x8F7B);
}

/// Obj_MoveByQSpeed
pub(super) fn uf08d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xF08D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F08D LDA #$08
    let t = 0x08;
    a = t; n = t;
    // F08F LDY #$F8
    let t = 0xF8;
    y = t; n = t;
    // F091 CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F093 BEQ $F099
    if n & 0xFF == 0 { return uf099(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // F095 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // F097 LDY #$F0
    let t = 0xF0;
    y = t; n = t;
    return uf099(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uf099(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xF099); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F099 STA $010E
    m.set_w(0x10E, a);
    // F09C STY $010F
    m.set_w(0x10F, y);
    // F09F LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // F0A1 BEQ $F0C0
    if n & 0xFF == 0 { return uf0c0(m, left - 14, a, x, y, n | f & !NZ); }
    // F0A3 JSR $F0AC
    m.push(0xF0); m.push(0xA5);
    return uf0ac(m, left - 19, a, x, y, n | f & !NZ);
}

pub(super) fn uf0a6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF0A6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F0A6 JSR $F0AC
    m.push(0xF0); m.push(0xA8);
    return uf0ac(m, left - 6, a, x, y, f);
}

pub(super) fn uf0a9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF0A9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F0A9 JSR $F0AC
    m.push(0xF0); m.push(0xAB);
    return uf0ac(m, left - 6, a, x, y, f);
}

/// Obj_MoveByQSpeed@ApplyQSpeedToPosition
pub(super) fn uf0ac(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xF0AC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F0AC LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // F0AE LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // F0AF BCS $F0CB
    if c != 0 { return uf0cb(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // F0B1 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // F0B2 BCS $F0D5
    if c != 0 { return uf0d5(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // F0B4 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // F0B5 BCS $F0C1
    if c != 0 { return uf0c1(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // F0B7 JSR $6FE8
    m.push(0xF0); m.push(0xB9);
    return to(m, left - 21, a, x, y, n | c << 16 | f & V, 0x6FE8);
}

pub(super) fn uf0ba(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xF0BA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F0BA LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // F0BC SBC #$00
    let t = 0x00;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F0BE STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    return uf0c0(m, left - 10, a, x, y, n | c << 16 | v);
}

/// Obj_MoveByQSpeed@Exit
pub(super) fn uf0c0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF0C0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F0C0 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xF0C0) }; return to(m, left - 6, a, x, y, f, t);
}

/// Obj_MoveByQSpeed@Down
pub(super) fn uf0c1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF0C1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F0C1 JSR $6FC1
    m.push(0xF0); m.push(0xC3);
    return to(m, left - 6, a, x, y, f, 0x6FC1);
}

pub(super) fn uf0c4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xF0C4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F0C4 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // F0C6 ADC #$00
    let t = 0x00;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F0C8 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // F0CA RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | c << 16 | v, 0xF0CA) }; return to(m, left - 16, a, x, y, n | c << 16 | v, t);
}

/// Obj_MoveByQSpeed@Right
pub(super) fn uf0cb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF0CB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F0CB JSR $6FC1
    m.push(0xF0); m.push(0xCD);
    return to(m, left - 6, a, x, y, f, 0x6FC1);
}

pub(super) fn uf0ce(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xF0CE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F0CE LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // F0D0 ADC #$00
    let t = 0x00;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F0D2 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // F0D4 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | c << 16 | v, 0xF0D4) }; return to(m, left - 16, a, x, y, n | c << 16 | v, t);
}

/// Obj_MoveByQSpeed@Left
pub(super) fn uf0d5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF0D5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F0D5 JSR $6FE8
    m.push(0xF0); m.push(0xD7);
    return to(m, left - 6, a, x, y, f, 0x6FE8);
}

pub(super) fn uf0d8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xF0D8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F0D8 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // F0DA SBC #$00
    let t = 0x00;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F0DC STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // F0DE RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | c << 16 | v, 0xF0DE) }; return to(m, left - 16, a, x, y, n | c << 16 | v, t);
}

/// Walker_CheckTileCollision
pub(super) fn uf0e3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xF0E3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F0E3 CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F0E5 BNE $F0F2
    if n & 0xFF != 0 { return uf0f2(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // F0E7 LDA $53
    let t = m.w(0x53);
    a = t; n = t;
    // F0E9 BEQ $F0EE
    if n & 0xFF == 0 { return uf0ee(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // F0EB JMP $F14E
    return uf14e(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uf0ee(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xF0EE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F0EE LDA $0E
    let t = m.w(0x0E);
    a = t; n = t;
    // F0F0 BMI $F148
    if n & N != 0 { return uf148(m, left - 7, a, x, y, n | f & !NZ); }
    return uf0f2(m, left - 5, a, x, y, n | f & !NZ);
}

/// Walker_CheckTileCollision@CheckGridOffset
pub(super) fn uf0f2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 39 { return out(m, left, a, x, y, f, 0xF0F2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F0F2 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // F0F5 BNE $F148
    if n & 0xFF != 0 { return uf148(m, left - 8, a, x, y, n | f & !NZ); }
    // F0F7 STA $0E
    m.set_w(0x0E, a);
    // F0F9 LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // F0FB BNE $F116
    if n & 0xFF != 0 { return uf116(m, left - 16, a, x, y, n | f & !NZ); }
    // F0FD CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F0FF BEQ $F148
    if n & 0xFF == 0 { return uf148(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // F101 LDA $04BF,X
    let t = m.w(x + 0x04BF); left -= (x + 0xBF >> 8) as i32;
    a = t; n = t;
    // F104 AND #$10
    let t = 0x10;
    a &= t; n = a;
    // F106 BNE $F110
    if n & 0xFF != 0 { return uf110(m, left - 27, a, x, y, n | c << 16 | f & V); }
    // F108 LDA $03F8,X
    let t = m.w(x + 0x03F8); left -= (x + 0xF8 >> 8) as i32;
    a = t; n = t;
    // F10B STA $0F
    m.set_w(0x0F, a);
    // F10D JMP $F129
    return uf129(m, left - 36, a, x, y, n | c << 16 | f & V);
}

/// Unused_WalkerReverseWhenBlocked
pub(super) fn uf110(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF110); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F110 JSR $F1D0
    m.push(0xF1); m.push(0x12);
    return uf1d0(m, left - 6, a, x, y, f);
}

pub(super) fn uf113(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xF113); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F113 JMP $F198
    return uf198(m, left - 3, a, x, y, f);
}

/// Walker_TestTileAhead
pub(super) fn uf116(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF116); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F116 JSR $EDFA
    m.push(0xF1); m.push(0x18);
    return uedfa(m, left - 6, a, x, y, f);
}

pub(super) fn uf119(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xF119); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F119 CMP $034A
    let t = m.w(0x34A);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F11C BCC $F14E
    if c == 0 { return uf14e(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // F11E CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F120 BEQ $F133
    if n & 0xFF == 0 { return uf133(m, left - 11, a, x, y, n | c << 16 | f & V); }
    return uf122(m, left - 10, a, x, y, n | c << 16 | f & V);
}

/// Walker_RejectDirAndTryNext
pub(super) fn uf122(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xF122); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F122 LDA $04BF,X
    let t = m.w(x + 0x04BF); left -= (x + 0xBF >> 8) as i32;
    a = t; n = t;
    // F125 AND #$10
    let t = 0x10;
    a &= t; n = a;
    // F127 BNE $F110
    if n & 0xFF != 0 { return uf110(m, left - 9, a, x, y, n | f & !NZ); }
    return uf129(m, left - 8, a, x, y, n | f & !NZ);
}

/// Walker_TryNextAltDir
pub(super) fn uf129(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF129); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F129 JSR $F1A0
    m.push(0xF1); m.push(0x2B);
    return uf1a0(m, left - 6, a, x, y, f);
}

pub(super) fn uf12c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xF12C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F12C STA $0F
    m.set_w(0x0F, a);
    // F12E LDA $0E
    let t = m.w(0x0E);
    a = t; n = t;
    // F130 BNE $F116
    if n & 0xFF != 0 { return uf116(m, left - 9, a, x, y, n | f & !NZ); }
    // F132 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 8, a, x, y, n | f & !NZ, 0xF132) }; return to(m, left - 14, a, x, y, n | f & !NZ, t);
}

/// Link_StopAtUnwalkableTile
pub(super) fn uf133(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xF133); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F133 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // F135 BNE $F13F
    if n & 0xFF != 0 { return uf13f(m, left - 6, a, x, y, n | f & !NZ); }
    // F137 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // F139 JSR $FFAC
    m.push(0xF1); m.push(0x3B);
    return uffac(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn uf13c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF13C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F13C JSR $A223
    m.push(0xF1); m.push(0x3E);
    return to(m, left - 6, a, x, y, f, 0xA223);
}

/// Link_StopAtUnwalkableTile@StopMoving
pub(super) fn uf13f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF13F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F13F JSR $F149
    m.push(0xF1); m.push(0x41);
    return uf149(m, left - 6, a, x, y, f);
}

pub(super) fn uf142(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xF142); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F142 STA $F8
    m.set_w(0xF8, a);
    // F144 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // F146 BEQ $F14E
    if n & 0xFF == 0 { return uf14e(m, left - 9, a, x, y, n | f & !NZ); }
    return uf148(m, left - 8, a, x, y, n | f & !NZ);
}

/// Walker_CheckTileCollision_Return
pub(super) fn uf148(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF148); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F148 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xF148) }; return to(m, left - 6, a, x, y, f, t);
}

/// Obj_ResetMovingDir
pub(super) fn uf149(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xF149); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F149 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F14B STA $0F
    m.set_w(0x0F, a);
    // F14D RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0xF14D) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// Walker_AcceptMovingDir
pub(super) fn uf14e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xF14E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F14E CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F150 BNE $F198
    if n & 0xFF != 0 { return uf198(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // F152 LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // F154 CMP #$05
    let t = 0x05;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F156 BNE $F195
    if n & 0xFF != 0 { return uf195(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // F158 LDA $64
    let t = m.w(0x64);
    a = t; n = t;
    // F15A BNE $F148
    if n & 0xFF != 0 { return uf148(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // F15C LDA $0394
    let t = m.w(0x394);
    a = t; n = t;
    // F15F BNE $F195
    if n & 0xFF != 0 { return uf195(m, left - 23, a, x, y, n | c << 16 | f & V); }
    return uf161(m, left - 22, a, x, y, n | c << 16 | f & V);
}

/// Link_CheckScreenEdge
pub(super) fn uf161(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xF161); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F161 LDX $84
    let t = m.w(0x84);
    x = t; n = t;
    // F163 LDA $03F8
    let t = m.w(0x3F8);
    a = t; n = t;
    // F166 BEQ $F195
    if n & 0xFF == 0 { return uf195(m, left - 10, a, x, y, n | f & !NZ); }
    // F168 JSR $7013
    m.push(0xF1); m.push(0x6A);
    return to(m, left - 15, a, x, y, n | f & !NZ, 0x7013);
}

pub(super) fn uf16b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xF16B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F16B LDA $6DC3,Y
    let t = m.s(y + 0x0DC3); left -= (y + 0xC3 >> 8) as i32;
    a = t; n = t;
    // F16E AND #$0C
    let t = 0x0C;
    a &= t; n = a;
    // F170 BNE $F174
    if n & 0xFF != 0 { return uf174(m, left - 9, a, x, y, n | f & !NZ); }
    // F172 LDX $70
    let t = m.w(0x70);
    x = t; n = t;
    return uf174(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn uf174(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xF174); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F174 STX $00
    m.set_w(0x00, x);
    // F176 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // F178 CMP $F0DF,Y
    let t = m.p(y + 0x1F0DF); left -= (y + 0xDF >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F17B BNE $F195
    if n & 0xFF != 0 { return uf195(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // F17D LDA $6DC3,Y
    let t = m.s(y + 0x0DC3); left -= (y + 0xC3 >> 8) as i32;
    a = t; n = t;
    // F180 STA $98
    m.set_w(0x98, a);
    return uf182(m, left - 19, a, x, y, n | c << 16 | f & V);
}

/// Mode5Play_GoToNextMode
pub(super) fn uf182(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0xF182); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F182 INC $12
    let i = 0x12; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // F184 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F186 STA $13
    m.set_w(0x13, a);
    // F188 STA $11
    m.set_w(0x11, a);
    // F18A STA $0F
    m.set_w(0x0F, a);
    // F18C STA $AC
    m.set_w(0xAC, a);
    // F18E STA $C0
    m.set_w(0xC0, a);
    // F190 STA $D3
    m.set_w(0xD3, a);
    // F192 STA $04F0
    m.set_w(0x4F0, a);
    return uf195(m, left - 29, a, x, y, n | f & !NZ);
}

/// Link_CheckScreenEdge_ReturnX0
pub(super) fn uf195(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xF195); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F195 LDX #$00
    let t = 0x00;
    x = t; n = t;
    // F197 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 2, a, x, y, n | f & !NZ, 0xF197) }; return to(m, left - 8, a, x, y, n | f & !NZ, t);
}

/// Walker_CheckRoomBound
pub(super) fn uf198(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF198); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F198 JSR $6FB8
    m.push(0xF1); m.push(0x9A);
    return to(m, left - 6, a, x, y, f, 0x6FB8);
}

pub(super) fn uf19b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xF19B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F19B BEQ $F122
    if n & 0xFF == 0 { return uf122(m, left - 3, a, x, y, f); }
    // F19D STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // F19F RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, f, 0xF19F) }; return to(m, left - 12, a, x, y, f, t);
}

/// Walker_GetNextAltDir
pub(super) fn uf1a0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xF1A0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F1A0 LDA $0E
    let t = m.w(0x0E);
    a = t; n = t;
    // F1A2 INC $0E
    let i = 0x0E; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // F1A4 JSR $E5E2
    m.push(0xF1); m.push(0xA6);
    return ue5e2(m, left - 14, a, x, y, n | f & !NZ);
}

/// Walker_AltDir_GetRandomObjPerpendicularDir
pub(super) fn uf1af(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xF1AF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F1AF LDY #$00
    let t = 0x00;
    y = t; n = t;
    // F1B1 LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // F1B3 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // F1B4 BCS $F1B7
    if c != 0 { return uf1b7(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // F1B6 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return uf1b7(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uf1b7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xF1B7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F1B7 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // F1B9 AND #$0C
    let t = 0x0C;
    a &= t; n = a;
    // F1BB BEQ $F1BF
    if n & 0xFF == 0 { return uf1bf(m, left - 9, a, x, y, n | f & !NZ); }
    // F1BD INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // F1BE INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return uf1bf(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn uf1bf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xF1BF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F1BF LDA $6DC3,Y
    let t = m.s(y + 0x0DC3); left -= (y + 0xC3 >> 8) as i32;
    a = t; n = t;
    // F1C2 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, n | f & !NZ, 0xF1C2) }; return to(m, left - 10, a, x, y, n | f & !NZ, t);
}

/// Walker_AltDir_GetMovingOppositeDir
pub(super) fn uf1c3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xF1C3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F1C3 LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // F1C5 PHA
    m.push(a);
    // F1C6 AND #$0A
    let t = 0x0A;
    a &= t; n = a;
    // F1C8 BEQ $F1CD
    if n & 0xFF == 0 { return uf1cd(m, left - 11, a, x, y, n | f & !NZ); }
    // F1CA PLA
    a = m.pull(); n = a;
    // F1CB LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // F1CC RTS
    let Some(t) = m.pull_return() else { return out(m, left - 16, a, x, y, n | c << 16 | f & V, 0xF1CC) }; return to(m, left - 22, a, x, y, n | c << 16 | f & V, t);
}

/// Walker_AltDir_GetMovingOppositeDir@IncreasingDir
pub(super) fn uf1cd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xF1CD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F1CD PLA
    a = m.pull(); n = a;
    // F1CE ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // F1CF RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | c << 16 | f & V, 0xF1CF) }; return to(m, left - 12, a, x, y, n | c << 16 | f & V, t);
}

/// Obj_ReverseDirAndMovingDir
pub(super) fn uf1d0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xF1D0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F1D0 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // F1D2 JSR $7013
    m.push(0xF1); m.push(0xD4);
    return to(m, left - 10, a, x, y, n | f & !NZ, 0x7013);
}

pub(super) fn uf1d5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xF1D5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F1D5 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // F1D7 STA $0F
    m.set_w(0x0F, a);
    // F1D9 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 7, a, x, y, f, 0xF1D9) }; return to(m, left - 13, a, x, y, f, t);
}

/// Walker_AltDir_EndLoop
pub(super) fn uf1da(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xF1DA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F1DA LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F1DC STA $0E
    m.set_w(0x0E, a);
    // F1DE RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0xF1DE) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// Walker_FaceUnblockedDir
pub(super) fn uf1df(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xF1DF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F1DF LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // F1E2 BNE $F1FC
    if n & 0xFF != 0 { return uf1fc(m, left - 7, a, x, y, n | f & !NZ); }
    // F1E4 STA $0E
    m.set_w(0x0E, a);
    return uf1e6(m, left - 9, a, x, y, n | f & !NZ);
}

/// Walker_FaceUnblockedDir@LoopSearchStep
pub(super) fn uf1e6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF1E6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F1E6 JSR $F1A0
    m.push(0xF1); m.push(0xE8);
    return uf1a0(m, left - 6, a, x, y, f);
}

pub(super) fn uf1e9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xF1E9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F1E9 STA $0F
    m.set_w(0x0F, a);
    // F1EB BEQ $F1FC
    if n & 0xFF == 0 { return uf1fc(m, left - 6, a, x, y, f); }
    // F1ED JSR $EDFA
    m.push(0xF1); m.push(0xEF);
    return uedfa(m, left - 11, a, x, y, f);
}

pub(super) fn uf1f0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xF1F0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F1F0 CMP $034A
    let t = m.w(0x34A);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F1F3 BCS $F1E6
    if c != 0 { return uf1e6(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // F1F5 JSR $6FB8
    m.push(0xF1); m.push(0xF7);
    return to(m, left - 12, a, x, y, n | c << 16 | f & V, 0x6FB8);
}

pub(super) fn uf1f8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF1F8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F1F8 BEQ $F1E6
    if n & 0xFF == 0 { return uf1e6(m, left - 3, a, x, y, f); }
    // F1FA STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    return uf1fc(m, left - 6, a, x, y, f);
}

/// Walker_FaceUnblockedDir_Return
pub(super) fn uf1fc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF1FC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F1FC RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xF1FC) }; return to(m, left - 6, a, x, y, f, t);
}

/// Link_EndMoveAndAnimate_ReturnToBank4
pub(super) fn uf213(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF213); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F213 JSR $F23C
    m.push(0xF2); m.push(0x15);
    return uf23c(m, left - 6, a, x, y, f);
}

pub(super) fn uf216(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xF216); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F216 LDA #$04
    let t = 0x04;
    a = t; n = t;
    // F218 JMP $FFAC
    return uffac(m, left - 5, a, x, y, n | f & !NZ);
}

/// Link_EndMoveAndDraw_ReturnToBank1
pub(super) fn uf21b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF21B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F21B JSR $F231
    m.push(0xF2); m.push(0x1D);
    return uf231(m, left - 6, a, x, y, f);
}

pub(super) fn uf21e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xF21E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F21E LDA #$01
    let t = 0x01;
    a = t; n = t;
    // F220 JMP $FFAC
    return uffac(m, left - 5, a, x, y, n | f & !NZ);
}

/// Link_EndMoveAndAnimate_ReturnToBank1
pub(super) fn uf223(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF223); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F223 JSR $F23C
    m.push(0xF2); m.push(0x25);
    return uf23c(m, left - 6, a, x, y, f);
}

pub(super) fn uf226(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xF226); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F226 JMP $F21E
    return uf21e(m, left - 3, a, x, y, f);
}

/// Link_EndMoveAndDraw_ReturnToBank4
pub(super) fn uf229(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF229); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F229 JSR $F231
    m.push(0xF2); m.push(0x2B);
    return uf231(m, left - 6, a, x, y, f);
}

pub(super) fn uf22c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xF22C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F22C LDA #$04
    let t = 0x04;
    a = t; n = t;
    // F22E JMP $FFAC
    return uffac(m, left - 5, a, x, y, n | f & !NZ);
}

/// Link_EndMoveAndDraw
pub(super) fn uf231(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xF231); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F231 LDA #$06
    let t = 0x06;
    a = t; n = t;
    // F233 STA $03D0
    m.set_w(0x3D0, a);
    // F236 BNE $F23C
    if n & 0xFF != 0 { return uf23c(m, left - 9, a, x, y, n | f & !NZ); }
    return uf238(m, left - 8, a, x, y, n | f & !NZ);
}

/// Link_EndMoveAndAnimateBetweenRooms
pub(super) fn uf238(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xF238); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F238 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // F23A BNE $F1FC
    if n & 0xFF != 0 { return uf1fc(m, left - 7, a, x, y, n | f & !NZ); }
    return uf23c(m, left - 5, a, x, y, n | f & !NZ);
}

/// Link_EndMoveAndAnimate
pub(super) fn uf23c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xF23C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F23C LDA $0522
    let t = m.w(0x522);
    a = t; n = t;
    // F23F BNE $F1FC
    if n & 0xFF != 0 { return uf1fc(m, left - 8, a, x, y, n | f & !NZ); }
    // F241 TAX
    x = a; n = x;
    // F242 LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // F244 CMP #$06
    let t = 0x06;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F246 BEQ $F255
    if n & 0xFF == 0 { return uf255(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // F248 CMP #$05
    let t = 0x05;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F24A BCC $F255
    if c == 0 { return uf255(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // F24C LDA $0394
    let t = m.w(0x394);
    a = t; n = t;
    // F24F BEQ $F265
    if n & 0xFF == 0 { return uf265(m, left - 26, a, x, y, n | c << 16 | f & V); }
    // F251 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // F253 BEQ $F258
    if n & 0xFF == 0 { return uf258(m, left - 30, a, x, y, n | c << 16 | f & V); }
    return uf255(m, left - 29, a, x, y, n | c << 16 | f & V);
}

/// Link_EndMoveAndAnimate@CheckWarpsAndAnimate
pub(super) fn uf255(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xF255); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F255 JMP $F2E3
    return uf2e3(m, left - 3, a, x, y, f);
}

/// Link_EndMoveAndAnimate@TruncGridOffset
pub(super) fn uf258(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xF258); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F258 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F25A STA $0394
    m.set_w(0x394, a);
    // F25D LDY $12
    let t = m.w(0x12);
    y = t; n = t;
    // F25F CPY #$05
    let t = 0x05;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // F261 BNE $F255
    if n & 0xFF != 0 { return uf255(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // F263 STA $5A
    m.set_w(0x5A, a);
    return uf265(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Link_EndMoveAndAnimate@CheckLadderRoom
pub(super) fn uf265(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xF265); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F265 LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // F267 CMP #$05
    let t = 0x05;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F269 BNE $F255
    if n & 0xFF != 0 { return uf255(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // F26B LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // F26D BNE $F27D
    if n & 0xFF != 0 { return uf27d(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // F26F LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    // F271 LDY #$05
    let t = 0x05;
    y = t; n = t;
    return uf273(m, left - 17, a, x, y, n | c << 16 | f & V);
}

/// Link_EndMoveAndAnimate@LoopLadderRoom
pub(super) fn uf273(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xF273); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F273 CMP $F20D,Y
    let t = m.p(y + 0x1F20D); left -= (y + 0x0D >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F276 BEQ $F27D
    if n & 0xFF == 0 { return uf27d(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // F278 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // F279 BPL $F273
    if n & N == 0 { return uf273(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // F27B BMI $F2E3
    if n & N != 0 { return uf2e3(m, left - 13, a, x, y, n | c << 16 | f & V); }
    return uf27d(m, left - 12, a, x, y, n | c << 16 | f & V);
}

/// Link_EndMoveAndAnimate@CheckLadder
pub(super) fn uf27d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 39 { return out(m, left, a, x, y, f, 0xF27D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F27D LDA $53
    let t = m.w(0x53);
    a = t; n = t;
    // F27F BNE $F2E3
    if n & 0xFF != 0 { return uf2e3(m, left - 6, a, x, y, n | f & !NZ); }
    // F281 LDA $0663
    let t = m.w(0x663);
    a = t; n = t;
    // F284 BEQ $F2E3
    if n & 0xFF == 0 { return uf2e3(m, left - 12, a, x, y, n | f & !NZ); }
    // F286 LDA $AC
    let t = m.w(0xAC);
    a = t; n = t;
    // F288 AND #$C0
    let t = 0xC0;
    a &= t; n = a;
    // F28A CMP #$40
    let t = 0x40;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F28C BEQ $F2E3
    if n & 0xFF == 0 { return uf2e3(m, left - 21, a, x, y, n | c << 16 | f & V); }
    // F28E LDA $64
    let t = m.w(0x64);
    a = t; n = t;
    // F290 BNE $F2E3
    if n & 0xFF != 0 { return uf2e3(m, left - 26, a, x, y, n | c << 16 | f & V); }
    // F292 LDX #$00
    let t = 0x00;
    x = t; n = t;
    // F294 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // F296 STA $0F
    m.set_w(0x0F, a);
    // F298 JSR $EDFA
    m.push(0xF2); m.push(0x9A);
    return uedfa(m, left - 39, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uf29b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xF29B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F29B LDY $10
    let t = m.w(0x10);
    y = t; n = t;
    // F29D BEQ $F2A5
    if n & 0xFF == 0 { return uf2a5(m, left - 6, a, x, y, n | f & !NZ); }
    // F29F CMP #$F4
    let t = 0xF4;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F2A1 BEQ $F2AD
    if n & 0xFF == 0 { return uf2ad(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // F2A3 BNE $F2E3
    if n & 0xFF != 0 { return uf2e3(m, left - 12, a, x, y, n | c << 16 | f & V); }
    return uf2a5(m, left - 11, a, x, y, n | c << 16 | f & V);
}

/// Link_EndMoveAndAnimate@CheckWaterOW
pub(super) fn uf2a5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xF2A5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F2A5 CMP #$8D
    let t = 0x8D;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F2A7 BCC $F2E3
    if c == 0 { return uf2e3(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // F2A9 CMP #$99
    let t = 0x99;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F2AB BCS $F2E3
    if c != 0 { return uf2e3(m, left - 9, a, x, y, n | c << 16 | f & V); }
    return uf2ad(m, left - 8, a, x, y, n | c << 16 | f & V);
}

/// Link_EndMoveAndAnimate@SetUpLadder
pub(super) fn uf2ad(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF2AD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F2AD JSR $FEBB
    m.push(0xF2); m.push(0xAF);
    return ufebb(m, left - 6, a, x, y, f);
}

pub(super) fn uf2b0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0xF2B0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F2B0 BEQ $F2E3
    if n & 0xFF == 0 { return uf2e3(m, left - 3, a, x, y, f); }
    // F2B2 LDA $03F8
    let t = m.w(0x3F8);
    a = t; n = t;
    // F2B5 BEQ $F2E3
    if n & 0xFF == 0 { return uf2e3(m, left - 9, a, x, y, n | f & !NZ); }
    // F2B7 LDX $59
    let t = m.w(0x59);
    x = t; n = t;
    // F2B9 CMP $98
    let t = m.w(0x98);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F2BB BNE $F2E3
    if n & 0xFF != 0 { return uf2e3(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // F2BD STX $64
    m.set_w(0x64, x);
    // F2BF STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // F2C1 JSR $7013
    m.push(0xF2); m.push(0xC3);
    return to(m, left - 29, a, x, y, n | c << 16 | f & V, 0x7013);
}

pub(super) fn uf2c4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 41 { return out(m, left, a, x, y, f, 0xF2C4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F2C4 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // F2C6 CLC
    c = 0;
    // F2C7 ADC $F1FD,Y
    let t = m.p(y + 0x1F1FD); left -= (y + 0xFD >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F2CA STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // F2CC LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // F2CE CLC
    c = 0;
    // F2CF ADC $F201,Y
    let t = m.p(y + 0x1F201); left -= (y + 0x01 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F2D2 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // F2D4 LDA #$5F
    let t = 0x5F;
    a = t; n = t;
    // F2D6 STA $034F,X
    m.set_w(x + 0x034F, a);
    // F2D9 JSR $EEE4
    m.push(0xF2); m.push(0xDB);
    return ueee4(m, left - 39, a, x, y, n | c << 16 | v);
}

pub(super) fn uf2dc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xF2DC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F2DC STA $04F0,X
    m.set_w(x + 0x04F0, a);
    // F2DF LDA #$01
    let t = 0x01;
    a = t; n = t;
    // F2E1 STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    return uf2e3(m, left - 11, a, x, y, n | f & !NZ);
}

/// Link_EndMoveAndAnimate@CheckWarps
pub(super) fn uf2e3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xF2E3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F2E3 LDX #$00
    let t = 0x00;
    x = t; n = t;
    // F2E5 LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // F2E7 CMP #$05
    let t = 0x05;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F2E9 BNE $F2FD
    if n & 0xFF != 0 { return uf2fd(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // F2EB LDA $049E
    let t = m.w(0x49E);
    a = t; n = t;
    // F2EE PHA
    m.push(a);
    // F2EF LDA #$05
    let t = 0x05;
    a = t; n = t;
    // F2F1 JSR $FFAC
    m.push(0xF2); m.push(0xF3);
    return uffac(m, left - 24, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uf2f4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF2F4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F2F4 JSR $B3F4
    m.push(0xF2); m.push(0xF6);
    return to(m, left - 6, a, x, y, f, 0xB3F4);
}

pub(super) fn uf2f7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xF2F7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F2F7 LDX #$00
    let t = 0x00;
    x = t; n = t;
    // F2F9 PLA
    a = m.pull(); n = a;
    // F2FA STA $049E
    m.set_w(0x49E, a);
    return uf2fd(m, left - 10, a, x, y, n | f & !NZ);
}

/// Link_EndMoveAndAnimate@Animate
pub(super) fn uf2fd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF2FD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F2FD JSR $FA3C
    m.push(0xF2); m.push(0xFF);
    return ufa3c(m, left - 6, a, x, y, f);
}

pub(super) fn uf300(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xF300); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F300 LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // F302 CMP #$09
    let t = 0x09;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F304 BEQ $F30A
    if n & 0xFF == 0 { return uf30a(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // F306 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // F308 BNE $F30E
    if n & 0xFF != 0 { return uf30e(m, left - 13, a, x, y, n | c << 16 | f & V); }
    return uf30a(m, left - 12, a, x, y, n | c << 16 | f & V);
}

/// Link_EndMoveAndAnimate@ShiftDown2Pixels
pub(super) fn uf30a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xF30A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F30A INC $01
    let i = 0x01; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // F30C INC $01
    let i = 0x01; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return uf30e(m, left - 10, a, x, y, n | f & !NZ);
}

/// Link_EndMoveAndAnimate@ChangeLookForState
pub(super) fn uf30e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xF30E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F30E LDA $AC
    let t = m.w(0xAC);
    a = t; n = t;
    // F310 AND #$30
    let t = 0x30;
    a &= t; n = a;
    // F312 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F314 BEQ $F31A
    if n & 0xFF == 0 { return uf31a(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // F316 CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F318 BNE $F31F
    if n & 0xFF != 0 { return uf31f(m, left - 14, a, x, y, n | c << 16 | f & V); }
    return uf31a(m, left - 13, a, x, y, n | c << 16 | f & V);
}

/// Link_EndMoveAndAnimate@WieldingObject
pub(super) fn uf31a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xF31A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F31A TYA
    a = y; n = a;
    // F31B CLC
    c = 0;
    // F31C ADC #$04
    let t = 0x04;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F31E TAY
    y = a; n = y;
    return uf31f(m, left - 8, a, x, y, n | c << 16 | v);
}

/// Link_EndMoveAndAnimate@Draw
pub(super) fn uf31f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xF31F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F31F TYA
    a = y; n = a;
    // F320 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // F322 JSR $77E7
    m.push(0xF3); m.push(0x24);
    return to(m, left - 10, a, x, y, n | f & !NZ, 0x77E7);
}

pub(super) fn uf325(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0xF325); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F325 LDA $0676
    let t = m.w(0x676);
    a = t; n = t;
    // F328 BNE $F340
    if n & 0xFF != 0 { return uf340(m, left - 7, a, x, y, n | f & !NZ); }
    // F32A LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // F32C CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F32E BNE $F36A
    if n & 0xFF != 0 { return uf36a(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // F330 LDX #$01
    let t = 0x01;
    x = t; n = t;
    // F332 LDA $0248,X
    let t = m.w(x + 0x0248); left -= (x + 0x48 >> 8) as i32;
    a = t; n = t;
    // F335 CMP #$0B
    let t = 0x0B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F337 BCS $F36A
    if c != 0 { return uf36a(m, left - 24, a, x, y, n | c << 16 | f & V); }
    // F339 PHA
    m.push(a);
    // F33A CLC
    c = 0;
    // F33B ADC #$50
    let t = 0x50;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F33D JMP $F35A
    return uf35a(m, left - 33, a, x, y, n | c << 16 | v);
}

/// Link_EndMoveAndAnimate@HandleMagicShield
pub(super) fn uf340(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xF340); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F340 LDX #$01
    let t = 0x01;
    x = t; n = t;
    // F342 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // F344 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // F345 BCC $F349
    if c == 0 { return uf349(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // F347 LDX #$05
    let t = 0x05;
    x = t; n = t;
    return uf349(m, left - 11, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uf349(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xF349); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F349 LDY #$04
    let t = 0x04;
    y = t; n = t;
    // F34B LDA $0248,X
    let t = m.w(x + 0x0248); left -= (x + 0x48 >> 8) as i32;
    a = t; n = t;
    // F34E PHA
    m.push(a);
    return uf34f(m, left - 9, a, x, y, n | f & !NZ);
}

/// Link_EndMoveAndAnimate@LoopShieldTile
pub(super) fn uf34f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xF34F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F34F DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // F350 BMI $F35D
    if n & N != 0 { return uf35d(m, left - 5, a, x, y, n | f & !NZ); }
    // F352 CMP $F205,Y
    let t = m.p(y + 0x1F205); left -= (y + 0x05 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F355 BNE $F34F
    if n & 0xFF != 0 { return uf34f(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // F357 LDA $F209,Y
    let t = m.p(y + 0x1F209); left -= (y + 0x09 >> 8) as i32;
    a = t; n = t;
    return uf35a(m, left - 14, a, x, y, n | c << 16 | f & V);
}

/// Link_EndMoveAndAnimate@ApplyShieldSprite
pub(super) fn uf35a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xF35A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F35A STA $0248,X
    m.set_w(x + 0x0248, a);
    return uf35d(m, left - 5, a, x, y, f);
}

/// Link_EndMoveAndAnimate@FixHFlip
pub(super) fn uf35d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xF35D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F35D PLA
    a = m.pull(); n = a;
    // F35E CMP #$0A
    let t = 0x0A;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F360 BNE $F36A
    if n & 0xFF != 0 { return uf36a(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // F362 LDA $0249,X
    let t = m.w(x + 0x0249); left -= (x + 0x49 >> 8) as i32;
    a = t; n = t;
    // F365 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // F367 STA $0249,X
    m.set_w(x + 0x0249, a);
    return uf36a(m, left - 19, a, x, y, n | c << 16 | f & V);
}

/// Link_EndMoveAndAnimate_Return
pub(super) fn uf36a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF36A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F36A RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xF36A) }; return to(m, left - 6, a, x, y, f, t);
}

/// SwordShot_UpdateOrMagicShot
pub(super) fn uf36f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xF36F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F36F LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F371 BEQ $F36A
    if n & 0xFF == 0 { return uf36a(m, left - 7, a, x, y, n | f & !NZ); }
    // F373 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // F374 BCC $F379
    if c == 0 { return uf379(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // F376 JMP $F41D
    return uf41d(m, left - 13, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uf379(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xF379); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F379 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // F37C BNE $F37E
    if n & 0xFF != 0 { return uf37e(m, left - 7, a, x, y, n | f & !NZ); }
    return uf37e(m, left - 6, a, x, y, n | f & !NZ);
}

pub(super) fn uf37e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xF37E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F37E LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // F380 JSR $7027
    m.push(0xF3); m.push(0x82);
    return to(m, left - 10, a, x, y, n | f & !NZ, 0x7027);
}

pub(super) fn uf383(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xF383); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F383 LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // F385 BEQ $F3D4
    if n & 0xFF == 0 { return uf3d4(m, left - 6, a, x, y, n | f & !NZ); }
    // F387 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // F38A AND #$07
    let t = 0x07;
    a &= t; n = a;
    // F38C BNE $F391
    if n & 0xFF != 0 { return uf391(m, left - 14, a, x, y, n | f & !NZ); }
    // F38E STA $0394,X
    m.set_w(x + 0x0394, a);
    return uf391(m, left - 18, a, x, y, n | f & !NZ);
}

/// SwordShot_DrawOrMagicShot
pub(super) fn uf391(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF391); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F391 JSR $FA93
    m.push(0xF3); m.push(0x93);
    return ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn uf394(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xF394); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F394 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // F396 PHA
    m.push(a);
    // F397 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // F399 BEQ $F3A2
    if n & 0xFF == 0 { return uf3a2(m, left - 12, a, x, y, n | f & !NZ); }
    // F39B LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // F39D CLC
    c = 0;
    // F39E ADC #$03
    let t = 0x03;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F3A0 STA $01
    m.set_w(0x01, a);
    return uf3a2(m, left - 21, a, x, y, n | c << 16 | v);
}

/// SwordShot_DrawOrMagicShot@Flash
pub(super) fn uf3a2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xF3A2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F3A2 PLA
    a = m.pull(); n = a;
    // F3A3 JSR $7013
    m.push(0xF3); m.push(0xA5);
    return to(m, left - 10, a, x, y, n | f & !NZ, 0x7013);
}

pub(super) fn uf3a6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xF3A6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F3A6 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // F3A8 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // F3AA ORA $F50D,Y
    let t = m.p(y + 0x1F50D); left -= (y + 0x0D >> 8) as i32;
    a |= t; n = a;
    // F3AD JSR $7988
    m.push(0xF3); m.push(0xAF);
    return to(m, left - 15, a, x, y, n | f & !NZ, 0x7988);
}

pub(super) fn uf3b0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xF3B0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F3B0 LDA $F509,Y
    let t = m.p(y + 0x1F509); left -= (y + 0x09 >> 8) as i32;
    a = t; n = t;
    // F3B3 STA $0C
    m.set_w(0x0C, a);
    // F3B5 CPY #$02
    let t = 0x02;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // F3B7 BNE $F3BB
    if n & 0xFF != 0 { return uf3bb(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // F3B9 INC $0F
    let i = 0x0F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return uf3bb(m, left - 16, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uf3bb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xF3BB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F3BB LDY #$22
    let t = 0x22;
    y = t; n = t;
    // F3BD CPX #$0D
    let t = 0x0D;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F3BF BCS $F3CA
    if c != 0 { return uf3ca(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // F3C1 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // F3C4 CMP #$57
    let t = 0x57;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F3C6 BEQ $F3D1
    if n & 0xFF == 0 { return uf3d1(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // F3C8 BNE $F3CF
    if n & 0xFF != 0 { return uf3cf(m, left - 17, a, x, y, n | c << 16 | f & V); }
    return uf3ca(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// SwordShot_DrawOrMagicShot@LinkShot
pub(super) fn uf3ca(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xF3CA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F3CA LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F3CC ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // F3CD BCC $F3D1
    if c == 0 { return uf3d1(m, left - 9, a, x, y, n | c << 16 | f & V); }
    return uf3cf(m, left - 8, a, x, y, n | c << 16 | f & V);
}

/// SwordShot_DrawOrMagicShot@WriteMagicSprites
pub(super) fn uf3cf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xF3CF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F3CF LDY #$23
    let t = 0x23;
    y = t; n = t;
    return uf3d1(m, left - 2, a, x, y, n | f & !NZ);
}

/// SwordShot_DrawOrMagicShot@WriteSprites
pub(super) fn uf3d1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xF3D1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F3D1 JMP $7915
    return to(m, left - 3, a, x, y, f, 0x7915);
}

/// SwordShot_HandleBlocked
pub(super) fn uf3d4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 39 { return out(m, left, a, x, y, f, 0xF3D4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F3D4 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F3D6 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // F3D7 BCC $F416
    if c == 0 { return uf416(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // F3D9 LDA $0661
    let t = m.w(0x661);
    a = t; n = t;
    // F3DC BEQ $F413
    if n & 0xFF == 0 { return uf413(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // F3DE LDA $AC
    let t = m.w(0xAC);
    a = t; n = t;
    // F3E0 PHA
    m.push(a);
    // F3E1 LDA $0513
    let t = m.w(0x513);
    a = t; n = t;
    // F3E4 PHA
    m.push(a);
    // F3E5 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F3E7 STA $0513
    m.set_w(0x513, a);
    // F3EA JSR $714F
    m.push(0xF3); m.push(0xEC);
    return to(m, left - 39, a, x, y, n | c << 16 | f & V, 0x714F);
}

pub(super) fn uf3ed(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 64 { return out(m, left, a, x, y, f, 0xF3ED); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F3ED PLA
    a = m.pull(); n = a;
    // F3EE STA $0513
    m.set_w(0x513, a);
    // F3F1 PLA
    a = m.pull(); n = a;
    // F3F2 STA $AC
    m.set_w(0xAC, a);
    // F3F4 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F3F6 CMP #$21
    let t = 0x21;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F3F8 BNE $F411
    if n & 0xFF != 0 { return uf411(m, left - 25, a, x, y, n | c << 16 | f & V); }
    // F3FA INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // F3FC LDY #$0E
    let t = 0x0E;
    y = t; n = t;
    // F3FE LDA $0070,Y
    let t = m.w(y + 0x0070); left -= (y + 0x70 >> 8) as i32;
    a = t; n = t;
    // F401 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // F403 LDA $0084,Y
    let t = m.w(y + 0x0084); left -= (y + 0x84 >> 8) as i32;
    a = t; n = t;
    // F406 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // F408 LDA $0098,Y
    let t = m.w(y + 0x0098); left -= (y + 0x98 >> 8) as i32;
    a = t; n = t;
    // F40B STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // F40D LDA #$4F
    let t = 0x4F;
    a = t; n = t;
    // F40F STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    return uf411(m, left - 61, a, x, y, n | c << 16 | f & V);
}

/// SwordShot_DeactivateSlot0E
pub(super) fn uf411(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xF411); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F411 LDX #$0E
    let t = 0x0E;
    x = t; n = t;
    return uf413(m, left - 2, a, x, y, n | f & !NZ);
}

/// SwordShot_Deactivate
pub(super) fn uf413(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xF413); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F413 JMP $F855
    return uf855(m, left - 3, a, x, y, f);
}

/// SwordShot_StartSpread
pub(super) fn uf416(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xF416); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F416 INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // F418 LDA #$FE
    let t = 0xFE;
    a = t; n = t;
    // F41A STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // F41C RTS
    let Some(t) = m.pull_return() else { return out(m, left - 12, a, x, y, n | f & !NZ, 0xF41C) }; return to(m, left - 18, a, x, y, n | f & !NZ, t);
}

/// SwordShot_UpdateSpread
pub(super) fn uf41d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xF41D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F41D LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // F41F STA $02
    m.set_w(0x02, a);
    // F421 STA $03
    m.set_w(0x03, a);
    // F423 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F425 STA $0F
    m.set_w(0x0F, a);
    // F427 LDY #$03
    let t = 0x03;
    y = t; n = t;
    return uf429(m, left - 17, a, x, y, n | f & !NZ);
}

/// SwordShot_UpdateSpread@DrawShotCorner
pub(super) fn uf429(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0xF429); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F429 TYA
    a = y; n = a;
    // F42A PHA
    m.push(a);
    // F42B LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // F42D PHA
    m.push(a);
    // F42E LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // F430 PHA
    m.push(a);
    // F431 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // F433 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // F435 ORA $F36B,Y
    let t = m.p(y + 0x1F36B); left -= (y + 0x6B >> 8) as i32;
    a |= t; n = a;
    // F438 JSR $7988
    m.push(0xF4); m.push(0x3A);
    return to(m, left - 32, a, x, y, n | f & !NZ, 0x7988);
}

pub(super) fn uf43b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0xF43B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F43B LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // F43D CLC
    c = 0;
    // F43E ADC $02
    let t = m.w(0x02);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F440 STA $00
    m.set_w(0x00, a);
    // F442 CMP $70,X
    let t = m.w(x + 0x70 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F444 BCC $F450
    if c == 0 { return uf450(m, left - 19, a, x, y, n | c << 16 | v); }
    // F446 CMP #$FC
    let t = 0xFC;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F448 BCS $F475
    if c != 0 { return uf475(m, left - 23, a, x, y, n | c << 16 | v); }
    // F44A SEC
    c = 1;
    // F44B SBC $70,X
    let t = m.w(x + 0x70 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F44D JMP $F455
    return uf455(m, left - 31, a, x, y, n | c << 16 | v);
}

/// SwordShot_UpdateSpread@ReverseSub
pub(super) fn uf450(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xF450); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F450 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // F452 SEC
    c = 1;
    // F453 SBC $00
    let t = m.w(0x00);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return uf455(m, left - 9, a, x, y, n | c << 16 | v);
}

/// SwordShot_UpdateSpread@CheckDistance
pub(super) fn uf455(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xF455); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F455 CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F457 BCS $F475
    if c != 0 { return uf475(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // F459 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // F45B CLC
    c = 0;
    // F45C ADC $03
    let t = m.w(0x03);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F45E STA $01
    m.set_w(0x01, a);
    // F460 LDY $10
    let t = m.w(0x10);
    y = t; n = t;
    // F462 BEQ $F46C
    if n & 0xFF == 0 { return uf46c(m, left - 22, a, x, y, n | c << 16 | v); }
    // F464 CMP #$3E
    let t = 0x3E;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F466 BCC $F475
    if c == 0 { return uf475(m, left - 26, a, x, y, n | c << 16 | v); }
    // F468 CMP #$E8
    let t = 0xE8;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F46A BCS $F475
    if c != 0 { return uf475(m, left - 30, a, x, y, n | c << 16 | v); }
    return uf46c(m, left - 29, a, x, y, n | c << 16 | v);
}

/// SwordShot_UpdateSpread@Draw
pub(super) fn uf46c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xF46C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F46C LDA #$02
    let t = 0x02;
    a = t; n = t;
    // F46E STA $0C
    m.set_w(0x0C, a);
    // F470 LDY #$23
    let t = 0x23;
    y = t; n = t;
    // F472 JSR $7915
    m.push(0xF4); m.push(0x74);
    return to(m, left - 13, a, x, y, n | f & !NZ, 0x7915);
}

/// SwordShot_UpdateSpread@NextCorner
pub(super) fn uf475(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0xF475); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F475 PLA
    a = m.pull(); n = a;
    // F476 STA $03
    m.set_w(0x03, a);
    // F478 PLA
    a = m.pull(); n = a;
    // F479 STA $02
    m.set_w(0x02, a);
    // F47B PLA
    a = m.pull(); n = a;
    // F47C PHA
    m.push(a);
    // F47D TAY
    y = a; n = y;
    // F47E CPY #$01
    let t = 0x01;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // F480 BNE $F484
    if n & 0xFF != 0 { return uf484(m, left - 28, a, x, y, n | c << 16 | f & V); }
    // F482 LDY #$03
    let t = 0x03;
    y = t; n = t;
    return uf484(m, left - 29, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uf484(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 42 { return out(m, left, a, x, y, f, 0xF484); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F484 LDA $0000,Y
    let t = m.w(y + 0x0000);
    a = t; n = t;
    // F487 EOR #$FF
    let t = 0xFF;
    a ^= t; n = a;
    // F489 CLC
    c = 0;
    // F48A ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F48C STA $0000,Y
    m.set_w(y + 0x0000, a);
    // F48F PLA
    a = m.pull(); n = a;
    // F490 TAY
    y = a; n = y;
    // F491 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // F492 BPL $F429
    if n & N == 0 { return uf429(m, left - 26, a, x, y, n | c << 16 | v); }
    // F494 DEC $98,X
    let i = x + 0x98 & 0xFF; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // F496 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // F498 CMP #$E8
    let t = 0xE8;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F49A BNE $F49F
    if n & 0xFF != 0 { return uf49f(m, left - 40, a, x, y, n | c << 16 | v); }
    // F49C JMP $F411
    return uf411(m, left - 42, a, x, y, n | c << 16 | v);
}

/// SwordShot_Return
pub(super) fn uf49f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF49F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F49F RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xF49F) }; return to(m, left - 6, a, x, y, f, t);
}

/// Boomerang_UpdateOrFood
pub(super) fn uf4a0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0xF4A0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F4A0 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F4A2 BEQ $F49F
    if n & 0xFF == 0 { return uf49f(m, left - 7, a, x, y, n | f & !NZ); }
    // F4A4 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // F4A5 BCC $F519
    if c == 0 { return uf519(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // F4A7 LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // F4A9 BNE $F4B9
    if n & 0xFF != 0 { return uf4b9(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // F4AB INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // F4AD LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F4AF AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // F4B1 CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F4B3 BEQ $F4E2
    if n & 0xFF == 0 { return uf4e2(m, left - 33, a, x, y, n | c << 16 | f & V); }
    // F4B5 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // F4B7 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    return uf4b9(m, left - 38, a, x, y, n | c << 16 | f & V);
}

/// Boomerang_UpdateOrFood@CheckMonsterType
pub(super) fn uf4b9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0xF4B9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F4B9 LDA $035F
    let t = m.w(0x35F);
    a = t; n = t;
    // F4BC CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F4BE BCC $F4D8
    if c == 0 { return uf4d8(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // F4C0 CMP #$0B
    let t = 0x0B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F4C2 BCC $F4D0
    if c == 0 { return uf4d0(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // F4C4 CMP #$12
    let t = 0x12;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F4C6 BEQ $F4D0
    if n & 0xFF == 0 { return uf4d0(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // F4C8 CMP #$1B
    let t = 0x1B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F4CA BEQ $F4D0
    if n & 0xFF == 0 { return uf4d0(m, left - 21, a, x, y, n | c << 16 | f & V); }
    // F4CC CMP #$1C
    let t = 0x1C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F4CE BNE $F4D8
    if n & 0xFF != 0 { return uf4d8(m, left - 25, a, x, y, n | c << 16 | f & V); }
    return uf4d0(m, left - 24, a, x, y, n | c << 16 | f & V);
}

/// Boomerang_UpdateOrFood@AttractMonsters
pub(super) fn uf4d0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xF4D0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F4D0 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // F4D2 STA $61
    m.set_w(0x61, a);
    // F4D4 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // F4D6 STA $62
    m.set_w(0x62, a);
    return uf4d8(m, left - 14, a, x, y, n | f & !NZ);
}

/// Boomerang_UpdateOrFood@Draw
pub(super) fn uf4d8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF4D8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F4D8 JSR $FA93
    m.push(0xF4); m.push(0xDA);
    return ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn uf4db(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xF4DB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F4DB LDA #$02
    let t = 0x02;
    a = t; n = t;
    // F4DD LDY #$06
    let t = 0x06;
    y = t; n = t;
    // F4DF JMP $790C
    return to(m, left - 7, a, x, y, n | f & !NZ, 0x790C);
}

/// Boomerang_UpdateOrFood@Deactivate
pub(super) fn uf4e2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xF4E2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F4E2 JMP $F855
    return uf855(m, left - 3, a, x, y, f);
}

/// Boomerang_UpdateOrArrow
pub(super) fn uf519(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xF519); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F519 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F51B BEQ $F49F
    if n & 0xFF == 0 { return uf49f(m, left - 8, a, x, y, n | f & !NZ); }
    // F51D LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F51F STA $00
    m.set_w(0x00, a);
    // F521 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F523 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // F525 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F527 BEQ $F52C
    if n & 0xFF == 0 { return uf52c(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // F529 JMP $F5B6
    return uf5b6(m, left - 24, a, x, y, n | c << 16 | f & V);
}

/// Boomerang_UpdateOrArrow@State10
pub(super) fn uf52c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xF52C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F52C LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F52E STA $0E
    m.set_w(0x0E, a);
    // F530 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // F532 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // F534 BEQ $F53B
    if n & 0xFF == 0 { return uf53b(m, left - 14, a, x, y, n | f & !NZ); }
    // F536 JSR $7027
    m.push(0xF5); m.push(0x38);
    return to(m, left - 19, a, x, y, n | f & !NZ, 0x7027);
}

pub(super) fn uf539(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xF539); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F539 INC $0E
    let i = 0x0E; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return uf53b(m, left - 5, a, x, y, n | f & !NZ);
}

pub(super) fn uf53b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xF53B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F53B LDA $0E
    let t = m.w(0x0E);
    a = t; n = t;
    // F53D ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // F53E BCS $F575
    if c != 0 { return uf575(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // F540 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // F542 AND #$0C
    let t = 0x0C;
    a &= t; n = a;
    // F544 BEQ $F549
    if n & 0xFF == 0 { return uf549(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // F546 JSR $7027
    m.push(0xF5); m.push(0x48);
    return to(m, left - 21, a, x, y, n | c << 16 | f & V, 0x7027);
}

pub(super) fn uf549(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xF549); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F549 LDA $0E
    let t = m.w(0x0E);
    a = t; n = t;
    // F54B ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // F54C BCS $F575
    if c != 0 { return uf575(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // F54E CPX #$0D
    let t = 0x0D;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F550 BCS $F559
    if c != 0 { return uf559(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // F552 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // F555 CMP #$5B
    let t = 0x5B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F557 BEQ $F57B
    if n & 0xFF == 0 { return uf57b(m, left - 20, a, x, y, n | c << 16 | f & V); }
    return uf559(m, left - 19, a, x, y, n | c << 16 | f & V);
}

/// Boomerang_UpdateOrArrow@CheckLinkArrow
pub(super) fn uf559(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xF559); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F559 CPX #$12
    let t = 0x12;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F55B BEQ $F57B
    if n & 0xFF == 0 { return uf57b(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // F55D LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // F560 BPL $F567
    if n & N == 0 { return uf567(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // F562 EOR #$FF
    let t = 0xFF;
    a ^= t; n = a;
    // F564 CLC
    c = 0;
    // F565 ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return uf567(m, left - 16, a, x, y, n | c << 16 | v);
}

/// Boomerang_UpdateOrArrow@CompareLimit
pub(super) fn uf567(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xF567); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F567 CMP $0380,X
    let t = m.w(x + 0x0380); left -= (x + 0x80 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F56A BCC $F578
    if c == 0 { return uf578(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // F56C LDA #$10
    let t = 0x10;
    a = t; n = t;
    // F56E STA $0380,X
    m.set_w(x + 0x0380, a);
    // F571 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // F573 STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    return uf575(m, left - 19, a, x, y, n | c << 16 | f & V);
}

/// Boomerang_UpdateOrArrow@HandleBlocked
pub(super) fn uf575(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xF575); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F575 JMP $F5E1
    return uf5e1(m, left - 3, a, x, y, f);
}

/// Boomerang_UpdateOrArrow@AnimateBoomerang
pub(super) fn uf578(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xF578); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F578 JMP $F6B8
    return uf6b8(m, left - 3, a, x, y, f);
}

/// Arrow_Draw
pub(super) fn uf57b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xF57B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F57B LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F57D STA $0F
    m.set_w(0x0F, a);
    // F57F LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // F581 CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F583 BNE $F587
    if n & 0xFF != 0 { return uf587(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // F585 INC $0F
    let i = 0x0F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return uf587(m, left - 18, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uf587(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF587); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F587 JSR $7013
    m.push(0xF5); m.push(0x89);
    return to(m, left - 6, a, x, y, f, 0x7013);
}

pub(super) fn uf58a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xF58A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F58A LDA $F509,Y
    let t = m.p(y + 0x1F509); left -= (y + 0x09 >> 8) as i32;
    a = t; n = t;
    // F58D STA $0C
    m.set_w(0x0C, a);
    // F58F LDA $F50D,Y
    let t = m.p(y + 0x1F50D); left -= (y + 0x0D >> 8) as i32;
    a = t; n = t;
    return uf592(m, left - 11, a, x, y, n | f & !NZ);
}

/// Arrow_SetAttrAndDraw
pub(super) fn uf592(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0xF592); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F592 STA $04
    m.set_w(0x04, a);
    // F594 CPX #$0D
    let t = 0x0D;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F596 BCS $F5A6
    if c != 0 { return uf5a6(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // F598 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // F59B CMP #$5B
    let t = 0x5B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F59D BNE $F5A6
    if n & 0xFF != 0 { return uf5a6(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // F59F LDA $04
    let t = m.w(0x04);
    a = t; n = t;
    // F5A1 CLC
    c = 0;
    // F5A2 ADC #$02
    let t = 0x02;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F5A4 BNE $F5AD
    if n & 0xFF != 0 { return uf5ad(m, left - 25, a, x, y, n | c << 16 | v); }
    return uf5a6(m, left - 24, a, x, y, n | c << 16 | v);
}

/// Arrow_SetAttrAndDraw@LinkArrow
pub(super) fn uf5a6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xF5A6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F5A6 CLC
    c = 0;
    // F5A7 ADC $0659
    let t = m.w(0x659);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F5AA SEC
    c = 1;
    // F5AB SBC #$01
    let t = 0x01;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return uf5ad(m, left - 10, a, x, y, n | c << 16 | v);
}

/// Arrow_SetAttrAndDraw@SetAttr
pub(super) fn uf5ad(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xF5AD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F5AD STA $04
    m.set_w(0x04, a);
    // F5AF LDA $04
    let t = m.w(0x04);
    a = t; n = t;
    // F5B1 STA $05
    m.set_w(0x05, a);
    // F5B3 JMP $F714
    return uf714(m, left - 12, a, x, y, n | f & !NZ);
}

/// Boomerang_UpdateOrArrow_State2Spark
pub(super) fn uf5b6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 39 { return out(m, left, a, x, y, f, 0xF5B6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F5B6 CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F5B8 BNE $F611
    if n & 0xFF != 0 { return uf611(m, left - 6, a, x, y, n | c << 16 | f & V); }
    // F5BA LDA #$28
    let t = 0x28;
    a = t; n = t;
    // F5BC STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // F5BE DEC $03D0,X
    let i = x + 0x03D0; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // F5C1 BNE $F5ED
    if n & 0xFF != 0 { return uf5ed(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // F5C3 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // F5C5 STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // F5C7 CPX #$0D
    let t = 0x0D;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F5C9 BCS $F5D2
    if c != 0 { return uf5d2(m, left - 30, a, x, y, n | c << 16 | f & V); }
    // F5CB LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // F5CE CMP #$5B
    let t = 0x5B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F5D0 BEQ $F5D6
    if n & 0xFF == 0 { return uf5d6(m, left - 38, a, x, y, n | c << 16 | f & V); }
    return uf5d2(m, left - 37, a, x, y, n | c << 16 | f & V);
}

/// Boomerang_UpdateOrArrow_State2Spark@CheckLinkArrow
pub(super) fn uf5d2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xF5D2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F5D2 CPX #$12
    let t = 0x12;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F5D4 BNE $F5E1
    if n & 0xFF != 0 { return uf5e1(m, left - 5, a, x, y, n | c << 16 | f & V); }
    return uf5d6(m, left - 4, a, x, y, n | c << 16 | f & V);
}

/// Boomerang_UpdateOrArrow_State2Spark@Deactivate
pub(super) fn uf5d6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF5D6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F5D6 JSR $F855
    m.push(0xF5); m.push(0xD8);
    return uf855(m, left - 6, a, x, y, f);
}

pub(super) fn uf5d9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xF5D9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F5D9 CPX #$0D
    let t = 0x0D;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F5DB BCS $F5E0
    if c != 0 { return uf5e0(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // F5DD JSR $8346
    m.push(0xF5); m.push(0xDF);
    return to(m, left - 10, a, x, y, n | c << 16 | f & V, 0x8346);
}

pub(super) fn uf5e0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF5E0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F5E0 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xF5E0) }; return to(m, left - 6, a, x, y, f, t);
}

/// Boomerang_HandleBlockedOrArrow
pub(super) fn uf5e1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xF5E1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F5E1 LDA #$03
    let t = 0x03;
    a = t; n = t;
    // F5E3 STA $03D0,X
    m.set_w(x + 0x03D0, a);
    // F5E6 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F5E8 CLC
    c = 0;
    // F5E9 ADC #$10
    let t = 0x10;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F5EB STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    return uf5ed(m, left - 19, a, x, y, n | c << 16 | v);
}

/// Boomerang_DrawOrArrowAndCollide
pub(super) fn uf5ed(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xF5ED); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F5ED CPX #$0D
    let t = 0x0D;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F5EF BCS $F5F8
    if c != 0 { return uf5f8(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // F5F1 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // F5F4 CMP #$5B
    let t = 0x5B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F5F6 BEQ $F5FF
    if n & 0xFF == 0 { return uf5ff(m, left - 13, a, x, y, n | c << 16 | f & V); }
    return uf5f8(m, left - 12, a, x, y, n | c << 16 | f & V);
}

/// Boomerang_DrawOrArrowAndCollide@CheckLinkWeapon
pub(super) fn uf5f8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xF5F8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F5F8 CPX #$12
    let t = 0x12;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F5FA BEQ $F5FF
    if n & 0xFF == 0 { return uf5ff(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // F5FC JMP $F6D3
    return uf6d3(m, left - 7, a, x, y, n | c << 16 | f & V);
}

/// Boomerang_DrawOrArrowAndCollide@PrepareArrow
pub(super) fn uf5ff(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xF5FF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F5FF LDA #$02
    let t = 0x02;
    a = t; n = t;
    // F601 STA $0C
    m.set_w(0x0C, a);
    // F603 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F605 STA $0F
    m.set_w(0x0F, a);
    // F607 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // F609 JSR $7013
    m.push(0xF6); m.push(0x0B);
    return to(m, left - 20, a, x, y, n | f & !NZ, 0x7013);
}

pub(super) fn uf60c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xF60C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F60C LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F60E JMP $F592
    return uf592(m, left - 5, a, x, y, n | f & !NZ);
}

/// Boomerang_UpdateSlowAndReturn
pub(super) fn uf611(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0xF611); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F611 CMP #$30
    let t = 0x30;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F613 BNE $F641
    if n & 0xFF != 0 { return uf641(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // F615 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F617 STA $0394,X
    m.set_w(x + 0x0394, a);
    // F61A LDA #$40
    let t = 0x40;
    a = t; n = t;
    // F61C STA $03BC,X
    m.set_w(x + 0x03BC, a);
    // F61F LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // F621 STA $0F
    m.set_w(0x0F, a);
    // F623 AND #$02
    let t = 0x02;
    a &= t; n = a;
    // F625 BEQ $F62D
    if n & 0xFF == 0 { return uf62d(m, left - 30, a, x, y, n | c << 16 | f & V); }
    // F627 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // F629 CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F62B BCC $F635
    if c == 0 { return uf635(m, left - 38, a, x, y, n | c << 16 | f & V); }
    return uf62d(m, left - 37, a, x, y, n | c << 16 | f & V);
}

/// Boomerang_UpdateSlowAndReturn@MoveBoomerang
pub(super) fn uf62d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF62D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F62D JSR $F08D
    m.push(0xF6); m.push(0x2F);
    return uf08d(m, left - 6, a, x, y, f);
}

pub(super) fn uf630(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xF630); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F630 DEC $0380,X
    let i = x + 0x0380; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // F633 BNE $F63E
    if n & 0xFF != 0 { return uf63e(m, left - 10, a, x, y, n | f & !NZ); }
    return uf635(m, left - 9, a, x, y, n | f & !NZ);
}

/// Boomerang_UpdateSlowAndReturn@SetState40
pub(super) fn uf635(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xF635); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F635 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // F637 STA $0380,X
    m.set_w(x + 0x0380, a);
    // F63A LDA #$40
    let t = 0x40;
    a = t; n = t;
    // F63C STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    return uf63e(m, left - 13, a, x, y, n | f & !NZ);
}

/// Boomerang_UpdateSlowAndReturn@AnimateBoomerang
pub(super) fn uf63e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xF63E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F63E JMP $F6B8
    return uf6b8(m, left - 3, a, x, y, f);
}

/// Boomerang_UpdateSlowAndReturn@ReturnToThrower
pub(super) fn uf641(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xF641); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F641 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F643 STA $0394,X
    m.set_w(x + 0x0394, a);
    // F646 CPX #$0D
    let t = 0x0D;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F648 BCS $F64D
    if c != 0 { return uf64d(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // F64A LDA $042C,X
    let t = m.w(x + 0x042C); left -= (x + 0x2C >> 8) as i32;
    a = t; n = t;
    return uf64d(m, left - 15, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uf64d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF64D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F64D JSR $704A
    m.push(0xF6); m.push(0x4F);
    return to(m, left - 6, a, x, y, f, 0x704A);
}

pub(super) fn uf650(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 47 { return out(m, left, a, x, y, f, 0xF650); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F650 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // F652 CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F654 BNE $F691
    if n & 0xFF != 0 { return uf691(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // F656 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F658 STA $0380,X
    m.set_w(x + 0x0380, a);
    // F65B CPX #$0D
    let t = 0x0D;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F65D BCC $F672
    if c == 0 { return uf672(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // F65F LDA $AC
    let t = m.w(0xAC);
    a = t; n = t;
    // F661 ORA #$20
    let t = 0x20;
    a |= t; n = a;
    // F663 STA $AC
    m.set_w(0xAC, a);
    // F665 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // F667 STA $03D0
    m.set_w(0x3D0, a);
    // F66A LDY #$0F
    let t = 0x0F;
    y = t; n = t;
    // F66C LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F66E STA $00AC,Y
    m.set_w(y + 0x00AC, a);
    // F671 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 41, a, x, y, n | c << 16 | f & V, 0xF671) }; return to(m, left - 47, a, x, y, n | c << 16 | f & V, t);
}

/// Boomerang_UpdateSlowAndReturn@MonsterCatches
pub(super) fn uf672(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xF672); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F672 LDY #$30
    let t = 0x30;
    y = t; n = t;
    // F674 LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // F676 CMP #$30
    let t = 0x30;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F678 BCC $F682
    if c == 0 { return uf682(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // F67A LDY #$50
    let t = 0x50;
    y = t; n = t;
    // F67C CMP #$70
    let t = 0x70;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F67E BCC $F682
    if c == 0 { return uf682(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // F680 LDY #$70
    let t = 0x70;
    y = t; n = t;
    return uf682(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Boomerang_UpdateSlowAndReturn@SetThrowerTimer
pub(super) fn uf682(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xF682); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F682 TYA
    a = y; n = a;
    // F683 LDY $042C,X
    let t = m.w(x + 0x042C); left -= (x + 0x2C >> 8) as i32;
    y = t; n = t;
    // F686 STA $0028,Y
    m.set_w(y + 0x0028, a);
    // F689 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F68B STA $00AC,Y
    m.set_w(y + 0x00AC, a);
    // F68E JMP $8346
    return to(m, left - 21, a, x, y, n | f & !NZ, 0x8346);
}

/// Boomerang_UpdateSlowAndReturn@MoveTowardThrower
pub(super) fn uf691(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xF691); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F691 LDY #$04
    let t = 0x04;
    y = t; n = t;
    // F693 JSR $706F
    m.push(0xF6); m.push(0x95);
    return to(m, left - 8, a, x, y, n | f & !NZ, 0x706F);
}

pub(super) fn uf696(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xF696); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F696 LDA $F4F7,Y
    let t = m.p(y + 0x1F4F7); left -= (y + 0xF7 >> 8) as i32;
    a = t; n = t;
    // F699 JSR $70AB
    m.push(0xF6); m.push(0x9B);
    return to(m, left - 10, a, x, y, n | f & !NZ, 0x70AB);
}

pub(super) fn uf69c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xF69C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F69C LDA $0A
    let t = m.w(0x0A);
    a = t; n = t;
    // F69E STA $0F
    m.set_w(0x0F, a);
    // F6A0 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // F6A2 TYA
    a = y; n = a;
    // F6A3 PHA
    m.push(a);
    // F6A4 JSR $F08D
    m.push(0xF6); m.push(0xA6);
    return uf08d(m, left - 21, a, x, y, n | f & !NZ);
}

pub(super) fn uf6a7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xF6A7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F6A7 PLA
    a = m.pull(); n = a;
    // F6A8 TAY
    y = a; n = y;
    // F6A9 LDA $F500,Y
    let t = m.p(y + 0x1F500);
    a = t; n = t;
    // F6AC JSR $70AB
    m.push(0xF6); m.push(0xAE);
    return to(m, left - 16, a, x, y, n | f & !NZ, 0x70AB);
}

pub(super) fn uf6af(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xF6AF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F6AF LDA $0B
    let t = m.w(0x0B);
    a = t; n = t;
    // F6B1 STA $0F
    m.set_w(0x0F, a);
    // F6B3 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // F6B5 JSR $F08D
    m.push(0xF6); m.push(0xB7);
    return uf08d(m, left - 16, a, x, y, n | f & !NZ);
}

/// Boomerang_AnimateAndCheckCollision
pub(super) fn uf6b8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 44 { return out(m, left, a, x, y, f, 0xF6B8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F6B8 DEC $03D0,X
    let i = x + 0x03D0; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // F6BB BNE $F6D3
    if n & 0xFF != 0 { return uf6d3(m, left - 10, a, x, y, n | f & !NZ); }
    // F6BD LDA #$02
    let t = 0x02;
    a = t; n = t;
    // F6BF STA $03D0,X
    m.set_w(x + 0x03D0, a);
    // F6C2 INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // F6C4 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F6C6 AND #$77
    let t = 0x77;
    a &= t; n = a;
    // F6C8 STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // F6CA CPX #$0D
    let t = 0x0D;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F6CC BCC $F6E8
    if c == 0 { return uf6e8(m, left - 37, a, x, y, n | c << 16 | f & V); }
    // F6CE LDY #$02
    let t = 0x02;
    y = t; n = t;
    // F6D0 JSR $6E10
    m.push(0xF6); m.push(0xD2);
    return to(m, left - 44, a, x, y, n | c << 16 | f & V, 0x6E10);
}

/// Boomerang_DrawAndCheckCollision
pub(super) fn uf6d3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xF6D3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F6D3 CPX #$0D
    let t = 0x0D;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F6D5 BCS $F6E8
    if c != 0 { return uf6e8(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // F6D7 JSR $7AA7
    m.push(0xF6); m.push(0xD9);
    return to(m, left - 10, a, x, y, n | c << 16 | f & V, 0x7AA7);
}

pub(super) fn uf6da(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xF6DA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F6DA LDA $034B
    let t = m.w(0x34B);
    a = t; n = t;
    // F6DD BEQ $F6E8
    if n & 0xFF == 0 { return uf6e8(m, left - 7, a, x, y, n | f & !NZ); }
    // F6DF LDA #$03
    let t = 0x03;
    a = t; n = t;
    // F6E1 STA $03D0,X
    m.set_w(x + 0x03D0, a);
    // F6E4 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // F6E6 STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    return uf6e8(m, left - 19, a, x, y, n | f & !NZ);
}

/// Boomerang_DrawSpinFrame
pub(super) fn uf6e8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 46 { return out(m, left, a, x, y, f, 0xF6E8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F6E8 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F6EA STA $00
    m.set_w(0x00, a);
    // F6EC LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F6EE AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // F6F0 TAY
    y = a; n = y;
    // F6F1 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F6F3 STA $01
    m.set_w(0x01, a);
    // F6F5 LDA $F4E5,Y
    let t = m.p(y + 0x1F4E5); left -= (y + 0xE5 >> 8) as i32;
    a = t; n = t;
    // F6F8 STA $0C
    m.set_w(0x0C, a);
    // F6FA TYA
    a = y; n = a;
    // F6FB LDA $F4EE,Y
    let t = m.p(y + 0x1F4EE); left -= (y + 0xEE >> 8) as i32;
    a = t; n = t;
    // F6FE STA $04
    m.set_w(0x04, a);
    // F700 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // F702 CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F704 BEQ $F709
    if n & 0xFF == 0 { return uf709(m, left - 41, a, x, y, n | c << 16 | f & V); }
    // F706 LDY $0675
    let t = m.w(0x675);
    y = t; n = t;
    return uf709(m, left - 44, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uf709(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xF709); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F709 TYA
    a = y; n = a;
    // F70A CLC
    c = 0;
    // F70B ADC $04
    let t = m.w(0x04);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F70D STA $04
    m.set_w(0x04, a);
    // F70F LDY #$1D
    let t = 0x1D;
    y = t; n = t;
    // F711 JMP $F720
    return uf720(m, left - 15, a, x, y, n | c << 16 | v);
}

/// Arrow_OffsetAndDraw
pub(super) fn uf714(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xF714); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F714 LDA $F511,Y
    let t = m.p(y + 0x1F511); left -= (y + 0x11 >> 8) as i32;
    a = t; n = t;
    // F717 STA $00
    m.set_w(0x00, a);
    // F719 LDA $F515,Y
    let t = m.p(y + 0x1F515); left -= (y + 0x15 >> 8) as i32;
    a = t; n = t;
    // F71C STA $01
    m.set_w(0x01, a);
    // F71E LDY #$02
    let t = 0x02;
    y = t; n = t;
    return uf720(m, left - 16, a, x, y, n | f & !NZ);
}

/// Arrow_DrawArrowOrBoomerang
pub(super) fn uf720(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 42 { return out(m, left, a, x, y, f, 0xF720); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F720 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // F722 CLC
    c = 0;
    // F723 ADC $00
    let t = m.w(0x00);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F725 STA $00
    m.set_w(0x00, a);
    // F727 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // F729 CLC
    c = 0;
    // F72A ADC $01
    let t = m.w(0x01);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F72C STA $01
    m.set_w(0x01, a);
    // F72E LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F730 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // F732 CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F734 BNE $F73B
    if n & 0xFF != 0 { return uf73b(m, left - 35, a, x, y, n | c << 16 | v); }
    // F736 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // F738 JSR $7988
    m.push(0xF7); m.push(0x3A);
    return to(m, left - 42, a, x, y, n | c << 16 | v, 0x7988);
}

/// Arrow_DrawArrowOrBoomerang@Draw
pub(super) fn uf73b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xF73B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F73B JMP $7915
    return to(m, left - 3, a, x, y, f, 0x7915);
}

/// Rod_UpdateRodOrArrow
pub(super) fn uf73e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xF73E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F73E LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F740 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // F742 CMP #$30
    let t = 0x30;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F744 BCS $F769
    if c != 0 { return uf769(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // F746 JMP $F519
    return uf519(m, left - 13, a, x, y, n | c << 16 | f & V);
}

/// Sword_UpdateSwordOrRod
pub(super) fn uf769(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0xF769); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F769 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F76B AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // F76D BEQ $F793
    if n & 0xFF == 0 { return uf793(m, left - 9, a, x, y, n | f & !NZ); }
    // F76F DEC $03D0,X
    let i = x + 0x03D0; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // F772 BNE $F794
    if n & 0xFF != 0 { return uf794(m, left - 18, a, x, y, n | f & !NZ); }
    // F774 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F776 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // F778 TAY
    y = a; n = y;
    // F779 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // F77B DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // F77C BEQ $F780
    if n & 0xFF == 0 { return uf780(m, left - 32, a, x, y, n | f & !NZ); }
    // F77E LDA #$01
    let t = 0x01;
    a = t; n = t;
    return uf780(m, left - 33, a, x, y, n | f & !NZ);
}

pub(super) fn uf780(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0xF780); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F780 STA $03D0
    m.set_w(0x3D0, a);
    // F783 STA $03D0,X
    m.set_w(x + 0x03D0, a);
    // F786 INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // F788 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F78A AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // F78C CMP #$06
    let t = 0x06;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F78E BCC $F794
    if c == 0 { return uf794(m, left - 26, a, x, y, n | c << 16 | f & V); }
    // F790 JSR $F855
    m.push(0xF7); m.push(0x92);
    return uf855(m, left - 31, a, x, y, n | c << 16 | f & V);
}

/// Sword_UpdateSwordOrRod@Exit
pub(super) fn uf793(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF793); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F793 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xF793) }; return to(m, left - 6, a, x, y, f, t);
}

/// Sword_UpdateSwordOrRod@DrawSwordOrRod
pub(super) fn uf794(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xF794); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F794 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F796 STA $0F
    m.set_w(0x0F, a);
    // F798 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F79A AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // F79C TAY
    y = a; n = y;
    // F79D LDA #$FC
    let t = 0xFC;
    a = t; n = t;
    // F79F CPY #$05
    let t = 0x05;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // F7A1 BEQ $F793
    if n & 0xFF == 0 { return uf793(m, left - 20, a, x, y, n | c << 16 | f & V); }
    return uf7a3(m, left - 19, a, x, y, n | c << 16 | f & V);
}

/// Sword_UpdateSwordOrRod@Add4
pub(super) fn uf7a3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xF7A3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F7A3 CLC
    c = 0;
    // F7A4 ADC #$04
    let t = 0x04;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F7A6 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // F7A7 BNE $F7A3
    if n & 0xFF != 0 { return uf7a3(m, left - 9, a, x, y, n | c << 16 | v); }
    // F7A9 STA $00
    m.set_w(0x00, a);
    // F7AB LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // F7AD STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // F7AF JSR $7013
    m.push(0xF7); m.push(0xB1);
    return to(m, left - 24, a, x, y, n | c << 16 | v, 0x7013);
}

pub(super) fn uf7b2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 61 { return out(m, left, a, x, y, f, 0xF7B2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F7B2 TYA
    a = y; n = a;
    // F7B3 CLC
    c = 0;
    // F7B4 ADC $00
    let t = m.w(0x00);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F7B6 TAY
    y = a; n = y;
    // F7B7 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // F7B9 CLC
    c = 0;
    // F7BA ADC $F749,Y
    let t = m.p(y + 0x1F749); left -= (y + 0x49 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F7BD STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // F7BF STA $00
    m.set_w(0x00, a);
    // F7C1 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // F7C3 CLC
    c = 0;
    // F7C4 ADC $F759,Y
    let t = m.p(y + 0x1F759); left -= (y + 0x59 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F7C7 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // F7C9 STA $01
    m.set_w(0x01, a);
    // F7CB LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F7CD AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // F7CF TAY
    y = a; n = y;
    // F7D0 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // F7D2 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // F7D3 BEQ $F7D7
    if n & 0xFF == 0 { return uf7d7(m, left - 56, a, x, y, n | c << 16 | v); }
    // F7D5 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    return uf7d7(m, left - 59, a, x, y, n | c << 16 | v);
}

/// Sword_UpdateSwordOrRod@CalcAttrs
pub(super) fn uf7d7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF7D7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F7D7 JSR $7013
    m.push(0xF7); m.push(0xD9);
    return to(m, left - 6, a, x, y, f, 0x7013);
}

pub(super) fn uf7da(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xF7DA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F7DA LDA $F509,Y
    let t = m.p(y + 0x1F509); left -= (y + 0x09 >> 8) as i32;
    a = t; n = t;
    // F7DD STA $0C
    m.set_w(0x0C, a);
    // F7DF LDA $F50D,Y
    let t = m.p(y + 0x1F50D); left -= (y + 0x0D >> 8) as i32;
    a = t; n = t;
    // F7E2 CPX #$0D
    let t = 0x0D;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F7E4 BEQ $F7EB
    if n & 0xFF == 0 { return uf7eb(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // F7E6 ORA #$01
    let t = 0x01;
    a |= t; n = a;
    // F7E8 JMP $F7F2
    return uf7f2(m, left - 20, a, x, y, n | c << 16 | f & V);
}

/// Sword_UpdateSwordOrRod@CalcSwordAttrs
pub(super) fn uf7eb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xF7EB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F7EB CLC
    c = 0;
    // F7EC ADC $0657
    let t = m.w(0x657);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F7EF SEC
    c = 1;
    // F7F0 SBC #$01
    let t = 0x01;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return uf7f2(m, left - 10, a, x, y, n | c << 16 | v);
}

/// Sword_UpdateSwordOrRod@SetAttrs
pub(super) fn uf7f2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF7F2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F7F2 JSR $7988
    m.push(0xF7); m.push(0xF4);
    return to(m, left - 6, a, x, y, f, 0x7988);
}

pub(super) fn uf7f5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xF7F5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F7F5 CPY #$02
    let t = 0x02;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // F7F7 BNE $F7FB
    if n & 0xFF != 0 { return uf7fb(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // F7F9 INC $0F
    let i = 0x0F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return uf7fb(m, left - 9, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uf7fb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xF7FB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F7FB LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F7FD AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // F7FF CMP #$01
    let t = 0x01;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F801 BEQ $F854
    if n & 0xFF == 0 { return uf854(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // F803 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // F805 CPX #$0D
    let t = 0x0D;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F807 BEQ $F80B
    if n & 0xFF == 0 { return uf80b(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // F809 LDY #$08
    let t = 0x08;
    y = t; n = t;
    return uf80b(m, left - 18, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uf80b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF80B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F80B JSR $7915
    m.push(0xF8); m.push(0x0D);
    return to(m, left - 6, a, x, y, f, 0x7915);
}

pub(super) fn uf80e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0xF80E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F80E LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F810 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // F812 CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F814 BNE $F854
    if n & 0xFF != 0 { return uf854(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // F816 CPX #$12
    let t = 0x12;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // F818 BNE $F85A
    if n & 0xFF != 0 { return uf85a(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // F81A LDX #$0E
    let t = 0x0E;
    x = t; n = t;
    // F81C LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F81E BEQ $F823
    if n & 0xFF == 0 { return uf823(m, left - 23, a, x, y, n | c << 16 | f & V); }
    // F820 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // F821 BCS $F854
    if c != 0 { return uf854(m, left - 27, a, x, y, n | c << 16 | f & V); }
    return uf823(m, left - 26, a, x, y, n | c << 16 | f & V);
}

/// Sword_UpdateSwordOrRod@MakeMagicShot
pub(super) fn uf823(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xF823); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F823 LDA #$04
    let t = 0x04;
    a = t; n = t;
    // F825 STA $0604
    m.set_w(0x604, a);
    // F828 LDA #$80
    let t = 0x80;
    a = t; n = t;
    return uf82a(m, left - 8, a, x, y, n | f & !NZ);
}

/// SwordShot_SetUpWithState
pub(super) fn uf82a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xF82A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F82A STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // F82C LDA #$10
    let t = 0x10;
    a = t; n = t;
    // F82E JSR $711F
    m.push(0xF8); m.push(0x30);
    return to(m, left - 12, a, x, y, n | f & !NZ, 0x711F);
}

pub(super) fn uf831(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xF831); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F831 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // F833 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // F835 BEQ $F841
    if n & 0xFF == 0 { return uf841(m, left - 9, a, x, y, n | f & !NZ); }
    // F837 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // F839 CMP #$14
    let t = 0x14;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F83B BCC $F855
    if c == 0 { return uf855(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // F83D CMP #$EC
    let t = 0xEC;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F83F BCS $F855
    if c != 0 { return uf855(m, left - 21, a, x, y, n | c << 16 | f & V); }
    return uf841(m, left - 20, a, x, y, n | c << 16 | f & V);
}

/// SwordShot_SetUpWithState@ChooseSpeed
pub(super) fn uf841(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xF841); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F841 LDY #$C0
    let t = 0xC0;
    y = t; n = t;
    // F843 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F845 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // F846 BCC $F84A
    if c == 0 { return uf84a(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // F848 LDY #$A0
    let t = 0xA0;
    y = t; n = t;
    return uf84a(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uf84a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xF84A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F84A TYA
    a = y; n = a;
    // F84B STA $03BC,X
    m.set_w(x + 0x03BC, a);
    // F84E LDA $0394
    let t = m.w(0x394);
    a = t; n = t;
    // F851 STA $0394,X
    m.set_w(x + 0x0394, a);
    return uf854(m, left - 16, a, x, y, n | f & !NZ);
}

/// Sword_UpdateSwordOrRod_Return
pub(super) fn uf854(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF854); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F854 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xF854) }; return to(m, left - 6, a, x, y, f, t);
}

/// Obj_ResetState
pub(super) fn uf855(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xF855); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F855 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F857 STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // F859 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | f & !NZ, 0xF859) }; return to(m, left - 12, a, x, y, n | f & !NZ, t);
}

/// SwordShot_Make
pub(super) fn uf85a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 52 { return out(m, left, a, x, y, f, 0xF85A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F85A LDX #$0E
    let t = 0x0E;
    x = t; n = t;
    // F85C LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F85E BNE $F854
    if n & 0xFF != 0 { return uf854(m, left - 9, a, x, y, n | f & !NZ); }
    // F860 LDA $0529
    let t = m.w(0x529);
    a = t; n = t;
    // F863 BNE $F87D
    if n & 0xFF != 0 { return uf87d(m, left - 15, a, x, y, n | f & !NZ); }
    // F865 LDA $066F
    let t = m.w(0x66F);
    a = t; n = t;
    // F868 PHA
    m.push(a);
    // F869 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // F86B STA $00
    m.set_w(0x00, a);
    // F86D PLA
    a = m.pull(); n = a;
    // F86E LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // F86F LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // F870 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // F871 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // F872 CMP $00
    let t = m.w(0x00);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F874 BNE $F854
    if n & 0xFF != 0 { return uf854(m, left - 44, a, x, y, n | c << 16 | f & V); }
    // F876 LDA $0670
    let t = m.w(0x670);
    a = t; n = t;
    // F879 CMP #$80
    let t = 0x80;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F87B BCC $F854
    if c == 0 { return uf854(m, left - 52, a, x, y, n | c << 16 | f & V); }
    return uf87d(m, left - 51, a, x, y, n | c << 16 | f & V);
}

/// SwordShot_Make@SetUp
pub(super) fn uf87d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xF87D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F87D LDA #$01
    let t = 0x01;
    a = t; n = t;
    // F87F JSR $6D7C
    m.push(0xF8); m.push(0x81);
    return to(m, left - 8, a, x, y, n | f & !NZ, 0x6D7C);
}

pub(super) fn uf882(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xF882); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F882 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // F884 BNE $F82A
    if n & 0xFF != 0 { return uf82a(m, left - 5, a, x, y, n | f & !NZ); }
    return uf886(m, left - 4, a, x, y, n | f & !NZ);
}

/// Fire_Update
pub(super) fn uf886(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 36 { return out(m, left, a, x, y, f, 0xF886); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F886 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F888 CMP #$21
    let t = 0x21;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F88A BNE $F8B1
    if n & 0xFF != 0 { return uf8b1(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // F88C LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // F88F PHA
    m.push(a);
    // F890 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F892 STA $0394,X
    m.set_w(x + 0x0394, a);
    // F895 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // F897 STA $0F
    m.set_w(0x0F, a);
    // F899 JSR $F08D
    m.push(0xF8); m.push(0x9B);
    return uf08d(m, left - 35, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uf89c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xF89C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F89C PLA
    a = m.pull(); n = a;
    // F89D CLC
    c = 0;
    // F89E ADC $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F8A1 STA $0394,X
    m.set_w(x + 0x0394, a);
    // F8A4 JSR $701F
    m.push(0xF8); m.push(0xA6);
    return to(m, left - 21, a, x, y, n | c << 16 | v, 0x701F);
}

pub(super) fn uf8a7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xF8A7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F8A7 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F8A9 BNE $F8C5
    if n & 0xFF != 0 { return uf8c5(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // F8AB LDA #$3F
    let t = 0x3F;
    a = t; n = t;
    // F8AD STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // F8AF INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return uf8b1(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Fire_Update@StandingFire
pub(super) fn uf8b1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xF8B1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F8B1 LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // F8B3 BEQ $F855
    if n & 0xFF == 0 { return uf855(m, left - 7, a, x, y, n | f & !NZ); }
    // F8B5 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // F8B7 BEQ $F8C5
    if n & 0xFF == 0 { return uf8c5(m, left - 12, a, x, y, n | f & !NZ); }
    // F8B9 TXA
    a = x; n = a;
    // F8BA PHA
    m.push(a);
    // F8BB LDA #$04
    let t = 0x04;
    a = t; n = t;
    // F8BD JSR $FFAC
    m.push(0xF8); m.push(0xBF);
    return uffac(m, left - 24, a, x, y, n | f & !NZ);
}

pub(super) fn uf8c0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF8C0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F8C0 JSR $B1BE
    m.push(0xF8); m.push(0xC2);
    return to(m, left - 6, a, x, y, f, 0xB1BE);
}

pub(super) fn uf8c3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF8C3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F8C3 PLA
    a = m.pull(); n = a;
    // F8C4 TAX
    x = a; n = x;
    return uf8c5(m, left - 6, a, x, y, n | f & !NZ);
}

/// Fire_Update@DrawAndCheckCollisions
pub(super) fn uf8c5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xF8C5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F8C5 LDA #$04
    let t = 0x04;
    a = t; n = t;
    // F8C7 JSR $FA89
    m.push(0xF8); m.push(0xC9);
    return ufa89(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn uf8ca(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF8CA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F8CA JSR $FA72
    m.push(0xF8); m.push(0xCC);
    return ufa72(m, left - 6, a, x, y, f);
}

pub(super) fn uf8cd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF8CD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F8CD JSR $7986
    m.push(0xF8); m.push(0xCF);
    return to(m, left - 6, a, x, y, f, 0x7986);
}

pub(super) fn uf8d0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xF8D0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F8D0 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F8D2 STA $0C
    m.set_w(0x0C, a);
    // F8D4 LDY #$40
    let t = 0x40;
    y = t; n = t;
    // F8D6 JSR $77E6
    m.push(0xF8); m.push(0xD8);
    return to(m, left - 13, a, x, y, n | f & !NZ, 0x77E6);
}

pub(super) fn uf8d9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xF8D9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F8D9 LDA $04F0
    let t = m.w(0x4F0);
    a = t; n = t;
    // F8DC BNE $F91D
    if n & 0xFF != 0 { return uf91d(m, left - 8, a, x, y, n | f & !NZ); }
    // F8DE STX $00
    m.set_w(0x00, x);
    // F8E0 LDX #$00
    let t = 0x00;
    x = t; n = t;
    // F8E2 LDY #$02
    let t = 0x02;
    y = t; n = t;
    // F8E4 JSR $F90D
    m.push(0xF8); m.push(0xE6);
    return uf90d(m, left - 19, a, x, y, n | f & !NZ);
}

pub(super) fn uf8e7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xF8E7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F8E7 LDX $00
    let t = m.w(0x00);
    x = t; n = t;
    // F8E9 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // F8EB JSR $F90D
    m.push(0xF8); m.push(0xED);
    return uf90d(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn uf8ee(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xF8EE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F8EE LDY $00
    let t = m.w(0x00);
    y = t; n = t;
    // F8F0 LDX #$00
    let t = 0x00;
    x = t; n = t;
    // F8F2 LDA #$0E
    let t = 0x0E;
    a = t; n = t;
    // F8F4 JSR $7DFB
    m.push(0xF8); m.push(0xF6);
    return to(m, left - 13, a, x, y, n | f & !NZ, 0x7DFB);
}

pub(super) fn uf8f7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xF8F7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F8F7 BEQ $F91D
    if n & 0xFF == 0 { return uf91d(m, left - 4, a, x, y, f); }
    // F8F9 LDX $00
    let t = m.w(0x00);
    x = t; n = t;
    // F8FB LDY #$00
    let t = 0x00;
    y = t; n = t;
    // F8FD STY $00
    m.set_w(0x00, y);
    // F8FF JSR $7E26
    m.push(0xF9); m.push(0x01);
    return to(m, left - 16, a, x, y, n | f & !NZ, 0x7E26);
}

pub(super) fn uf902(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xF902); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F902 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // F904 STA $0D
    m.set_w(0x0D, a);
    // F906 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // F908 STA $0E
    m.set_w(0x0E, a);
    // F90A JMP $7B4F
    return to(m, left - 13, a, x, y, n | f & !NZ, 0x7B4F);
}

/// Obj_GetWideMiddle
pub(super) fn uf90d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0xF90D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F90D LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // F90F CLC
    c = 0;
    // F910 ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F912 STA $0002,Y
    m.set_w(y + 0x0002, a);
    // F915 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // F917 CLC
    c = 0;
    // F918 ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F91A STA $0003,Y
    m.set_w(y + 0x0003, a);
    return uf91d(m, left - 26, a, x, y, n | c << 16 | v);
}

/// Fire_Update_Return
pub(super) fn uf91d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF91D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F91D RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xF91D) }; return to(m, left - 6, a, x, y, f, t);
}

/// Bomb_UpdateBombOrFire
pub(super) fn uf92a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xF92A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F92A LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F92C BEQ $F95F
    if n & 0xFF == 0 { return uf95f(m, left - 7, a, x, y, n | f & !NZ); }
    // F92E AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // F930 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F932 BEQ $F937
    if n & 0xFF == 0 { return uf937(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // F934 JMP $F886
    return uf886(m, left - 15, a, x, y, n | c << 16 | f & V);
}

/// Bomb_Update
pub(super) fn uf937(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 50 { return out(m, left, a, x, y, f, 0xF937); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F937 LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // F939 BNE $F9AE
    if n & 0xFF != 0 { return uf9ae(m, left - 7, a, x, y, n | f & !NZ); }
    // F93B LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F93D AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // F93F TAY
    y = a; n = y;
    // F940 LDA $F91D,Y
    let t = m.p(y + 0x1F91D); left -= (y + 0x1D >> 8) as i32;
    a = t; n = t;
    // F943 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // F945 INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // F947 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F949 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // F94B PHA
    m.push(a);
    // F94C CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F94E BNE $F955
    if n & 0xFF != 0 { return uf955(m, left - 42, a, x, y, n | c << 16 | f & V); }
    // F950 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // F952 JSR $6D80
    m.push(0xF9); m.push(0x54);
    return to(m, left - 49, a, x, y, n | c << 16 | f & V, 0x6D80);
}

/// Bomb_Update@CheckState5
pub(super) fn uf955(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xF955); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F955 PLA
    a = m.pull(); n = a;
    // F956 CMP #$05
    let t = 0x05;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F958 BNE $F960
    if n & 0xFF != 0 { return uf960(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // F95A JSR $F855
    m.push(0xF9); m.push(0x5C);
    return uf855(m, left - 14, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uf95d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xF95D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F95D STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    return uf95f(m, left - 4, a, x, y, f);
}

/// Bomb_Update_Return
pub(super) fn uf95f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF95F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F95F RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xF95F) }; return to(m, left - 6, a, x, y, f, t);
}

/// Bomb_TryOpenWall
pub(super) fn uf960(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xF960); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F960 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F962 BNE $F9AE
    if n & 0xFF != 0 { return uf9ae(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // F964 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // F966 BEQ $F9AE
    if n & 0xFF == 0 { return uf9ae(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // F968 LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // F96A CMP #$09
    let t = 0x09;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F96C BEQ $F9AE
    if n & 0xFF == 0 { return uf9ae(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // F96E LDY #$04
    let t = 0x04;
    y = t; n = t;
    return uf970(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Bomb_TryOpenWall@LoopHotspot
pub(super) fn uf970(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xF970); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F970 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // F971 BMI $F9AE
    if n & N != 0 { return uf9ae(m, left - 5, a, x, y, n | f & !NZ); }
    // F973 LDA $F922,Y
    let t = m.p(y + 0x1F922); left -= (y + 0x22 >> 8) as i32;
    a = t; n = t;
    // F976 SEC
    c = 1;
    // F977 SBC $70,X
    let t = m.w(x + 0x70 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F979 JSR $701F
    m.push(0xF9); m.push(0x7B);
    return to(m, left - 20, a, x, y, n | c << 16 | v, 0x701F);
}

pub(super) fn uf97c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xF97C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F97C CMP #$18
    let t = 0x18;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F97E BCS $F970
    if c != 0 { return uf970(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // F980 LDA $F926,Y
    let t = m.p(y + 0x1F926); left -= (y + 0x26 >> 8) as i32;
    a = t; n = t;
    // F983 SEC
    c = 1;
    // F984 SBC $84,X
    let t = m.w(x + 0x84 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F986 JSR $701F
    m.push(0xF9); m.push(0x88);
    return to(m, left - 20, a, x, y, n | c << 16 | v, 0x701F);
}

pub(super) fn uf989(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xF989); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F989 CMP #$18
    let t = 0x18;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F98B BCS $F970
    if c != 0 { return uf970(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // F98D LDA $6DC3,Y
    let t = m.s(y + 0x0DC3); left -= (y + 0xC3 >> 8) as i32;
    a = t; n = t;
    // F990 STA $02
    m.set_w(0x02, a);
    // F992 AND $EE
    let t = m.w(0xEE);
    a &= t; n = a;
    // F994 BNE $F9AE
    if n & 0xFF != 0 { return uf9ae(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // F996 LDA $54
    let t = m.w(0x54);
    a = t; n = t;
    // F998 BNE $F9AE
    if n & 0xFF != 0 { return uf9ae(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // F99A LDA #$05
    let t = 0x05;
    a = t; n = t;
    // F99C JSR $FFAC
    m.push(0xF9); m.push(0x9E);
    return uffac(m, left - 29, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uf99f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF99F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F99F JSR $A3F6
    m.push(0xF9); m.push(0xA1);
    return to(m, left - 6, a, x, y, f, 0xA3F6);
}

pub(super) fn uf9a2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xF9A2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F9A2 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F9A4 BNE $F9AE
    if n & 0xFF != 0 { return uf9ae(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // F9A6 LDA #$06
    let t = 0x06;
    a = t; n = t;
    // F9A8 STA $54
    m.set_w(0x54, a);
    // F9AA LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // F9AC STA $55
    m.set_w(0x55, a);
    return uf9ae(m, left - 15, a, x, y, n | c << 16 | f & V);
}

/// Bomb_Draw
pub(super) fn uf9ae(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF9AE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F9AE JSR $FA93
    m.push(0xF9); m.push(0xB0);
    return ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn uf9b1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF9B1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F9B1 JSR $F9BF
    m.push(0xF9); m.push(0xB3);
    return uf9bf(m, left - 6, a, x, y, f);
}

pub(super) fn uf9b4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xF9B4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F9B4 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F9B6 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // F9B8 CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // F9BA BEQ $F95F
    if n & 0xFF == 0 { return uf95f(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // F9BC JMP $F9E5
    return uf9e5(m, left - 13, a, x, y, n | c << 16 | f & V);
}

/// Bomb_DrawBombOrCloudAt
pub(super) fn uf9bf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xF9BF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F9BF JSR $71BB
    m.push(0xF9); m.push(0xC1);
    return to(m, left - 6, a, x, y, f, 0x71BB);
}

/// Bomb_DrawBombOrCloudNoFlash
pub(super) fn uf9c2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xF9C2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F9C2 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // F9C4 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // F9C6 SEC
    c = 1;
    // F9C7 SBC #$02
    let t = 0x02;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return uf9c9(m, left - 10, a, x, y, n | c << 16 | v);
}

/// Anim_DrawCloud
pub(super) fn uf9c9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xF9C9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F9C9 STA $0C
    m.set_w(0x0C, a);
    // F9CB LDY #$00
    let t = 0x00;
    y = t; n = t;
    // F9CD STY $0F
    m.set_w(0x0F, y);
    // F9CF INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // F9D0 STY $04
    m.set_w(0x04, y);
    // F9D2 STY $05
    m.set_w(0x05, y);
    // F9D4 LDY #$01
    let t = 0x01;
    y = t; n = t;
    // F9D6 JMP $7915
    return to(m, left - 21, a, x, y, n | f & !NZ, 0x7915);
}

/// Bomb_DrawOuterClouds
pub(super) fn uf9e5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xF9E5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F9E5 LDY #$02
    let t = 0x02;
    y = t; n = t;
    return uf9e7(m, left - 2, a, x, y, n | f & !NZ);
}

/// Bomb_DrawOuterClouds@LoopCloud
pub(super) fn uf9e7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xF9E7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F9E7 TYA
    a = y; n = a;
    // F9E8 PHA
    m.push(a);
    // F9E9 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // F9EB LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // F9EC BCC $F9F3
    if c == 0 { return uf9f3(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // F9EE TYA
    a = y; n = a;
    // F9EF CLC
    c = 0;
    // F9F0 ADC #$06
    let t = 0x06;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F9F2 TAY
    y = a; n = y;
    return uf9f3(m, left - 20, a, x, y, n | c << 16 | v);
}

/// Bomb_DrawOuterClouds@Draw
pub(super) fn uf9f3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0xF9F3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // F9F3 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // F9F5 CLC
    c = 0;
    // F9F6 ADC $F9D9,Y
    let t = m.p(y + 0x1F9D9); left -= (y + 0xD9 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // F9F9 STA $01
    m.set_w(0x01, a);
    // F9FB LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // F9FD CLC
    c = 0;
    // F9FE ADC $F9DC,Y
    let t = m.p(y + 0x1F9DC); left -= (y + 0xDC >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // FA01 STA $00
    m.set_w(0x00, a);
    // FA03 JSR $F9C2
    m.push(0xFA); m.push(0x05);
    return uf9c2(m, left - 32, a, x, y, n | c << 16 | v);
}

pub(super) fn ufa06(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xFA06); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FA06 PLA
    a = m.pull(); n = a;
    // FA07 TAY
    y = a; n = y;
    // FA08 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // FA09 BPL $F9E7
    if n & N == 0 { return uf9e7(m, left - 12, a, x, y, n | f & !NZ); }
    // FA0B RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | f & !NZ, 0xFA0B) }; return to(m, left - 16, a, x, y, n | f & !NZ, t);
}

/// Obj_AnimateMetastate
pub(super) fn ufa0c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xFA0C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FA0C JSR $FA93
    m.push(0xFA); m.push(0x0E);
    return ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn ufa0f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xFA0F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FA0F LDA $0405,X
    let t = m.w(x + 0x0405); left -= (x + 0x05 >> 8) as i32;
    a = t; n = t;
    // FA12 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FA14 BCS $FA27
    if c != 0 { return ufa27(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // FA16 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // FA18 JSR $F9C9
    m.push(0xFA); m.push(0x1A);
    return uf9c9(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Obj_AnimateMetastate@CheckTimer
pub(super) fn ufa1b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xFA1B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FA1B LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // FA1D BNE $FA26
    if n & 0xFF != 0 { return ufa26(m, left - 7, a, x, y, n | f & !NZ); }
    return ufa1f(m, left - 6, a, x, y, n | f & !NZ);
}

/// Obj_AnimateMetastate@IncMetastate
pub(super) fn ufa1f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xFA1F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FA1F LDA #$06
    let t = 0x06;
    a = t; n = t;
    // FA21 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // FA23 INC $0405,X
    let i = x + 0x0405; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ufa26(m, left - 13, a, x, y, n | f & !NZ);
}

/// Obj_AnimateMetastate@Exit
pub(super) fn ufa26(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xFA26); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FA26 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xFA26) }; return to(m, left - 6, a, x, y, f, t);
}

/// Obj_AnimateMetastate@AnimateSpark
pub(super) fn ufa27(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xFA27); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FA27 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // FA29 BEQ $FA1F
    if n & 0xFF == 0 { return ufa1f(m, left - 5, a, x, y, n | f & !NZ); }
    // FA2B AND #$01
    let t = 0x01;
    a &= t; n = a;
    // FA2D STA $0C
    m.set_w(0x0C, a);
    // FA2F LDA #$01
    let t = 0x01;
    a = t; n = t;
    // FA31 JSR $7988
    m.push(0xFA); m.push(0x33);
    return to(m, left - 17, a, x, y, n | f & !NZ, 0x7988);
}

pub(super) fn ufa34(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xFA34); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FA34 LDY #$24
    let t = 0x24;
    y = t; n = t;
    // FA36 JSR $7915
    m.push(0xFA); m.push(0x38);
    return to(m, left - 8, a, x, y, n | f & !NZ, 0x7915);
}

pub(super) fn ufa39(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xFA39); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FA39 JMP $FA1B
    return ufa1b(m, left - 3, a, x, y, f);
}

/// Link_AnimateWalking
pub(super) fn ufa3c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xFA3C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FA3C LDA $AC
    let t = m.w(0xAC);
    a = t; n = t;
    // FA3E BNE $FA4F
    if n & 0xFF != 0 { return ufa4f(m, left - 6, a, x, y, n | f & !NZ); }
    // FA40 LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // FA42 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FA44 BEQ $FA4F
    if n & 0xFF == 0 { return ufa4f(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // FA46 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FA48 BEQ $FA4F
    if n & 0xFF == 0 { return ufa4f(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // FA4A LDA $03F8
    let t = m.w(0x3F8);
    a = t; n = t;
    // FA4D BEQ $FA62
    if n & 0xFF == 0 { return ufa62(m, left - 23, a, x, y, n | c << 16 | f & V); }
    return ufa4f(m, left - 22, a, x, y, n | c << 16 | f & V);
}

/// Anim_AnimateObjWalking
pub(super) fn ufa4f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xFA4F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FA4F DEC $03D0,X
    let i = x + 0x03D0; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // FA52 BNE $FA62
    if n & 0xFF != 0 { return ufa62(m, left - 10, a, x, y, n | f & !NZ); }
    // FA54 CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // FA56 BNE $FA5B
    if n & 0xFF != 0 { return ufa5b(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // FA58 JSR $FAAE
    m.push(0xFA); m.push(0x5A);
    return ufaae(m, left - 19, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ufa5b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xFA5B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FA5B LDA #$06
    let t = 0x06;
    a = t; n = t;
    // FA5D STA $00
    m.set_w(0x00, a);
    // FA5F JSR $FAA0
    m.push(0xFA); m.push(0x61);
    return ufaa0(m, left - 11, a, x, y, n | f & !NZ);
}

/// Anim_SetUpWalkingSprites
pub(super) fn ufa62(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xFA62); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FA62 JSR $FA93
    m.push(0xFA); m.push(0x64);
    return ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn ufa65(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xFA65); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FA65 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // FA67 AND #$0C
    let t = 0x0C;
    a &= t; n = a;
    // FA69 BEQ $FA78
    if n & 0xFF == 0 { return ufa78(m, left - 9, a, x, y, n | f & !NZ); }
    // FA6B LDY #$03
    let t = 0x03;
    y = t; n = t;
    // FA6D AND #$08
    let t = 0x08;
    a &= t; n = a;
    // FA6F BNE $FA72
    if n & 0xFF != 0 { return ufa72(m, left - 15, a, x, y, n | f & !NZ); }
    // FA71 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    return ufa72(m, left - 16, a, x, y, n | f & !NZ);
}

/// Anim_SetObjHFlipForSpriteDescriptor
pub(super) fn ufa72(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xFA72); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FA72 LDA $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    a = t; n = t;
    // FA75 STA $0F
    m.set_w(0x0F, a);
    // FA77 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 7, a, x, y, n | f & !NZ, 0xFA77) }; return to(m, left - 13, a, x, y, n | f & !NZ, t);
}

/// Anim_SetUpHorizontalWalkingSprites
pub(super) fn ufa78(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xFA78); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FA78 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // FA7A LDA $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    a = t; n = t;
    // FA7D BEQ $FA80
    if n & 0xFF == 0 { return ufa80(m, left - 9, a, x, y, n | f & !NZ); }
    // FA7F INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return ufa80(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn ufa80(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xFA80); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FA80 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // FA82 AND #$01
    let t = 0x01;
    a &= t; n = a;
    // FA84 BNE $FA88
    if n & 0xFF != 0 { return ufa88(m, left - 9, a, x, y, n | f & !NZ); }
    // FA86 INC $0F
    let i = 0x0F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ufa88(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn ufa88(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xFA88); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FA88 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xFA88) }; return to(m, left - 6, a, x, y, f, t);
}

/// Anim_AdvanceAnimCounterAndSetObjPosForSpriteDescriptor
pub(super) fn ufa89(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xFA89); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FA89 STA $00
    m.set_w(0x00, a);
    // FA8B DEC $03D0,X
    let i = x + 0x03D0; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // FA8E BNE $FA93
    if n & 0xFF != 0 { return ufa93(m, left - 13, a, x, y, n | f & !NZ); }
    // FA90 JSR $FAA0
    m.push(0xFA); m.push(0x92);
    return ufaa0(m, left - 18, a, x, y, n | f & !NZ);
}

/// Anim_FetchObjPosForSpriteDescriptor
pub(super) fn ufa93(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0xFA93); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FA93 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // FA95 STA $00
    m.set_w(0x00, a);
    // FA97 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // FA99 STA $01
    m.set_w(0x01, a);
    // FA9B LDA #$00
    let t = 0x00;
    a = t; n = t;
    // FA9D STA $0F
    m.set_w(0x0F, a);
    // FA9F RTS
    let Some(t) = m.pull_return() else { return out(m, left - 19, a, x, y, n | f & !NZ, 0xFA9F) }; return to(m, left - 25, a, x, y, n | f & !NZ, t);
}

/// Anim_RollOverCounter
pub(super) fn ufaa0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0xFAA0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FAA0 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // FAA2 STA $03D0,X
    m.set_w(x + 0x03D0, a);
    // FAA5 LDA $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    a = t; n = t;
    // FAA8 EOR #$01
    let t = 0x01;
    a ^= t; n = a;
    // FAAA STA $03E4,X
    m.set_w(x + 0x03E4, a);
    // FAAD RTS
    let Some(t) = m.pull_return() else { return out(m, left - 19, a, x, y, n | f & !NZ, 0xFAAD) }; return to(m, left - 25, a, x, y, n | f & !NZ, t);
}

/// Link_AdvanceItemUseState
pub(super) fn ufaae(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xFAAE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FAAE LDA $AC
    let t = m.w(0xAC);
    a = t; n = t;
    // FAB0 AND #$30
    let t = 0x30;
    a &= t; n = a;
    // FAB2 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FAB4 BNE $FABE
    if n & 0xFF != 0 { return ufabe(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // FAB6 LDA $AC
    let t = m.w(0xAC);
    a = t; n = t;
    // FAB8 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // FABA BNE $FACD
    if n & 0xFF != 0 { return ufacd(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // FABC BEQ $FAC8
    if n & 0xFF == 0 { return ufac8(m, left - 19, a, x, y, n | c << 16 | f & V); }
    return ufabe(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Link_AdvanceItemUseState@CheckState20
pub(super) fn ufabe(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xFABE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FABE CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FAC0 BNE $FAD9
    if n & 0xFF != 0 { return ufad9(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // FAC2 LDA $AC
    let t = m.w(0xAC);
    a = t; n = t;
    // FAC4 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // FAC6 BNE $FACD
    if n & 0xFF != 0 { return ufacd(m, left - 12, a, x, y, n | c << 16 | f & V); }
    return ufac8(m, left - 11, a, x, y, n | c << 16 | f & V);
}

/// Link_AdvanceItemUseState@IncState
pub(super) fn ufac8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xFAC8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FAC8 INC $AC
    let i = 0xAC; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // FACA JMP $FAD3
    return ufad3(m, left - 8, a, x, y, n | f & !NZ);
}

/// Link_AdvanceItemUseState@CombineStateWith30
pub(super) fn ufacd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xFACD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FACD LDA $AC
    let t = m.w(0xAC);
    a = t; n = t;
    // FACF ORA #$30
    let t = 0x30;
    a |= t; n = a;
    // FAD1 STA $AC
    m.set_w(0xAC, a);
    return ufad3(m, left - 8, a, x, y, n | f & !NZ);
}

/// Link_AdvanceItemUseState@SetAnimFrame1
pub(super) fn ufad3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xFAD3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FAD3 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // FAD5 STA $03E4
    m.set_w(0x3E4, a);
    // FAD8 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | f & !NZ, 0xFAD8) }; return to(m, left - 12, a, x, y, n | f & !NZ, t);
}

/// Link_AdvanceItemUseState@CheckState30
pub(super) fn ufad9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xFAD9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FAD9 CMP #$30
    let t = 0x30;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FADB BNE $FAE3
    if n & 0xFF != 0 { return ufae3(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // FADD LDA $AC
    let t = m.w(0xAC);
    a = t; n = t;
    // FADF AND #$C0
    let t = 0xC0;
    a &= t; n = a;
    // FAE1 STA $AC
    m.set_w(0xAC, a);
    return ufae3(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ufae3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xFAE3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FAE3 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xFAE3) }; return to(m, left - 6, a, x, y, f, t);
}

/// Obj_Update
pub(super) fn ufb74(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xFB74); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FB74 PHA
    m.push(a);
    // FB75 LDA #$04
    let t = 0x04;
    a = t; n = t;
    // FB77 JSR $FFAC
    m.push(0xFB); m.push(0x79);
    return uffac(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ufb7a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 37 { return out(m, left, a, x, y, f, 0xFB7A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FB7A PLA
    a = m.pull(); n = a;
    // FB7B LDY $0492,X
    let t = m.w(x + 0x0492); left -= (x + 0x92 >> 8) as i32;
    y = t; n = t;
    // FB7E STY $0F
    m.set_w(0x0F, y);
    // FB80 BEQ $FB9D
    if n & 0xFF == 0 { return ufb9d(m, left - 14, a, x, y, n | f & !NZ); }
    // FB82 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // FB85 CMP #$1E
    let t = 0x1E;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FB87 BEQ $FB95
    if n & 0xFF == 0 { return ufb95(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // FB89 CMP #$22
    let t = 0x22;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FB8B BEQ $FB95
    if n & 0xFF == 0 { return ufb95(m, left - 26, a, x, y, n | c << 16 | f & V); }
    // FB8D CMP #$53
    let t = 0x53;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FB8F BCS $FB95
    if c != 0 { return ufb95(m, left - 30, a, x, y, n | c << 16 | f & V); }
    // FB91 LDA #$07
    let t = 0x07;
    a = t; n = t;
    // FB93 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    return ufb95(m, left - 35, a, x, y, n | c << 16 | f & V);
}

/// Obj_Update@Init
pub(super) fn ufb95(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xFB95); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FB95 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // FB97 STA $0492,X
    m.set_w(x + 0x0492, a);
    // FB9A JMP $FCDA
    return ufcda(m, left - 10, a, x, y, n | f & !NZ);
}

/// Obj_Update@Update
pub(super) fn ufb9d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xFB9D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FB9D LDY $0405,X
    let t = m.w(x + 0x0405); left -= (x + 0x05 >> 8) as i32;
    y = t; n = t;
    // FBA0 BEQ $FBA5
    if n & 0xFF == 0 { return ufba5(m, left - 7, a, x, y, n | f & !NZ); }
    // FBA2 JMP $FC88
    return ufc88(m, left - 9, a, x, y, n | f & !NZ);
}

pub(super) fn ufba5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xFBA5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FBA5 CMP #$6A
    let t = 0x6A;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FBA7 BCC $FBB1
    if c == 0 { return ufbb1(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // FBA9 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // FBAB JSR $FFAC
    m.push(0xFB); m.push(0xAD);
    return uffac(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ufbae(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xFBAE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FBAE JMP $86DB
    return to(m, left - 3, a, x, y, f, 0x86DB);
}

/// Obj_Update@NormalObject
pub(super) fn ufbb1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xFBB1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FBB1 JSR $E5E2
    m.push(0xFB); m.push(0xB3);
    return ue5e2(m, left - 6, a, x, y, f);
}

/// Obj_UpdateMetastate
pub(super) fn ufc88(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xFC88); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FC88 JSR $FA0C
    m.push(0xFC); m.push(0x8A);
    return ufa0c(m, left - 6, a, x, y, f);
}

pub(super) fn ufc8b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xFC8B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FC8B LDA $0405,X
    let t = m.w(x + 0x0405); left -= (x + 0x05 >> 8) as i32;
    a = t; n = t;
    // FC8E AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // FC90 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FC92 BCS $FC95
    if c != 0 { return ufc95(m, left - 11, a, x, y, n | c << 16 | f & V); }
    return ufc94(m, left - 10, a, x, y, n | c << 16 | f & V);
}

/// Obj_DoNothing
pub(super) fn ufc94(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xFC94); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FC94 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xFC94) }; return to(m, left - 6, a, x, y, f, t);
}

/// Obj_EndMetastate
pub(super) fn ufc95(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 45 { return out(m, left, a, x, y, f, 0xFC95); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FC95 LDA $0405,X
    let t = m.w(x + 0x0405); left -= (x + 0x05 >> 8) as i32;
    a = t; n = t;
    // FC98 AND #$10
    let t = 0x10;
    a &= t; n = a;
    // FC9A BEQ $FCD7
    if n & 0xFF == 0 { return ufcd7(m, left - 9, a, x, y, n | f & !NZ); }
    // FC9C LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // FC9F STA $0412,X
    m.set_w(x + 0x0412, a);
    // FCA2 CMP #$5D
    let t = 0x5D;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FCA4 BEQ $FCC7
    if n & 0xFF == 0 { return ufcc7(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // FCA6 CMP #$14
    let t = 0x14;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FCA8 BEQ $FCC7
    if n & 0xFF == 0 { return ufcc7(m, left - 26, a, x, y, n | c << 16 | f & V); }
    // FCAA CMP #$1C
    let t = 0x1C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FCAC BEQ $FCC7
    if n & 0xFF == 0 { return ufcc7(m, left - 30, a, x, y, n | c << 16 | f & V); }
    // FCAE LDA $052A
    let t = m.w(0x52A);
    a = t; n = t;
    // FCB1 CLC
    c = 0;
    // FCB2 ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // FCB4 CMP #$0A
    let t = 0x0A;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FCB6 BNE $FCBA
    if n & 0xFF != 0 { return ufcba(m, left - 42, a, x, y, n | c << 16 | v); }
    // FCB8 LDA #$00
    let t = 0x00;
    a = t; n = t;
    return ufcba(m, left - 43, a, x, y, n | c << 16 | v);
}

pub(super) fn ufcba(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xFCBA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FCBA STA $052A
    m.set_w(0x52A, a);
    // FCBD LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // FCC0 CMP #$11
    let t = 0x11;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FCC2 BEQ $FCC7
    if n & 0xFF == 0 { return ufcc7(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // FCC4 INC $034F
    let i = 0x34F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ufcc7(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Obj_EndMetastate@DropItem
pub(super) fn ufcc7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0xFCC7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FCC7 LDA #$60
    let t = 0x60;
    a = t; n = t;
    // FCC9 STA $034F,X
    m.set_w(x + 0x034F, a);
    // FCCC STA $0492,X
    m.set_w(x + 0x0492, a);
    // FCCF LDA #$81
    let t = 0x81;
    a = t; n = t;
    // FCD1 STA $04BF,X
    m.set_w(x + 0x04BF, a);
    // FCD4 JSR $B06A
    m.push(0xFC); m.push(0xD6);
    return to(m, left - 25, a, x, y, n | f & !NZ, 0xB06A);
}

/// Obj_EndMetastate@Reset
pub(super) fn ufcd7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xFCD7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FCD7 JMP $FEDA
    return ufeda(m, left - 3, a, x, y, f);
}

/// Obj_Init
pub(super) fn ufcda(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 44 { return out(m, left, a, x, y, f, 0xFCDA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FCDA LDX $0340
    let t = m.w(0x340);
    x = t; n = t;
    // FCDD LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // FCDF BNE $FD3C
    if n & 0xFF != 0 { return ufd3c(m, left - 11, a, x, y, n | f & !NZ); }
    // FCE1 LDA $04CD
    let t = m.w(0x4CD);
    a = t; n = t;
    // FCE4 AND #$08
    let t = 0x08;
    a &= t; n = a;
    // FCE6 BEQ $FD3C
    if n & 0xFF == 0 { return ufd3c(m, left - 19, a, x, y, n | f & !NZ); }
    // FCE8 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // FCEB CMP #$11
    let t = 0x11;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FCED BEQ $FD3C
    if n & 0xFF == 0 { return ufd3c(m, left - 27, a, x, y, n | c << 16 | f & V); }
    // FCEF CMP #$40
    let t = 0x40;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FCF1 BEQ $FD3C
    if n & 0xFF == 0 { return ufd3c(m, left - 31, a, x, y, n | c << 16 | f & V); }
    // FCF3 CMP #$1E
    let t = 0x1E;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FCF5 BEQ $FD3C
    if n & 0xFF == 0 { return ufd3c(m, left - 35, a, x, y, n | c << 16 | f & V); }
    // FCF7 CMP #$2E
    let t = 0x2E;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FCF9 BEQ $FD3C
    if n & 0xFF == 0 { return ufd3c(m, left - 39, a, x, y, n | c << 16 | f & V); }
    // FCFB CMP #$53
    let t = 0x53;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FCFD BCS $FD3C
    if c != 0 { return ufd3c(m, left - 43, a, x, y, n | c << 16 | f & V); }
    return ufcff(m, left - 41, a, x, y, n | c << 16 | f & V);
}

/// Obj_Init@UninitMonsterFromEdge
pub(super) fn ufcff(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xFCFF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FCFF LDA $4B
    let t = m.w(0x4B);
    a = t; n = t;
    // FD01 BEQ $FD07
    if n & 0xFF == 0 { return ufd07(m, left - 6, a, x, y, n | f & !NZ); }
    // FD03 STA $0492,X
    m.set_w(x + 0x0492, a);
    // FD06 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | f & !NZ, 0xFD06) }; return to(m, left - 16, a, x, y, n | f & !NZ, t);
}

/// Obj_Init@InitMonsterFromEdge
pub(super) fn ufd07(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xFD07); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FD07 LDX $0340
    let t = m.w(0x340);
    x = t; n = t;
    // FD0A LDA #$05
    let t = 0x05;
    a = t; n = t;
    // FD0C JSR $FFAC
    m.push(0xFD); m.push(0x0E);
    return uffac(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn ufd0f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xFD0F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FD0F JSR $9024
    m.push(0xFD); m.push(0x11);
    return to(m, left - 6, a, x, y, f, 0x9024);
}

pub(super) fn ufd12(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 54 { return out(m, left, a, x, y, f, 0xFD12); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FD12 LDA $0525
    let t = m.w(0x525);
    a = t; n = t;
    // FD15 PHA
    m.push(a);
    // FD16 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // FD17 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // FD18 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // FD19 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // FD1A STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // FD1C PLA
    a = m.pull(); n = a;
    // FD1D AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // FD1F SEC
    c = 1;
    // FD20 SBC #$03
    let t = 0x03;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // FD22 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // FD24 LDA $19,X
    let t = m.w(x + 0x19 & 0xFF);
    a = t; n = t;
    // FD26 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // FD28 CLC
    c = 0;
    // FD29 ADC #$02
    let t = 0x02;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // FD2B STA $4B
    m.set_w(0x4B, a);
    // FD2D LDA #$05
    let t = 0x05;
    a = t; n = t;
    // FD2F JSR $FFAC
    m.push(0xFD); m.push(0x31);
    return uffac(m, left - 54, a, x, y, n | c << 16 | v);
}

pub(super) fn ufd32(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xFD32); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FD32 JSR $8A13
    m.push(0xFD); m.push(0x34);
    return to(m, left - 6, a, x, y, f, 0x8A13);
}

pub(super) fn ufd35(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xFD35); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FD35 BCS $FCFF
    if c != 0 { return ufcff(m, left - 4, a, x, y, f); }
    // FD37 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // FD39 STA $0405,X
    m.set_w(x + 0x0405, a);
    return ufd3c(m, left - 9, a, x, y, n | f & !NZ);
}

/// Obj_Init@NormalSpawn
pub(super) fn ufd3c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xFD3C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FD3C LDA #$04
    let t = 0x04;
    a = t; n = t;
    // FD3E JSR $FFAC
    m.push(0xFD); m.push(0x40);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ufd41(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0xFD41); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FD41 LDX $0340
    let t = m.w(0x340);
    x = t; n = t;
    // FD44 LDY $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    y = t; n = t;
    // FD47 CPY #$1E
    let t = 0x1E;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // FD49 BEQ $FD56
    if n & 0xFF == 0 { return ufd56(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // FD4B CPY #$22
    let t = 0x22;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // FD4D BEQ $FD56
    if n & 0xFF == 0 { return ufd56(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // FD4F CPY #$53
    let t = 0x53;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // FD51 BCS $FD56
    if c != 0 { return ufd56(m, left - 21, a, x, y, n | c << 16 | f & V); }
    // FD53 TXA
    a = x; n = a;
    // FD54 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    return ufd56(m, left - 26, a, x, y, n | c << 16 | f & V);
}

/// Obj_Init@FetchAttrs
pub(super) fn ufd56(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xFD56); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FD56 LDA $FAEF,Y
    let t = m.p(y + 0x1FAEF); left -= (y + 0xEF >> 8) as i32;
    a = t; n = t;
    // FD59 STA $04BF,X
    m.set_w(x + 0x04BF, a);
    // FD5C TYA
    a = y; n = a;
    // FD5D STA $00
    m.set_w(0x00, a);
    // FD5F LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // FD60 TAY
    y = a; n = y;
    // FD61 LDA $FB4E,Y
    let t = m.p(y + 0x1FB4E); left -= (y + 0x4E >> 8) as i32;
    a = t; n = t;
    // FD64 JSR $B000
    m.push(0xFD); m.push(0x66);
    return to(m, left - 28, a, x, y, n | c << 16 | f & V, 0xB000);
}

pub(super) fn ufd67(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xFD67); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FD67 STA $0485,X
    m.set_w(x + 0x0485, a);
    // FD6A LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // FD6C CMP #$6A
    let t = 0x6A;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FD6E BCC $FD78
    if c == 0 { return ufd78(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // FD70 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // FD72 JSR $FFAC
    m.push(0xFD); m.push(0x74);
    return uffac(m, left - 20, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ufd75(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xFD75); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FD75 JMP $85D0
    return to(m, left - 3, a, x, y, f, 0x85D0);
}

/// Obj_Init@CheckTileObj
pub(super) fn ufd78(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xFD78); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FD78 CMP #$5F
    let t = 0x5F;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FD7A BCC $FD7F
    if c == 0 { return ufd7f(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // FD7C JMP $FECA
    return ufeca(m, left - 7, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ufd7f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xFD7F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FD7F JSR $E5E2
    m.push(0xFD); m.push(0x81);
    return ue5e2(m, left - 6, a, x, y, f);
}

/// Whirlwind_Update
pub(super) fn ufe40(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xFE40); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FE40 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // FE42 JSR $FFAC
    m.push(0xFE); m.push(0x44);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ufe45(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xFE45); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FE45 JMP $A018
    return to(m, left - 3, a, x, y, f, 0xA018);
}

/// RupeeStash_Init
pub(super) fn ufe48(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xFE48); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FE48 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // FE4A JSR $FFAC
    m.push(0xFE); m.push(0x4C);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ufe4d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xFE4D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FE4D JMP $A2E2
    return to(m, left - 3, a, x, y, f, 0xA2E2);
}

/// RupeeStash_Update
pub(super) fn ufe50(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xFE50); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FE50 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // FE52 JSR $FFAC
    m.push(0xFE); m.push(0x54);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ufe55(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xFE55); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FE55 JMP $A3EE
    return to(m, left - 3, a, x, y, f, 0xA3EE);
}

/// Trap_Init
pub(super) fn ufe58(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xFE58); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FE58 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // FE5A JSR $FFAC
    m.push(0xFE); m.push(0x5C);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ufe5d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xFE5D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FE5D JMP $A31A
    return to(m, left - 3, a, x, y, f, 0xA31A);
}

/// Trap_Update
pub(super) fn ufe60(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xFE60); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FE60 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // FE62 JSR $FFAC
    m.push(0xFE); m.push(0x64);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ufe65(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xFE65); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FE65 JMP $A34A
    return to(m, left - 3, a, x, y, f, 0xA34A);
}

/// Person_InitUnderworld
pub(super) fn ufe68(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xFE68); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FE68 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // FE6A JSR $FFAC
    m.push(0xFE); m.push(0x6C);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ufe6d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xFE6D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FE6D JMP $89FC
    return to(m, left - 3, a, x, y, f, 0x89FC);
}

/// Person_InitLifeOrMoney
pub(super) fn ufe70(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xFE70); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FE70 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // FE72 JSR $FFAC
    m.push(0xFE); m.push(0x74);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ufe75(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xFE75); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FE75 JMP $8A40
    return to(m, left - 3, a, x, y, f, 0x8A40);
}

/// Grumble_Init
pub(super) fn ufe78(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xFE78); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FE78 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // FE7A JSR $FFAC
    m.push(0xFE); m.push(0x7C);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ufe7d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xFE7D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FE7D JMP $8AB4
    return to(m, left - 3, a, x, y, f, 0x8AB4);
}

/// Person_UpdateUnderworld
pub(super) fn ufe80(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xFE80); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FE80 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // FE82 JSR $FFAC
    m.push(0xFE); m.push(0x84);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ufe85(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xFE85); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FE85 JMP $8AD9
    return to(m, left - 3, a, x, y, f, 0x8AD9);
}

/// Person_UpdateLifeOrMoney
pub(super) fn ufe88(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xFE88); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FE88 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // FE8A JSR $FFAC
    m.push(0xFE); m.push(0x8C);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ufe8d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xFE8D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FE8D JMP $8BA6
    return to(m, left - 3, a, x, y, f, 0x8BA6);
}

/// Grumble_Update
pub(super) fn ufe90(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xFE90); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FE90 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // FE92 JSR $FFAC
    m.push(0xFE); m.push(0x94);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ufe95(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xFE95); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FE95 JMP $8C5A
    return to(m, left - 3, a, x, y, f, 0x8C5A);
}

/// Obj_DecInvincibilityTimer
pub(super) fn ufe98(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xFE98); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FE98 LDA $04F0,X
    let t = m.w(x + 0x04F0); left -= (x + 0xF0 >> 8) as i32;
    a = t; n = t;
    // FE9B BEQ $FEA5
    if n & 0xFF == 0 { return ufea5(m, left - 7, a, x, y, n | f & !NZ); }
    // FE9D LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // FE9F LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // FEA0 BCS $FEA5
    if c != 0 { return ufea5(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // FEA2 DEC $04F0,X
    let i = x + 0x04F0; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return ufea5(m, left - 20, a, x, y, n | c << 16 | f & V);
}

/// Obj_DecInvincibilityTimer@Exit
pub(super) fn ufea5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xFEA5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FEA5 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xFEA5) }; return to(m, left - 6, a, x, y, f, t);
}

/// DeadDummy_StartDeathSparkle
pub(super) fn ufea6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xFEA6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FEA6 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // FEA8 STA $0602
    m.set_w(0x602, a);
    // FEAB LDA #$10
    let t = 0x10;
    a = t; n = t;
    // FEAD STA $0405,X
    m.set_w(x + 0x0405, a);
    // FEB0 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 13, a, x, y, n | f & !NZ, 0xFEB0) }; return to(m, left - 19, a, x, y, n | f & !NZ, t);
}

/// Obj_DestroyMonster
pub(super) fn ufeb1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xFEB1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FEB1 LDA #$00
    let t = 0x00;
    a = t; n = t;
    return ufeb3(m, left - 2, a, x, y, n | f & !NZ);
}

/// Obj_SetTypeAndClear
pub(super) fn ufeb3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xFEB3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FEB3 STA $034F,X
    m.set_w(x + 0x034F, a);
    // FEB6 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // FEB8 JMP $71A5
    return to(m, left - 10, a, x, y, n | f & !NZ, 0x71A5);
}

/// Obj_FindEmptyMonsterSlot
pub(super) fn ufebb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xFEBB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FEBB LDY #$0C
    let t = 0x0C;
    y = t; n = t;
    return ufebd(m, left - 2, a, x, y, n | f & !NZ);
}

/// Obj_FindEmptyMonsterSlot@Loop
pub(super) fn ufebd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xFEBD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FEBD DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // FEBE BEQ $FEC7
    if n & 0xFF == 0 { return ufec7(m, left - 5, a, x, y, n | f & !NZ); }
    // FEC0 LDA $034F,Y
    let t = m.w(y + 0x034F); left -= (y + 0x4F >> 8) as i32;
    a = t; n = t;
    // FEC3 BNE $FEBD
    if n & 0xFF != 0 { return ufebd(m, left - 11, a, x, y, n | f & !NZ); }
    // FEC5 STY $59
    m.set_w(0x59, y);
    return ufec7(m, left - 13, a, x, y, n | f & !NZ);
}

/// Obj_FindEmptyMonsterSlot@End
pub(super) fn ufec7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xFEC7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FEC7 CPY #$00
    let t = 0x00;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // FEC9 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 2, a, x, y, n | c << 16 | f & V, 0xFEC9) }; return to(m, left - 8, a, x, y, n | c << 16 | f & V, t);
}

/// Obj_InitTileObjOrItem
pub(super) fn ufeca(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xFECA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FECA LDA #$81
    let t = 0x81;
    a = t; n = t;
    // FECC STA $04BF,X
    m.set_w(x + 0x04BF, a);
    // FECF BNE $FED6
    if n & 0xFF != 0 { return ufed6(m, left - 10, a, x, y, n | f & !NZ); }
    return ufed1(m, left - 9, a, x, y, n | f & !NZ);
}

/// FluteSecret_Init
pub(super) fn ufed1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xFED1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FED1 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // FED3 STA $051A
    m.set_w(0x51A, a);
    return ufed6(m, left - 6, a, x, y, n | f & !NZ);
}

/// Obj_ResetMetastateAndTimer
pub(super) fn ufed6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xFED6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FED6 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // FED8 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    return ufeda(m, left - 6, a, x, y, n | f & !NZ);
}

/// Obj_ResetMetastate
pub(super) fn ufeda(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xFEDA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FEDA LDA #$00
    let t = 0x00;
    a = t; n = t;
    // FEDC STA $0405,X
    m.set_w(x + 0x0405, a);
    // FEDF RTS
    let Some(t) = m.pull_return() else { return out(m, left - 7, a, x, y, n | f & !NZ, 0xFEDF) }; return to(m, left - 13, a, x, y, n | f & !NZ, t);
}

/// FluteSecret_Update
pub(super) fn ufef4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0xFEF4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FEF4 LDY $051A
    let t = m.w(0x51A);
    y = t; n = t;
    // FEF7 CPY #$0C
    let t = 0x0C;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // FEF9 BCS $FF28
    if c != 0 { return uff28(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // FEFB LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // FEFD AND #$07
    let t = 0x07;
    a &= t; n = a;
    // FEFF CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // FF01 BNE $FF28
    if n & 0xFF != 0 { return uff28(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // FF03 INC $051A
    let i = 0x51A; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // FF06 CPY #$0B
    let t = 0x0B;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // FF08 BEQ $FF29
    if n & 0xFF == 0 { return uff29(m, left - 28, a, x, y, n | c << 16 | f & V); }
    return uff0a(m, left - 27, a, x, y, n | c << 16 | f & V);
}

/// FluteSecret_CuePondPaletteRow
pub(super) fn uff0a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xFF0A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FF0A TYA
    a = y; n = a;
    // FF0B PHA
    m.push(a);
    // FF0C LDY #$07
    let t = 0x07;
    y = t; n = t;
    return uff0e(m, left - 7, a, x, y, n | f & !NZ);
}

/// FluteSecret_CuePondPaletteRow@CopyBytes
pub(super) fn uff0e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 39 { return out(m, left, a, x, y, f, 0xFF0E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FF0E LDA $FEE0,Y
    let t = m.p(y + 0x1FEE0); left -= (y + 0xE0 >> 8) as i32;
    a = t; n = t;
    // FF11 STA $0302,Y
    m.set_w(y + 0x0302, a);
    // FF14 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // FF15 BPL $FF0E
    if n & N == 0 { return uff0e(m, left - 14, a, x, y, n | f & !NZ); }
    // FF17 PLA
    a = m.pull(); n = a;
    // FF18 TAY
    y = a; n = y;
    // FF19 LDA $FEE8,Y
    let t = m.p(y + 0x1FEE8); left -= (y + 0xE8 >> 8) as i32;
    a = t; n = t;
    // FF1C STA $0308
    m.set_w(0x308, a);
    // FF1F CPY #$0A
    let t = 0x0A;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // FF21 BNE $FF28
    if n & 0xFF != 0 { return uff28(m, left - 32, a, x, y, n | c << 16 | f & V); }
    // FF23 LDA #$99
    let t = 0x99;
    a = t; n = t;
    // FF25 STA $034A
    m.set_w(0x34A, a);
    return uff28(m, left - 37, a, x, y, n | c << 16 | f & V);
}

/// FluteSecret_Return
pub(super) fn uff28(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xFF28); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FF28 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xFF28) }; return to(m, left - 6, a, x, y, f, t);
}

/// FluteSecret_RevealPondStairs
pub(super) fn uff29(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xFF29); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FF29 LDA #$60
    let t = 0x60;
    a = t; n = t;
    // FF2B STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // FF2D LDA #$90
    let t = 0x90;
    a = t; n = t;
    // FF2F STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // FF31 JMP $8F32
    return to(m, left - 15, a, x, y, n | f & !NZ, 0x8F32);
}

/// FluteSecret_ReversePondCycle
pub(super) fn uff34(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xFF34); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FF34 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // FF36 AND #$04
    let t = 0x04;
    a &= t; n = a;
    // FF38 BEQ $FF28
    if n & 0xFF == 0 { return uff28(m, left - 8, a, x, y, n | f & !NZ); }
    // FF3A DEC $051A
    let i = 0x51A; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // FF3D LDY $051A
    let t = m.w(0x51A);
    y = t; n = t;
    // FF40 JMP $FF0A
    return uff0a(m, left - 20, a, x, y, n | f & !NZ);
}

/// Reset_Handler
pub(super) fn uff50(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xFF50); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FF50 SEI
    m.set_status(Status::I, true);
    // FF51 CLD
    m.set_status(Status::D, false);
    // FF52 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // FF54 STA $2000
    left = m.chip_write(left - 9, 0x2000, a);
    return uff57(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn uff57(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xFF57); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FF57 LDX #$FF
    let t = 0xFF;
    x = t; n = t;
    // FF59 TXS
    m.set_sp(x);
    return uff5a(m, left - 4, a, x, y, n | f & !NZ);
}

pub(super) fn uff5a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xFF5A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FF5A LDA $2002
    let t; (left, t) = m.chip_read(left - 3, 0x2002);
    a = t; n = t;
    return uff5d(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn uff5d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xFF5D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FF5D AND #$80
    let t = 0x80;
    a &= t; n = a;
    // FF5F BEQ $FF5A
    if n & 0xFF == 0 { left = m.pass_over(left - 5, 9, 0x80, a); return uff5a(m, left, a, x, y, n | f & !NZ); }
    return uff61(m, left - 4, a, x, y, n | f & !NZ);
}

pub(super) fn uff61(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xFF61); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FF61 LDA $2002
    let t; (left, t) = m.chip_read(left - 3, 0x2002);
    a = t; n = t;
    return uff64(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn uff64(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xFF64); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FF64 AND #$80
    let t = 0x80;
    a &= t; n = a;
    // FF66 BEQ $FF61
    if n & 0xFF == 0 { left = m.pass_over(left - 5, 9, 0x80, a); return uff61(m, left, a, x, y, n | f & !NZ); }
    // FF68 ORA #$FF
    let t = 0xFF;
    a |= t; n = a;
    return out(m, left - 6, a, x, y, n | f & !NZ, 0xFF6A);
}

pub(super) fn uff73(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xFF73); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FF73 STA $E000
    if !m.board(a) { return out(m, left, a, x, y, f, 0xFF73); }
    // FF76 LDA #$0F
    let t = 0x0F;
    a = t; n = t;
    // FF78 JSR $FF98
    m.push(0xFF); m.push(0x7A);
    return out(m, left - 12, a, x, y, n | f & !NZ, 0xFF98);
}

pub(super) fn uff7b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xFF7B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FF7B LDA #$00
    let t = 0x00;
    a = t; n = t;
    return out(m, left - 2, a, x, y, n | f & !NZ, 0xFF7D);
}

pub(super) fn uff80(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xFF80); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FF80 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    return out(m, left - 2, a, x, y, n | c << 16 | f & V, 0xFF81);
}

pub(super) fn uff84(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xFF84); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FF84 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    return out(m, left - 2, a, x, y, n | c << 16 | f & V, 0xFF85);
}

pub(super) fn uff88(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xFF88); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FF88 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    return out(m, left - 2, a, x, y, n | c << 16 | f & V, 0xFF89);
}

pub(super) fn uff8c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xFF8C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FF8C LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    return out(m, left - 2, a, x, y, n | c << 16 | f & V, 0xFF8D);
}

pub(super) fn uff90(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xFF90); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FF90 LDA #$07
    let t = 0x07;
    a = t; n = t;
    // FF92 JSR $FFAC
    m.push(0xFF); m.push(0x94);
    return uffac(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn uff95(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xFF95); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FF95 JMP $E440
    return ue440(m, left - 3, a, x, y, f);
}

pub(super) fn uff9b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xFF9B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FF9B LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    return out(m, left - 2, a, x, y, n | c << 16 | f & V, 0xFF9C);
}

pub(super) fn uff9f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xFF9F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FF9F LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    return out(m, left - 2, a, x, y, n | c << 16 | f & V, 0xFFA0);
}

pub(super) fn uffa3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xFFA3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FFA3 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    return out(m, left - 2, a, x, y, n | c << 16 | f & V, 0xFFA4);
}

pub(super) fn uffa7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xFFA7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FFA7 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    return out(m, left - 2, a, x, y, n | c << 16 | f & V, 0xFFA8);
}

pub(super) fn uffab(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xFFAB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FFAB RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xFFAB) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mmc1_SwitchBank
pub(super) fn uffac(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0xFFAC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // FFAC STA $E000
    if !m.board(a) { return out(m, left, a, x, y, f, 0xFFAC); }
    // FFAF LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // FFB0 STA $E000
    if !m.board(a) { return out(m, left - 6, a, x, y, n | c << 16 | f & V, 0xFFB0); }
    // FFB3 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // FFB4 STA $E000
    if !m.board(a) { return out(m, left - 12, a, x, y, n | c << 16 | f & V, 0xFFB4); }
    // FFB7 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // FFB8 STA $E000
    if !m.board(a) { return out(m, left - 18, a, x, y, n | c << 16 | f & V, 0xFFB8); }
    // FFBB LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // FFBC STA $E000
    if !m.board(a) { return out(m, left - 24, a, x, y, n | c << 16 | f & V, 0xFFBC); }
    // FFBF RTS
    let Some(t) = m.pull_return() else { return out(m, left - 28, a, x, y, n | c << 16 | f & V, 0xFFBF) }; return to(m, left - 34, a, x, y, n | c << 16 | f & V, t);
}
