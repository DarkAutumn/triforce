// Written by `cargo run -p units -- write` from the ROM and zelda-asm's labels; never edited. See `zcore::units`.
use super::*;

/// Chr_TransferLevelPatterns
pub(super) fn u8044(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8044); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8044 JSR $E625
    m.push(0x80); m.push(0x46);
    return bank7::ue625(m, left - 6, a, x, y, f);
}

pub(super) fn u8047(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x8047); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8047 LDA $2002
    let t; (left, t) = m.chip_read(left - 3, 0x2002);
    a = t; n = t;
    return u804a(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u804a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x804A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 804A JSR $805E
    m.push(0x80); m.push(0x4C);
    return u805e(m, left - 6, a, x, y, f);
}

pub(super) fn u804d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x804D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 804D LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // 804F BNE $8064
    if n & 0xFF != 0 { return u8064(m, left - 6, a, x, y, n | f & !NZ); }
    return u8051(m, left - 5, a, x, y, n | f & !NZ);
}

/// Chr_TransferLevelPatterns@LoopBlockOW
pub(super) fn u8051(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8051); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8051 JSR $8091
    m.push(0x80); m.push(0x53);
    return u8091(m, left - 6, a, x, y, f);
}

pub(super) fn u8054(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8054); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8054 JSR $80DC
    m.push(0x80); m.push(0x56);
    return u80dc(m, left - 6, a, x, y, f);
}

pub(super) fn u8057(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8057); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8057 LDA $051D
    let t = m.w(0x51D);
    a = t; n = t;
    // 805A CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 805C BNE $8051
    if n & 0xFF != 0 { return u8051(m, left - 9, a, x, y, n | c << 16 | f & V); }
    return u805e(m, left - 8, a, x, y, n | c << 16 | f & V);
}

/// Chr_ResetPatternBlockIndex
pub(super) fn u805e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x805E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 805E LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8060 STA $051D
    m.set_w(0x51D, a);
    // 8063 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | f & !NZ, 0x8063) }; return to(m, left - 12, a, x, y, n | f & !NZ, t);
}

/// Chr_TransferLevelPatternsUW
pub(super) fn u8064(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8064); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8064 JSR $8080
    m.push(0x80); m.push(0x66);
    return u8080(m, left - 6, a, x, y, f);
}

pub(super) fn u8067(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8067); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8067 JSR $80CC
    m.push(0x80); m.push(0x69);
    return u80cc(m, left - 6, a, x, y, f);
}

pub(super) fn u806a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x806A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 806A LDA $051D
    let t = m.w(0x51D);
    a = t; n = t;
    // 806D CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 806F BNE $8064
    if n & 0xFF != 0 { return u8064(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8071 JSR $80AC
    m.push(0x80); m.push(0x73);
    return u80ac(m, left - 14, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8074(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8074); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8074 JSR $80CC
    m.push(0x80); m.push(0x76);
    return u80cc(m, left - 6, a, x, y, f);
}

pub(super) fn u8077(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8077); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8077 JSR $80BC
    m.push(0x80); m.push(0x79);
    return u80bc(m, left - 6, a, x, y, f);
}

pub(super) fn u807a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x807A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 807A JSR $80CC
    m.push(0x80); m.push(0x7C);
    return u80cc(m, left - 6, a, x, y, f);
}

pub(super) fn u807d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x807D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 807D JMP $805E
    return u805e(m, left - 3, a, x, y, f);
}

/// Chr_FetchCommonPatternAddrUW
pub(super) fn u8080(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 32 { return out(m, left, a, x, y, f, 0x8080); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8080 LDA $051D
    let t = m.w(0x51D);
    a = t; n = t;
    // 8083 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 8084 TAX
    x = a; n = x;
    // 8085 LDA $8028,X
    let t = m.p(x + 0x0C028); left -= (x + 0x28 >> 8) as i32;
    a = t; n = t;
    // 8088 STA $00
    m.set_w(0x00, a);
    // 808A INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 808B LDA $8028,X
    let t = m.p(x + 0x0C028); left -= (x + 0x28 >> 8) as i32;
    a = t; n = t;
    // 808E STA $01
    m.set_w(0x01, a);
    // 8090 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 24, a, x, y, n | c << 16 | f & V, 0x8090) }; return to(m, left - 30, a, x, y, n | c << 16 | f & V, t);
}

/// Chr_FetchPatternAddrAndSizeOW
pub(super) fn u8091(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 48 { return out(m, left, a, x, y, f, 0x8091); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8091 LDA $051D
    let t = m.w(0x51D);
    a = t; n = t;
    // 8094 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 8095 TAX
    x = a; n = x;
    // 8096 LDA $802C,X
    let t = m.p(x + 0x0C02C); left -= (x + 0x2C >> 8) as i32;
    a = t; n = t;
    // 8099 STA $00
    m.set_w(0x00, a);
    // 809B LDA $8038,X
    let t = m.p(x + 0x0C038); left -= (x + 0x38 >> 8) as i32;
    a = t; n = t;
    // 809E STA $02
    m.set_w(0x02, a);
    // 80A0 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 80A1 LDA $802C,X
    let t = m.p(x + 0x0C02C); left -= (x + 0x2C >> 8) as i32;
    a = t; n = t;
    // 80A4 STA $01
    m.set_w(0x01, a);
    // 80A6 LDA $8038,X
    let t = m.p(x + 0x0C038); left -= (x + 0x38 >> 8) as i32;
    a = t; n = t;
    // 80A9 STA $03
    m.set_w(0x03, a);
    // 80AB RTS
    let Some(t) = m.pull_return() else { return out(m, left - 38, a, x, y, n | c << 16 | f & V, 0x80AB) }; return to(m, left - 44, a, x, y, n | c << 16 | f & V, t);
}

/// Chr_FetchLevelMonsterPatternAddr
pub(super) fn u80ac(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0x80AC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80AC LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // 80AE ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 80AF TAX
    x = a; n = x;
    // 80B0 LDA $8000,X
    let t = m.p(x + 0x0C000);
    a = t; n = t;
    // 80B3 STA $00
    m.set_w(0x00, a);
    // 80B5 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 80B6 LDA $8000,X
    let t = m.p(x + 0x0C000);
    a = t; n = t;
    // 80B9 STA $01
    m.set_w(0x01, a);
    // 80BB RTS
    let Some(t) = m.pull_return() else { return out(m, left - 23, a, x, y, n | c << 16 | f & V, 0x80BB) }; return to(m, left - 29, a, x, y, n | c << 16 | f & V, t);
}

/// Chr_FetchLevelBossPatternAddr
pub(super) fn u80bc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0x80BC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80BC LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // 80BE ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 80BF TAX
    x = a; n = x;
    // 80C0 LDA $8014,X
    let t = m.p(x + 0x0C014); left -= (x + 0x14 >> 8) as i32;
    a = t; n = t;
    // 80C3 STA $00
    m.set_w(0x00, a);
    // 80C5 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 80C6 LDA $8014,X
    let t = m.p(x + 0x0C014); left -= (x + 0x14 >> 8) as i32;
    a = t; n = t;
    // 80C9 STA $01
    m.set_w(0x01, a);
    // 80CB RTS
    let Some(t) = m.pull_return() else { return out(m, left - 23, a, x, y, n | c << 16 | f & V, 0x80CB) }; return to(m, left - 29, a, x, y, n | c << 16 | f & V, t);
}

/// Chr_FetchSizeAndTransferPatternUW
pub(super) fn u80cc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x80CC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80CC LDA $051D
    let t = m.w(0x51D);
    a = t; n = t;
    // 80CF ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 80D0 TAX
    x = a; n = x;
    // 80D1 LDA $803C,X
    let t = m.p(x + 0x0C03C); left -= (x + 0x3C >> 8) as i32;
    a = t; n = t;
    // 80D4 STA $02
    m.set_w(0x02, a);
    // 80D6 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 80D7 LDA $803C,X
    let t = m.p(x + 0x0C03C); left -= (x + 0x3C >> 8) as i32;
    a = t; n = t;
    // 80DA STA $03
    m.set_w(0x03, a);
    return u80dc(m, left - 24, a, x, y, n | c << 16 | f & V);
}

/// Chr_TransferPatternBlock_Bank3
pub(super) fn u80dc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x80DC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80DC LDA $051D
    let t = m.w(0x51D);
    a = t; n = t;
    // 80DF ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 80E0 TAX
    x = a; n = x;
    // 80E1 LDA $8030,X
    let t = m.p(x + 0x0C030); left -= (x + 0x30 >> 8) as i32;
    a = t; n = t;
    // 80E4 STA $2006
    left = m.chip_write(left - 15, 0x2006, a);
    return u80e7(m, left, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u80e7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x80E7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80E7 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 80E8 LDA $8030,X
    let t = m.p(x + 0x0C030); left -= (x + 0x30 >> 8) as i32;
    a = t; n = t;
    // 80EB STA $2006
    left = m.chip_write(left - 9, 0x2006, a);
    return u80ee(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u80ee(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x80EE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80EE LDY #$00
    let t = 0x00;
    y = t; n = t;
    return u80f0(m, left - 2, a, x, y, n | f & !NZ);
}

/// Chr_TransferPatternBlock_Bank3@LoopCopy
pub(super) fn u80f0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x80F0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80F0 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0x80F0) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 80F2 STA $2007
    left = m.chip_write(left - 8, 0x2007, a);
    return u80f5(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u80f5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 58 { return out(m, left, a, x, y, f, 0x80F5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80F5 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 80F7 CLC
    c = 0;
    // 80F8 ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 80FA STA $00
    m.set_w(0x00, a);
    // 80FC LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // 80FE ADC #$00
    let t = 0x00;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8100 STA $01
    m.set_w(0x01, a);
    // 8102 LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // 8104 SEC
    c = 1;
    // 8105 SBC #$01
    let t = 0x01;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8107 STA $03
    m.set_w(0x03, a);
    // 8109 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 810B SBC #$00
    let t = 0x00;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 810D STA $02
    m.set_w(0x02, a);
    // 810F LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 8111 BNE $80F0
    if n & 0xFF != 0 { return u80f0(m, left - 43, a, x, y, n | c << 16 | v); }
    // 8113 LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // 8115 BNE $80F0
    if n & 0xFF != 0 { return u80f0(m, left - 48, a, x, y, n | c << 16 | v); }
    // 8117 INC $051D
    let i = 0x51D; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 811A RTS
    let Some(t) = m.pull_return() else { return out(m, left - 52, a, x, y, n | c << 16 | v, 0x811A) }; return to(m, left - 58, a, x, y, n | c << 16 | v, t);
}
