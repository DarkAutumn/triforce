// Written by `cargo run -p units -- write` from the ROM and zelda-asm's labels; never edited. See `zcore::units`.
use super::*;

/// Mode2Load_Init_Submodes
pub(super) fn u803e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x803E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 803E LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // 8040 JSR $E5E2
    m.push(0x80); m.push(0x42);
    return bank7::ue5e2(m, left - 9, a, x, y, n | f & !NZ);
}

/// Mode2Load_Init_Sub0
pub(super) fn u8047(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0x8047); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8047 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // 8049 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 804A TAX
    x = a; n = x;
    // 804B LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // 804D LDA $062D,Y
    let t = m.w(y + 0x062D); left -= (y + 0x2D >> 8) as i32;
    a = t; n = t;
    // 8050 BNE $805E
    if n & 0xFF != 0 { return u805e(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // 8052 LDA $8000,X
    let t = m.p(x + 0x18000);
    a = t; n = t;
    // 8055 STA $00
    m.set_w(0x00, a);
    // 8057 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 8058 LDA $8000,X
    let t = m.p(x + 0x18000);
    a = t; n = t;
    // 805B JMP $8067
    return u8067(m, left - 32, a, x, y, n | c << 16 | f & V);
}

/// Mode2Load_Init_Sub0@SecondQuest
pub(super) fn u805e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x805E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 805E LDA $802A,X
    let t = m.p(x + 0x1802A); left -= (x + 0x2A >> 8) as i32;
    a = t; n = t;
    // 8061 STA $00
    m.set_w(0x00, a);
    // 8063 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 8064 LDA $802A,X
    let t = m.p(x + 0x1802A); left -= (x + 0x2A >> 8) as i32;
    a = t; n = t;
    return u8067(m, left - 13, a, x, y, n | f & !NZ);
}

/// Mode2Load_Init_Sub0@Copy
pub(super) fn u8067(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8067); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8067 STA $01
    m.set_w(0x01, a);
    // 8069 JSR $80A4
    m.push(0x80); m.push(0x6B);
    return u80a4(m, left - 9, a, x, y, f);
}

pub(super) fn u806c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x806C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 806C JSR $80D7
    m.push(0x80); m.push(0x6E);
    return u80d7(m, left - 6, a, x, y, f);
}

pub(super) fn u806f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x806F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 806F RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x806F) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode2Load_Init_Sub1
pub(super) fn u8070(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0x8070); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8070 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // 8072 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 8073 TAX
    x = a; n = x;
    // 8074 LDA $8014,X
    let t = m.p(x + 0x18014); left -= (x + 0x14 >> 8) as i32;
    a = t; n = t;
    // 8077 STA $00
    m.set_w(0x00, a);
    // 8079 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 807A LDA $8014,X
    let t = m.p(x + 0x18014); left -= (x + 0x14 >> 8) as i32;
    a = t; n = t;
    // 807D STA $01
    m.set_w(0x01, a);
    // 807F JSR $80B5
    m.push(0x80); m.push(0x81);
    return u80b5(m, left - 29, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8082(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8082); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8082 JSR $80D7
    m.push(0x80); m.push(0x84);
    return u80d7(m, left - 6, a, x, y, f);
}

pub(super) fn u8085(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x8085); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8085 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8087 STA $13
    m.set_w(0x13, a);
    // 8089 INC $11
    let i = 0x11; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 808B RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | f & !NZ, 0x808B) }; return to(m, left - 16, a, x, y, n | f & !NZ, t);
}

/// Bank_CopyCommonDataToRam
pub(super) fn u808c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x808C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 808C LDX #$00
    let t = 0x00;
    x = t; n = t;
    // 808E LDA $8028,X
    let t = m.p(x + 0x18028); left -= (x + 0x28 >> 8) as i32;
    a = t; n = t;
    // 8091 STA $00
    m.set_w(0x00, a);
    // 8093 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 8094 LDA $8028,X
    let t = m.p(x + 0x18028); left -= (x + 0x28 >> 8) as i32;
    a = t; n = t;
    // 8097 STA $01
    m.set_w(0x01, a);
    // 8099 JSR $80C6
    m.push(0x80); m.push(0x9B);
    return u80c6(m, left - 24, a, x, y, n | f & !NZ);
}

pub(super) fn u809c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x809C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 809C JSR $80D7
    m.push(0x80); m.push(0x9E);
    return u80d7(m, left - 6, a, x, y, f);
}

pub(super) fn u809f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x809F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 809F LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 80A1 STA $13
    m.set_w(0x13, a);
    // 80A3 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0x80A3) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// Level_SetBlockCopyDest
pub(super) fn u80a4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x80A4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80A4 LDA #$7E
    let t = 0x7E;
    a = t; n = t;
    // 80A6 STA $02
    m.set_w(0x02, a);
    // 80A8 LDA #$68
    let t = 0x68;
    a = t; n = t;
    // 80AA STA $03
    m.set_w(0x03, a);
    // 80AC LDA #$7D
    let t = 0x7D;
    a = t; n = t;
    // 80AE STA $04
    m.set_w(0x04, a);
    // 80B0 LDA #$6B
    let t = 0x6B;
    a = t; n = t;
    // 80B2 STA $05
    m.set_w(0x05, a);
    // 80B4 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 20, a, x, y, n | f & !NZ, 0x80B4) }; return to(m, left - 26, a, x, y, n | f & !NZ, t);
}

/// Level_SetInfoCopyDest
pub(super) fn u80b5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x80B5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80B5 LDA #$7E
    let t = 0x7E;
    a = t; n = t;
    // 80B7 STA $02
    m.set_w(0x02, a);
    // 80B9 LDA #$6B
    let t = 0x6B;
    a = t; n = t;
    // 80BB STA $03
    m.set_w(0x03, a);
    // 80BD LDA #$7D
    let t = 0x7D;
    a = t; n = t;
    // 80BF STA $04
    m.set_w(0x04, a);
    // 80C1 LDA #$6C
    let t = 0x6C;
    a = t; n = t;
    // 80C3 STA $05
    m.set_w(0x05, a);
    // 80C5 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 20, a, x, y, n | f & !NZ, 0x80C5) }; return to(m, left - 26, a, x, y, n | f & !NZ, t);
}

/// Bank_SetCommonDataCopyDest
pub(super) fn u80c6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x80C6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80C6 LDA #$F0
    let t = 0xF0;
    a = t; n = t;
    // 80C8 STA $02
    m.set_w(0x02, a);
    // 80CA LDA #$67
    let t = 0x67;
    a = t; n = t;
    // 80CC STA $03
    m.set_w(0x03, a);
    // 80CE LDA #$7D
    let t = 0x7D;
    a = t; n = t;
    // 80D0 STA $04
    m.set_w(0x04, a);
    // 80D2 LDA #$68
    let t = 0x68;
    a = t; n = t;
    // 80D4 STA $05
    m.set_w(0x05, a);
    // 80D6 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 20, a, x, y, n | f & !NZ, 0x80D6) }; return to(m, left - 26, a, x, y, n | f & !NZ, t);
}

/// Level_CopyBlockAndIncSubmode
pub(super) fn u80d7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x80D7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80D7 LDY #$00
    let t = 0x00;
    y = t; n = t;
    return u80d9(m, left - 2, a, x, y, n | f & !NZ);
}

/// Level_CopyBlockAndIncSubmode@Loop
pub(super) fn u80d9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 39 { return out(m, left, a, x, y, f, 0x80D9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80D9 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0x80D9) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 80DB STA ($02),Y
    if !m.write_at(m.pointer(0x02) + y & 0xFFFF, a) { return out(m, left - 5, a, x, y, n | f & !NZ, 0x80DB) }
    // 80DD LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 80DF CMP $04
    let t = m.w(0x04);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 80E1 BNE $80EC
    if n & 0xFF != 0 { return u80ec(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // 80E3 LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // 80E5 CMP $05
    let t = m.w(0x05);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 80E7 BNE $80EC
    if n & 0xFF != 0 { return u80ec(m, left - 28, a, x, y, n | c << 16 | f & V); }
    // 80E9 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 80EB RTS
    let Some(t) = m.pull_return() else { return out(m, left - 32, a, x, y, n | c << 16 | f & V, 0x80EB) }; return to(m, left - 38, a, x, y, n | c << 16 | f & V, t);
}

/// Level_CopyBlockAndIncSubmode@Next
pub(super) fn u80ec(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 39 { return out(m, left, a, x, y, f, 0x80EC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80EC LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 80EE CLC
    c = 0;
    // 80EF ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 80F1 STA $02
    m.set_w(0x02, a);
    // 80F3 LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // 80F5 ADC #$00
    let t = 0x00;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 80F7 STA $03
    m.set_w(0x03, a);
    // 80F9 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 80FB CLC
    c = 0;
    // 80FC ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 80FE STA $00
    m.set_w(0x00, a);
    // 8100 LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // 8102 ADC #$00
    let t = 0x00;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8104 STA $01
    m.set_w(0x01, a);
    // 8106 JMP $80D9
    return u80d9(m, left - 39, a, x, y, n | c << 16 | v);
}

/// Mode2Load_Update_Full
pub(super) fn u8109(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 42 { return out(m, left, a, x, y, f, 0x8109); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8109 LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // 810B LDA $062D,Y
    let t = m.w(y + 0x062D); left -= (y + 0x2D >> 8) as i32;
    a = t; n = t;
    // 810E BEQ $812C
    if n & 0xFF == 0 { return u812c(m, left - 10, a, x, y, n | f & !NZ); }
    // 8110 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // 8112 BEQ $812D
    if n & 0xFF == 0 { return u812d(m, left - 15, a, x, y, n | f & !NZ); }
    // 8114 TAX
    x = a; n = x;
    // 8115 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 8116 TAY
    y = a; n = y;
    // 8117 LDA $83A2,Y
    let t = m.p(y + 0x183A2); left -= (y + 0xA2 >> 8) as i32;
    a = t; n = t;
    // 811A STA $00
    m.set_w(0x00, a);
    // 811C LDA $83A3,Y
    let t = m.p(y + 0x183A3); left -= (y + 0xA3 >> 8) as i32;
    a = t; n = t;
    // 811F STA $01
    m.set_w(0x01, a);
    // 8121 LDY $83B5,X
    let t = m.p(x + 0x183B5); left -= (x + 0xB5 >> 8) as i32;
    y = t; n = t;
    return u8124(m, left - 38, a, x, y, n | c << 16 | f & V);
}

/// Mode2Load_Update_Full@ReplaceInfoBytes
pub(super) fn u8124(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x8124); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8124 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0x8124) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 8126 STA $6BA7,Y
    if !m.write_at(y + 0x6BA7 & 0xFFFF, a) { return out(m, left - 5, a, x, y, n | f & !NZ, 0x8126) }
    // 8129 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 812A BPL $8124
    if n & N == 0 { return u8124(m, left - 15, a, x, y, n | f & !NZ); }
    return u812c(m, left - 14, a, x, y, n | f & !NZ);
}

/// Mode2Load_Update_Full@Exit
pub(super) fn u812c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x812C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 812C RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x812C) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode2Load_Update_Full@PatchQ2Rooms
pub(super) fn u812d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x812D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 812D LDY #$07
    let t = 0x07;
    y = t; n = t;
    return u812f(m, left - 2, a, x, y, n | f & !NZ);
}

/// Mode2Load_Update_Full@ReplaceRoomBytes
pub(super) fn u812f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 67 { return out(m, left, a, x, y, f, 0x812F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 812F LDX $815F,Y
    let t = m.p(y + 0x1815F); left -= (y + 0x5F >> 8) as i32;
    x = t; n = t;
    // 8132 LDA $8167,Y
    let t = m.p(y + 0x18167); left -= (y + 0x67 >> 8) as i32;
    a = t; n = t;
    // 8135 STA $68FE,X
    m.set_s(x + 0x08FE, a);
    // 8138 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 8139 BPL $812F
    if n & N == 0 { return u812f(m, left - 18, a, x, y, n | f & !NZ); }
    // 813B LDA #$7B
    let t = 0x7B;
    a = t; n = t;
    // 813D STA $6A09
    m.set_s(0x0A09, a);
    // 8140 LDA #$7B
    let t = 0x7B;
    a = t; n = t;
    // 8142 STA $6A3A
    m.set_s(0x0A3A, a);
    // 8145 LDA #$5A
    let t = 0x5A;
    a = t; n = t;
    // 8147 STA $6A72
    m.set_s(0x0A72, a);
    // 814A LDA #$72
    let t = 0x72;
    a = t; n = t;
    // 814C STA $68BA
    m.set_s(0x08BA, a);
    // 814F LDA #$72
    let t = 0x72;
    a = t; n = t;
    // 8151 STA $68F2
    m.set_s(0x08F2, a);
    // 8154 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 8156 STA $6B3A
    m.set_s(0x0B3A, a);
    // 8159 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 815B STA $6B72
    m.set_s(0x0B72, a);
    // 815E RTS
    let Some(t) = m.pull_return() else { return out(m, left - 59, a, x, y, n | f & !NZ, 0x815E) }; return to(m, left - 65, a, x, y, n | f & !NZ, t);
}

/// Transfer_SendCurBuf
pub(super) fn ua080(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xA080); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A080 LDX $14
    let t = m.w(0x14);
    x = t; n = t;
    // A082 LDA $A000,X
    let t = m.p(x + 0x1A000);
    a = t; n = t;
    // A085 STA $00
    m.set_w(0x00, a);
    // A087 LDA $A001,X
    let t = m.p(x + 0x1A001); left -= (x + 0x01 >> 8) as i32;
    a = t; n = t;
    // A08A STA $01
    m.set_w(0x01, a);
    // A08C JSR $A0F6
    m.push(0xA0); m.push(0x8E);
    return ua0f6(m, left - 23, a, x, y, n | f & !NZ);
}

pub(super) fn ua08f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xA08F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A08F LDA #$3F
    let t = 0x3F;
    a = t; n = t;
    // A091 STA $0300
    m.set_w(0x300, a);
    // A094 LDX #$00
    let t = 0x00;
    x = t; n = t;
    // A096 STX $14
    m.set_w(0x14, x);
    // A098 STX $5C
    m.set_w(0x5C, x);
    // A09A STX $0301
    m.set_w(0x301, x);
    // A09D DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // A09E STX $0302
    m.set_w(0x302, x);
    // A0A1 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 24, a, x, y, n | f & !NZ, 0xA0A1) }; return to(m, left - 30, a, x, y, n | f & !NZ, t);
}

/// Transfer_WriteRecord
pub(super) fn ua0a2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xA0A2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0A2 PHA
    m.push(a);
    // A0A3 STA $2006
    left = m.chip_write(left - 6, 0x2006, a);
    return ua0a6(m, left, a, x, y, f);
}

pub(super) fn ua0a6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA0A6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0A6 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A0A7 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 2, a, x, y, n | f & !NZ, 0xA0A7) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A0A9 STA $2006
    left = m.chip_write(left - 10, 0x2006, a);
    return ua0ac(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ua0ac(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xA0AC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0AC INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A0AD LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 2, a, x, y, n | f & !NZ, 0xA0AD) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A0AF ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A0B0 PHA
    m.push(a);
    // A0B1 LDA $FF
    let t = m.w(0xFF);
    a = t; n = t;
    // A0B3 ORA #$04
    let t = 0x04;
    a |= t; n = a;
    // A0B5 BCS $A0B9
    if c != 0 { return ua0b9(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // A0B7 AND #$FB
    let t = 0xFB;
    a &= t; n = a;
    return ua0b9(m, left - 21, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua0b9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xA0B9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0B9 STA $2000
    left = m.chip_write(left - 3, 0x2000, a);
    return ua0bc(m, left, a, x, y, f);
}

pub(super) fn ua0bc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xA0BC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0BC STA $FF
    m.set_w(0xFF, a);
    // A0BE PLA
    a = m.pull(); n = a;
    // A0BF ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A0C0 PHP
    let t = m.status(n | c << 16 | f & V); m.push(t | 0x30);
    // A0C1 BCC $A0C6
    if c == 0 { return ua0c6(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // A0C3 ORA #$02
    let t = 0x02;
    a |= t; n = a;
    // A0C5 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return ua0c6(m, left - 18, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua0c6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA0C6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0C6 PLP
    let t = m.pull(); m.set_mode(t); n = nz_of(t); c = t & 1; v = (t & 0x40) << 11;
    // A0C7 CLC
    c = 0;
    // A0C8 BNE $A0CB
    if n & 0xFF != 0 { return ua0cb(m, left - 9, a, x, y, n | c << 16 | v); }
    // A0CA SEC
    c = 1;
    return ua0cb(m, left - 10, a, x, y, n | c << 16 | v);
}

pub(super) fn ua0cb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA0CB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0CB ROR A
    let t = a; let k = c; c = t & 1; let t = t >> 1 | k << 7; a = t; n = t;
    // A0CC LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A0CD TAX
    x = a; n = x;
    return ua0ce(m, left - 6, a, x, y, n | c << 16 | f & V);
}

/// Transfer_WriteRecord@Loop
pub(super) fn ua0ce(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xA0CE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0CE BCS $A0D1
    if c != 0 { return ua0d1(m, left - 3, a, x, y, f); }
    // A0D0 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return ua0d1(m, left - 4, a, x, y, n | f & !NZ);
}

pub(super) fn ua0d1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA0D1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0D1 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA0D1) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A0D3 STA $2007
    left = m.chip_write(left - 8, 0x2007, a);
    return ua0d6(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ua0d6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA0D6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0D6 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // A0D7 BNE $A0CE
    if n & 0xFF != 0 { return ua0ce(m, left - 5, a, x, y, n | f & !NZ); }
    // A0D9 PLA
    a = m.pull(); n = a;
    // A0DA CMP #$3F
    let t = 0x3F;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A0DC BNE $A0EA
    if n & 0xFF != 0 { return ua0ea(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // A0DE STA $2006
    left = m.chip_write(left - 15, 0x2006, a);
    return ua0e1(m, left, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua0e1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xA0E1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0E1 STX $2006
    left = m.chip_write(left - 3, 0x2006, x);
    return ua0e4(m, left, a, x, y, f);
}

pub(super) fn ua0e4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xA0E4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0E4 STX $2006
    left = m.chip_write(left - 3, 0x2006, x);
    return ua0e7(m, left, a, x, y, f);
}

pub(super) fn ua0e7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xA0E7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0E7 STX $2006
    left = m.chip_write(left - 3, 0x2006, x);
    return ua0ea(m, left, a, x, y, f);
}

/// Transfer_WriteRecord@AdvanceSource
pub(super) fn ua0ea(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xA0EA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0EA SEC
    c = 1;
    // A0EB TYA
    a = y; n = a;
    // A0EC ADC $00
    let t = m.w(0x00);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A0EE STA $00
    m.set_w(0x00, a);
    // A0F0 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A0F2 ADC $01
    let t = m.w(0x01);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A0F4 STA $01
    m.set_w(0x01, a);
    return ua0f6(m, left - 18, a, x, y, n | c << 16 | v);
}

/// Transfer_WriteBuf
pub(super) fn ua0f6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xA0F6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0F6 LDX $2002
    let t; (left, t) = m.chip_read(left - 3, 0x2002);
    x = t; n = t;
    return ua0f9(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ua0f9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA0F9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0F9 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // A0FB LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 2, a, x, y, n | f & !NZ, 0xA0FB) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A0FD BPL $A0A2
    if n & N == 0 { return ua0a2(m, left - 10, a, x, y, n | f & !NZ); }
    // A0FF RTS
    let Some(t) = m.pull_return() else { return out(m, left - 9, a, x, y, n | f & !NZ, 0xA0FF) }; return to(m, left - 15, a, x, y, n | f & !NZ, t);
}
