// Written by `cargo run -p units -- write` from the ROM and zelda-asm's labels; never edited. See `zcore::units`.
use super::*;

/// Chr_TransferCommonPatterns
pub(super) fn u8012(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8012); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8012 JSR $E625
    m.push(0x80); m.push(0x14);
    return bank7::ue625(m, left - 6, a, x, y, f);
}

pub(super) fn u8015(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x8015); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8015 LDA $2002
    let t; (left, t) = m.chip_read(left - 3, 0x2002);
    a = t; n = t;
    return u8018(m, left, a, x, y, n | f & !NZ);
}

/// Chr_TransferCommonPatterns@LoopBlock
pub(super) fn u8018(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 32 { return out(m, left, a, x, y, f, 0x8018); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8018 LDA $051D
    let t = m.w(0x51D);
    a = t; n = t;
    // 801B ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 801C TAX
    x = a; n = x;
    // 801D LDA $8000,X
    let t = m.p(x + 0x08000);
    a = t; n = t;
    // 8020 STA $00
    m.set_w(0x00, a);
    // 8022 LDA $8006,X
    let t = m.p(x + 0x08006); left -= (x + 0x06 >> 8) as i32;
    a = t; n = t;
    // 8025 STA $02
    m.set_w(0x02, a);
    // 8027 LDA $800C,X
    let t = m.p(x + 0x0800C); left -= (x + 0x0C >> 8) as i32;
    a = t; n = t;
    // 802A STA $2006
    left = m.chip_write(left - 29, 0x2006, a);
    return u802d(m, left, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u802d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x802D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 802D INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 802E LDA $8000,X
    let t = m.p(x + 0x08000);
    a = t; n = t;
    // 8031 STA $01
    m.set_w(0x01, a);
    // 8033 LDA $8006,X
    let t = m.p(x + 0x08006); left -= (x + 0x06 >> 8) as i32;
    a = t; n = t;
    // 8036 STA $03
    m.set_w(0x03, a);
    // 8038 LDA $800C,X
    let t = m.p(x + 0x0800C); left -= (x + 0x0C >> 8) as i32;
    a = t; n = t;
    // 803B JSR $804F
    m.push(0x80); m.push(0x3D);
    return u804f(m, left - 26, a, x, y, n | f & !NZ);
}

pub(super) fn u803e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x803E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 803E LDA $051D
    let t = m.w(0x51D);
    a = t; n = t;
    // 8041 CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8043 BNE $8018
    if n & 0xFF != 0 { return u8018(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8045 LDA #$5A
    let t = 0x5A;
    a = t; n = t;
    // 8047 STA $F5
    m.set_w(0xF5, a);
    // 8049 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 804B STA $051D
    m.set_w(0x51D, a);
    // 804E RTS
    let Some(t) = m.pull_return() else { return out(m, left - 19, a, x, y, n | c << 16 | f & V, 0x804E) }; return to(m, left - 25, a, x, y, n | c << 16 | f & V, t);
}

/// Chr_TransferPatternBlock_Bank2
pub(super) fn u804f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x804F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 804F STA $2006
    left = m.chip_write(left - 3, 0x2006, a);
    return u8052(m, left, a, x, y, f);
}

pub(super) fn u8052(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x8052); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8052 LDY #$00
    let t = 0x00;
    y = t; n = t;
    return u8054(m, left - 2, a, x, y, n | f & !NZ);
}

/// Chr_TransferPatternBlock_Bank2@Loop
pub(super) fn u8054(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8054); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8054 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0x8054) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 8056 STA $2007
    left = m.chip_write(left - 8, 0x2007, a);
    return u8059(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u8059(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 58 { return out(m, left, a, x, y, f, 0x8059); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8059 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 805B CLC
    c = 0;
    // 805C ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 805E STA $00
    m.set_w(0x00, a);
    // 8060 LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // 8062 ADC #$00
    let t = 0x00;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8064 STA $01
    m.set_w(0x01, a);
    // 8066 LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // 8068 SEC
    c = 1;
    // 8069 SBC #$01
    let t = 0x01;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 806B STA $03
    m.set_w(0x03, a);
    // 806D LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 806F SBC #$00
    let t = 0x00;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8071 STA $02
    m.set_w(0x02, a);
    // 8073 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 8075 BNE $8054
    if n & 0xFF != 0 { return u8054(m, left - 42, a, x, y, n | c << 16 | v); }
    // 8077 LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // 8079 BNE $8054
    if n & 0xFF != 0 { return u8054(m, left - 47, a, x, y, n | c << 16 | v); }
    // 807B INC $051D
    let i = 0x51D; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 807E RTS
    let Some(t) = m.pull_return() else { return out(m, left - 52, a, x, y, n | c << 16 | v, 0x807E) }; return to(m, left - 58, a, x, y, n | c << 16 | v, t);
}

/// Mode0Demo_Init
pub(super) fn u9000(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9000); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9000 JSR $E625
    m.push(0x90); m.push(0x02);
    return bank7::ue625(m, left - 6, a, x, y, f);
}

pub(super) fn u9003(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x9003); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9003 LDA $042C
    let t = m.w(0x42C);
    a = t; n = t;
    // 9006 BNE $9014
    if n & 0xFF != 0 { return u9014(m, left - 7, a, x, y, n | f & !NZ); }
    // 9008 LDA $042D
    let t = m.w(0x42D);
    a = t; n = t;
    // 900B JSR $E5E2
    m.push(0x90); m.push(0x0D);
    return bank7::ue5e2(m, left - 16, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Init_Phase1
pub(super) fn u9014(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9014); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9014 LDA $042D
    let t = m.w(0x42D);
    a = t; n = t;
    // 9017 JSR $E5E2
    m.push(0x90); m.push(0x19);
    return bank7::ue5e2(m, left - 10, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Update
pub(super) fn u9020(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x9020); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9020 LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // 9022 BNE $9030
    if n & 0xFF != 0 { return u9030(m, left - 6, a, x, y, n | f & !NZ); }
    // 9024 LDA $0528
    let t = m.w(0x528);
    a = t; n = t;
    // 9027 BNE $9030
    if n & 0xFF != 0 { return u9030(m, left - 12, a, x, y, n | f & !NZ); }
    // 9029 JSR $90CF
    m.push(0x90); m.push(0x2B);
    return u90cf(m, left - 17, a, x, y, n | f & !NZ);
}

pub(super) fn u902c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x902C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 902C LDA $11
    let t = m.w(0x11);
    a = t; n = t;
    // 902E BEQ $905C
    if n & 0xFF == 0 { return u905c(m, left - 6, a, x, y, n | f & !NZ); }
    return u9030(m, left - 5, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Update@HandleSubmodes
pub(super) fn u9030(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x9030); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9030 LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // 9032 JSR $E5E2
    m.push(0x90); m.push(0x34);
    return bank7::ue5e2(m, left - 9, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Update_Sub0
pub(super) fn u903b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x903B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 903B LDA $F8
    let t = m.w(0xF8);
    a = t; n = t;
    // 903D AND #$10
    let t = 0x10;
    a &= t; n = a;
    // 903F BEQ $905C
    if n & 0xFF == 0 { return u905c(m, left - 8, a, x, y, n | f & !NZ); }
    // 9041 STA $F6
    m.set_w(0xF6, a);
    // 9043 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9045 STA $0600
    m.set_w(0x600, a);
    // 9048 JSR $6EE9
    m.push(0x90); m.push(0x4A);
    return to(m, left - 22, a, x, y, n | f & !NZ, 0x6EE9);
}

pub(super) fn u904b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x904B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 904B LDA #$5A
    let t = 0x5A;
    a = t; n = t;
    // 904D STA $0528
    m.set_w(0x528, a);
    // 9050 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9052 JSR $E625
    m.push(0x90); m.push(0x54);
    return bank7::ue625(m, left - 17, a, x, y, n | f & !NZ);
}

pub(super) fn u9055(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9055); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9055 JSR $E5F7
    m.push(0x90); m.push(0x57);
    return bank7::ue5f7(m, left - 6, a, x, y, f);
}

pub(super) fn u9058(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x9058); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9058 LDA #$12
    let t = 0x12;
    a = t; n = t;
    // 905A STA $14
    m.set_w(0x14, a);
    return u905c(m, left - 5, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Return
pub(super) fn u905c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x905C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 905C RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x905C) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode0Demo_Update_Sub2
pub(super) fn u905d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x905D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 905D JSR $E625
    m.push(0x90); m.push(0x5F);
    return bank7::ue625(m, left - 6, a, x, y, f);
}

pub(super) fn u9060(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x9060); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9060 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9062 STA $16
    m.set_w(0x16, a);
    // 9064 JSR $6DF1
    m.push(0x90); m.push(0x66);
    return to(m, left - 11, a, x, y, n | f & !NZ, 0x6DF1);
}

pub(super) fn u9067(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x9067); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9067 LDY #$02
    let t = 0x02;
    y = t; n = t;
    return u9069(m, left - 2, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Update_Sub2@LoopFormatSlot
pub(super) fn u9069(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x9069); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9069 LDA ($06),Y
    let p = m.pointer(0x06); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0x9069) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 906B STA $0633,Y
    m.set_w(y + 0x0633, a);
    // 906E BNE $9083
    if n & 0xFF != 0 { return u9083(m, left - 13, a, x, y, n | f & !NZ); }
    // 9070 TYA
    a = y; n = a;
    // 9071 PHA
    m.push(a);
    // 9072 STY $16
    m.set_w(0x16, y);
    // 9074 JSR $6DF1
    m.push(0x90); m.push(0x76);
    return to(m, left - 26, a, x, y, n | f & !NZ, 0x6DF1);
}

pub(super) fn u9077(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9077); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9077 JSR $A35D
    m.push(0x90); m.push(0x79);
    return ua35d(m, left - 6, a, x, y, f);
}

pub(super) fn u907a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x907A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 907A LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 907C STA $16
    m.set_w(0x16, a);
    // 907E JSR $6DF1
    m.push(0x90); m.push(0x80);
    return to(m, left - 11, a, x, y, n | f & !NZ, 0x6DF1);
}

pub(super) fn u9081(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9081); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9081 PLA
    a = m.pull(); n = a;
    // 9082 TAY
    y = a; n = y;
    return u9083(m, left - 6, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Update_Sub2@NextFormatSlot
pub(super) fn u9083(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0x9083); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9083 LDA ($0A),Y
    let p = m.pointer(0x0A); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0x9083) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 9085 STA $0630,Y
    m.set_w(y + 0x0630, a);
    // 9088 LDA ($0C),Y
    let p = m.pointer(0x0C); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 10, a, x, y, n | f & !NZ, 0x9088) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 908A STA $062D,Y
    m.set_w(y + 0x062D, a);
    // 908D DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 908E BPL $9069
    if n & N == 0 { return u9069(m, left - 25, a, x, y, n | f & !NZ); }
    // 9090 LDY #$18
    let t = 0x18;
    y = t; n = t;
    // 9092 LDX #$00
    let t = 0x00;
    x = t; n = t;
    return u9094(m, left - 28, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Update_Sub2@LoopHeart
pub(super) fn u9094(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0x9094); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9094 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0x9094) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 9096 PHA
    m.push(a);
    // 9097 TXA
    a = x; n = a;
    // 9098 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9099 BCS $90A7
    if c != 0 { return u90a7(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 909B PLA
    a = m.pull(); n = a;
    // 909C AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 909E STA $0C
    m.set_w(0x0C, a);
    // 90A0 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 90A1 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 90A2 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 90A3 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 90A4 ORA $0C
    let t = m.w(0x0C);
    a |= t; n = a;
    // 90A6 PHA
    m.push(a);
    return u90a7(m, left - 37, a, x, y, n | c << 16 | f & V);
}

/// Mode0Demo_Update_Sub2@StoreValue
pub(super) fn u90a7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 32 { return out(m, left, a, x, y, f, 0x90A7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 90A7 PLA
    a = m.pull(); n = a;
    // 90A8 STA $0650,X
    m.set_w(x + 0x0650, a);
    // 90AB INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 90AC INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 90AD CPX #$06
    let t = 0x06;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 90AF BEQ $90BC
    if n & 0xFF == 0 { return u90bc(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // 90B1 TXA
    a = x; n = a;
    // 90B2 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 90B3 BCS $9094
    if c != 0 { return u9094(m, left - 24, a, x, y, n | c << 16 | f & V); }
    // 90B5 TYA
    a = y; n = a;
    // 90B6 ADC #$26
    let t = 0x26;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 90B8 TAY
    y = a; n = y;
    // 90B9 JMP $9094
    return u9094(m, left - 32, a, x, y, n | c << 16 | v);
}

/// Mode0Demo_Update_Sub2@CopyNames
pub(super) fn u90bc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x90BC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 90BC LDY #$17
    let t = 0x17;
    y = t; n = t;
    return u90be(m, left - 2, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Update_Sub2@LoopNameByte
pub(super) fn u90be(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0x90BE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 90BE LDA ($04),Y
    let p = m.pointer(0x04); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0x90BE) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 90C0 STA $0638,Y
    m.set_w(y + 0x0638, a);
    // 90C3 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 90C4 BPL $90BE
    if n & N == 0 { return u90be(m, left - 15, a, x, y, n | f & !NZ); }
    // 90C6 INC $12
    let i = 0x12; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 90C8 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 90CA STA $11
    m.set_w(0x11, a);
    // 90CC STA $13
    m.set_w(0x13, a);
    // 90CE RTS
    let Some(t) = m.pull_return() else { return out(m, left - 27, a, x, y, n | f & !NZ, 0x90CE) }; return to(m, left - 33, a, x, y, n | f & !NZ, t);
}

/// Mode0Demo_Animate
pub(super) fn u90cf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x90CF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 90CF LDA $042C
    let t = m.w(0x42C);
    a = t; n = t;
    // 90D2 BNE $90DE
    if n & 0xFF != 0 { return u90de(m, left - 7, a, x, y, n | f & !NZ); }
    // 90D4 LDA $042D
    let t = m.w(0x42D);
    a = t; n = t;
    // 90D7 JSR $E5E2
    m.push(0x90); m.push(0xD9);
    return bank7::ue5e2(m, left - 16, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Animate_Phase1
pub(super) fn u90de(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x90DE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 90DE LDA $042D
    let t = m.w(0x42D);
    a = t; n = t;
    // 90E1 JSR $E5E2
    m.push(0x90); m.push(0xE3);
    return bank7::ue5e2(m, left - 10, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Init_ClearArtifacts
pub(super) fn u94e7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x94E7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 94E7 JSR $E46D
    m.push(0x94); m.push(0xE9);
    return bank7::ue46d(m, left - 6, a, x, y, f);
}

/// Mode0Demo_IncSubphase
pub(super) fn u94ea(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x94EA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 94EA INC $042D
    let i = 0x42D; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 94ED RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | f & !NZ, 0x94ED) }; return to(m, left - 12, a, x, y, n | f & !NZ, t);
}

/// Mode0Demo_Init_TransferTitlePalette
pub(super) fn u9512(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9512); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9512 LDX #$23
    let t = 0x23;
    x = t; n = t;
    // 9514 STX $0300
    m.set_w(0x300, x);
    // 9517 STX $0301
    m.set_w(0x301, x);
    return u951a(m, left - 10, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Init_TransferTitlePalette@CopyTitlePalette
pub(super) fn u951a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x951A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 951A LDA $94EE,X
    let t = m.p(x + 0x094EE); left -= (x + 0xEE >> 8) as i32;
    a = t; n = t;
    // 951D STA $0302,X
    m.set_w(x + 0x0302, a);
    // 9520 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 9521 BPL $951A
    if n & N == 0 { return u951a(m, left - 14, a, x, y, n | f & !NZ); }
    // 9523 LDX #$0A
    let t = 0x0A;
    x = t; n = t;
    // 9525 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9527 STA $042E
    m.set_w(0x42E, a);
    // 952A STA $042F
    m.set_w(0x42F, a);
    return u952d(m, left - 25, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Init_TransferTitlePalette@ClearVars
pub(super) fn u952d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x952D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 952D STA $0412,X
    m.set_w(x + 0x0412, a);
    // 9530 STA $041F,X
    m.set_w(x + 0x041F, a);
    // 9533 STA $0437,X
    m.set_w(x + 0x0437, a);
    // 9536 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 9537 BPL $952D
    if n & N == 0 { return u952d(m, left - 20, a, x, y, n | f & !NZ); }
    // 9539 LDX #$0A
    let t = 0x0A;
    x = t; n = t;
    return u953b(m, left - 21, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Init_TransferTitlePalette@DisableObjects
pub(super) fn u953b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x953B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 953B LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 953D STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // 953F DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 9540 BNE $953B
    if n & 0xFF != 0 { return u953b(m, left - 11, a, x, y, n | f & !NZ); }
    // 9542 JMP $94EA
    return u94ea(m, left - 13, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Init_PlayTitleSong
pub(super) fn u9545(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x9545); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9545 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 9547 STA $0600
    m.set_w(0x600, a);
    // 954A LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 954C JMP $95A2
    return u95a2(m, left - 11, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Init_TransferStoryPalette
pub(super) fn u9573(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9573); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9573 LDX #$23
    let t = 0x23;
    x = t; n = t;
    // 9575 STX $0300
    m.set_w(0x300, x);
    // 9578 STX $0301
    m.set_w(0x301, x);
    return u957b(m, left - 10, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Init_TransferStoryPalette@CopyStoryPalette
pub(super) fn u957b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x957B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 957B LDA $954F,X
    let t = m.p(x + 0x0954F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 957E STA $0302,X
    m.set_w(x + 0x0302, a);
    // 9581 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 9582 BPL $957B
    if n & N == 0 { return u957b(m, left - 14, a, x, y, n | f & !NZ); }
    // 9584 LDX #$0A
    let t = 0x0A;
    x = t; n = t;
    // 9586 LDA #$00
    let t = 0x00;
    a = t; n = t;
    return u9588(m, left - 17, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Init_TransferStoryPalette@ClearVars
pub(super) fn u9588(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x9588); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9588 STA $0412,X
    m.set_w(x + 0x0412, a);
    // 958B STA $041F,X
    m.set_w(x + 0x041F, a);
    // 958E STA $0437,X
    m.set_w(x + 0x0437, a);
    // 9591 STA $0444,X
    m.set_w(x + 0x0444, a);
    // 9594 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 9595 BPL $9588
    if n & N == 0 { return u9588(m, left - 25, a, x, y, n | f & !NZ); }
    // 9597 JMP $94EA
    return u94ea(m, left - 27, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Init_TransferStoryTiles
pub(super) fn u959a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x959A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 959A INC $5C
    let i = 0x5C; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 959C LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 959E STA $FC
    m.set_w(0xFC, a);
    // 95A0 LDA #$02
    let t = 0x02;
    a = t; n = t;
    return u95a2(m, left - 12, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Init_End
pub(super) fn u95a2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x95A2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 95A2 STA $14
    m.set_w(0x14, a);
    // 95A4 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 95A6 STA $042D
    m.set_w(0x42D, a);
    // 95A9 INC $11
    let i = 0x11; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 95AB RTS
    let Some(t) = m.pull_return() else { return out(m, left - 14, a, x, y, n | f & !NZ, 0x95AB) }; return to(m, left - 20, a, x, y, n | f & !NZ, t);
}

/// Mode0Demo_Animate_Phase0_Sub0
pub(super) fn u95ac(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x95AC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 95AC LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 95AE AND #$01
    let t = 0x01;
    a &= t; n = a;
    // 95B0 BEQ $95BD
    if n & 0xFF == 0 { return u95bd(m, left - 8, a, x, y, n | f & !NZ); }
    // 95B2 INC $041A
    let i = 0x41A; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 95B5 LDA $041A
    let t = m.w(0x41A);
    a = t; n = t;
    // 95B8 BNE $95BD
    if n & 0xFF != 0 { return u95bd(m, left - 20, a, x, y, n | f & !NZ); }
    // 95BA JMP $94EA
    return u94ea(m, left - 22, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Animate_Phase0_Sub0@SkipTimer
pub(super) fn u95bd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x95BD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 95BD JSR $986B
    m.push(0x95); m.push(0xBF);
    return u986b(m, left - 6, a, x, y, f);
}

pub(super) fn u95c0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x95C0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 95C0 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x95C0) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode0Demo_Animate_Phase1_Sub0
pub(super) fn u95c1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0x95C1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 95C1 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 95C3 AND #$01
    let t = 0x01;
    a &= t; n = a;
    // 95C5 BEQ $95D8
    if n & 0xFF == 0 { return u95d8(m, left - 8, a, x, y, n | f & !NZ); }
    // 95C7 INC $FC
    let i = 0xFC; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 95C9 LDA $FC
    let t = m.w(0xFC);
    a = t; n = t;
    // 95CB CMP #$F0
    let t = 0xF0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 95CD BNE $95D8
    if n & 0xFF != 0 { return u95d8(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // 95CF INC $0415
    let i = 0x415; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 95D2 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 95D4 STA $FC
    m.set_w(0xFC, a);
    // 95D6 INC $5C
    let i = 0x5C; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u95d8(m, left - 35, a, x, y, n | c << 16 | f & V);
}

/// Mode0Demo_Animate_Phase1_Sub0@CheckVScroll
pub(super) fn u95d8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x95D8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 95D8 LDA $FC
    let t = m.w(0xFC);
    a = t; n = t;
    // 95DA CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 95DC BNE $95EB
    if n & 0xFF != 0 { return u95eb(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 95DE LDA $0415
    let t = m.w(0x415);
    a = t; n = t;
    // 95E1 BEQ $95EB
    if n & 0xFF == 0 { return u95eb(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // 95E3 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 95E5 STA $0415
    m.set_w(0x415, a);
    // 95E8 INC $042D
    let i = 0x42D; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u95eb(m, left - 25, a, x, y, n | c << 16 | f & V);
}

/// Mode0Demo_Animate_Phase1_Sub0@Exit
pub(super) fn u95eb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x95EB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 95EB RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x95EB) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode0Demo_Animate_Phase1_Sub1
pub(super) fn u95ec(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x95EC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 95EC INC $041A
    let i = 0x41A; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 95EF LDA $041A
    let t = m.w(0x41A);
    a = t; n = t;
    // 95F2 BNE $95F7
    if n & 0xFF != 0 { return u95f7(m, left - 13, a, x, y, n | f & !NZ); }
    // 95F4 INC $042D
    let i = 0x42D; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u95f7(m, left - 18, a, x, y, n | f & !NZ);
}

pub(super) fn u95f7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0x95F7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 95F7 LDA #$29
    let t = 0x29;
    a = t; n = t;
    // 95F9 STA $041D
    m.set_w(0x41D, a);
    // 95FC LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 95FE STA $041C
    m.set_w(0x41C, a);
    // 9601 LDA #$2B
    let t = 0x2B;
    a = t; n = t;
    // 9603 STA $0418
    m.set_w(0x418, a);
    // 9606 LDA #$E0
    let t = 0xE0;
    a = t; n = t;
    // 9608 STA $0417
    m.set_w(0x417, a);
    // 960B RTS
    let Some(t) = m.pull_return() else { return out(m, left - 24, a, x, y, n | f & !NZ, 0x960B) }; return to(m, left - 30, a, x, y, n | f & !NZ, t);
}

/// Mode0Demo_Animate_Phase1_Sub2
pub(super) fn u960c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x960C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 960C JSR $E5F7
    m.push(0x96); m.push(0x0E);
    return bank7::ue5f7(m, left - 6, a, x, y, f);
}

pub(super) fn u960f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x960F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 960F JSR $972A
    m.push(0x96); m.push(0x11);
    return u972a(m, left - 6, a, x, y, f);
}

pub(super) fn u9612(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9612); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9612 JSR $979D
    m.push(0x96); m.push(0x14);
    return u979d(m, left - 6, a, x, y, f);
}

pub(super) fn u9615(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x9615); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9615 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 9617 AND #$01
    let t = 0x01;
    a &= t; n = a;
    // 9619 BEQ $963E
    if n & 0xFF == 0 { return u963e(m, left - 8, a, x, y, n | f & !NZ); }
    // 961B LDX #$0A
    let t = 0x0A;
    x = t; n = t;
    return u961d(m, left - 9, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Animate_Phase1_Sub2@DecObjYs
pub(super) fn u961d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x961D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 961D DEC $84,X
    let i = x + 0x84 & 0xFF; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 961F DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 9620 BNE $961D
    if n & 0xFF != 0 { return u961d(m, left - 11, a, x, y, n | f & !NZ); }
    // 9622 INC $041B
    let i = 0x41B; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9625 LDA $041B
    let t = m.w(0x41B);
    a = t; n = t;
    // 9628 BNE $962D
    if n & 0xFF != 0 { return u962d(m, left - 23, a, x, y, n | f & !NZ); }
    // 962A INC $0415
    let i = 0x415; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u962d(m, left - 28, a, x, y, n | f & !NZ);
}

pub(super) fn u962d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x962D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 962D LDA $0415
    let t = m.w(0x415);
    a = t; n = t;
    // 9630 CMP #$05
    let t = 0x05;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9632 BNE $963F
    if n & 0xFF != 0 { return u963f(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 9634 LDA $041B
    let t = m.w(0x41B);
    a = t; n = t;
    // 9637 CMP #$80
    let t = 0x80;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9639 BNE $963F
    if n & 0xFF != 0 { return u963f(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // 963B INC $042D
    let i = 0x42D; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u963e(m, left - 22, a, x, y, n | c << 16 | f & V);
}

/// Mode0Demo_Animate_Phase1_Sub2@Exit
pub(super) fn u963e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x963E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 963E RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x963E) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode0Demo_Animate_Phase1_Sub2@Scroll
pub(super) fn u963f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x963F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 963F INC $FC
    let i = 0xFC; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9641 LDA $FC
    let t = m.w(0xFC);
    a = t; n = t;
    // 9643 CMP #$F0
    let t = 0xF0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9645 BNE $964D
    if n & 0xFF != 0 { return u964d(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 9647 INC $5C
    let i = 0x5C; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9649 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 964B STA $FC
    m.set_w(0xFC, a);
    return u964d(m, left - 22, a, x, y, n | c << 16 | f & V);
}

/// Mode0Demo_Animate_Phase1_Sub2@CheckLine
pub(super) fn u964d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x964D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 964D LDA $041B
    let t = m.w(0x41B);
    a = t; n = t;
    // 9650 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // 9652 BNE $963E
    if n & 0xFF != 0 { return u963e(m, left - 9, a, x, y, n | f & !NZ); }
    // 9654 JSR $973A
    m.push(0x96); m.push(0x56);
    return u973a(m, left - 14, a, x, y, n | f & !NZ);
}

pub(super) fn u9657(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x9657); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9657 LDX #$20
    let t = 0x20;
    x = t; n = t;
    // 9659 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 965B STA $0305,X
    m.set_w(x + 0x0305, a);
    // 965E DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    return u965f(m, left - 11, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Animate_Phase1_Sub2@ClearLine
pub(super) fn u965f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 52 { return out(m, left, a, x, y, f, 0x965F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 965F LDA #$24
    let t = 0x24;
    a = t; n = t;
    // 9661 STA $0305,X
    m.set_w(x + 0x0305, a);
    // 9664 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 9665 BPL $965F
    if n & N == 0 { return u965f(m, left - 12, a, x, y, n | f & !NZ); }
    // 9667 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 9669 STA $0304
    m.set_w(0x304, a);
    // 966C LDA $041D
    let t = m.w(0x41D);
    a = t; n = t;
    // 966F STA $0302
    m.set_w(0x302, a);
    // 9672 LDA $041C
    let t = m.w(0x41C);
    a = t; n = t;
    // 9675 STA $0303
    m.set_w(0x303, a);
    // 9678 CLC
    c = 0;
    // 9679 ADC #$20
    let t = 0x20;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 967B STA $041C
    m.set_w(0x41C, a);
    // 967E BNE $9686
    if n & 0xFF != 0 { return u9686(m, left - 44, a, x, y, n | c << 16 | v); }
    // 9680 INC $041D
    let i = 0x41D; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9683 JMP $96A7
    return u96a7(m, left - 52, a, x, y, n | c << 16 | v);
}

/// Mode0Demo_Animate_Phase1_Sub2@CheckNTEnd
pub(super) fn u9686(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x9686); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9686 CMP #$C0
    let t = 0xC0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9688 BNE $96A7
    if n & 0xFF != 0 { return u96a7(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 968A LDA $041D
    let t = m.w(0x41D);
    a = t; n = t;
    // 968D CMP #$2B
    let t = 0x2B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 968F BNE $9699
    if n & 0xFF != 0 { return u9699(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 9691 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 9693 STA $041D
    m.set_w(0x41D, a);
    // 9696 JMP $96A2
    return u96a2(m, left - 21, a, x, y, n | c << 16 | f & V);
}

/// Mode0Demo_Animate_Phase1_Sub2@CheckNT0
pub(super) fn u9699(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9699); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9699 CMP #$23
    let t = 0x23;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 969B BNE $96A7
    if n & 0xFF != 0 { return u96a7(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 969D LDA #$28
    let t = 0x28;
    a = t; n = t;
    // 969F STA $041D
    m.set_w(0x41D, a);
    return u96a2(m, left - 10, a, x, y, n | c << 16 | f & V);
}

/// Mode0Demo_Animate_Phase1_Sub2@ResetVramLo
pub(super) fn u96a2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x96A2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 96A2 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 96A4 STA $041C
    m.set_w(0x41C, a);
    return u96a7(m, left - 6, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Animate_Phase1_Sub2@CheckText
pub(super) fn u96a7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 47 { return out(m, left, a, x, y, f, 0x96A7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 96A7 LDX $0419
    let t = m.w(0x419);
    x = t; n = t;
    // 96AA LDA $915E,X
    let t = m.p(x + 0x0915E); left -= (x + 0x5E >> 8) as i32;
    a = t; n = t;
    // 96AD AND #$80
    let t = 0x80;
    a &= t; n = a;
    // 96AF BEQ $96D6
    if n & 0xFF == 0 { return u96d6(m, left - 13, a, x, y, n | f & !NZ); }
    // 96B1 LDA $042E
    let t = m.w(0x42E);
    a = t; n = t;
    // 96B4 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 96B5 TAX
    x = a; n = x;
    // 96B6 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 96B8 LDA $94AD,X
    let t = m.p(x + 0x094AD); left -= (x + 0xAD >> 8) as i32;
    a = t; n = t;
    // 96BB STA $00
    m.set_w(0x00, a);
    // 96BD LDA $94AE,X
    let t = m.p(x + 0x094AE); left -= (x + 0xAE >> 8) as i32;
    a = t; n = t;
    // 96C0 STA $01
    m.set_w(0x01, a);
    // 96C2 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 36, a, x, y, n | c << 16 | f & V, 0x96C2) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 96C4 TAX
    x = a; n = x;
    return u96c5(m, left - 43, a, x, y, n | c << 16 | f & V);
}

/// Mode0Demo_Animate_Phase1_Sub2@CopyLine
pub(super) fn u96c5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x96C5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 96C5 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 96C6 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 2, a, x, y, n | f & !NZ, 0x96C6) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 96C8 CMP #$FF
    let t = 0xFF;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 96CA BEQ $96D3
    if n & 0xFF == 0 { return u96d3(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 96CC STA $0305,X
    m.set_w(x + 0x0305, a);
    // 96CF INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 96D0 JMP $96C5
    return u96c5(m, left - 21, a, x, y, n | c << 16 | f & V);
}

/// Mode0Demo_Animate_Phase1_Sub2@EndLine
pub(super) fn u96d3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x96D3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 96D3 INC $042E
    let i = 0x42E; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u96d6(m, left - 6, a, x, y, n | f & !NZ);
}

/// Mode0Demo_Animate_Phase1_Sub2@ProcessAttrs
pub(super) fn u96d6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x96D6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 96D6 JSR $96DD
    m.push(0x96); m.push(0xD8);
    return u96dd(m, left - 6, a, x, y, f);
}

pub(super) fn u96d9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x96D9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 96D9 INC $0419
    let i = 0x419; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 96DC RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | f & !NZ, 0x96DC) }; return to(m, left - 12, a, x, y, n | f & !NZ, t);
}

/// Demo_QueueLineAttrs
pub(super) fn u96dd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 84 { return out(m, left, a, x, y, f, 0x96DD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 96DD LDX $0419
    let t = m.w(0x419);
    x = t; n = t;
    // 96E0 LDA $915E,X
    let t = m.p(x + 0x0915E); left -= (x + 0x5E >> 8) as i32;
    a = t; n = t;
    // 96E3 AND #$40
    let t = 0x40;
    a &= t; n = a;
    // 96E5 BEQ $9729
    if n & 0xFF == 0 { return u9729(m, left - 14, a, x, y, n | f & !NZ); }
    // 96E7 LDA $0418
    let t = m.w(0x418);
    a = t; n = t;
    // 96EA STA $0325
    m.set_w(0x325, a);
    // 96ED LDA $0417
    let t = m.w(0x417);
    a = t; n = t;
    // 96F0 STA $0326
    m.set_w(0x326, a);
    // 96F3 LDA #$48
    let t = 0x48;
    a = t; n = t;
    // 96F5 STA $0327
    m.set_w(0x327, a);
    // 96F8 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 96FA STA $0328
    m.set_w(0x328, a);
    // 96FD LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 96FF STA $0329
    m.set_w(0x329, a);
    // 9702 INC $0416
    let i = 0x416; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9705 LDA $0417
    let t = m.w(0x417);
    a = t; n = t;
    // 9708 CLC
    c = 0;
    // 9709 ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 970B STA $0417
    m.set_w(0x417, a);
    // 970E BNE $9729
    if n & 0xFF != 0 { return u9729(m, left - 67, a, x, y, n | c << 16 | v); }
    // 9710 LDA $0418
    let t = m.w(0x418);
    a = t; n = t;
    // 9713 CMP #$23
    let t = 0x23;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9715 BNE $971F
    if n & 0xFF != 0 { return u971f(m, left - 75, a, x, y, n | c << 16 | v); }
    // 9717 LDA #$2B
    let t = 0x2B;
    a = t; n = t;
    // 9719 STA $0418
    m.set_w(0x418, a);
    // 971C JMP $9724
    return u9724(m, left - 83, a, x, y, n | c << 16 | v);
}

/// Demo_QueueLineAttrs@SetNT0
pub(super) fn u971f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x971F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 971F LDA #$23
    let t = 0x23;
    a = t; n = t;
    // 9721 STA $0418
    m.set_w(0x418, a);
    return u9724(m, left - 6, a, x, y, n | f & !NZ);
}

/// Demo_QueueLineAttrs@SetVramLo
pub(super) fn u9724(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9724); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9724 LDA #$C0
    let t = 0xC0;
    a = t; n = t;
    // 9726 STA $0417
    m.set_w(0x417, a);
    return u9729(m, left - 6, a, x, y, n | f & !NZ);
}

/// Demo_QueueLineAttrs@Exit
pub(super) fn u9729(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9729); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9729 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9729) }; return to(m, left - 6, a, x, y, f, t);
}

/// Demo_FreeScrolledOffObjects
pub(super) fn u972a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x972A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 972A LDX #$0A
    let t = 0x0A;
    x = t; n = t;
    return u972c(m, left - 2, a, x, y, n | f & !NZ);
}

/// Demo_FreeScrolledOffObjects@Loop
pub(super) fn u972c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x972C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 972C LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 972E CMP #$F0
    let t = 0xF0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9730 BNE $9736
    if n & 0xFF != 0 { return u9736(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 9732 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 9734 STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    return u9736(m, left - 14, a, x, y, n | c << 16 | f & V);
}

/// Demo_FreeScrolledOffObjects@Next
pub(super) fn u9736(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9736); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9736 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 9737 BNE $972C
    if n & 0xFF != 0 { return u972c(m, left - 5, a, x, y, n | f & !NZ); }
    // 9739 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, n | f & !NZ, 0x9739) }; return to(m, left - 10, a, x, y, n | f & !NZ, t);
}

/// Demo_SpawnLineItems
pub(super) fn u973a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x973A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 973A LDY $0419
    let t = m.w(0x419);
    y = t; n = t;
    // 973D LDA $915E,Y
    let t = m.p(y + 0x0915E); left -= (y + 0x5E >> 8) as i32;
    a = t; n = t;
    // 9740 AND #$20
    let t = 0x20;
    a &= t; n = a;
    // 9742 BNE $9745
    if n & 0xFF != 0 { return u9745(m, left - 13, a, x, y, n | f & !NZ); }
    // 9744 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 12, a, x, y, n | f & !NZ, 0x9744) }; return to(m, left - 18, a, x, y, n | f & !NZ, t);
}

/// Demo_SpawnLineItems@MakeObject
pub(super) fn u9745(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x9745); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9745 LDX #$0A
    let t = 0x0A;
    x = t; n = t;
    return u9747(m, left - 2, a, x, y, n | f & !NZ);
}

/// Demo_SpawnLineItems@FindDisabled
pub(super) fn u9747(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x9747); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9747 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 9749 BNE $974F
    if n & 0xFF != 0 { return u974f(m, left - 7, a, x, y, n | f & !NZ); }
    // 974B DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 974C JMP $9747
    return u9747(m, left - 11, a, x, y, n | f & !NZ);
}

/// Demo_SpawnLineItems@SetUpObject
pub(super) fn u974f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 100 { return out(m, left, a, x, y, f, 0x974F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 974F LDY $042F
    let t = m.w(0x42F);
    y = t; n = t;
    // 9752 LDA $9240,Y
    let t = m.p(y + 0x09240); left -= (y + 0x40 >> 8) as i32;
    a = t; n = t;
    // 9755 STA $0444,X
    m.set_w(x + 0x0444, a);
    // 9758 LDA #$EF
    let t = 0xEF;
    a = t; n = t;
    // 975A STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 975C LDA $9268
    let t = m.p(0x09268);
    a = t; n = t;
    // 975F STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 9761 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9763 STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // 9765 LDA $0444,X
    let t = m.w(x + 0x0444); left -= (x + 0x44 >> 8) as i32;
    a = t; n = t;
    // 9768 CMP #$30
    let t = 0x30;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 976A BCS $9796
    if c != 0 { return u9796(m, left - 42, a, x, y, n | c << 16 | f & V); }
    // 976C DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 976D LDA $9256,Y
    let t = m.p(y + 0x09256); left -= (y + 0x56 >> 8) as i32;
    a = t; n = t;
    // 9770 STA $0444,X
    m.set_w(x + 0x0444, a);
    // 9773 LDA #$EF
    let t = 0xEF;
    a = t; n = t;
    // 9775 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 9777 LDA $9269
    let t = m.p(0x09269);
    a = t; n = t;
    // 977A STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 977C LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 977E STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // 9780 LDA $9240,Y
    let t = m.p(y + 0x09240); left -= (y + 0x40 >> 8) as i32;
    a = t; n = t;
    // 9783 CMP #$1B
    let t = 0x1B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9785 BNE $9792
    if n & 0xFF != 0 { return u9792(m, left - 81, a, x, y, n | c << 16 | f & V); }
    // 9787 LDA #$78
    let t = 0x78;
    a = t; n = t;
    // 9789 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 978B STA $71,X
    m.set_w(x + 0x71 & 0xFF, a);
    // 978D LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 978F STA $0430
    m.set_w(0x430, a);
    return u9792(m, left - 96, a, x, y, n | c << 16 | f & V);
}

/// Demo_SpawnLineItems@IncRow
pub(super) fn u9792(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x9792); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9792 INC $042F
    let i = 0x42F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9795 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | f & !NZ, 0x9795) }; return to(m, left - 12, a, x, y, n | f & !NZ, t);
}

/// Demo_SpawnLineItems@CenterLink
pub(super) fn u9796(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x9796); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9796 LDA #$68
    let t = 0x68;
    a = t; n = t;
    // 9798 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 979A JMP $9792
    return u9792(m, left - 9, a, x, y, n | f & !NZ);
}

/// Demo_AnimateObjects
pub(super) fn u979d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x979D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 979D LDX #$0A
    let t = 0x0A;
    x = t; n = t;
    return u979f(m, left - 2, a, x, y, n | f & !NZ);
}

/// Demo_AnimateObjects@LoopObject
pub(super) fn u979f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x979F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 979F LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 97A1 BNE $97C1
    if n & 0xFF != 0 { return u97c1(m, left - 7, a, x, y, n | f & !NZ); }
    // 97A3 TXA
    a = x; n = a;
    // 97A4 PHA
    m.push(a);
    // 97A5 LDA $0444,X
    let t = m.w(x + 0x0444); left -= (x + 0x44 >> 8) as i32;
    a = t; n = t;
    // 97A8 CMP #$23
    let t = 0x23;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 97AA BNE $97B2
    if n & 0xFF != 0 { return u97b2(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // 97AC JSR $97D8
    m.push(0x97); m.push(0xAE);
    return u97d8(m, left - 25, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u97af(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x97AF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 97AF JMP $97BF
    return u97bf(m, left - 3, a, x, y, f);
}

/// Demo_AnimateObjects@AnimateNormal
pub(super) fn u97b2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x97B2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 97B2 CMP #$30
    let t = 0x30;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 97B4 BCS $97BC
    if c != 0 { return u97bc(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 97B6 JSR $E70E
    m.push(0x97); m.push(0xB8);
    return bank7::ue70e(m, left - 10, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u97b9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x97B9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 97B9 JMP $97BF
    return u97bf(m, left - 3, a, x, y, f);
}

/// Demo_AnimateObjects@AnimateFinal
pub(super) fn u97bc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x97BC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 97BC JSR $97EA
    m.push(0x97); m.push(0xBE);
    return u97ea(m, left - 6, a, x, y, f);
}

/// Demo_AnimateObjects@PopAndNextObject
pub(super) fn u97bf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x97BF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 97BF PLA
    a = m.pull(); n = a;
    // 97C0 TAX
    x = a; n = x;
    return u97c1(m, left - 6, a, x, y, n | f & !NZ);
}

/// Demo_AnimateObjects@NextObject
pub(super) fn u97c1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x97C1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 97C1 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 97C2 BNE $979F
    if n & 0xFF != 0 { return u979f(m, left - 5, a, x, y, n | f & !NZ); }
    // 97C4 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, n | f & !NZ, 0x97C4) }; return to(m, left - 10, a, x, y, n | f & !NZ, t);
}

/// Unused_DemoDecSpriteYs
pub(super) fn u97c5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x97C5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 97C5 LDX #$04
    let t = 0x04;
    x = t; n = t;
    // 97C7 CMP #$14
    let t = 0x14;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 97C9 BNE $97CD
    if n & 0xFF != 0 { return u97cd(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // 97CB LDX #$0C
    let t = 0x0C;
    x = t; n = t;
    return u97cd(m, left - 8, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u97cd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x97CD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 97CD DEC $0250,X
    let i = x + 0x0250; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 97D0 TAX
    x = a; n = x;
    // 97D1 SEC
    c = 1;
    // 97D2 SBC #$04
    let t = 0x04;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 97D4 TAX
    x = a; n = x;
    // 97D5 BPL $97CD
    if n & N == 0 { return u97cd(m, left - 18, a, x, y, n | c << 16 | v); }
    // 97D7 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 17, a, x, y, n | c << 16 | v, 0x97D7) }; return to(m, left - 23, a, x, y, n | c << 16 | v, t);
}

/// Demo_DrawFairy
pub(super) fn u97d8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x97D8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 97D8 JSR $FA93
    m.push(0x97); m.push(0xDA);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn u97db(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x97DB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 97DB JSR $7986
    m.push(0x97); m.push(0xDD);
    return to(m, left - 6, a, x, y, f, 0x7986);
}

pub(super) fn u97de(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x97DE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 97DE ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 97DF AND $15
    let t = m.w(0x15);
    a &= t; n = a;
    // 97E1 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 97E2 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 97E3 STA $0C
    m.set_w(0x0C, a);
    // 97E5 LDY #$14
    let t = 0x14;
    y = t; n = t;
    // 97E7 JMP $7915
    return to(m, left - 17, a, x, y, n | c << 16 | f & V, 0x7915);
}

/// Demo_DrawStoryFinalItem
pub(super) fn u97ea(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 48 { return out(m, left, a, x, y, f, 0x97EA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 97EA LDA $0444,X
    let t = m.w(x + 0x0444); left -= (x + 0x44 >> 8) as i32;
    a = t; n = t;
    // 97ED AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 97EF ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 97F0 STA $00
    m.set_w(0x00, a);
    // 97F2 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 97F3 CLC
    c = 0;
    // 97F4 ADC $00
    let t = m.w(0x00);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 97F6 TAY
    y = a; n = y;
    // 97F7 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 97F9 STA $00
    m.set_w(0x00, a);
    // 97FB LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 97FD STA $01
    m.set_w(0x01, a);
    // 97FF LDA #$05
    let t = 0x05;
    a = t; n = t;
    // 9801 STA $02
    m.set_w(0x02, a);
    // 9803 TYA
    a = y; n = a;
    // 9804 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 9805 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 9806 TAX
    x = a; n = x;
    return u9807(m, left - 47, a, x, y, n | c << 16 | v);
}

/// Demo_DrawStoryFinalItem@LoopSprite
pub(super) fn u9807(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 46 { return out(m, left, a, x, y, f, 0x9807); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9807 LDA $926A,Y
    let t = m.p(y + 0x0926A); left -= (y + 0x6A >> 8) as i32;
    a = t; n = t;
    // 980A BEQ $9823
    if n & 0xFF == 0 { return u9823(m, left - 7, a, x, y, n | f & !NZ); }
    // 980C STA $0201,X
    m.set_w(x + 0x0201, a);
    // 980F LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 9811 STA $0200,X
    m.set_w(x + 0x0200, a);
    // 9814 LDA $9282,Y
    let t = m.p(y + 0x09282); left -= (y + 0x82 >> 8) as i32;
    a = t; n = t;
    // 9817 STA $0202,X
    m.set_w(x + 0x0202, a);
    // 981A LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // 981C STA $0203,X
    m.set_w(x + 0x0203, a);
    // 981F INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 9820 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 9821 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 9822 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    return u9823(m, left - 44, a, x, y, n | f & !NZ);
}

/// Demo_DrawStoryFinalItem@SkipSprite
pub(super) fn u9823(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x9823); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9823 LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // 9825 CLC
    c = 0;
    // 9826 ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9828 STA $01
    m.set_w(0x01, a);
    // 982A INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 982B DEC $02
    let i = 0x02; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 982D BPL $9807
    if n & N == 0 { return u9807(m, left - 20, a, x, y, n | c << 16 | v); }
    // 982F RTS
    let Some(t) = m.pull_return() else { return out(m, left - 19, a, x, y, n | c << 16 | v, 0x982F) }; return to(m, left - 25, a, x, y, n | c << 16 | v, t);
}

/// Mode0Demo_Animate_Phase1_Sub3
pub(super) fn u9830(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x9830); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9830 INC $041A
    let i = 0x41A; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9833 LDA $041A
    let t = m.w(0x41A);
    a = t; n = t;
    // 9836 BNE $9854
    if n & 0xFF != 0 { return u9854(m, left - 13, a, x, y, n | f & !NZ); }
    // 9838 INC $042D
    let i = 0x42D; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 983B RTS
    let Some(t) = m.pull_return() else { return out(m, left - 18, a, x, y, n | f & !NZ, 0x983B) }; return to(m, left - 24, a, x, y, n | f & !NZ, t);
}

/// Mode0Demo_Animate_Phase1_Sub4
pub(super) fn u983c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 37 { return out(m, left, a, x, y, f, 0x983C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 983C INC $041A
    let i = 0x41A; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 983F LDA $041A
    let t = m.w(0x41A);
    a = t; n = t;
    // 9842 CMP #$39
    let t = 0x39;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9844 BNE $9854
    if n & 0xFF != 0 { return u9854(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 9846 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9848 STA $11
    m.set_w(0x11, a);
    // 984A STA $041A
    m.set_w(0x41A, a);
    // 984D STA $042C
    m.set_w(0x42C, a);
    // 9850 STA $042D
    m.set_w(0x42D, a);
    // 9853 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 31, a, x, y, n | c << 16 | f & V, 0x9853) }; return to(m, left - 37, a, x, y, n | c << 16 | f & V, t);
}

/// Mode0Demo_Animate_Phase1_DrawObjects
pub(super) fn u9854(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9854); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9854 JSR $E5F7
    m.push(0x98); m.push(0x56);
    return bank7::ue5f7(m, left - 6, a, x, y, f);
}

pub(super) fn u9857(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9857); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9857 JSR $979D
    m.push(0x98); m.push(0x59);
    return u979d(m, left - 6, a, x, y, f);
}

pub(super) fn u985a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x985A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 985A RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x985A) }; return to(m, left - 6, a, x, y, f, t);
}

/// Title_AnimateSpritesAndGlow
pub(super) fn u986b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x986B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 986B LDY #$70
    let t = 0x70;
    y = t; n = t;
    return u986d(m, left - 2, a, x, y, n | f & !NZ);
}

/// Title_AnimateSpritesAndGlow@CopySprites
pub(super) fn u986d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x986D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 986D LDA $90ED,Y
    let t = m.p(y + 0x090ED); left -= (y + 0xED >> 8) as i32;
    a = t; n = t;
    // 9870 STA $01FF,Y
    m.set_w(y + 0x01FF, a);
    // 9873 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 9874 BNE $986D
    if n & 0xFF != 0 { return u986d(m, left - 14, a, x, y, n | f & !NZ); }
    // 9876 JSR $98C3
    m.push(0x98); m.push(0x78);
    return u98c3(m, left - 19, a, x, y, n | f & !NZ);
}

pub(super) fn u9879(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9879); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9879 LDA $0412
    let t = m.w(0x412);
    a = t; n = t;
    // 987C BNE $98AB
    if n & 0xFF != 0 { return u98ab(m, left - 7, a, x, y, n | f & !NZ); }
    // 987E LDY #$07
    let t = 0x07;
    y = t; n = t;
    return u9880(m, left - 8, a, x, y, n | f & !NZ);
}

/// Title_AnimateSpritesAndGlow@CopyTriforcePalette
pub(super) fn u9880(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 59 { return out(m, left, a, x, y, f, 0x9880); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9880 LDA $985B,Y
    let t = m.p(y + 0x0985B); left -= (y + 0x5B >> 8) as i32;
    a = t; n = t;
    // 9883 STA $0302,Y
    m.set_w(y + 0x0302, a);
    // 9886 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 9887 BPL $9880
    if n & N == 0 { return u9880(m, left - 14, a, x, y, n | f & !NZ); }
    // 9889 LDY $0413
    let t = m.w(0x413);
    y = t; n = t;
    // 988C LDA $9863,Y
    let t = m.p(y + 0x09863); left -= (y + 0x63 >> 8) as i32;
    a = t; n = t;
    // 988F STA $0307
    m.set_w(0x307, a);
    // 9892 LDA #$06
    let t = 0x06;
    a = t; n = t;
    // 9894 STA $0412
    m.set_w(0x412, a);
    // 9897 INC $0413
    let i = 0x413; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 989A LDA $0413
    let t = m.w(0x413);
    a = t; n = t;
    // 989D CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 989F BNE $98AB
    if n & 0xFF != 0 { return u98ab(m, left - 46, a, x, y, n | c << 16 | f & V); }
    // 98A1 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 98A3 STA $0412
    m.set_w(0x412, a);
    // 98A6 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 98A8 STA $0413
    m.set_w(0x413, a);
    return u98ab(m, left - 57, a, x, y, n | c << 16 | f & V);
}

/// Title_AnimateSpritesAndGlow@DecGlowTimer
pub(super) fn u98ab(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x98AB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98AB DEC $0412
    let i = 0x412; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 98AE RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | f & !NZ, 0x98AE) }; return to(m, left - 12, a, x, y, n | f & !NZ, t);
}

/// Title_UpdateWaterfall
pub(super) fn u98c3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 48 { return out(m, left, a, x, y, f, 0x98C3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98C3 LDA $041F
    let t = m.w(0x41F);
    a = t; n = t;
    // 98C6 BNE $98E9
    if n & 0xFF != 0 { return u98e9(m, left - 7, a, x, y, n | f & !NZ); }
    // 98C8 LDA #$B6
    let t = 0xB6;
    a = t; n = t;
    // 98CA STA $0420
    m.set_w(0x420, a);
    // 98CD LDA #$C8
    let t = 0xC8;
    a = t; n = t;
    // 98CF STA $0421
    m.set_w(0x421, a);
    // 98D2 LDA #$D8
    let t = 0xD8;
    a = t; n = t;
    // 98D4 STA $0422
    m.set_w(0x422, a);
    // 98D7 LDA #$C0
    let t = 0xC0;
    a = t; n = t;
    // 98D9 STA $0423
    m.set_w(0x423, a);
    // 98DC LDA #$D0
    let t = 0xD0;
    a = t; n = t;
    // 98DE STA $0424
    m.set_w(0x424, a);
    // 98E1 LDA #$DD
    let t = 0xDD;
    a = t; n = t;
    // 98E3 STA $0425
    m.set_w(0x425, a);
    // 98E6 INC $041F
    let i = 0x41F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u98e9(m, left - 48, a, x, y, n | f & !NZ);
}

/// Title_UpdateWaterfall@UpdateSprites
pub(super) fn u98e9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x98E9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98E9 LDX #$02
    let t = 0x02;
    x = t; n = t;
    return u98eb(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn u98eb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x98EB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98EB JSR $98F5
    m.push(0x98); m.push(0xED);
    return u98f5(m, left - 6, a, x, y, f);
}

pub(super) fn u98ee(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x98EE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98EE DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 98EF BPL $98EB
    if n & N == 0 { return u98eb(m, left - 5, a, x, y, n | f & !NZ); }
    // 98F1 JSR $9943
    m.push(0x98); m.push(0xF3);
    return u9943(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn u98f4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x98F4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98F4 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x98F4) }; return to(m, left - 6, a, x, y, f, t);
}

/// Title_DrawWaterfallWave
pub(super) fn u98f5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0x98F5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98F5 INC $0420,X
    let i = x + 0x0420; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 98F8 INC $0420,X
    let i = x + 0x0420; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 98FB LDA $0420,X
    let t = m.w(x + 0x0420); left -= (x + 0x20 >> 8) as i32;
    a = t; n = t;
    // 98FE CMP #$E3
    let t = 0xE3;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9900 BCC $9907
    if c == 0 { return u9907(m, left - 23, a, x, y, n | c << 16 | f & V); }
    // 9902 LDA #$B2
    let t = 0xB2;
    a = t; n = t;
    // 9904 STA $0420,X
    m.set_w(x + 0x0420, a);
    return u9907(m, left - 29, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9907(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x9907); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9907 STA $05
    m.set_w(0x05, a);
    // 9909 TAY
    y = a; n = y;
    // 990A LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 990C CPY #$C2
    let t = 0xC2;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 990E BCS $9917
    if c != 0 { return u9917(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 9910 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9911 CPY #$B9
    let t = 0xB9;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 9913 BCS $9917
    if c != 0 { return u9917(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // 9915 LDA #$00
    let t = 0x00;
    a = t; n = t;
    return u9917(m, left - 19, a, x, y, n | c << 16 | f & V);
}

/// Title_DrawWaterfallWave@SetOffset
pub(super) fn u9917(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x9917); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9917 STA $00
    m.set_w(0x00, a);
    // 9919 STX $02
    m.set_w(0x02, x);
    // 991B LDY $98BB,X
    let t = m.p(x + 0x098BB); left -= (x + 0xBB >> 8) as i32;
    y = t; n = t;
    // 991E LDX #$03
    let t = 0x03;
    x = t; n = t;
    return u9920(m, left - 12, a, x, y, n | f & !NZ);
}

/// Title_DrawWaterfallWave@LoopSprite
pub(super) fn u9920(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 61 { return out(m, left, a, x, y, f, 0x9920); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9920 LDA $98AF,X
    let t = m.p(x + 0x098AF); left -= (x + 0xAF >> 8) as i32;
    a = t; n = t;
    // 9923 CLC
    c = 0;
    // 9924 ADC $00
    let t = m.w(0x00);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9926 STA $0201,Y
    m.set_w(y + 0x0201, a);
    // 9929 LDA $98B7,X
    let t = m.p(x + 0x098B7); left -= (x + 0xB7 >> 8) as i32;
    a = t; n = t;
    // 992C STA $0203,Y
    m.set_w(y + 0x0203, a);
    // 992F LDA $05
    let t = m.w(0x05);
    a = t; n = t;
    // 9931 STA $0200,Y
    m.set_w(y + 0x0200, a);
    // 9934 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9936 STA $0202,Y
    m.set_w(y + 0x0202, a);
    // 9939 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 993A INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 993B INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 993C INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 993D DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 993E BPL $9920
    if n & N == 0 { return u9920(m, left - 51, a, x, y, n | c << 16 | v); }
    // 9940 LDX $02
    let t = m.w(0x02);
    x = t; n = t;
    // 9942 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 53, a, x, y, n | c << 16 | v, 0x9942) }; return to(m, left - 59, a, x, y, n | c << 16 | v, t);
}

/// Title_DrawWaterfallCrest
pub(super) fn u9943(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x9943); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9943 LDX #$03
    let t = 0x03;
    x = t; n = t;
    // 9945 LDY #$F0
    let t = 0xF0;
    y = t; n = t;
    return u9947(m, left - 4, a, x, y, n | f & !NZ);
}

/// Title_DrawWaterfallCrest@LoopSprite
pub(super) fn u9947(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 57 { return out(m, left, a, x, y, f, 0x9947); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9947 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 9949 AND #$08
    let t = 0x08;
    a &= t; n = a;
    // 994B ADC $98B3,X
    let t = m.p(x + 0x098B3); left -= (x + 0xB3 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 994E STA $0201,Y
    m.set_w(y + 0x0201, a);
    // 9951 LDA #$A8
    let t = 0xA8;
    a = t; n = t;
    // 9953 STA $0200,Y
    m.set_w(y + 0x0200, a);
    // 9956 LDA $98B7,X
    let t = m.p(x + 0x098B7); left -= (x + 0xB7 >> 8) as i32;
    a = t; n = t;
    // 9959 STA $0203,Y
    m.set_w(y + 0x0203, a);
    // 995C LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 995E STA $0202,Y
    m.set_w(y + 0x0202, a);
    // 9961 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 9962 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 9963 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 9964 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 9965 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 9966 BPL $9947
    if n & N == 0 { return u9947(m, left - 50, a, x, y, n | c << 16 | v); }
    // 9968 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 49, a, x, y, n | c << 16 | v, 0x9968) }; return to(m, left - 55, a, x, y, n | c << 16 | v, t);
}

/// Mode0Demo_Animate_Phase0_Sub1
pub(super) fn u9b79(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 75 { return out(m, left, a, x, y, f, 0x9B79); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B79 LDA $0438
    let t = m.w(0x438);
    a = t; n = t;
    // 9B7C BNE $9BD0
    if n & 0xFF != 0 { return u9bd0(m, left - 7, a, x, y, n | f & !NZ); }
    // 9B7E LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9B80 STA $01
    m.set_w(0x01, a);
    // 9B82 LDA $0437
    let t = m.w(0x437);
    a = t; n = t;
    // 9B85 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 9B86 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 9B87 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 9B88 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 9B89 ROL $01
    let i = 0x01; let t = m.w(i); let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; m.set_w(i, t); n = t;
    // 9B8B ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 9B8C ROL $01
    let i = 0x01; let t = m.w(i); let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; m.set_w(i, t); n = t;
    // 9B8E ADC #$69
    let t = 0x69;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9B90 STA $00
    m.set_w(0x00, a);
    // 9B92 LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // 9B94 ADC #$99
    let t = 0x99;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9B96 STA $01
    m.set_w(0x01, a);
    // 9B98 LDA #$3F
    let t = 0x3F;
    a = t; n = t;
    // 9B9A STA $0302
    m.set_w(0x302, a);
    // 9B9D LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9B9F STA $0303
    m.set_w(0x303, a);
    // 9BA2 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 9BA4 STA $0304
    m.set_w(0x304, a);
    // 9BA7 LDY #$1F
    let t = 0x1F;
    y = t; n = t;
    // 9BA9 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 9BAB STA $0306,Y
    m.set_w(y + 0x0306, a);
    return u9bae(m, left - 75, a, x, y, n | c << 16 | v);
}

/// Mode0Demo_Animate_Phase0_Sub1@CopyPalette
pub(super) fn u9bae(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 53 { return out(m, left, a, x, y, f, 0x9BAE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BAE LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0x9BAE) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 9BB0 STA $0305,Y
    m.set_w(y + 0x0305, a);
    // 9BB3 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 9BB4 BPL $9BAE
    if n & N == 0 { return u9bae(m, left - 15, a, x, y, n | f & !NZ); }
    // 9BB6 INC $0437
    let i = 0x437; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9BB9 LDY $0437
    let t = m.w(0x437);
    y = t; n = t;
    // 9BBC LDA $9B68,Y
    let t = m.p(y + 0x09B68); left -= (y + 0x68 >> 8) as i32;
    a = t; n = t;
    // 9BBF STA $0438
    m.set_w(0x438, a);
    // 9BC2 CPY #$0E
    let t = 0x0E;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 9BC4 BCC $9BD0
    if c == 0 { return u9bd0(m, left - 37, a, x, y, n | c << 16 | f & V); }
    // 9BC6 INC $042C
    let i = 0x42C; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9BC9 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9BCB STA $042D
    m.set_w(0x42D, a);
    // 9BCE STA $11
    m.set_w(0x11, a);
    return u9bd0(m, left - 51, a, x, y, n | c << 16 | f & V);
}

/// Mode0Demo_Animate_Phase0_Sub1@UpdateAnimation
pub(super) fn u9bd0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x9BD0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BD0 DEC $0438
    let i = 0x438; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 9BD3 JSR $98C3
    m.push(0x9B); m.push(0xD5);
    return u98c3(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u9bd6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9BD6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BD6 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9BD6) }; return to(m, left - 6, a, x, y, f, t);
}

/// Save_FetchFileBAddressSet
pub(super) fn u9d2a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x9D2A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D2A LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 9D2C LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    return u9d2e(m, left - 5, a, x, y, n | f & !NZ);
}

/// Save_FetchFileBAddressSet@AddE
pub(super) fn u9d2e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x9D2E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D2E CLC
    c = 0;
    // 9D2F ADC #$0E
    let t = 0x0E;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9D31 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 9D32 BPL $9D2E
    if n & N == 0 { return u9d2e(m, left - 9, a, x, y, n | c << 16 | v); }
    // 9D34 TAY
    y = a; n = y;
    // 9D35 LDX #$0D
    let t = 0x0D;
    x = t; n = t;
    return u9d37(m, left - 12, a, x, y, n | c << 16 | v);
}

/// Save_FetchFileBAddressSet@CopyAddresses
pub(super) fn u9d37(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x9D37); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D37 LDA $9D00,Y
    let t = m.p(y + 0x09D00);
    a = t; n = t;
    // 9D3A STA $C0,X
    m.set_w(x + 0xC0 & 0xFF, a);
    // 9D3C DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 9D3D DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 9D3E BPL $9D37
    if n & N == 0 { return u9d37(m, left - 15, a, x, y, n | f & !NZ); }
    // 9D40 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 14, a, x, y, n | f & !NZ, 0x9D40) }; return to(m, left - 20, a, x, y, n | f & !NZ, t);
}

/// ModeERegister_Init_Full
pub(super) fn u9e11(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x9E11); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E11 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9E13 STA $16
    m.set_w(0x16, a);
    // 9E15 JSR $9FDE
    m.push(0x9E); m.push(0x17);
    return u9fde(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn u9e18(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9E18); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E18 JSR $E625
    m.push(0x9E); m.push(0x1A);
    return bank7::ue625(m, left - 6, a, x, y, f);
}

pub(super) fn u9e1b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x9E1B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E1B LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // 9E1D BNE $9E5A
    if n & 0xFF != 0 { return u9e5a(m, left - 6, a, x, y, n | f & !NZ); }
    // 9E1F JSR $E46D
    m.push(0x9E); m.push(0x21);
    return bank7::ue46d(m, left - 11, a, x, y, n | f & !NZ);
}

/// ModeERegister_Init_Full@FormatSlotsB
pub(super) fn u9e22(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9E22); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E22 JSR $9D2A
    m.push(0x9E); m.push(0x24);
    return u9d2a(m, left - 6, a, x, y, f);
}

pub(super) fn u9e25(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9E25); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E25 JSR $A437
    m.push(0x9E); m.push(0x27);
    return ua437(m, left - 6, a, x, y, f);
}

pub(super) fn u9e28(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x9E28); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E28 INC $16
    let i = 0x16; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9E2A LDA $16
    let t = m.w(0x16);
    a = t; n = t;
    // 9E2C CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9E2E BNE $9E22
    if n & 0xFF != 0 { return u9e22(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 9E30 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9E32 STA $16
    m.set_w(0x16, a);
    // 9E34 LDX #$1C
    let t = 0x1C;
    x = t; n = t;
    return u9e36(m, left - 19, a, x, y, n | c << 16 | f & V);
}

/// ModeERegister_Init_Full@CopyTiles
pub(super) fn u9e36(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x9E36); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E36 LDA $9D41,X
    let t = m.p(x + 0x09D41); left -= (x + 0x41 >> 8) as i32;
    a = t; n = t;
    // 9E39 STA $0302,X
    m.set_w(x + 0x0302, a);
    // 9E3C DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 9E3D BPL $9E36
    if n & N == 0 { return u9e36(m, left - 14, a, x, y, n | f & !NZ); }
    // 9E3F LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // 9E41 CMP #$0E
    let t = 0x0E;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9E43 BNE $9E52
    if n & 0xFF != 0 { return u9e52(m, left - 21, a, x, y, n | c << 16 | f & V); }
    // 9E45 LDY #$00
    let t = 0x00;
    y = t; n = t;
    return u9e47(m, left - 22, a, x, y, n | c << 16 | f & V);
}

/// ModeERegister_Init_Full@OverwriteTitle
pub(super) fn u9e47(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x9E47); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E47 LDA $9D5E,Y
    let t = m.p(y + 0x09D5E); left -= (y + 0x5E >> 8) as i32;
    a = t; n = t;
    // 9E4A STA $0309,Y
    m.set_w(y + 0x0309, a);
    // 9E4D INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 9E4E CPY #$12
    let t = 0x12;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 9E50 BNE $9E47
    if n & 0xFF != 0 { return u9e47(m, left - 16, a, x, y, n | c << 16 | f & V); }
    return u9e52(m, left - 15, a, x, y, n | c << 16 | f & V);
}

/// ModeERegister_Init_Full@SetBufLen
pub(super) fn u9e52(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x9E52); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E52 LDA #$1D
    let t = 0x1D;
    a = t; n = t;
    return u9e54(m, left - 2, a, x, y, n | f & !NZ);
}

/// ModeERegister_Init_Full@SetTransferBufLenAndIncSubmode
pub(super) fn u9e54(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x9E54); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E54 STA $0301
    m.set_w(0x301, a);
    // 9E57 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9E59 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 9, a, x, y, n | f & !NZ, 0x9E59) }; return to(m, left - 15, a, x, y, n | f & !NZ, t);
}

/// ModeERegister_Init_Full@CheckSub1
pub(super) fn u9e5a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9E5A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E5A CMP #$01
    let t = 0x01;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9E5C BNE $9E99
    if n & 0xFF != 0 { return u9e99(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 9E5E LDX #$33
    let t = 0x33;
    x = t; n = t;
    return u9e60(m, left - 6, a, x, y, n | c << 16 | f & V);
}

/// ModeERegister_Init_Full@CopySlotTemplates
pub(super) fn u9e60(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x9E60); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E60 LDA $9D7B,X
    let t = m.p(x + 0x09D7B); left -= (x + 0x7B >> 8) as i32;
    a = t; n = t;
    // 9E63 STA $0302,X
    m.set_w(x + 0x0302, a);
    // 9E66 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 9E67 BPL $9E60
    if n & N == 0 { return u9e60(m, left - 14, a, x, y, n | f & !NZ); }
    // 9E69 LDX #$00
    let t = 0x00;
    x = t; n = t;
    // 9E6B LDY #$00
    let t = 0x00;
    y = t; n = t;
    return u9e6d(m, left - 17, a, x, y, n | f & !NZ);
}

/// ModeERegister_Init_Full@OverwriteName
pub(super) fn u9e6d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 39 { return out(m, left, a, x, y, f, 0x9E6D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E6D LDA $0638,Y
    let t = m.w(y + 0x0638); left -= (y + 0x38 >> 8) as i32;
    a = t; n = t;
    // 9E70 STA $0305,X
    m.set_w(x + 0x0305, a);
    // 9E73 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 9E74 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 9E75 TYA
    a = y; n = a;
    // 9E76 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // 9E78 BNE $9E6D
    if n & 0xFF != 0 { return u9e6d(m, left - 20, a, x, y, n | f & !NZ); }
    // 9E7A INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 9E7B INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 9E7C INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 9E7D CPX #$21
    let t = 0x21;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 9E7F BNE $9E6D
    if n & 0xFF != 0 { return u9e6d(m, left - 30, a, x, y, n | c << 16 | f & V); }
    // 9E81 LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // 9E83 CMP #$0E
    let t = 0x0E;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9E85 BNE $9E95
    if n & 0xFF != 0 { return u9e95(m, left - 37, a, x, y, n | c << 16 | f & V); }
    // 9E87 LDY #$00
    let t = 0x00;
    y = t; n = t;
    return u9e89(m, left - 38, a, x, y, n | c << 16 | f & V);
}

/// ModeERegister_Init_Full@OverwriteEndOption
pub(super) fn u9e89(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x9E89); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E89 LDA $9D70,Y
    let t = m.p(y + 0x09D70); left -= (y + 0x70 >> 8) as i32;
    a = t; n = t;
    // 9E8C STA $0305,X
    m.set_w(x + 0x0305, a);
    // 9E8F INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 9E90 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 9E91 CPY #$0B
    let t = 0x0B;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 9E93 BNE $9E89
    if n & 0xFF != 0 { return u9e89(m, left - 18, a, x, y, n | c << 16 | f & V); }
    return u9e95(m, left - 17, a, x, y, n | c << 16 | f & V);
}

/// ModeERegister_Init_Full@SkipOverwriteEndOption
pub(super) fn u9e95(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x9E95); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E95 LDA #$34
    let t = 0x34;
    a = t; n = t;
    // 9E97 BNE $9E54
    if n & 0xFF != 0 { return u9e54(m, left - 5, a, x, y, n | f & !NZ); }
    return u9e99(m, left - 4, a, x, y, n | f & !NZ);
}

/// ModeERegister_Init_Full@CheckSub2
pub(super) fn u9e99(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9E99); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E99 CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9E9B BNE $9EA4
    if n & 0xFF != 0 { return u9ea4(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 9E9D LDA #$16
    let t = 0x16;
    a = t; n = t;
    return u9e9f(m, left - 6, a, x, y, n | c << 16 | f & V);
}

/// ModeERegister_Init_Full@SelectMenuBuf
pub(super) fn u9e9f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x9E9F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E9F STA $14
    m.set_w(0x14, a);
    // 9EA1 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9EA3 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 8, a, x, y, n | f & !NZ, 0x9EA3) }; return to(m, left - 14, a, x, y, n | f & !NZ, t);
}

/// ModeERegister_Init_Full@CheckSub3
pub(super) fn u9ea4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x9EA4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9EA4 CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9EA6 BNE $9EB9
    if n & 0xFF != 0 { return u9eb9(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 9EA8 LDA #$15
    let t = 0x15;
    a = t; n = t;
    // 9EAA LDY $12
    let t = m.w(0x12);
    y = t; n = t;
    // 9EAC CPY #$0F
    let t = 0x0F;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 9EAE BNE $9EB2
    if n & 0xFF != 0 { return u9eb2(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // 9EB0 LDA #$30
    let t = 0x30;
    a = t; n = t;
    return u9eb2(m, left - 15, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9eb2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x9EB2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9EB2 STA $6810
    m.set_s(0x0810, a);
    // 9EB5 LDA #$12
    let t = 0x12;
    a = t; n = t;
    // 9EB7 BNE $9E9F
    if n & 0xFF != 0 { return u9e9f(m, left - 9, a, x, y, n | f & !NZ); }
    return u9eb9(m, left - 8, a, x, y, n | f & !NZ);
}

/// ModeERegister_Init_Full@Sub4
pub(super) fn u9eb9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x9EB9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9EB9 LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // 9EBB CMP #$0F
    let t = 0x0F;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9EBD BEQ $9ED0
    if n & 0xFF == 0 { return u9ed0(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 9EBF LDX #$03
    let t = 0x03;
    x = t; n = t;
    // 9EC1 LDY #$FF
    let t = 0xFF;
    y = t; n = t;
    // 9EC3 STY $16
    m.set_w(0x16, y);
    return u9ec5(m, left - 14, a, x, y, n | c << 16 | f & V);
}

/// ModeERegister_Init_Full@FindInactiveSlot
pub(super) fn u9ec5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x9EC5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9EC5 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 9EC6 INC $16
    let i = 0x16; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9EC8 LDA $0633,Y
    let t = m.w(y + 0x0633); left -= (y + 0x33 >> 8) as i32;
    a = t; n = t;
    // 9ECB BEQ $9ED0
    if n & 0xFF == 0 { return u9ed0(m, left - 14, a, x, y, n | f & !NZ); }
    // 9ECD DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 9ECE BPL $9EC5
    if n & N == 0 { return u9ec5(m, left - 18, a, x, y, n | f & !NZ); }
    return u9ed0(m, left - 17, a, x, y, n | f & !NZ);
}

/// ModeERegister_Init_Full@FoundInactiveSlot
pub(super) fn u9ed0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9ED0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9ED0 JSR $A18E
    m.push(0x9E); m.push(0xD2);
    return ua18e(m, left - 6, a, x, y, f);
}

pub(super) fn u9ed3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x9ED3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9ED3 LDA $16
    let t = m.w(0x16);
    a = t; n = t;
    // 9ED5 CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9ED7 BNE $9EDE
    if n & 0xFF != 0 { return u9ede(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 9ED9 LDA #$F8
    let t = 0xF8;
    a = t; n = t;
    // 9EDB STA $0208
    m.set_w(0x208, a);
    return u9ede(m, left - 13, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9ede(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x9EDE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9EDE LDA #$50
    let t = 0x50;
    a = t; n = t;
    // 9EE0 STA $00
    m.set_w(0x00, a);
    // 9EE2 LDA #$30
    let t = 0x30;
    a = t; n = t;
    // 9EE4 STA $01
    m.set_w(0x01, a);
    // 9EE6 INC $11
    let i = 0x11; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9EE8 JMP $A638
    return ua638(m, left - 18, a, x, y, n | f & !NZ);
}

/// ModeERegister_Update
pub(super) fn u9ef0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x9EF0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9EF0 LDA $F8
    let t = m.w(0xF8);
    a = t; n = t;
    // 9EF2 AND #$10
    let t = 0x10;
    a &= t; n = a;
    // 9EF4 BEQ $9EFC
    if n & 0xFF == 0 { return u9efc(m, left - 8, a, x, y, n | f & !NZ); }
    // 9EF6 LDA $16
    let t = m.w(0x16);
    a = t; n = t;
    // 9EF8 CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9EFA BEQ $9EFF
    if n & 0xFF == 0 { return u9eff(m, left - 15, a, x, y, n | c << 16 | f & V); }
    return u9efc(m, left - 14, a, x, y, n | c << 16 | f & V);
}

/// ModeERegister_Update@GoIdle
pub(super) fn u9efc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x9EFC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9EFC JMP $9FB0
    return u9fb0(m, left - 3, a, x, y, f);
}

/// ModeERegister_Update@ChoseEnd
pub(super) fn u9eff(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x9EFF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9EFF LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9F01 STA $0607
    m.set_w(0x607, a);
    // 9F04 STA $0425
    m.set_w(0x425, a);
    // 9F07 STA $0423
    m.set_w(0x423, a);
    // 9F0A STA $16
    m.set_w(0x16, a);
    // 9F0C TAX
    x = a; n = x;
    return u9f0d(m, left - 19, a, x, y, n | f & !NZ);
}

/// ModeERegister_Update@LoopSaveSlot
pub(super) fn u9f0d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 45 { return out(m, left, a, x, y, f, 0x9F0D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F0D LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // 9F0F LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 9F11 STA $652A,Y
    m.set_s(y + 0x052A, a);
    // 9F14 TYA
    a = y; n = a;
    // 9F15 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 9F16 TAY
    y = a; n = y;
    // 9F17 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9F19 STA $0426
    m.set_w(0x426, a);
    // 9F1C STA $6D9C,Y
    if !m.write_at(y + 0x6D9C & 0xFFFF, a) { return out(m, left - 22, a, x, y, n | c << 16 | f & V, 0x9F1C) }
    // 9F1F INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 9F20 STA $6D9C,Y
    if !m.write_at(y + 0x6D9C & 0xFFFF, a) { return out(m, left - 29, a, x, y, n | c << 16 | f & V, 0x9F20) }
    // 9F23 TXA
    a = x; n = a;
    // 9F24 PHA
    m.push(a);
    // 9F25 JSR $9D2A
    m.push(0x9F); m.push(0x27);
    return u9d2a(m, left - 45, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9f28(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9F28); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F28 PLA
    a = m.pull(); n = a;
    // 9F29 TAX
    x = a; n = x;
    return u9f2a(m, left - 6, a, x, y, n | f & !NZ);
}

/// ModeERegister_Update@CopyName
pub(super) fn u9f2a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 75 { return out(m, left, a, x, y, f, 0x9F2A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F2A LDY $0423
    let t = m.w(0x423);
    y = t; n = t;
    // 9F2D LDA $0638,Y
    let t = m.w(y + 0x0638); left -= (y + 0x38 >> 8) as i32;
    a = t; n = t;
    // 9F30 LDY $0425
    let t = m.w(0x425);
    y = t; n = t;
    // 9F33 STA ($C4),Y
    if !m.write_at(m.pointer(0xC4) + y & 0xFFFF, a) { return out(m, left - 12, a, x, y, n | f & !NZ, 0x9F33) }
    // 9F35 CMP #$24
    let t = 0x24;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9F37 BEQ $9F79
    if n & 0xFF == 0 { return u9f79(m, left - 23, a, x, y, n | c << 16 | f & V); }
    // 9F39 LDA $0633,X
    let t = m.w(x + 0x0633); left -= (x + 0x33 >> 8) as i32;
    a = t; n = t;
    // 9F3C BNE $9F79
    if n & 0xFF != 0 { return u9f79(m, left - 29, a, x, y, n | c << 16 | f & V); }
    // 9F3E LDY #$18
    let t = 0x18;
    y = t; n = t;
    // 9F40 LDA #$22
    let t = 0x22;
    a = t; n = t;
    // 9F42 STA ($C0),Y
    if !m.write_at(m.pointer(0xC0) + y & 0xFFFF, a) { return out(m, left - 32, a, x, y, n | c << 16 | f & V, 0x9F42) }
    // 9F44 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 9F45 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 9F47 STA ($C0),Y
    if !m.write_at(m.pointer(0xC0) + y & 0xFFFF, a) { return out(m, left - 42, a, x, y, n | c << 16 | f & V, 0x9F47) }
    // 9F49 LDY #$25
    let t = 0x25;
    y = t; n = t;
    // 9F4B LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 9F4D STA ($C0),Y
    if !m.write_at(m.pointer(0xC0) + y & 0xFFFF, a) { return out(m, left - 52, a, x, y, n | c << 16 | f & V, 0x9F4D) }
    // 9F4F TXA
    a = x; n = a;
    // 9F50 PHA
    m.push(a);
    // 9F51 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 9F52 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 9F53 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 9F54 TAY
    y = a; n = y;
    // 9F55 LDX #$00
    let t = 0x00;
    x = t; n = t;
    return u9f57(m, left - 73, a, x, y, n | c << 16 | f & V);
}

/// ModeERegister_Update@CompareToZelda
pub(super) fn u9f57(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 39 { return out(m, left, a, x, y, f, 0x9F57); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F57 LDA $0638,Y
    let t = m.w(y + 0x0638); left -= (y + 0x38 >> 8) as i32;
    a = t; n = t;
    // 9F5A CMP $9EEB,X
    let t = m.p(x + 0x09EEB); left -= (x + 0xEB >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9F5D BNE $9F6E
    if n & 0xFF != 0 { return u9f6e(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 9F5F INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 9F60 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 9F61 CPX #$05
    let t = 0x05;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 9F63 BCC $9F57
    if c == 0 { return u9f57(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // 9F65 PLA
    a = m.pull(); n = a;
    // 9F66 PHA
    m.push(a);
    // 9F67 TAX
    x = a; n = x;
    // 9F68 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 9F6A LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 9F6C STA ($CC),Y
    if !m.write_at(m.pointer(0xCC) + y & 0xFFFF, a) { return out(m, left - 31, a, x, y, n | c << 16 | f & V, 0x9F6C) }
    return u9f6e(m, left - 37, a, x, y, n | c << 16 | f & V);
}

/// ModeERegister_Update@FlagBReady
pub(super) fn u9f6e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x9F6E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F6E PLA
    a = m.pull(); n = a;
    // 9F6F TAX
    x = a; n = x;
    // 9F70 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 9F72 STA $0426
    m.set_w(0x426, a);
    // 9F75 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 9F77 STA ($C6),Y
    if !m.write_at(m.pointer(0xC6) + y & 0xFFFF, a) { return out(m, left - 14, a, x, y, n | f & !NZ, 0x9F77) }
    return u9f79(m, left - 20, a, x, y, n | f & !NZ);
}

/// ModeERegister_Update@NextChar
pub(super) fn u9f79(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 40 { return out(m, left, a, x, y, f, 0x9F79); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F79 INC $0423
    let i = 0x423; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9F7C INC $0425
    let i = 0x425; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9F7F LDA $0425
    let t = m.w(0x425);
    a = t; n = t;
    // 9F82 CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9F84 BNE $9F2A
    if n & 0xFF != 0 { return u9f2a(m, left - 21, a, x, y, n | c << 16 | f & V); }
    // 9F86 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 9F87 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9F89 STA $0425
    m.set_w(0x425, a);
    // 9F8C LDA $0426
    let t = m.w(0x426);
    a = t; n = t;
    // 9F8F BEQ $9F94
    if n & 0xFF == 0 { return u9f94(m, left - 35, a, x, y, n | c << 16 | f & V); }
    // 9F91 JSR $A3C8
    m.push(0x9F); m.push(0x93);
    return ua3c8(m, left - 40, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9f94(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x9F94); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F94 INC $16
    let i = 0x16; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9F96 LDA $16
    let t = m.w(0x16);
    a = t; n = t;
    // 9F98 CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9F9A BEQ $9F9F
    if n & 0xFF == 0 { return u9f9f(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 9F9C JMP $9F0D
    return u9f0d(m, left - 15, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9f9f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x9F9F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F9F LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9FA1 STA $0426
    m.set_w(0x426, a);
    // 9FA4 STA $16
    m.set_w(0x16, a);
    // 9FA6 JSR $9FDE
    m.push(0x9F); m.push(0xA8);
    return u9fde(m, left - 15, a, x, y, n | f & !NZ);
}

pub(super) fn u9fa9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9FA9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9FA9 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 9FAB STA $11
    m.set_w(0x11, a);
    // 9FAD JMP $A803
    return ua803(m, left - 8, a, x, y, n | f & !NZ);
}

/// ModeERegister_Update@Idle
pub(super) fn u9fb0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x9FB0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9FB0 LDA $16
    let t = m.w(0x16);
    a = t; n = t;
    // 9FB2 CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9FB4 BEQ $9FB9
    if n & 0xFF == 0 { return u9fb9(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 9FB6 JSR $A011
    m.push(0x9F); m.push(0xB8);
    return ua011(m, left - 13, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9fb9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9FB9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9FB9 JSR $A204
    m.push(0x9F); m.push(0xBB);
    return ua204(m, left - 6, a, x, y, f);
}

pub(super) fn u9fbc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9FBC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9FBC JSR $A1C3
    m.push(0x9F); m.push(0xBE);
    return ua1c3(m, left - 6, a, x, y, f);
}

pub(super) fn u9fbf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9FBF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9FBF JSR $A1DD
    m.push(0x9F); m.push(0xC1);
    return ua1dd(m, left - 6, a, x, y, f);
}

pub(super) fn u9fc2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x9FC2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9FC2 JMP $A10B
    return ua10b(m, left - 3, a, x, y, f);
}

/// ModeFEliminate_Update
pub(super) fn u9fc5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9FC5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9FC5 LDA $F8
    let t = m.w(0xF8);
    a = t; n = t;
    // 9FC7 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9FC9 BEQ $9FCE
    if n & 0xFF == 0 { return u9fce(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 9FCB JMP $A204
    return ua204(m, left - 10, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9fce(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x9FCE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9FCE LDA $16
    let t = m.w(0x16);
    a = t; n = t;
    // 9FD0 CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9FD2 BNE $9FE8
    if n & 0xFF != 0 { return u9fe8(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 9FD4 LDA #$0E
    let t = 0x0E;
    a = t; n = t;
    // 9FD6 STA $12
    m.set_w(0x12, a);
    // 9FD8 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9FDA STA $11
    m.set_w(0x11, a);
    // 9FDC STA $13
    m.set_w(0x13, a);
    return u9fde(m, left - 20, a, x, y, n | c << 16 | f & V);
}

/// ModeERegister_ResetNameInput
pub(super) fn u9fde(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x9FDE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9FDE STA $041F
    m.set_w(0x41F, a);
    // 9FE1 STA $0420
    m.set_w(0x420, a);
    // 9FE4 STA $0421
    m.set_w(0x421, a);
    // 9FE7 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 12, a, x, y, f, 0x9FE7) }; return to(m, left - 18, a, x, y, f, t);
}

/// ModeFEliminate_DeleteSlot
pub(super) fn u9fe8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x9FE8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9FE8 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 9FEA STA $0601
    m.set_w(0x601, a);
    // 9FED LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // 9FEF LDX $9E08,Y
    let t = m.p(y + 0x09E08); left -= (y + 0x08 >> 8) as i32;
    x = t; n = t;
    // 9FF2 LDY #$04
    let t = 0x04;
    y = t; n = t;
    return u9ff4(m, left - 15, a, x, y, n | f & !NZ);
}

/// ModeFEliminate_DeleteSlot@CopyBlankBuf
pub(super) fn u9ff4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x9FF4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9FF4 LDA $9DE8,X
    let t = m.p(x + 0x09DE8); left -= (x + 0xE8 >> 8) as i32;
    a = t; n = t;
    // 9FF7 STA $0302,Y
    m.set_w(y + 0x0302, a);
    // 9FFA DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 9FFB DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 9FFC BPL $9FF4
    if n & N == 0 { return u9ff4(m, left - 16, a, x, y, n | f & !NZ); }
    // 9FFE JSR $6DF1
    m.push(0xA0); m.push(0x00);
    return to(m, left - 21, a, x, y, n | f & !NZ, 0x6DF1);
}

pub(super) fn ua001(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA001); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A001 JSR $A35D
    m.push(0xA0); m.push(0x03);
    return ua35d(m, left - 6, a, x, y, f);
}

pub(super) fn ua004(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA004); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A004 JSR $A80C
    m.push(0xA0); m.push(0x06);
    return ua80c(m, left - 6, a, x, y, f);
}

pub(super) fn ua007(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xA007); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A007 LDY #$07
    let t = 0x07;
    y = t; n = t;
    return ua009(m, left - 2, a, x, y, n | f & !NZ);
}

/// ModeFEliminate_DeleteSlot@ClearName
pub(super) fn ua009(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xA009); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A009 LDA #$24
    let t = 0x24;
    a = t; n = t;
    // A00B STA ($0C),Y
    if !m.write_at(m.pointer(0x0C) + y & 0xFFFF, a) { return out(m, left - 2, a, x, y, n | f & !NZ, 0xA00B) }
    // A00D DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A00E BPL $A009
    if n & N == 0 { return ua009(m, left - 13, a, x, y, n | f & !NZ); }
    // A010 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 12, a, x, y, n | f & !NZ, 0xA010) }; return to(m, left - 18, a, x, y, n | f & !NZ, t);
}

/// ModeERegister_HandleDirections
pub(super) fn ua011(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA011); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A011 LDA $FA
    let t = m.w(0xFA);
    a = t; n = t;
    // A013 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // A015 BNE $A021
    if n & 0xFF != 0 { return ua021(m, left - 8, a, x, y, n | f & !NZ); }
    return ua017(m, left - 7, a, x, y, n | f & !NZ);
}

/// ModeERegister_ResetButtonRepeat
pub(super) fn ua017(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xA017); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A017 STA $0426
    m.set_w(0x426, a);
    // A01A STA $0428
    m.set_w(0x428, a);
    // A01D STA $0429
    m.set_w(0x429, a);
    // A020 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 12, a, x, y, f, 0xA020) }; return to(m, left - 18, a, x, y, f, t);
}

/// ModeERegister_MoveCharBoardCursor
pub(super) fn ua021(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xA021); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A021 TAY
    y = a; n = y;
    // A022 LDA $0426
    let t = m.w(0x426);
    a = t; n = t;
    // A025 BNE $A02D
    if n & 0xFF != 0 { return ua02d(m, left - 9, a, x, y, n | f & !NZ); }
    // A027 STY $0427
    m.set_w(0x427, y);
    // A02A INC $0426
    let i = 0x426; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua02d(m, left - 18, a, x, y, n | f & !NZ);
}

/// ModeERegister_MoveCharBoardCursor@CheckSameButton
pub(super) fn ua02d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xA02D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A02D LDA $FA
    let t = m.w(0xFA);
    a = t; n = t;
    // A02F AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // A031 CMP $0427
    let t = m.w(0x427);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A034 BEQ $A03B
    if n & 0xFF == 0 { return ua03b(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // A036 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A038 JSR $A017
    m.push(0xA0); m.push(0x3A);
    return ua017(m, left - 19, a, x, y, n | c << 16 | f & V);
}

/// ModeERegister_MoveCharBoardCursor@CheckRepeat
pub(super) fn ua03b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xA03B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A03B LDA $0429
    let t = m.w(0x429);
    a = t; n = t;
    // A03E BEQ $A044
    if n & 0xFF == 0 { return ua044(m, left - 7, a, x, y, n | f & !NZ); }
    // A040 DEC $0429
    let i = 0x429; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A043 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 12, a, x, y, n | f & !NZ, 0xA043) }; return to(m, left - 18, a, x, y, n | f & !NZ, t);
}

/// ModeERegister_MoveCharBoardCursor@ChooseRepeatDelay
pub(super) fn ua044(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA044); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A044 LDY #$08
    let t = 0x08;
    y = t; n = t;
    // A046 LDA $0428
    let t = m.w(0x428);
    a = t; n = t;
    // A049 BNE $A04D
    if n & 0xFF != 0 { return ua04d(m, left - 9, a, x, y, n | f & !NZ); }
    // A04B LDY #$10
    let t = 0x10;
    y = t; n = t;
    return ua04d(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn ua04d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 46 { return out(m, left, a, x, y, f, 0xA04D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A04D STY $0429
    m.set_w(0x429, y);
    // A050 LDA $FA
    let t = m.w(0xFA);
    a = t; n = t;
    // A052 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // A054 CMP #$01
    let t = 0x01;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A056 BNE $A07C
    if n & 0xFF != 0 { return ua07c(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // A058 INC $041F
    let i = 0x41F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A05B LDA $71
    let t = m.w(0x71);
    a = t; n = t;
    // A05D CLC
    c = 0;
    // A05E ADC #$10
    let t = 0x10;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A060 STA $71
    m.set_w(0x71, a);
    // A062 CMP #$E0
    let t = 0xE0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A064 BNE $A079
    if n & 0xFF != 0 { return ua079(m, left - 34, a, x, y, n | c << 16 | v); }
    // A066 LDA #$30
    let t = 0x30;
    a = t; n = t;
    // A068 STA $71
    m.set_w(0x71, a);
    // A06A LDX #$00
    let t = 0x00;
    x = t; n = t;
    // A06C JSR $A0F0
    m.push(0xA0); m.push(0x6E);
    return ua0f0(m, left - 46, a, x, y, n | c << 16 | v);
}

pub(super) fn ua06f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA06F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A06F LDA $042A
    let t = m.w(0x42A);
    a = t; n = t;
    // A072 BEQ $A079
    if n & 0xFF == 0 { return ua079(m, left - 7, a, x, y, n | f & !NZ); }
    // A074 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A076 STA $041F
    m.set_w(0x41F, a);
    return ua079(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn ua079(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA079); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A079 JMP $A0E7
    return ua0e7(m, left - 3, a, x, y, f);
}

/// ModeERegister_MoveCharBoardCursor@Left
pub(super) fn ua07c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 37 { return out(m, left, a, x, y, f, 0xA07C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A07C CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A07E BNE $A0A4
    if n & 0xFF != 0 { return ua0a4(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A080 DEC $041F
    let i = 0x41F; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A083 LDA $71
    let t = m.w(0x71);
    a = t; n = t;
    // A085 SEC
    c = 1;
    // A086 SBC #$10
    let t = 0x10;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A088 STA $71
    m.set_w(0x71, a);
    // A08A CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A08C BNE $A0A1
    if n & 0xFF != 0 { return ua0a1(m, left - 25, a, x, y, n | c << 16 | v); }
    // A08E LDA #$D0
    let t = 0xD0;
    a = t; n = t;
    // A090 STA $71
    m.set_w(0x71, a);
    // A092 LDX #$03
    let t = 0x03;
    x = t; n = t;
    // A094 JSR $A0F0
    m.push(0xA0); m.push(0x96);
    return ua0f0(m, left - 37, a, x, y, n | c << 16 | v);
}

pub(super) fn ua097(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA097); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A097 LDA $042A
    let t = m.w(0x42A);
    a = t; n = t;
    // A09A BEQ $A0A1
    if n & 0xFF == 0 { return ua0a1(m, left - 7, a, x, y, n | f & !NZ); }
    // A09C LDA #$2B
    let t = 0x2B;
    a = t; n = t;
    // A09E STA $041F
    m.set_w(0x41F, a);
    return ua0a1(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn ua0a1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA0A1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0A1 JMP $A0E7
    return ua0e7(m, left - 3, a, x, y, f);
}

/// ModeERegister_MoveCharBoardCursor@Down
pub(super) fn ua0a4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xA0A4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0A4 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A0A6 BNE $A0C7
    if n & 0xFF != 0 { return ua0c7(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A0A8 LDA $041F
    let t = m.w(0x41F);
    a = t; n = t;
    // A0AB CLC
    c = 0;
    // A0AC ADC #$0B
    let t = 0x0B;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A0AE STA $041F
    m.set_w(0x41F, a);
    // A0B1 LDX #$00
    let t = 0x00;
    x = t; n = t;
    // A0B3 JSR $A0F0
    m.push(0xA0); m.push(0xB5);
    return ua0f0(m, left - 24, a, x, y, n | c << 16 | v);
}

pub(super) fn ua0b6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xA0B6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0B6 LDA $042A
    let t = m.w(0x42A);
    a = t; n = t;
    // A0B9 BEQ $A0C4
    if n & 0xFF == 0 { return ua0c4(m, left - 7, a, x, y, n | f & !NZ); }
    // A0BB LDA $041F
    let t = m.w(0x41F);
    a = t; n = t;
    // A0BE SEC
    c = 1;
    // A0BF SBC #$2C
    let t = 0x2C;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A0C1 STA $041F
    m.set_w(0x41F, a);
    return ua0c4(m, left - 18, a, x, y, n | c << 16 | v);
}

/// ModeERegister_MoveCharBoardCursor@Finish
pub(super) fn ua0c4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA0C4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0C4 JMP $A0E7
    return ua0e7(m, left - 3, a, x, y, f);
}

/// ModeERegister_MoveCharBoardCursor@Up
pub(super) fn ua0c7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xA0C7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0C7 CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A0C9 BNE $A0EF
    if n & 0xFF != 0 { return ua0ef(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A0CB LDA $041F
    let t = m.w(0x41F);
    a = t; n = t;
    // A0CE SEC
    c = 1;
    // A0CF SBC #$0B
    let t = 0x0B;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A0D1 STA $041F
    m.set_w(0x41F, a);
    // A0D4 LDX #$03
    let t = 0x03;
    x = t; n = t;
    // A0D6 JSR $A0F0
    m.push(0xA0); m.push(0xD8);
    return ua0f0(m, left - 24, a, x, y, n | c << 16 | v);
}

pub(super) fn ua0d9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xA0D9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0D9 LDA $042A
    let t = m.w(0x42A);
    a = t; n = t;
    // A0DC BEQ $A0E7
    if n & 0xFF == 0 { return ua0e7(m, left - 7, a, x, y, n | f & !NZ); }
    // A0DE LDA $041F
    let t = m.w(0x41F);
    a = t; n = t;
    // A0E1 CLC
    c = 0;
    // A0E2 ADC #$2C
    let t = 0x2C;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A0E4 STA $041F
    m.set_w(0x41F, a);
    return ua0e7(m, left - 18, a, x, y, n | c << 16 | v);
}

/// ModeERegister_MoveCharBoardCursor@FinishInput
pub(super) fn ua0e7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA0E7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0E7 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // A0E9 STA $0428
    m.set_w(0x428, a);
    // A0EC STA $0602
    m.set_w(0x602, a);
    return ua0ef(m, left - 10, a, x, y, n | f & !NZ);
}

/// ModeERegister_MoveCharBoardCursor@Exit
pub(super) fn ua0ef(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA0EF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0EF RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xA0EF) }; return to(m, left - 6, a, x, y, f, t);
}

/// ModeERegister_StepCharBoardCursorY
pub(super) fn ua0f0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 36 { return out(m, left, a, x, y, f, 0xA0F0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0F0 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // A0F2 LDA $85
    let t = m.w(0x85);
    a = t; n = t;
    // A0F4 CLC
    c = 0;
    // A0F5 ADC $9E02,X
    let t = m.p(x + 0x09E02); left -= (x + 0x02 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A0F8 STA $85
    m.set_w(0x85, a);
    // A0FA INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // A0FB CMP $9E02,X
    let t = m.p(x + 0x09E02); left -= (x + 0x02 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A0FE BNE $A107
    if n & 0xFF != 0 { return ua107(m, left - 23, a, x, y, n | c << 16 | v); }
    // A100 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // A101 LDA $9E02,X
    let t = m.p(x + 0x09E02); left -= (x + 0x02 >> 8) as i32;
    a = t; n = t;
    // A104 STA $85
    m.set_w(0x85, a);
    // A106 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return ua107(m, left - 33, a, x, y, n | c << 16 | v);
}

/// ModeERegister_StepCharBoardCursorY@ReturnValue
pub(super) fn ua107(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xA107); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A107 STY $042A
    m.set_w(0x42A, y);
    return ua10a(m, left - 4, a, x, y, f);
}

/// ModeERegister_StepCharBoardCursorY_Return
pub(super) fn ua10a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA10A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A10A RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xA10A) }; return to(m, left - 6, a, x, y, f, t);
}

/// ModeERegister_HandleAOrB
pub(super) fn ua10b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0xA10B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A10B LDA $0420
    let t = m.w(0x420);
    a = t; n = t;
    // A10E BNE $A12E
    if n & 0xFF != 0 { return ua12e(m, left - 7, a, x, y, n | f & !NZ); }
    // A110 LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // A112 CPY #$03
    let t = 0x03;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // A114 BEQ $A10A
    if n & 0xFF == 0 { return ua10a(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // A116 LDA $9E0B,Y
    let t = m.p(y + 0x09E0B); left -= (y + 0x0B >> 8) as i32;
    a = t; n = t;
    // A119 STA $0421
    m.set_w(0x421, a);
    // A11C LDX $9E0E,Y
    let t = m.p(y + 0x09E0E); left -= (y + 0x0E >> 8) as i32;
    x = t; n = t;
    // A11F LDY #$02
    let t = 0x02;
    y = t; n = t;
    return ua121(m, left - 27, a, x, y, n | c << 16 | f & V);
}

/// ModeERegister_HandleAOrB@CopyHeaderTemplate
pub(super) fn ua121(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xA121); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A121 LDA $9DDF,X
    let t = m.p(x + 0x09DDF); left -= (x + 0xDF >> 8) as i32;
    a = t; n = t;
    // A124 STA $0422,Y
    m.set_w(y + 0x0422, a);
    // A127 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // A128 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A129 BPL $A121
    if n & N == 0 { return ua121(m, left - 16, a, x, y, n | f & !NZ); }
    // A12B INC $0420
    let i = 0x420; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua12e(m, left - 21, a, x, y, n | f & !NZ);
}

/// ModeERegister_HandleAOrB@CheckAB
pub(super) fn ua12e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xA12E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A12E LDA $F8
    let t = m.w(0xF8);
    a = t; n = t;
    // A130 AND #$C0
    let t = 0xC0;
    a &= t; n = a;
    // A132 BEQ $A18B
    if n & 0xFF == 0 { return ua18b(m, left - 8, a, x, y, n | f & !NZ); }
    // A134 CMP #$80
    let t = 0x80;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A136 BNE $A15A
    if n & 0xFF != 0 { return ua15a(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // A138 LDY #$20
    let t = 0x20;
    y = t; n = t;
    // A13A STY $0604
    m.set_w(0x604, y);
    // A13D LDY #$02
    let t = 0x02;
    y = t; n = t;
    return ua13f(m, left - 19, a, x, y, n | c << 16 | f & V);
}

/// ModeERegister_HandleAOrB@CopyHeader
pub(super) fn ua13f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 40 { return out(m, left, a, x, y, f, 0xA13F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A13F LDA $0422,Y
    let t = m.w(y + 0x0422); left -= (y + 0x22 >> 8) as i32;
    a = t; n = t;
    // A142 STA $0302,Y
    m.set_w(y + 0x0302, a);
    // A145 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A146 BPL $A13F
    if n & N == 0 { return ua13f(m, left - 14, a, x, y, n | f & !NZ); }
    // A148 STY $0306
    m.set_w(0x306, y);
    // A14B LDX $0421
    let t = m.w(0x421);
    x = t; n = t;
    // A14E LDY $041F
    let t = m.w(0x41F);
    y = t; n = t;
    // A151 LDA $9DB3,Y
    let t = m.p(y + 0x09DB3); left -= (y + 0xB3 >> 8) as i32;
    a = t; n = t;
    // A154 STA $0305
    m.set_w(0x305, a);
    // A157 STA $0638,X
    m.set_w(x + 0x0638, a);
    return ua15a(m, left - 38, a, x, y, n | f & !NZ);
}

/// ModeERegister_HandleAOrB@MoveCursor
pub(super) fn ua15a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 68 { return out(m, left, a, x, y, f, 0xA15A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A15A LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // A15C CLC
    c = 0;
    // A15D ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A15F STA $70
    m.set_w(0x70, a);
    // A161 INC $0421
    let i = 0x421; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A164 INC $0423
    let i = 0x423; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A167 LDA $0423
    let t = m.w(0x423);
    a = t; n = t;
    // A16A AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // A16C CMP #$06
    let t = 0x06;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A16E BNE $A18B
    if n & 0xFF != 0 { return ua18b(m, left - 33, a, x, y, n | c << 16 | v); }
    // A170 LDA $0423
    let t = m.w(0x423);
    a = t; n = t;
    // A173 SEC
    c = 1;
    // A174 SBC #$08
    let t = 0x08;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A176 STA $0423
    m.set_w(0x423, a);
    // A179 LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // A17B LDA $9E0B,Y
    let t = m.p(y + 0x09E0B); left -= (y + 0x0B >> 8) as i32;
    a = t; n = t;
    // A17E STA $0421
    m.set_w(0x421, a);
    // A181 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // A183 CMP #$B0
    let t = 0xB0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A185 BNE $A18B
    if n & 0xFF != 0 { return ua18b(m, left - 63, a, x, y, n | c << 16 | v); }
    // A187 LDA #$70
    let t = 0x70;
    a = t; n = t;
    // A189 STA $70
    m.set_w(0x70, a);
    return ua18b(m, left - 67, a, x, y, n | c << 16 | v);
}

/// ModeERegister_HandleAOrB@Exit
pub(super) fn ua18b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA18B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A18B JMP $A1D7
    return ua1d7(m, left - 3, a, x, y, f);
}

/// ModeERegister_SetUpCursorSprites
pub(super) fn ua18e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xA18E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A18E LDY #$0A
    let t = 0x0A;
    y = t; n = t;
    return ua190(m, left - 2, a, x, y, n | f & !NZ);
}

/// ModeERegister_SetUpCursorSprites@CopySprites
pub(super) fn ua190(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 68 { return out(m, left, a, x, y, f, 0xA190); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A190 LDA $9DF7,Y
    let t = m.p(y + 0x09DF7); left -= (y + 0xF7 >> 8) as i32;
    a = t; n = t;
    // A193 STA $0201,Y
    m.set_w(y + 0x0201, a);
    // A196 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A197 BPL $A190
    if n & N == 0 { return ua190(m, left - 14, a, x, y, n | f & !NZ); }
    // A199 LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // A19B LDA $9DAF,Y
    let t = m.p(y + 0x09DAF); left -= (y + 0xAF >> 8) as i32;
    a = t; n = t;
    // A19E STA $84
    m.set_w(0x84, a);
    // A1A0 STA $0200
    m.set_w(0x200, a);
    // A1A3 LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // A1A5 CMP #$0F
    let t = 0x0F;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A1A7 BEQ $A1C2
    if n & 0xFF == 0 { return ua1c2(m, left - 35, a, x, y, n | c << 16 | f & V); }
    // A1A9 LDA #$F3
    let t = 0xF3;
    a = t; n = t;
    // A1AB STA $0201
    m.set_w(0x201, a);
    // A1AE LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // A1B0 SEC
    c = 1;
    // A1B1 SBC #$08
    let t = 0x08;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A1B3 STA $0204
    m.set_w(0x204, a);
    // A1B6 LDA #$70
    let t = 0x70;
    a = t; n = t;
    // A1B8 STA $70
    m.set_w(0x70, a);
    // A1BA LDA #$87
    let t = 0x87;
    a = t; n = t;
    // A1BC STA $85
    m.set_w(0x85, a);
    // A1BE LDA #$30
    let t = 0x30;
    a = t; n = t;
    // A1C0 STA $71
    m.set_w(0x71, a);
    return ua1c2(m, left - 66, a, x, y, n | c << 16 | v);
}

/// ModeERegister_SetUpCursorSprites@Exit
pub(super) fn ua1c2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA1C2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1C2 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xA1C2) }; return to(m, left - 6, a, x, y, f, t);
}

/// ModeERegister_WriteNameCursorSprite
pub(super) fn ua1c3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xA1C3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1C3 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // A1C5 CMP #$77
    let t = 0x77;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A1C7 BNE $A1CF
    if n & 0xFF != 0 { return ua1cf(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // A1C9 LDA #$F8
    let t = 0xF8;
    a = t; n = t;
    // A1CB STA $0204
    m.set_w(0x204, a);
    // A1CE RTS
    let Some(t) = m.pull_return() else { return out(m, left - 13, a, x, y, n | c << 16 | f & V, 0xA1CE) }; return to(m, left - 19, a, x, y, n | c << 16 | f & V, t);
}

/// ModeERegister_WriteNameCursorSprite@WriteCursorY
pub(super) fn ua1cf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xA1CF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1CF LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // A1D1 JSR $A1F7
    m.push(0xA1); m.push(0xD3);
    return ua1f7(m, left - 9, a, x, y, n | f & !NZ);
}

pub(super) fn ua1d4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xA1D4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1D4 STY $0204
    m.set_w(0x204, y);
    return ua1d7(m, left - 4, a, x, y, f);
}

/// ModeERegister_SetNameCursorSpriteX
pub(super) fn ua1d7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xA1D7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1D7 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // A1D9 STA $0207
    m.set_w(0x207, a);
    // A1DC RTS
    let Some(t) = m.pull_return() else { return out(m, left - 7, a, x, y, n | f & !NZ, 0xA1DC) }; return to(m, left - 13, a, x, y, n | f & !NZ, t);
}

/// ModeERegister_WriteCharBoardCursorSprite
pub(super) fn ua1dd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xA1DD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1DD LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // A1DF CMP #$77
    let t = 0x77;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A1E1 BNE $A1E9
    if n & 0xFF != 0 { return ua1e9(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // A1E3 LDA #$F8
    let t = 0xF8;
    a = t; n = t;
    // A1E5 STA $0208
    m.set_w(0x208, a);
    // A1E8 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 13, a, x, y, n | c << 16 | f & V, 0xA1E8) }; return to(m, left - 19, a, x, y, n | c << 16 | f & V, t);
}

/// ModeERegister_WriteCharBoardCursorSprite@WriteCursorCoords
pub(super) fn ua1e9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xA1E9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1E9 LDA $85
    let t = m.w(0x85);
    a = t; n = t;
    // A1EB JSR $A1F7
    m.push(0xA1); m.push(0xED);
    return ua1f7(m, left - 9, a, x, y, n | f & !NZ);
}

pub(super) fn ua1ee(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xA1EE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1EE STY $0208
    m.set_w(0x208, y);
    // A1F1 LDA $71
    let t = m.w(0x71);
    a = t; n = t;
    // A1F3 STA $020B
    m.set_w(0x20B, a);
    // A1F6 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 11, a, x, y, n | f & !NZ, 0xA1F6) }; return to(m, left - 17, a, x, y, n | f & !NZ, t);
}

/// ModeERegister_FlashCursorY
pub(super) fn ua1f7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xA1F7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1F7 SEC
    c = 1;
    // A1F8 SBC #$08
    let t = 0x08;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A1FA TAY
    y = a; n = y;
    // A1FB LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // A1FD AND #$08
    let t = 0x08;
    a &= t; n = a;
    // A1FF BNE $A203
    if n & 0xFF != 0 { return ua203(m, left - 14, a, x, y, n | c << 16 | v); }
    // A201 LDY #$F8
    let t = 0xF8;
    y = t; n = t;
    return ua203(m, left - 15, a, x, y, n | c << 16 | v);
}

pub(super) fn ua203(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA203); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A203 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xA203) }; return to(m, left - 6, a, x, y, f, t);
}

/// ModeERegister_CycleSlotOnSelect
pub(super) fn ua204(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA204); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A204 LDA $F8
    let t = m.w(0xF8);
    a = t; n = t;
    // A206 AND #$20
    let t = 0x20;
    a &= t; n = a;
    // A208 BEQ $A253
    if n & 0xFF == 0 { return ua253(m, left - 8, a, x, y, n | f & !NZ); }
    return ua20a(m, left - 7, a, x, y, n | f & !NZ);
}

/// ModeERegister_CycleSlotOnSelect@ChangeSelection
pub(super) fn ua20a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xA20A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A20A LDA #$01
    let t = 0x01;
    a = t; n = t;
    // A20C STA $0602
    m.set_w(0x602, a);
    // A20F INC $16
    let i = 0x16; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A211 LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // A213 CPY #$04
    let t = 0x04;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // A215 BNE $A21B
    if n & 0xFF != 0 { return ua21b(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // A217 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // A219 STY $16
    m.set_w(0x16, y);
    return ua21b(m, left - 23, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua21b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0xA21B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A21B LDA $9DAF,Y
    let t = m.p(y + 0x09DAF); left -= (y + 0xAF >> 8) as i32;
    a = t; n = t;
    // A21E STA $0200
    m.set_w(0x200, a);
    // A221 LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // A223 CMP #$0F
    let t = 0x0F;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A225 BEQ $A253
    if n & 0xFF == 0 { return ua253(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // A227 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // A229 CLC
    c = 0;
    // A22A ADC #$18
    let t = 0x18;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A22C STA $84
    m.set_w(0x84, a);
    // A22E CMP #$8F
    let t = 0x8F;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A230 BNE $A236
    if n & 0xFF != 0 { return ua236(m, left - 30, a, x, y, n | c << 16 | v); }
    // A232 LDA #$2F
    let t = 0x2F;
    a = t; n = t;
    // A234 STA $84
    m.set_w(0x84, a);
    return ua236(m, left - 34, a, x, y, n | c << 16 | v);
}

pub(super) fn ua236(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0xA236); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A236 STA $0200
    m.set_w(0x200, a);
    // A239 LDA #$70
    let t = 0x70;
    a = t; n = t;
    // A23B STA $0207
    m.set_w(0x207, a);
    // A23E STA $70
    m.set_w(0x70, a);
    // A240 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A242 STA $0420
    m.set_w(0x420, a);
    // A245 STA $0421
    m.set_w(0x421, a);
    // A248 LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // A24A CPY #$03
    let t = 0x03;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // A24C BEQ $A253
    if n & 0xFF == 0 { return ua253(m, left - 31, a, x, y, n | c << 16 | f & V); }
    // A24E LDA $0633,Y
    let t = m.w(y + 0x0633); left -= (y + 0x33 >> 8) as i32;
    a = t; n = t;
    // A251 BNE $A20A
    if n & 0xFF != 0 { return ua20a(m, left - 37, a, x, y, n | c << 16 | f & V); }
    return ua253(m, left - 36, a, x, y, n | c << 16 | f & V);
}

/// ModeERegister_CycleSlotOnSelect@Exit
pub(super) fn ua253(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA253); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A253 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xA253) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode1Menu_Init_Full
pub(super) fn ua28a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA28A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A28A JSR $E625
    m.push(0xA2); m.push(0x8C);
    return bank7::ue625(m, left - 6, a, x, y, f);
}

pub(super) fn ua28d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xA28D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A28D LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // A28F JSR $E5E2
    m.push(0xA2); m.push(0x91);
    return bank7::ue5e2(m, left - 9, a, x, y, n | f & !NZ);
}

/// Save_CommitOrRepairFiles
pub(super) fn ua2a0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA2A0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2A0 JSR $E625
    m.push(0xA2); m.push(0xA2);
    return bank7::ue625(m, left - 6, a, x, y, f);
}

pub(super) fn ua2a3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xA2A3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2A3 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A2A5 STA $16
    m.set_w(0x16, a);
    return ua2a7(m, left - 5, a, x, y, n | f & !NZ);
}

/// Save_CommitOrRepairFiles@LoopSlot
pub(super) fn ua2a7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA2A7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2A7 LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // A2A9 LDA $652A,Y
    let t = m.s(y + 0x052A); left -= (y + 0x2A >> 8) as i32;
    a = t; n = t;
    // A2AC BNE $A2CD
    if n & 0xFF != 0 { return ua2cd(m, left - 10, a, x, y, n | f & !NZ); }
    // A2AE JSR $9D2A
    m.push(0xA2); m.push(0xB0);
    return u9d2a(m, left - 15, a, x, y, n | f & !NZ);
}

pub(super) fn ua2b1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA2B1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2B1 JSR $A3E1
    m.push(0xA2); m.push(0xB3);
    return ua3e1(m, left - 6, a, x, y, f);
}

pub(super) fn ua2b4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0xA2B4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2B4 LDA $16
    let t = m.w(0x16);
    a = t; n = t;
    // A2B6 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A2B7 TAY
    y = a; n = y;
    // A2B8 LDA $6D9C,Y
    let t = m.s(y + 0x0D9C); left -= (y + 0x9C >> 8) as i32;
    a = t; n = t;
    // A2BB CMP $CE
    let t = m.w(0xCE);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A2BD BNE $A2CD
    if n & 0xFF != 0 { return ua2cd(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // A2BF INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A2C0 LDA $6D9C,Y
    let t = m.s(y + 0x0D9C); left -= (y + 0x9C >> 8) as i32;
    a = t; n = t;
    // A2C3 CMP $CF
    let t = m.w(0xCF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A2C5 BNE $A2CD
    if n & 0xFF != 0 { return ua2cd(m, left - 28, a, x, y, n | c << 16 | f & V); }
    // A2C7 JSR $A764
    m.push(0xA2); m.push(0xC9);
    return ua764(m, left - 33, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua2ca(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA2CA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2CA JMP $A2FC
    return ua2fc(m, left - 3, a, x, y, f);
}

/// Save_CommitOrRepairFiles@CheckFileA
pub(super) fn ua2cd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA2CD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2CD JSR $6DF1
    m.push(0xA2); m.push(0xCF);
    return to(m, left - 6, a, x, y, f, 0x6DF1);
}

pub(super) fn ua2d0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA2D0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2D0 JSR $A307
    m.push(0xA2); m.push(0xD2);
    return ua307(m, left - 6, a, x, y, f);
}

pub(super) fn ua2d3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 51 { return out(m, left, a, x, y, f, 0xA2D3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2D3 LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // A2D5 LDA $651E,Y
    let t = m.s(y + 0x051E); left -= (y + 0x1E >> 8) as i32;
    a = t; n = t;
    // A2D8 CMP #$5A
    let t = 0x5A;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A2DA BNE $A2F6
    if n & 0xFF != 0 { return ua2f6(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // A2DC LDA $6521,Y
    let t = m.s(y + 0x0521); left -= (y + 0x21 >> 8) as i32;
    a = t; n = t;
    // A2DF CMP #$A5
    let t = 0xA5;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A2E1 BNE $A2F6
    if n & 0xFF != 0 { return ua2f6(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // A2E3 LDA $16
    let t = m.w(0x16);
    a = t; n = t;
    // A2E5 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A2E6 TAY
    y = a; n = y;
    // A2E7 LDA $6524,Y
    let t = m.s(y + 0x0524); left -= (y + 0x24 >> 8) as i32;
    a = t; n = t;
    // A2EA CMP $0E
    let t = m.w(0x0E);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A2EC BNE $A2F6
    if n & 0xFF != 0 { return ua2f6(m, left - 36, a, x, y, n | c << 16 | f & V); }
    // A2EE INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A2EF LDA $6524,Y
    let t = m.s(y + 0x0524); left -= (y + 0x24 >> 8) as i32;
    a = t; n = t;
    // A2F2 CMP $0F
    let t = m.w(0x0F);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A2F4 BEQ $A2FC
    if n & 0xFF == 0 { return ua2fc(m, left - 47, a, x, y, n | c << 16 | f & V); }
    return ua2f6(m, left - 46, a, x, y, n | c << 16 | f & V);
}

/// Save_CommitOrRepairFiles@FormatA
pub(super) fn ua2f6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA2F6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2F6 JSR $6DF1
    m.push(0xA2); m.push(0xF8);
    return to(m, left - 6, a, x, y, f, 0x6DF1);
}

pub(super) fn ua2f9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA2F9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2F9 JSR $A35D
    m.push(0xA2); m.push(0xFB);
    return ua35d(m, left - 6, a, x, y, f);
}

/// Save_CommitOrRepairFiles@NextSlot
pub(super) fn ua2fc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xA2FC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2FC INC $16
    let i = 0x16; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A2FE LDA $16
    let t = m.w(0x16);
    a = t; n = t;
    // A300 CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A302 BNE $A2A7
    if n & 0xFF != 0 { return ua2a7(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // A304 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A306 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 17, a, x, y, n | c << 16 | f & V, 0xA306) }; return to(m, left - 23, a, x, y, n | c << 16 | f & V, t);
}

/// Save_CalcFileAChecksum
pub(super) fn ua307(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA307); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A307 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A309 STA $0E
    m.set_w(0x0E, a);
    // A30B STA $0F
    m.set_w(0x0F, a);
    // A30D LDY #$07
    let t = 0x07;
    y = t; n = t;
    return ua30f(m, left - 10, a, x, y, n | f & !NZ);
}

/// Save_CalcFileAChecksum@SumName
pub(super) fn ua30f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA30F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A30F LDA ($04),Y
    let p = m.pointer(0x04); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA30F) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A311 JSR $A351
    m.push(0xA3); m.push(0x13);
    return ua351(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ua314(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA314); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A314 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A315 BPL $A30F
    if n & N == 0 { return ua30f(m, left - 5, a, x, y, n | f & !NZ); }
    // A317 LDY #$27
    let t = 0x27;
    y = t; n = t;
    return ua319(m, left - 6, a, x, y, n | f & !NZ);
}

/// Save_CalcFileAChecksum@SumItems
pub(super) fn ua319(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA319); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A319 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA319) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A31B JSR $A351
    m.push(0xA3); m.push(0x1D);
    return ua351(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ua31e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA31E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A31E DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A31F BPL $A319
    if n & N == 0 { return ua319(m, left - 5, a, x, y, n | f & !NZ); }
    // A321 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // A323 STA $01
    m.set_w(0x01, a);
    // A325 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // A327 STA $00
    m.set_w(0x00, a);
    // A329 LDY #$00
    let t = 0x00;
    y = t; n = t;
    return ua32b(m, left - 16, a, x, y, n | f & !NZ);
}

/// Save_CalcFileAChecksum@SumWorldFlags
pub(super) fn ua32b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA32B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A32B LDA ($02),Y
    let p = m.pointer(0x02); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA32B) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A32D JSR $A351
    m.push(0xA3); m.push(0x2F);
    return ua351(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ua330(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA330); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A330 INC $02
    let i = 0x02; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A332 BNE $A336
    if n & 0xFF != 0 { return ua336(m, left - 8, a, x, y, n | f & !NZ); }
    // A334 INC $03
    let i = 0x03; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua336(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn ua336(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0xA336); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A336 DEC $01
    let i = 0x01; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A338 BNE $A32B
    if n & 0xFF != 0 { return ua32b(m, left - 8, a, x, y, n | f & !NZ); }
    // A33A DEC $00
    let i = 0x00; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A33C LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // A33E BPL $A32B
    if n & N == 0 { return ua32b(m, left - 18, a, x, y, n | f & !NZ); }
    // A340 LDA ($06),Y
    let p = m.pointer(0x06); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 17, a, x, y, n | f & !NZ, 0xA340) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A342 JSR $A351
    m.push(0xA3); m.push(0x44);
    return ua351(m, left - 28, a, x, y, n | f & !NZ);
}

pub(super) fn ua345(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA345); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A345 LDA ($08),Y
    let p = m.pointer(0x08); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA345) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A347 JSR $A351
    m.push(0xA3); m.push(0x49);
    return ua351(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ua34a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA34A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A34A LDA ($0A),Y
    let p = m.pointer(0x0A); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA34A) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A34C JSR $A351
    m.push(0xA3); m.push(0x4E);
    return ua351(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ua34f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA34F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A34F LDA ($0C),Y
    let p = m.pointer(0x0C); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA34F) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    return ua351(m, left - 5, a, x, y, n | f & !NZ);
}

/// Save_AddToFileAChecksum
pub(super) fn ua351(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xA351); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A351 CLC
    c = 0;
    // A352 ADC $0F
    let t = m.w(0x0F);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A354 STA $0F
    m.set_w(0x0F, a);
    // A356 LDA $0E
    let t = m.w(0x0E);
    a = t; n = t;
    // A358 ADC #$00
    let t = 0x00;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A35A STA $0E
    m.set_w(0x0E, a);
    // A35C RTS
    let Some(t) = m.pull_return() else { return out(m, left - 16, a, x, y, n | c << 16 | v, 0xA35C) }; return to(m, left - 22, a, x, y, n | c << 16 | v, t);
}

/// Save_FormatFileA
pub(super) fn ua35d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xA35D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A35D LDY #$07
    let t = 0x07;
    y = t; n = t;
    // A35F LDA #$24
    let t = 0x24;
    a = t; n = t;
    return ua361(m, left - 4, a, x, y, n | f & !NZ);
}

/// Save_FormatFileA@ClearName
pub(super) fn ua361(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xA361); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A361 STA ($04),Y
    if !m.write_at(m.pointer(0x04) + y & 0xFFFF, a) { return out(m, left, a, x, y, f, 0xA361) }
    // A363 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A364 BPL $A361
    if n & N == 0 { return ua361(m, left - 11, a, x, y, n | f & !NZ); }
    // A366 LDY #$27
    let t = 0x27;
    y = t; n = t;
    // A368 LDA #$00
    let t = 0x00;
    a = t; n = t;
    return ua36a(m, left - 14, a, x, y, n | f & !NZ);
}

/// Save_FormatFileA@ClearItems
pub(super) fn ua36a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xA36A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A36A STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left, a, x, y, f, 0xA36A) }
    // A36C DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A36D BPL $A36A
    if n & N == 0 { return ua36a(m, left - 11, a, x, y, n | f & !NZ); }
    // A36F LDA #$80
    let t = 0x80;
    a = t; n = t;
    // A371 STA $01
    m.set_w(0x01, a);
    // A373 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // A375 STA $00
    m.set_w(0x00, a);
    // A377 LDY #$00
    let t = 0x00;
    y = t; n = t;
    return ua379(m, left - 22, a, x, y, n | f & !NZ);
}

/// Save_FormatFileA@ClearWorldFlags
pub(super) fn ua379(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xA379); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A379 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A37B STA ($02),Y
    if !m.write_at(m.pointer(0x02) + y & 0xFFFF, a) { return out(m, left - 2, a, x, y, n | f & !NZ, 0xA37B) }
    // A37D INC $02
    let i = 0x02; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A37F BNE $A383
    if n & 0xFF != 0 { return ua383(m, left - 16, a, x, y, n | f & !NZ); }
    // A381 INC $03
    let i = 0x03; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua383(m, left - 20, a, x, y, n | f & !NZ);
}

pub(super) fn ua383(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 49 { return out(m, left, a, x, y, f, 0xA383); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A383 DEC $01
    let i = 0x01; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A385 BNE $A379
    if n & 0xFF != 0 { return ua379(m, left - 8, a, x, y, n | f & !NZ); }
    // A387 DEC $00
    let i = 0x00; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A389 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // A38B BPL $A379
    if n & N == 0 { return ua379(m, left - 18, a, x, y, n | f & !NZ); }
    // A38D LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A38F STA ($06),Y
    if !m.write_at(m.pointer(0x06) + y & 0xFFFF, a) { return out(m, left - 19, a, x, y, n | f & !NZ, 0xA38F) }
    // A391 STA ($08),Y
    if !m.write_at(m.pointer(0x08) + y & 0xFFFF, a) { return out(m, left - 25, a, x, y, n | f & !NZ, 0xA391) }
    // A393 STA ($0A),Y
    if !m.write_at(m.pointer(0x0A) + y & 0xFFFF, a) { return out(m, left - 31, a, x, y, n | f & !NZ, 0xA393) }
    // A395 STA ($0C),Y
    if !m.write_at(m.pointer(0x0C) + y & 0xFFFF, a) { return out(m, left - 37, a, x, y, n | f & !NZ, 0xA395) }
    // A397 JSR $6DF1
    m.push(0xA3); m.push(0x99);
    return to(m, left - 49, a, x, y, n | f & !NZ, 0x6DF1);
}

pub(super) fn ua39a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA39A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A39A JSR $A307
    m.push(0xA3); m.push(0x9C);
    return ua307(m, left - 6, a, x, y, f);
}

pub(super) fn ua39d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 71 { return out(m, left, a, x, y, f, 0xA39D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A39D LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // A39F LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A3A1 STA $0633,Y
    m.set_w(y + 0x0633, a);
    // A3A4 STA $062D,Y
    m.set_w(y + 0x062D, a);
    // A3A7 STA $0630,Y
    m.set_w(y + 0x0630, a);
    // A3AA LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // A3AC STA $652A,Y
    m.set_s(y + 0x052A, a);
    // A3AF LDA #$5A
    let t = 0x5A;
    a = t; n = t;
    // A3B1 STA $651E,Y
    m.set_s(y + 0x051E, a);
    // A3B4 LDA #$A5
    let t = 0xA5;
    a = t; n = t;
    // A3B6 STA $6521,Y
    m.set_s(y + 0x0521, a);
    // A3B9 TYA
    a = y; n = a;
    // A3BA ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A3BB TAY
    y = a; n = y;
    // A3BC LDA $0E
    let t = m.w(0x0E);
    a = t; n = t;
    // A3BE STA $6524,Y
    m.set_s(y + 0x0524, a);
    // A3C1 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A3C2 LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // A3C4 STA $6524,Y
    m.set_s(y + 0x0524, a);
    // A3C7 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 65, a, x, y, n | c << 16 | f & V, 0xA3C7) }; return to(m, left - 71, a, x, y, n | c << 16 | f & V, t);
}

/// Save_StoreFileBChecksumUncommitted
pub(super) fn ua3c8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA3C8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3C8 JSR $A3E1
    m.push(0xA3); m.push(0xCA);
    return ua3e1(m, left - 6, a, x, y, f);
}

pub(super) fn ua3cb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 40 { return out(m, left, a, x, y, f, 0xA3CB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3CB LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // A3CD LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A3CF STA $652A,Y
    m.set_s(y + 0x052A, a);
    // A3D2 TYA
    a = y; n = a;
    // A3D3 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A3D4 TAY
    y = a; n = y;
    // A3D5 LDA $CE
    let t = m.w(0xCE);
    a = t; n = t;
    // A3D7 STA $6D9C,Y
    if !m.write_at(y + 0x6D9C & 0xFFFF, a) { return out(m, left - 19, a, x, y, n | c << 16 | f & V, 0xA3D7) }
    // A3DA INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A3DB LDA $CF
    let t = m.w(0xCF);
    a = t; n = t;
    // A3DD STA $6D9C,Y
    if !m.write_at(y + 0x6D9C & 0xFFFF, a) { return out(m, left - 29, a, x, y, n | c << 16 | f & V, 0xA3DD) }
    // A3E0 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 34, a, x, y, n | c << 16 | f & V, 0xA3E0) }; return to(m, left - 40, a, x, y, n | c << 16 | f & V, t);
}

/// Save_CalcFileBChecksum
pub(super) fn ua3e1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA3E1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3E1 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A3E3 STA $CE
    m.set_w(0xCE, a);
    // A3E5 STA $CF
    m.set_w(0xCF, a);
    // A3E7 LDY #$07
    let t = 0x07;
    y = t; n = t;
    return ua3e9(m, left - 10, a, x, y, n | f & !NZ);
}

/// Save_CalcFileBChecksum@SumName
pub(super) fn ua3e9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA3E9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3E9 LDA ($C4),Y
    let p = m.pointer(0xC4); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA3E9) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A3EB JSR $A42B
    m.push(0xA3); m.push(0xED);
    return ua42b(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ua3ee(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA3EE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3EE DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A3EF BPL $A3E9
    if n & N == 0 { return ua3e9(m, left - 5, a, x, y, n | f & !NZ); }
    // A3F1 LDY #$27
    let t = 0x27;
    y = t; n = t;
    return ua3f3(m, left - 6, a, x, y, n | f & !NZ);
}

/// Save_CalcFileBChecksum@SumItems
pub(super) fn ua3f3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA3F3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3F3 LDA ($C0),Y
    let p = m.pointer(0xC0); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA3F3) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A3F5 JSR $A42B
    m.push(0xA3); m.push(0xF7);
    return ua42b(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ua3f8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA3F8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3F8 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A3F9 BPL $A3F3
    if n & N == 0 { return ua3f3(m, left - 5, a, x, y, n | f & !NZ); }
    // A3FB LDA #$80
    let t = 0x80;
    a = t; n = t;
    // A3FD STA $C1
    m.set_w(0xC1, a);
    // A3FF LDA #$01
    let t = 0x01;
    a = t; n = t;
    // A401 STA $C0
    m.set_w(0xC0, a);
    // A403 LDY #$00
    let t = 0x00;
    y = t; n = t;
    return ua405(m, left - 16, a, x, y, n | f & !NZ);
}

/// Save_CalcFileBChecksum@SumWorldFlags
pub(super) fn ua405(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA405); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A405 LDA ($C2),Y
    let p = m.pointer(0xC2); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA405) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A407 JSR $A42B
    m.push(0xA4); m.push(0x09);
    return ua42b(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ua40a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA40A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A40A INC $C2
    let i = 0xC2; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A40C BNE $A410
    if n & 0xFF != 0 { return ua410(m, left - 8, a, x, y, n | f & !NZ); }
    // A40E INC $C3
    let i = 0xC3; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua410(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn ua410(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0xA410); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A410 DEC $C1
    let i = 0xC1; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A412 BNE $A405
    if n & 0xFF != 0 { return ua405(m, left - 8, a, x, y, n | f & !NZ); }
    // A414 DEC $C0
    let i = 0xC0; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A416 LDA $C0
    let t = m.w(0xC0);
    a = t; n = t;
    // A418 BPL $A405
    if n & N == 0 { return ua405(m, left - 18, a, x, y, n | f & !NZ); }
    // A41A LDA ($C6),Y
    let p = m.pointer(0xC6); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 17, a, x, y, n | f & !NZ, 0xA41A) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A41C JSR $A42B
    m.push(0xA4); m.push(0x1E);
    return ua42b(m, left - 28, a, x, y, n | f & !NZ);
}

pub(super) fn ua41f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA41F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A41F LDA ($C8),Y
    let p = m.pointer(0xC8); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA41F) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A421 JSR $A42B
    m.push(0xA4); m.push(0x23);
    return ua42b(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ua424(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA424); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A424 LDA ($CA),Y
    let p = m.pointer(0xCA); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA424) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A426 JSR $A42B
    m.push(0xA4); m.push(0x28);
    return ua42b(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ua429(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA429); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A429 LDA ($CC),Y
    let p = m.pointer(0xCC); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA429) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    return ua42b(m, left - 5, a, x, y, n | f & !NZ);
}

/// Save_AddToFileBChecksum
pub(super) fn ua42b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xA42B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A42B CLC
    c = 0;
    // A42C ADC $CF
    let t = m.w(0xCF);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A42E STA $CF
    m.set_w(0xCF, a);
    // A430 LDA $CE
    let t = m.w(0xCE);
    a = t; n = t;
    // A432 ADC #$00
    let t = 0x00;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A434 STA $CE
    m.set_w(0xCE, a);
    // A436 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 16, a, x, y, n | c << 16 | v, 0xA436) }; return to(m, left - 22, a, x, y, n | c << 16 | v, t);
}

/// Save_FormatFileB
pub(super) fn ua437(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xA437); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A437 LDY #$07
    let t = 0x07;
    y = t; n = t;
    // A439 LDA #$24
    let t = 0x24;
    a = t; n = t;
    return ua43b(m, left - 4, a, x, y, n | f & !NZ);
}

/// Save_FormatFileB@ClearName
pub(super) fn ua43b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xA43B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A43B STA ($C4),Y
    if !m.write_at(m.pointer(0xC4) + y & 0xFFFF, a) { return out(m, left, a, x, y, f, 0xA43B) }
    // A43D DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A43E BPL $A43B
    if n & N == 0 { return ua43b(m, left - 11, a, x, y, n | f & !NZ); }
    // A440 LDY #$27
    let t = 0x27;
    y = t; n = t;
    // A442 LDA #$00
    let t = 0x00;
    a = t; n = t;
    return ua444(m, left - 14, a, x, y, n | f & !NZ);
}

/// Save_FormatFileB@ClearItems
pub(super) fn ua444(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xA444); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A444 STA ($C0),Y
    if !m.write_at(m.pointer(0xC0) + y & 0xFFFF, a) { return out(m, left, a, x, y, f, 0xA444) }
    // A446 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A447 BPL $A444
    if n & N == 0 { return ua444(m, left - 11, a, x, y, n | f & !NZ); }
    // A449 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // A44B STA $C1
    m.set_w(0xC1, a);
    // A44D LDA #$01
    let t = 0x01;
    a = t; n = t;
    // A44F STA $C0
    m.set_w(0xC0, a);
    // A451 LDY #$00
    let t = 0x00;
    y = t; n = t;
    return ua453(m, left - 22, a, x, y, n | f & !NZ);
}

/// Save_FormatFileB@ClearWorldFlags
pub(super) fn ua453(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xA453); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A453 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A455 STA ($C2),Y
    if !m.write_at(m.pointer(0xC2) + y & 0xFFFF, a) { return out(m, left - 2, a, x, y, n | f & !NZ, 0xA455) }
    // A457 INC $C2
    let i = 0xC2; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A459 BNE $A45D
    if n & 0xFF != 0 { return ua45d(m, left - 16, a, x, y, n | f & !NZ); }
    // A45B INC $C3
    let i = 0xC3; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua45d(m, left - 20, a, x, y, n | f & !NZ);
}

pub(super) fn ua45d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 49 { return out(m, left, a, x, y, f, 0xA45D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A45D DEC $C1
    let i = 0xC1; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A45F BNE $A453
    if n & 0xFF != 0 { return ua453(m, left - 8, a, x, y, n | f & !NZ); }
    // A461 DEC $C0
    let i = 0xC0; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A463 LDA $C0
    let t = m.w(0xC0);
    a = t; n = t;
    // A465 BPL $A453
    if n & N == 0 { return ua453(m, left - 18, a, x, y, n | f & !NZ); }
    // A467 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A469 STA ($C6),Y
    if !m.write_at(m.pointer(0xC6) + y & 0xFFFF, a) { return out(m, left - 19, a, x, y, n | f & !NZ, 0xA469) }
    // A46B STA ($C8),Y
    if !m.write_at(m.pointer(0xC8) + y & 0xFFFF, a) { return out(m, left - 25, a, x, y, n | f & !NZ, 0xA46B) }
    // A46D STA ($CA),Y
    if !m.write_at(m.pointer(0xCA) + y & 0xFFFF, a) { return out(m, left - 31, a, x, y, n | f & !NZ, 0xA46D) }
    // A46F STA ($CC),Y
    if !m.write_at(m.pointer(0xCC) + y & 0xFFFF, a) { return out(m, left - 37, a, x, y, n | f & !NZ, 0xA46F) }
    // A471 JSR $9D2A
    m.push(0xA4); m.push(0x73);
    return u9d2a(m, left - 49, a, x, y, n | f & !NZ);
}

pub(super) fn ua474(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA474); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A474 JSR $A3E1
    m.push(0xA4); m.push(0x76);
    return ua3e1(m, left - 6, a, x, y, f);
}

pub(super) fn ua477(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA477); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A477 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // A479 LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // A47B STA $652A,Y
    m.set_s(y + 0x052A, a);
    // A47E RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | f & !NZ, 0xA47E) }; return to(m, left - 16, a, x, y, n | f & !NZ, t);
}

/// Mode1Menu_Init_Sub1Palettes
pub(super) fn ua47f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA47F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A47F LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A481 STA $16
    m.set_w(0x16, a);
    // A483 JSR $6DF1
    m.push(0xA4); m.push(0x85);
    return to(m, left - 11, a, x, y, n | f & !NZ, 0x6DF1);
}

pub(super) fn ua486(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xA486); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A486 LDY #$0B
    let t = 0x0B;
    y = t; n = t;
    // A488 LDX #$00
    let t = 0x00;
    x = t; n = t;
    return ua48a(m, left - 4, a, x, y, n | f & !NZ);
}

/// Mode1Menu_Init_Sub1Palettes@LoopSlot
pub(super) fn ua48a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 51 { return out(m, left, a, x, y, f, 0xA48A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A48A TYA
    a = y; n = a;
    // A48B PHA
    m.push(a);
    // A48C LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 5, a, x, y, n | f & !NZ, 0xA48C) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A48E TAY
    y = a; n = y;
    // A48F LDA $A287,Y
    let t = m.p(y + 0x0A287); left -= (y + 0x87 >> 8) as i32;
    a = t; n = t;
    // A492 STA $6804,X
    m.set_s(x + 0x0804, a);
    // A495 PLA
    a = m.pull(); n = a;
    // A496 CLC
    c = 0;
    // A497 ADC #$28
    let t = 0x28;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A499 TAY
    y = a; n = y;
    // A49A TXA
    a = x; n = a;
    // A49B CLC
    c = 0;
    // A49C ADC #$04
    let t = 0x04;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A49E TAX
    x = a; n = x;
    // A49F CPX #$0C
    let t = 0x0C;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A4A1 BCC $A48A
    if c == 0 { return ua48a(m, left - 44, a, x, y, n | c << 16 | v); }
    // A4A3 JSR $6DB7
    m.push(0xA4); m.push(0xA5);
    return to(m, left - 49, a, x, y, n | c << 16 | v, 0x6DB7);
}

pub(super) fn ua4a6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA4A6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4A6 LDA #$12
    let t = 0x12;
    a = t; n = t;
    // A4A8 STA $14
    m.set_w(0x14, a);
    // A4AA INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A4AC JSR $E46D
    m.push(0xA4); m.push(0xAE);
    return bank7::ue46d(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn ua4af(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA4AF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4AF LDY #$04
    let t = 0x04;
    y = t; n = t;
    // A4B1 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A4B3 STA $0529
    m.set_w(0x529, a);
    return ua4b6(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ua4b6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xA4B6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4B6 STA $0621,Y
    m.set_w(y + 0x0621, a);
    // A4B9 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A4BA BPL $A4B6
    if n & N == 0 { return ua4b6(m, left - 10, a, x, y, n | f & !NZ); }
    // A4BC RTS
    let Some(t) = m.pull_return() else { return out(m, left - 9, a, x, y, n | f & !NZ, 0xA4BC) }; return to(m, left - 15, a, x, y, n | f & !NZ, t);
}

/// Mode1Menu_Init_Sub2Tiles
pub(super) fn ua4bd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA4BD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4BD LDA #$14
    let t = 0x14;
    a = t; n = t;
    // A4BF STA $14
    m.set_w(0x14, a);
    // A4C1 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A4C3 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | f & !NZ, 0xA4C3) }; return to(m, left - 16, a, x, y, n | f & !NZ, t);
}

/// Mode1Menu_Init_Sub3SlotLine
pub(super) fn ua4c4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xA4C4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4C4 LDY #$1F
    let t = 0x1F;
    y = t; n = t;
    return ua4c6(m, left - 2, a, x, y, n | f & !NZ);
}

/// Mode1Menu_Init_Sub3SlotLine@CopySlotLineTemplate
pub(super) fn ua4c6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xA4C6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4C6 LDA $A254,Y
    let t = m.p(y + 0x0A254); left -= (y + 0x54 >> 8) as i32;
    a = t; n = t;
    // A4C9 STA $0302,Y
    m.set_w(y + 0x0302, a);
    // A4CC DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A4CD BPL $A4C6
    if n & N == 0 { return ua4c6(m, left - 14, a, x, y, n | f & !NZ); }
    // A4CF LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    return ua4d1(m, left - 16, a, x, y, n | f & !NZ);
}

/// Mode1Menu_Init_Sub3SlotLine@OffsetSlotLineAddr
pub(super) fn ua4d1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 55 { return out(m, left, a, x, y, f, 0xA4D1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4D1 LDA $0303
    let t = m.w(0x303);
    a = t; n = t;
    // A4D4 CLC
    c = 0;
    // A4D5 ADC #$60
    let t = 0x60;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A4D7 STA $0303
    m.set_w(0x303, a);
    // A4DA LDA $0317
    let t = m.w(0x317);
    a = t; n = t;
    // A4DD CLC
    c = 0;
    // A4DE ADC #$60
    let t = 0x60;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A4E0 STA $0317
    m.set_w(0x317, a);
    // A4E3 LDA $0302
    let t = m.w(0x302);
    a = t; n = t;
    // A4E6 ADC #$00
    let t = 0x00;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A4E8 STA $0302
    m.set_w(0x302, a);
    // A4EB STA $0316
    m.set_w(0x316, a);
    // A4EE DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A4EF BPL $A4D1
    if n & N == 0 { return ua4d1(m, left - 43, a, x, y, n | c << 16 | v); }
    // A4F1 LDA $16
    let t = m.w(0x16);
    a = t; n = t;
    // A4F3 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A4F4 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A4F5 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A4F6 TAX
    x = a; n = x;
    // A4F7 LDY #$03
    let t = 0x03;
    y = t; n = t;
    return ua4f9(m, left - 55, a, x, y, n | c << 16 | v);
}

/// Mode1Menu_Init_Sub3SlotLine@CopyName
pub(super) fn ua4f9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 51 { return out(m, left, a, x, y, f, 0xA4F9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4F9 LDA $0638,X
    let t = m.w(x + 0x0638); left -= (x + 0x38 >> 8) as i32;
    a = t; n = t;
    // A4FC STA $0302,Y
    m.set_w(y + 0x0302, a);
    // A4FF INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // A500 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A501 CPY #$0B
    let t = 0x0B;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // A503 BNE $A4F9
    if n & 0xFF != 0 { return ua4f9(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // A505 LDA $16
    let t = m.w(0x16);
    a = t; n = t;
    // A507 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A508 TAY
    y = a; n = y;
    // A509 LDA $0650,Y
    let t = m.w(y + 0x0650); left -= (y + 0x50 >> 8) as i32;
    a = t; n = t;
    // A50C STA $0E
    m.set_w(0x0E, a);
    // A50E INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A50F LDA $0650,Y
    let t = m.w(y + 0x0650); left -= (y + 0x50 >> 8) as i32;
    a = t; n = t;
    // A512 STA $0F
    m.set_w(0x0F, a);
    // A514 LDY #$0C
    let t = 0x0C;
    y = t; n = t;
    // A516 JSR $6E79
    m.push(0xA5); m.push(0x18);
    return to(m, left - 48, a, x, y, n | c << 16 | f & V, 0x6E79);
}

pub(super) fn ua519(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA519); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A519 INC $16
    let i = 0x16; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A51B INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A51D RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | f & !NZ, 0xA51D) }; return to(m, left - 16, a, x, y, n | f & !NZ, t);
}

/// Mode1Menu_Init_Sub6DeathCounts
pub(super) fn ua51e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xA51E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A51E LDY #$12
    let t = 0x12;
    y = t; n = t;
    return ua520(m, left - 2, a, x, y, n | f & !NZ);
}

/// Mode1Menu_Init_Sub6DeathCounts@CopyTemplate
pub(super) fn ua520(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xA520); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A520 LDA $A274,Y
    let t = m.p(y + 0x0A274); left -= (y + 0x74 >> 8) as i32;
    a = t; n = t;
    // A523 STA $0302,Y
    m.set_w(y + 0x0302, a);
    // A526 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A527 BPL $A520
    if n & N == 0 { return ua520(m, left - 14, a, x, y, n | f & !NZ); }
    // A529 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A52B STA $0A
    m.set_w(0x0A, a);
    // A52D LDA #$03
    let t = 0x03;
    a = t; n = t;
    // A52F STA $0B
    m.set_w(0x0B, a);
    return ua531(m, left - 23, a, x, y, n | f & !NZ);
}

/// Mode1Menu_Init_Sub6DeathCounts@LoopSlot
pub(super) fn ua531(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xA531); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A531 LDY $0A
    let t = m.w(0x0A);
    y = t; n = t;
    // A533 LDA $0630,Y
    let t = m.w(y + 0x0630); left -= (y + 0x30 >> 8) as i32;
    a = t; n = t;
    // A536 JSR $6E55
    m.push(0xA5); m.push(0x38);
    return to(m, left - 13, a, x, y, n | f & !NZ, 0x6E55);
}

pub(super) fn ua539(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 53 { return out(m, left, a, x, y, f, 0xA539); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A539 LDX $0B
    let t = m.w(0x0B);
    x = t; n = t;
    // A53B LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // A53D STA $0302,X
    m.set_w(x + 0x0302, a);
    // A540 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // A542 STA $0303,X
    m.set_w(x + 0x0303, a);
    // A545 LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // A547 BNE $A562
    if n & 0xFF != 0 { return ua562(m, left - 25, a, x, y, n | f & !NZ); }
    // A549 LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // A54B CMP #$24
    let t = 0x24;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A54D BNE $A560
    if n & 0xFF != 0 { return ua560(m, left - 32, a, x, y, n | c << 16 | f & V); }
    // A54F LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // A551 CMP #$24
    let t = 0x24;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A553 BNE $A560
    if n & 0xFF != 0 { return ua560(m, left - 39, a, x, y, n | c << 16 | f & V); }
    // A555 LDY $0A
    let t = m.w(0x0A);
    y = t; n = t;
    // A557 LDA $0633,Y
    let t = m.w(y + 0x0633); left -= (y + 0x33 >> 8) as i32;
    a = t; n = t;
    // A55A BNE $A560
    if n & 0xFF != 0 { return ua560(m, left - 48, a, x, y, n | c << 16 | f & V); }
    // A55C LDA #$24
    let t = 0x24;
    a = t; n = t;
    // A55E BNE $A562
    if n & 0xFF != 0 { return ua562(m, left - 52, a, x, y, n | c << 16 | f & V); }
    return ua560(m, left - 51, a, x, y, n | c << 16 | f & V);
}

/// Mode1Menu_Init_Sub6DeathCounts@Emit0
pub(super) fn ua560(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xA560); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A560 LDA #$00
    let t = 0x00;
    a = t; n = t;
    return ua562(m, left - 2, a, x, y, n | f & !NZ);
}

/// Mode1Menu_Init_Sub6DeathCounts@EmitChar
pub(super) fn ua562(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0xA562); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A562 STA $0304,X
    m.set_w(x + 0x0304, a);
    // A565 TXA
    a = x; n = a;
    // A566 CLC
    c = 0;
    // A567 ADC #$06
    let t = 0x06;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A569 STA $0B
    m.set_w(0x0B, a);
    // A56B INC $0A
    let i = 0x0A; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A56D LDA $0A
    let t = m.w(0x0A);
    a = t; n = t;
    // A56F CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A571 BNE $A531
    if n & 0xFF != 0 { return ua531(m, left - 27, a, x, y, n | c << 16 | v); }
    // A573 LDY #$FF
    let t = 0xFF;
    y = t; n = t;
    // A575 STY $16
    m.set_w(0x16, y);
    // A577 STY $0526
    m.set_w(0x526, y);
    return ua57a(m, left - 35, a, x, y, n | c << 16 | v);
}

/// Mode1Menu_Init_Sub6DeathCounts@FindActiveSlot
pub(super) fn ua57a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xA57A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A57A INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A57B INC $16
    let i = 0x16; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A57D LDA $0633,Y
    let t = m.w(y + 0x0633); left -= (y + 0x33 >> 8) as i32;
    a = t; n = t;
    // A580 BEQ $A57A
    if n & 0xFF == 0 { return ua57a(m, left - 14, a, x, y, n | f & !NZ); }
    // A582 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A584 STA $13
    m.set_w(0x13, a);
    // A586 INC $11
    let i = 0x11; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A588 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 23, a, x, y, n | f & !NZ, 0xA588) }; return to(m, left - 29, a, x, y, n | f & !NZ, t);
}

/// Mode1Menu_Update
pub(super) fn ua591(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xA591); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A591 LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // A593 JSR $E5E2
    m.push(0xA5); m.push(0x95);
    return bank7::ue5e2(m, left - 9, a, x, y, n | f & !NZ);
}

/// Mode1Menu_Update_Sub0Choose
pub(super) fn ua59a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xA59A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A59A LDA $F8
    let t = m.w(0xF8);
    a = t; n = t;
    // A59C AND #$10
    let t = 0x10;
    a &= t; n = a;
    // A59E BNE $A5DC
    if n & 0xFF != 0 { return ua5dc(m, left - 8, a, x, y, n | f & !NZ); }
    // A5A0 LDA $F8
    let t = m.w(0xF8);
    a = t; n = t;
    // A5A2 AND #$20
    let t = 0x20;
    a &= t; n = a;
    // A5A4 BEQ $A5B7
    if n & 0xFF == 0 { return ua5b7(m, left - 15, a, x, y, n | f & !NZ); }
    return ua5a6(m, left - 14, a, x, y, n | f & !NZ);
}

/// Mode1Menu_Update_Sub0Choose@ChangeSelection
pub(super) fn ua5a6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xA5A6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5A6 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // A5A8 STA $0602
    m.set_w(0x602, a);
    // A5AB INC $16
    let i = 0x16; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A5AD LDA $16
    let t = m.w(0x16);
    a = t; n = t;
    // A5AF CMP #$05
    let t = 0x05;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A5B1 BNE $A5B7
    if n & 0xFF != 0 { return ua5b7(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // A5B3 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A5B5 STA $16
    m.set_w(0x16, a);
    return ua5b7(m, left - 23, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua5b7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA5B7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5B7 LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // A5B9 LDA $0633,Y
    let t = m.w(y + 0x0633); left -= (y + 0x33 >> 8) as i32;
    a = t; n = t;
    // A5BC BEQ $A5A6
    if n & 0xFF == 0 { return ua5a6(m, left - 10, a, x, y, n | f & !NZ); }
    // A5BE LDY #$02
    let t = 0x02;
    y = t; n = t;
    return ua5c0(m, left - 11, a, x, y, n | f & !NZ);
}

/// Mode1Menu_Update_Sub0Choose@WriteCursorSprite
pub(super) fn ua5c0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 39 { return out(m, left, a, x, y, f, 0xA5C0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5C0 LDA $A589,Y
    let t = m.p(y + 0x0A589); left -= (y + 0x89 >> 8) as i32;
    a = t; n = t;
    // A5C3 STA $0201,Y
    m.set_w(y + 0x0201, a);
    // A5C6 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A5C7 BPL $A5C0
    if n & N == 0 { return ua5c0(m, left - 14, a, x, y, n | f & !NZ); }
    // A5C9 LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // A5CB LDA $A58C,Y
    let t = m.p(y + 0x0A58C); left -= (y + 0x8C >> 8) as i32;
    a = t; n = t;
    // A5CE STA $0200
    m.set_w(0x200, a);
    // A5D1 LDA #$58
    let t = 0x58;
    a = t; n = t;
    // A5D3 STA $01
    m.set_w(0x01, a);
    // A5D5 LDA #$30
    let t = 0x30;
    a = t; n = t;
    // A5D7 STA $00
    m.set_w(0x00, a);
    // A5D9 JMP $A638
    return ua638(m, left - 37, a, x, y, n | f & !NZ);
}

/// Mode1Menu_Update_Sub0Choose@Exit
pub(super) fn ua5dc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA5DC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5DC INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A5DE RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0xA5DE) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// Mode1Menu_Update_Sub1Load
pub(super) fn ua5df(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xA5DF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5DF LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A5E1 STA $0607
    m.set_w(0x607, a);
    // A5E4 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A5E6 STA $10
    m.set_w(0x10, a);
    // A5E8 STA $0656
    m.set_w(0x656, a);
    // A5EB JSR $E625
    m.push(0xA5); m.push(0xED);
    return bank7::ue625(m, left - 21, a, x, y, n | f & !NZ);
}

pub(super) fn ua5ee(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xA5EE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5EE LDA $16
    let t = m.w(0x16);
    a = t; n = t;
    // A5F0 CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A5F2 BCC $A5FE
    if c == 0 { return ua5fe(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // A5F4 LDA $16
    let t = m.w(0x16);
    a = t; n = t;
    // A5F6 CLC
    c = 0;
    // A5F7 ADC #$0B
    let t = 0x0B;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A5F9 STA $12
    m.set_w(0x12, a);
    // A5FB JMP $EBA3
    return bank7::ueba3(m, left - 20, a, x, y, n | c << 16 | v);
}

/// Mode1Menu_Update_Sub1Load@ChoseSlot
pub(super) fn ua5fe(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA5FE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5FE JSR $E625
    m.push(0xA6); m.push(0x00);
    return bank7::ue625(m, left - 6, a, x, y, f);
}

pub(super) fn ua601(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA601); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A601 JSR $6DF1
    m.push(0xA6); m.push(0x03);
    return to(m, left - 6, a, x, y, f, 0x6DF1);
}

pub(super) fn ua604(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xA604); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A604 LDY #$27
    let t = 0x27;
    y = t; n = t;
    return ua606(m, left - 2, a, x, y, n | f & !NZ);
}

/// Mode1Menu_Update_Sub1Load@CopyItems
pub(super) fn ua606(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xA606); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A606 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA606) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A608 STA $0657,Y
    m.set_w(y + 0x0657, a);
    // A60B DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A60C BPL $A606
    if n & N == 0 { return ua606(m, left - 15, a, x, y, n | f & !NZ); }
    // A60E LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A610 STA $052E
    m.set_w(0x52E, a);
    // A613 STA $AC
    m.set_w(0xAC, a);
    // A615 STA $066C
    m.set_w(0x66C, a);
    // A618 TAY
    y = a; n = y;
    return ua619(m, left - 29, a, x, y, n | f & !NZ);
}

/// Mode1Menu_Update_Sub1Load@CopyWorldFlags
pub(super) fn ua619(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xA619); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A619 LDA ($02),Y
    let p = m.pointer(0x02); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA619) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A61B STA ($0E),Y
    if !m.write_at(m.pointer(0x0E) + y & 0xFFFF, a) { return out(m, left - 5, a, x, y, n | f & !NZ, 0xA61B) }
    // A61D INC $02
    let i = 0x02; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A61F BNE $A623
    if n & 0xFF != 0 { return ua623(m, left - 19, a, x, y, n | f & !NZ); }
    // A621 INC $03
    let i = 0x03; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua623(m, left - 23, a, x, y, n | f & !NZ);
}

pub(super) fn ua623(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA623); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A623 INC $0E
    let i = 0x0E; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A625 BNE $A629
    if n & 0xFF != 0 { return ua629(m, left - 8, a, x, y, n | f & !NZ); }
    // A627 INC $0F
    let i = 0x0F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua629(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn ua629(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xA629); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A629 LDA $0E
    let t = m.w(0x0E);
    a = t; n = t;
    // A62B CMP #$FF
    let t = 0xFF;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A62D BNE $A619
    if n & 0xFF != 0 { return ua619(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // A62F LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // A631 CMP #$07
    let t = 0x07;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A633 BNE $A619
    if n & 0xFF != 0 { return ua619(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // A635 JMP $EBA1
    return bank7::ueba1(m, left - 17, a, x, y, n | c << 16 | f & V);
}

/// Mode1Menu_WriteLinkSprites
pub(super) fn ua638(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xA638); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A638 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // A63A STA $02
    m.set_w(0x02, a);
    // A63C LDA #$0A
    let t = 0x0A;
    a = t; n = t;
    // A63E STA $03
    m.set_w(0x03, a);
    // A640 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A642 JSR $7988
    m.push(0xA6); m.push(0x44);
    return to(m, left - 18, a, x, y, n | f & !NZ, 0x7988);
}

pub(super) fn ua645(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA645); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A645 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // A647 STA $0343
    m.set_w(0x343, a);
    return ua64a(m, left - 6, a, x, y, n | f & !NZ);
}

/// Mode1Menu_WriteLinkSprites@LoopSlot
pub(super) fn ua64a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 42 { return out(m, left, a, x, y, f, 0xA64A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A64A LDA $0343
    let t = m.w(0x343);
    a = t; n = t;
    // A64D CLC
    c = 0;
    // A64E ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A650 STA $0343
    m.set_w(0x343, a);
    // A653 CLC
    c = 0;
    // A654 ADC #$04
    let t = 0x04;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A656 STA $0344
    m.set_w(0x344, a);
    // A659 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // A65B STA $07
    m.set_w(0x07, a);
    // A65D LDA #$08
    let t = 0x08;
    a = t; n = t;
    // A65F STA $0A
    m.set_w(0x0A, a);
    // A661 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // A663 PHA
    m.push(a);
    // A664 JSR $7885
    m.push(0xA6); m.push(0x66);
    return to(m, left - 42, a, x, y, n | c << 16 | v, 0x7885);
}

pub(super) fn ua667(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 61 { return out(m, left, a, x, y, f, 0xA667); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A667 TAX
    x = a; n = x;
    // A668 PLA
    a = m.pull(); n = a;
    // A669 STA $00
    m.set_w(0x00, a);
    // A66B LDY $04
    let t = m.w(0x04);
    y = t; n = t;
    // A66D LDA $062D,Y
    let t = m.w(y + 0x062D); left -= (y + 0x2D >> 8) as i32;
    a = t; n = t;
    // A670 BEQ $A68F
    if n & 0xFF == 0 { return ua68f(m, left - 19, a, x, y, n | f & !NZ); }
    // A672 LDY $0343
    let t = m.w(0x343);
    y = t; n = t;
    // A675 LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // A677 SEC
    c = 1;
    // A678 SBC #$03
    let t = 0x03;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A67A STA $0280,Y
    m.set_w(y + 0x0280, a);
    // A67D LDA #$20
    let t = 0x20;
    a = t; n = t;
    // A67F STA $0281,Y
    m.set_w(y + 0x0281, a);
    // A682 LDA #$03
    let t = 0x03;
    a = t; n = t;
    // A684 STA $0282,Y
    m.set_w(y + 0x0282, a);
    // A687 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // A689 CLC
    c = 0;
    // A68A ADC #$0C
    let t = 0x0C;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A68C STA $0283,Y
    m.set_w(y + 0x0283, a);
    return ua68f(m, left - 60, a, x, y, n | c << 16 | v);
}

/// Mode1Menu_WriteLinkSprites@NextSlot
pub(super) fn ua68f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0xA68F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A68F LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // A691 CLC
    c = 0;
    // A692 ADC #$18
    let t = 0x18;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A694 STA $01
    m.set_w(0x01, a);
    // A696 INC $04
    let i = 0x04; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A698 INC $05
    let i = 0x05; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A69A LDA $04
    let t = m.w(0x04);
    a = t; n = t;
    // A69C CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A69E BNE $A64A
    if n & 0xFF != 0 { return ua64a(m, left - 28, a, x, y, n | c << 16 | v); }
    // A6A0 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 27, a, x, y, n | c << 16 | v, 0xA6A0) }; return to(m, left - 33, a, x, y, n | c << 16 | v, t);
}

/// ModeDSave_Update
pub(super) fn ua6ad(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xA6AD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6AD LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // A6AF JSR $E5E2
    m.push(0xA6); m.push(0xB1);
    return bank7::ue5e2(m, left - 9, a, x, y, n | f & !NZ);
}

/// ModeDSave_Update_Sub0BuildFileB
pub(super) fn ua6b8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA6B8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6B8 JSR $9D2A
    m.push(0xA6); m.push(0xBA);
    return u9d2a(m, left - 6, a, x, y, f);
}

pub(super) fn ua6bb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA6BB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6BB JSR $A437
    m.push(0xA6); m.push(0xBD);
    return ua437(m, left - 6, a, x, y, f);
}

pub(super) fn ua6be(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA6BE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6BE JSR $9D2A
    m.push(0xA6); m.push(0xC0);
    return u9d2a(m, left - 6, a, x, y, f);
}

pub(super) fn ua6c1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA6C1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6C1 JSR $6DF1
    m.push(0xA6); m.push(0xC3);
    return to(m, left - 6, a, x, y, f, 0x6DF1);
}

pub(super) fn ua6c4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xA6C4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6C4 LDY #$27
    let t = 0x27;
    y = t; n = t;
    return ua6c6(m, left - 2, a, x, y, n | f & !NZ);
}

/// ModeDSave_Update_Sub0BuildFileB@CopyItems
pub(super) fn ua6c6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 66 { return out(m, left, a, x, y, f, 0xA6C6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6C6 LDA $0657,Y
    let t = m.w(y + 0x0657); left -= (y + 0x57 >> 8) as i32;
    a = t; n = t;
    // A6C9 STA ($C0),Y
    if !m.write_at(m.pointer(0xC0) + y & 0xFFFF, a) { return out(m, left - 4, a, x, y, n | f & !NZ, 0xA6C9) }
    // A6CB DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A6CC BPL $A6C6
    if n & N == 0 { return ua6c6(m, left - 15, a, x, y, n | f & !NZ); }
    // A6CE LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // A6D0 LDA $0630,Y
    let t = m.w(y + 0x0630); left -= (y + 0x30 >> 8) as i32;
    a = t; n = t;
    // A6D3 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // A6D5 STA ($CA),Y
    if !m.write_at(m.pointer(0xCA) + y & 0xFFFF, a) { return out(m, left - 23, a, x, y, n | f & !NZ, 0xA6D5) }
    // A6D7 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // A6D9 STA ($C6),Y
    if !m.write_at(m.pointer(0xC6) + y & 0xFFFF, a) { return out(m, left - 31, a, x, y, n | f & !NZ, 0xA6D9) }
    // A6DB LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // A6DD STA $0633,Y
    m.set_w(y + 0x0633, a);
    // A6E0 LDA $062D,Y
    let t = m.w(y + 0x062D); left -= (y + 0x2D >> 8) as i32;
    a = t; n = t;
    // A6E3 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // A6E5 STA ($CC),Y
    if !m.write_at(m.pointer(0xCC) + y & 0xFFFF, a) { return out(m, left - 51, a, x, y, n | f & !NZ, 0xA6E5) }
    // A6E7 JSR $A80C
    m.push(0xA6); m.push(0xE9);
    return ua80c(m, left - 63, a, x, y, n | f & !NZ);
}

pub(super) fn ua6ea(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xA6EA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6EA LDY #$07
    let t = 0x07;
    y = t; n = t;
    return ua6ec(m, left - 2, a, x, y, n | f & !NZ);
}

/// ModeDSave_Update_Sub0BuildFileB@CopyName
pub(super) fn ua6ec(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 59 { return out(m, left, a, x, y, f, 0xA6EC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6EC LDA ($0C),Y
    let p = m.pointer(0x0C); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA6EC) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A6EE STA ($C4),Y
    if !m.write_at(m.pointer(0xC4) + y & 0xFFFF, a) { return out(m, left - 5, a, x, y, n | f & !NZ, 0xA6EE) }
    // A6F0 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A6F1 BPL $A6EC
    if n & N == 0 { return ua6ec(m, left - 16, a, x, y, n | f & !NZ); }
    // A6F3 LDA $066F
    let t = m.w(0x66F);
    a = t; n = t;
    // A6F6 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // A6F8 PHA
    m.push(a);
    // A6F9 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A6FA LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A6FB LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A6FC LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A6FD STA $0A
    m.set_w(0x0A, a);
    // A6FF PLA
    a = m.pull(); n = a;
    // A700 ORA $0A
    let t = m.w(0x0A);
    a |= t; n = a;
    // A702 STA $066F
    m.set_w(0x66F, a);
    // A705 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // A707 STA $0670
    m.set_w(0x670, a);
    // A70A JSR $A819
    m.push(0xA7); m.push(0x0C);
    return ua819(m, left - 58, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua70d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xA70D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A70D LDY #$00
    let t = 0x00;
    y = t; n = t;
    return ua70f(m, left - 2, a, x, y, n | f & !NZ);
}

/// ModeDSave_Update_Sub0BuildFileB@CopyWorldFlags
pub(super) fn ua70f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xA70F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A70F LDA ($0E),Y
    let p = m.pointer(0x0E); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA70F) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A711 STA ($C2),Y
    if !m.write_at(m.pointer(0xC2) + y & 0xFFFF, a) { return out(m, left - 5, a, x, y, n | f & !NZ, 0xA711) }
    // A713 INC $C2
    let i = 0xC2; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A715 BNE $A719
    if n & 0xFF != 0 { return ua719(m, left - 19, a, x, y, n | f & !NZ); }
    // A717 INC $C3
    let i = 0xC3; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua719(m, left - 23, a, x, y, n | f & !NZ);
}

pub(super) fn ua719(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA719); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A719 INC $0E
    let i = 0x0E; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A71B BNE $A71F
    if n & 0xFF != 0 { return ua71f(m, left - 8, a, x, y, n | f & !NZ); }
    // A71D INC $0F
    let i = 0x0F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua71f(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn ua71f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xA71F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A71F LDA $0E
    let t = m.w(0x0E);
    a = t; n = t;
    // A721 CMP #$FF
    let t = 0xFF;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A723 BNE $A70F
    if n & 0xFF != 0 { return ua70f(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // A725 LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // A727 CMP #$07
    let t = 0x07;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A729 BNE $A70F
    if n & 0xFF != 0 { return ua70f(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // A72B JSR $9D2A
    m.push(0xA7); m.push(0x2D);
    return u9d2a(m, left - 20, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua72e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA72E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A72E JSR $A3C8
    m.push(0xA7); m.push(0x30);
    return ua3c8(m, left - 6, a, x, y, f);
}

pub(super) fn ua731(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA731); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A731 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A733 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0xA733) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// ModeDSave_Update_Sub1Commit
pub(super) fn ua734(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA734); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A734 LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // A736 LDA $652A,Y
    let t = m.s(y + 0x052A); left -= (y + 0x2A >> 8) as i32;
    a = t; n = t;
    // A739 BNE $A757
    if n & 0xFF != 0 { return ua757(m, left - 10, a, x, y, n | f & !NZ); }
    // A73B JSR $9D2A
    m.push(0xA7); m.push(0x3D);
    return u9d2a(m, left - 15, a, x, y, n | f & !NZ);
}

pub(super) fn ua73e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA73E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A73E JSR $A3E1
    m.push(0xA7); m.push(0x40);
    return ua3e1(m, left - 6, a, x, y, f);
}

pub(super) fn ua741(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0xA741); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A741 LDA $16
    let t = m.w(0x16);
    a = t; n = t;
    // A743 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A744 TAY
    y = a; n = y;
    // A745 LDA $6D9C,Y
    let t = m.s(y + 0x0D9C); left -= (y + 0x9C >> 8) as i32;
    a = t; n = t;
    // A748 CMP $CE
    let t = m.w(0xCE);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A74A BNE $A75A
    if n & 0xFF != 0 { return ua75a(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // A74C INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A74D LDA $6D9C,Y
    let t = m.s(y + 0x0D9C); left -= (y + 0x9C >> 8) as i32;
    a = t; n = t;
    // A750 CMP $CF
    let t = m.w(0xCF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A752 BNE $A75A
    if n & 0xFF != 0 { return ua75a(m, left - 28, a, x, y, n | c << 16 | f & V); }
    // A754 JSR $A764
    m.push(0xA7); m.push(0x56);
    return ua764(m, left - 33, a, x, y, n | c << 16 | f & V);
}

/// ModeDSave_Update_Sub1Commit@IncSubmode
pub(super) fn ua757(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA757); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A757 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A759 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0xA759) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// ModeDSave_Update_Sub1Commit@DiscardFileB
pub(super) fn ua75a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xA75A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A75A LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // A75C LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // A75E STA $652A,Y
    m.set_s(y + 0x052A, a);
    // A761 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A763 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 15, a, x, y, n | f & !NZ, 0xA763) }; return to(m, left - 21, a, x, y, n | f & !NZ, t);
}

/// Save_CopyFileBToFileA
pub(super) fn ua764(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 41 { return out(m, left, a, x, y, f, 0xA764); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A764 LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // A766 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A768 STA $651E,Y
    m.set_s(y + 0x051E, a);
    // A76B STA $6521,Y
    m.set_s(y + 0x0521, a);
    // A76E TYA
    a = y; n = a;
    // A76F ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A770 TAY
    y = a; n = y;
    // A771 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A773 STA $6524,Y
    m.set_s(y + 0x0524, a);
    // A776 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A777 STA $6524,Y
    m.set_s(y + 0x0524, a);
    // A77A JSR $9D2A
    m.push(0xA7); m.push(0x7C);
    return u9d2a(m, left - 41, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua77d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA77D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A77D JSR $6DF1
    m.push(0xA7); m.push(0x7F);
    return to(m, left - 6, a, x, y, f, 0x6DF1);
}

pub(super) fn ua780(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xA780); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A780 LDY #$27
    let t = 0x27;
    y = t; n = t;
    return ua782(m, left - 2, a, x, y, n | f & !NZ);
}

/// Save_CopyFileBToFileA@CopyItems
pub(super) fn ua782(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 125 { return out(m, left, a, x, y, f, 0xA782); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A782 LDA ($C0),Y
    let p = m.pointer(0xC0); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA782) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A784 STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 5, a, x, y, n | f & !NZ, 0xA784) }
    // A786 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A787 BPL $A782
    if n & N == 0 { return ua782(m, left - 16, a, x, y, n | f & !NZ); }
    // A789 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // A78B LDA ($C6),Y
    let p = m.pointer(0xC6); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 17, a, x, y, n | f & !NZ, 0xA78B) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A78D STA ($06),Y
    if !m.write_at(m.pointer(0x06) + y & 0xFFFF, a) { return out(m, left - 22, a, x, y, n | f & !NZ, 0xA78D) }
    // A78F LDA ($C8),Y
    let p = m.pointer(0xC8); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 28, a, x, y, n | f & !NZ, 0xA78F) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A791 STA ($08),Y
    if !m.write_at(m.pointer(0x08) + y & 0xFFFF, a) { return out(m, left - 33, a, x, y, n | f & !NZ, 0xA791) }
    // A793 LDA ($CA),Y
    let p = m.pointer(0xCA); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 39, a, x, y, n | f & !NZ, 0xA793) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A795 STA ($0A),Y
    if !m.write_at(m.pointer(0x0A) + y & 0xFFFF, a) { return out(m, left - 44, a, x, y, n | f & !NZ, 0xA795) }
    // A797 LDA ($CC),Y
    let p = m.pointer(0xCC); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 50, a, x, y, n | f & !NZ, 0xA797) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A799 STA ($0C),Y
    if !m.write_at(m.pointer(0x0C) + y & 0xFFFF, a) { return out(m, left - 55, a, x, y, n | f & !NZ, 0xA799) }
    // A79B LDA ($06),Y
    let p = m.pointer(0x06); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 61, a, x, y, n | f & !NZ, 0xA79B) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A79D PHA
    m.push(a);
    // A79E LDA ($0A),Y
    let p = m.pointer(0x0A); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 69, a, x, y, n | f & !NZ, 0xA79E) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A7A0 PHA
    m.push(a);
    // A7A1 LDA ($0C),Y
    let p = m.pointer(0x0C); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 77, a, x, y, n | f & !NZ, 0xA7A1) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A7A3 PHA
    m.push(a);
    // A7A4 LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // A7A6 PLA
    a = m.pull(); n = a;
    // A7A7 STA $062D,Y
    m.set_w(y + 0x062D, a);
    // A7AA PLA
    a = m.pull(); n = a;
    // A7AB STA $0630,Y
    m.set_w(y + 0x0630, a);
    // A7AE PLA
    a = m.pull(); n = a;
    // A7AF STA $0633,Y
    m.set_w(y + 0x0633, a);
    // A7B2 LDY #$07
    let t = 0x07;
    y = t; n = t;
    return ua7b4(m, left - 117, a, x, y, n | f & !NZ);
}

/// Save_CopyFileBToFileA@CopyName
pub(super) fn ua7b4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xA7B4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A7B4 LDA ($C4),Y
    let p = m.pointer(0xC4); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA7B4) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A7B6 STA ($04),Y
    if !m.write_at(m.pointer(0x04) + y & 0xFFFF, a) { return out(m, left - 5, a, x, y, n | f & !NZ, 0xA7B6) }
    // A7B8 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A7B9 BPL $A7B4
    if n & N == 0 { return ua7b4(m, left - 16, a, x, y, n | f & !NZ); }
    // A7BB LDY #$00
    let t = 0x00;
    y = t; n = t;
    return ua7bd(m, left - 17, a, x, y, n | f & !NZ);
}

/// Save_CopyFileBToFileA@CopyWorldFlags
pub(super) fn ua7bd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xA7BD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A7BD LDA ($C2),Y
    let p = m.pointer(0xC2); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA7BD) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A7BF STA ($02),Y
    if !m.write_at(m.pointer(0x02) + y & 0xFFFF, a) { return out(m, left - 5, a, x, y, n | f & !NZ, 0xA7BF) }
    // A7C1 INC $02
    let i = 0x02; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A7C3 BNE $A7C7
    if n & 0xFF != 0 { return ua7c7(m, left - 19, a, x, y, n | f & !NZ); }
    // A7C5 INC $03
    let i = 0x03; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua7c7(m, left - 23, a, x, y, n | f & !NZ);
}

pub(super) fn ua7c7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA7C7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A7C7 INC $C2
    let i = 0xC2; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A7C9 BNE $A7CD
    if n & 0xFF != 0 { return ua7cd(m, left - 8, a, x, y, n | f & !NZ); }
    // A7CB INC $C3
    let i = 0xC3; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua7cd(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn ua7cd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA7CD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A7CD INC $0E
    let i = 0x0E; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A7CF BNE $A7D3
    if n & 0xFF != 0 { return ua7d3(m, left - 8, a, x, y, n | f & !NZ); }
    // A7D1 INC $0F
    let i = 0x0F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua7d3(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn ua7d3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 75 { return out(m, left, a, x, y, f, 0xA7D3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A7D3 LDA $0E
    let t = m.w(0x0E);
    a = t; n = t;
    // A7D5 CMP #$FF
    let t = 0xFF;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A7D7 BNE $A7BD
    if n & 0xFF != 0 { return ua7bd(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // A7D9 LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // A7DB CMP #$07
    let t = 0x07;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A7DD BNE $A7BD
    if n & 0xFF != 0 { return ua7bd(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // A7DF LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // A7E1 LDA #$5A
    let t = 0x5A;
    a = t; n = t;
    // A7E3 STA $651E,Y
    m.set_s(y + 0x051E, a);
    // A7E6 LDA #$A5
    let t = 0xA5;
    a = t; n = t;
    // A7E8 STA $6521,Y
    m.set_s(y + 0x0521, a);
    // A7EB TYA
    a = y; n = a;
    // A7EC ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A7ED TAY
    y = a; n = y;
    // A7EE LDA $6D9C,Y
    let t = m.s(y + 0x0D9C); left -= (y + 0x9C >> 8) as i32;
    a = t; n = t;
    // A7F1 STA $6524,Y
    m.set_s(y + 0x0524, a);
    // A7F4 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A7F5 LDA $6D9C,Y
    let t = m.s(y + 0x0D9C); left -= (y + 0x9C >> 8) as i32;
    a = t; n = t;
    // A7F8 STA $6524,Y
    m.set_s(y + 0x0524, a);
    // A7FB LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // A7FD LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // A7FF STA $652A,Y
    m.set_s(y + 0x052A, a);
    // A802 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 67, a, x, y, n | c << 16 | f & V, 0xA802) }; return to(m, left - 73, a, x, y, n | c << 16 | f & V, t);
}

/// ModeDSave_Update_Sub2Leave
pub(super) fn ua803(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA803); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A803 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A805 STA $12
    m.set_w(0x12, a);
    // A807 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // A809 STA $13
    m.set_w(0x13, a);
    // A80B RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | f & !NZ, 0xA80B) }; return to(m, left - 16, a, x, y, n | f & !NZ, t);
}

/// Save_FetchSlotNameAddress
pub(super) fn ua80c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0xA80C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A80C LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // A80E LDA $A6A7,Y
    let t = m.p(y + 0x0A6A7); left -= (y + 0xA7 >> 8) as i32;
    a = t; n = t;
    // A811 STA $0C
    m.set_w(0x0C, a);
    // A813 LDA $A6AA,Y
    let t = m.p(y + 0x0A6AA); left -= (y + 0xAA >> 8) as i32;
    a = t; n = t;
    // A816 STA $0D
    m.set_w(0x0D, a);
    // A818 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 17, a, x, y, n | f & !NZ, 0xA818) }; return to(m, left - 23, a, x, y, n | f & !NZ, t);
}

/// Save_StoreSlotHearts
pub(super) fn ua819(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xA819); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A819 LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // A81B LDA $A6A1,Y
    let t = m.p(y + 0x0A6A1); left -= (y + 0xA1 >> 8) as i32;
    a = t; n = t;
    // A81E STA $0C
    m.set_w(0x0C, a);
    // A820 LDA $A6A4,Y
    let t = m.p(y + 0x0A6A4); left -= (y + 0xA4 >> 8) as i32;
    a = t; n = t;
    // A823 STA $0D
    m.set_w(0x0D, a);
    // A825 LDY #$01
    let t = 0x01;
    y = t; n = t;
    return ua827(m, left - 19, a, x, y, n | f & !NZ);
}

/// Save_StoreSlotHearts@CopyHearts
pub(super) fn ua827(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xA827); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A827 LDA $066F,Y
    let t = m.w(y + 0x066F); left -= (y + 0x6F >> 8) as i32;
    a = t; n = t;
    // A82A STA ($0C),Y
    if !m.write_at(m.pointer(0x0C) + y & 0xFFFF, a) { return out(m, left - 4, a, x, y, n | f & !NZ, 0xA82A) }
    // A82C DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A82D BPL $A827
    if n & N == 0 { return ua827(m, left - 15, a, x, y, n | f & !NZ); }
    // A82F RTS
    let Some(t) = m.pull_return() else { return out(m, left - 14, a, x, y, n | f & !NZ, 0xA82F) }; return to(m, left - 20, a, x, y, n | f & !NZ, t);
}

/// Mode13WinGame_Init_Full
pub(super) fn ua900(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xA900); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A900 LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // A902 JSR $E5E2
    m.push(0xA9); m.push(0x04);
    return bank7::ue5e2(m, left - 9, a, x, y, n | f & !NZ);
}

/// Mode13WinGame_Init_Sub0Curtain
pub(super) fn ua90f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA90F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A90F JSR $A921
    m.push(0xA9); m.push(0x11);
    return ua921(m, left - 6, a, x, y, f);
}

pub(super) fn ua912(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA912); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A912 LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // A914 BEQ $A958
    if n & 0xFF == 0 { return ua958(m, left - 6, a, x, y, n | f & !NZ); }
    // A916 JSR $E5F7
    m.push(0xA9); m.push(0x18);
    return bank7::ue5f7(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ua919(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA919); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A919 JSR $F231
    m.push(0xA9); m.push(0x1B);
    return bank7::uf231(m, left - 6, a, x, y, f);
}

pub(super) fn ua91c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xA91C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A91C LDX #$01
    let t = 0x01;
    x = t; n = t;
    // A91E JMP $79CA
    return to(m, left - 5, a, x, y, n | f & !NZ, 0x79CA);
}

/// Mode13WinGame_UpdateCurtain
pub(super) fn ua921(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xA921); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A921 LDA $28
    let t = m.w(0x28);
    a = t; n = t;
    // A923 BNE $A939
    if n & 0xFF != 0 { return ua939(m, left - 6, a, x, y, n | f & !NZ); }
    // A925 LDA $0609
    let t = m.w(0x609);
    a = t; n = t;
    // A928 BNE $A939
    if n & 0xFF != 0 { return ua939(m, left - 12, a, x, y, n | f & !NZ); }
    // A92A JSR $7240
    m.push(0xA9); m.push(0x2C);
    return to(m, left - 17, a, x, y, n | f & !NZ, 0x7240);
}

pub(super) fn ua92d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xA92D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A92D LDA $7C
    let t = m.w(0x7C);
    a = t; n = t;
    // A92F CMP #$11
    let t = 0x11;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A931 BCS $A939
    if c != 0 { return ua939(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // A933 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // A935 STA $28
    m.set_w(0x28, a);
    // A937 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua939(m, left - 17, a, x, y, n | c << 16 | f & V);
}

/// Mode13WinGame_UpdateCurtain@Exit
pub(super) fn ua939(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA939); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A939 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xA939) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode13WinGame_Init_Sub1ResetTextbox
pub(super) fn ua93f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xA93F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A93F LDY #$04
    let t = 0x04;
    y = t; n = t;
    return ua941(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn ua941(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0xA941); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A941 LDA $A93A,Y
    let t = m.p(y + 0x0A93A); left -= (y + 0x3A >> 8) as i32;
    a = t; n = t;
    // A944 STA $0302,Y
    m.set_w(y + 0x0302, a);
    // A947 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A948 BPL $A941
    if n & N == 0 { return ua941(m, left - 14, a, x, y, n | f & !NZ); }
    // A94A LDA #$A4
    let t = 0xA4;
    a = t; n = t;
    // A94C STA $045F
    m.set_w(0x45F, a);
    // A94F LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A951 STA $0416
    m.set_w(0x416, a);
    // A954 STA $AD
    m.set_w(0xAD, a);
    // A956 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua958(m, left - 33, a, x, y, n | f & !NZ);
}

/// Mode13WinGame_Init_Sub1_Return
pub(super) fn ua958(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA958); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A958 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xA958) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode13WinGame_Init_Sub2ThanksText
pub(super) fn ua97f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA97F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A97F JSR $A995
    m.push(0xA9); m.push(0x81);
    return ua995(m, left - 6, a, x, y, f);
}

pub(super) fn ua982(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xA982); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A982 LDA $AD
    let t = m.w(0xAD);
    a = t; n = t;
    // A984 BEQ $A98C
    if n & 0xFF == 0 { return ua98c(m, left - 6, a, x, y, n | f & !NZ); }
    // A986 LDA #$50
    let t = 0x50;
    a = t; n = t;
    // A988 STA $29
    m.set_w(0x29, a);
    // A98A INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua98c(m, left - 15, a, x, y, n | f & !NZ);
}

pub(super) fn ua98c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA98C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A98C RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xA98C) }; return to(m, left - 6, a, x, y, f, t);
}

/// Ending_UpdateThanksTextbox
pub(super) fn ua995(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA995); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A995 JSR $F231
    m.push(0xA9); m.push(0x97);
    return bank7::uf231(m, left - 6, a, x, y, f);
}

pub(super) fn ua998(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA998); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A998 LDA $29
    let t = m.w(0x29);
    a = t; n = t;
    // A99A BNE $A9F4
    if n & 0xFF != 0 { return ua9f4(m, left - 6, a, x, y, n | f & !NZ); }
    // A99C LDA #$06
    let t = 0x06;
    a = t; n = t;
    // A99E STA $29
    m.set_w(0x29, a);
    // A9A0 LDY #$04
    let t = 0x04;
    y = t; n = t;
    return ua9a2(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn ua9a2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xA9A2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A9A2 LDA $A98D,Y
    let t = m.p(y + 0x0A98D); left -= (y + 0x8D >> 8) as i32;
    a = t; n = t;
    // A9A5 STA $0302,Y
    m.set_w(y + 0x0302, a);
    // A9A8 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A9A9 BPL $A9A2
    if n & N == 0 { return ua9a2(m, left - 14, a, x, y, n | f & !NZ); }
    return ua9ab(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn ua9ab(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 80 { return out(m, left, a, x, y, f, 0xA9AB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A9AB LDA $045F
    let t = m.w(0x45F);
    a = t; n = t;
    // A9AE STA $0303
    m.set_w(0x303, a);
    // A9B1 INC $045F
    let i = 0x45F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A9B4 LDA #$59
    let t = 0x59;
    a = t; n = t;
    // A9B6 STA $00
    m.set_w(0x00, a);
    // A9B8 LDA #$A9
    let t = 0xA9;
    a = t; n = t;
    // A9BA STA $01
    m.set_w(0x01, a);
    // A9BC LDY $0416
    let t = m.w(0x416);
    y = t; n = t;
    // A9BF INC $0416
    let i = 0x416; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A9C2 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 34, a, x, y, n | f & !NZ, 0xA9C2) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A9C4 AND #$3F
    let t = 0x3F;
    a &= t; n = a;
    // A9C6 CMP #$25
    let t = 0x25;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A9C8 BEQ $A9AB
    if n & 0xFF == 0 { return ua9ab(m, left - 46, a, x, y, n | c << 16 | f & V); }
    // A9CA STA $0305
    m.set_w(0x305, a);
    // A9CD LDA #$10
    let t = 0x10;
    a = t; n = t;
    // A9CF STA $0604
    m.set_w(0x604, a);
    // A9D2 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 55, a, x, y, n | c << 16 | f & V, 0xA9D2) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A9D4 AND #$C0
    let t = 0xC0;
    a &= t; n = a;
    // A9D6 BEQ $A9F4
    if n & 0xFF == 0 { return ua9f4(m, left - 65, a, x, y, n | c << 16 | f & V); }
    // A9D8 LDY #$02
    let t = 0x02;
    y = t; n = t;
    // A9DA CMP #$C0
    let t = 0xC0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A9DC BEQ $A9E4
    if n & 0xFF == 0 { return ua9e4(m, left - 71, a, x, y, n | c << 16 | f & V); }
    // A9DE DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A9DF CMP #$40
    let t = 0x40;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A9E1 BEQ $A9E4
    if n & 0xFF == 0 { return ua9e4(m, left - 77, a, x, y, n | c << 16 | f & V); }
    // A9E3 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    return ua9e4(m, left - 78, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua9e4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xA9E4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A9E4 LDA $A992,Y
    let t = m.p(y + 0x0A992); left -= (y + 0x92 >> 8) as i32;
    a = t; n = t;
    // A9E7 STA $045F
    m.set_w(0x45F, a);
    // A9EA CPY #$02
    let t = 0x02;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // A9EC BNE $A9F4
    if n & 0xFF != 0 { return ua9f4(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // A9EE INC $AD
    let i = 0xAD; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A9F0 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A9F2 STA $AC
    m.set_w(0xAC, a);
    return ua9f4(m, left - 22, a, x, y, n | c << 16 | f & V);
}

/// Ending_UpdateThanksTextbox_Return
pub(super) fn ua9f4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA9F4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A9F4 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xA9F4) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode13WinGame_Init_Sub3Silence
pub(super) fn ua9f5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA9F5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A9F5 LDA $29
    let t = m.w(0x29);
    a = t; n = t;
    // A9F7 BNE $A9F4
    if n & 0xFF != 0 { return ua9f4(m, left - 6, a, x, y, n | f & !NZ); }
    // A9F9 JSR $6EE9
    m.push(0xA9); m.push(0xFB);
    return to(m, left - 11, a, x, y, n | f & !NZ, 0x6EE9);
}

pub(super) fn ua9fc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA9FC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A9FC INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A9FE RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0xA9FE) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// Mode13WinGame_Init_Sub4BeginUpdate
pub(super) fn ua9ff(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA9FF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A9FF LDA #$08
    let t = 0x08;
    a = t; n = t;
    // AA01 STA $050B
    m.set_w(0x50B, a);
    // AA04 JSR $6C90
    m.push(0xAA); m.push(0x06);
    return to(m, left - 12, a, x, y, n | f & !NZ, 0x6C90);
}

pub(super) fn uaa07(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xAA07); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA07 STA $0412
    m.set_w(0x412, a);
    // AA0A STA $0413
    m.set_w(0x413, a);
    // AA0D JMP $E5F7
    return bank7::ue5f7(m, left - 11, a, x, y, f);
}

/// Mode13WinGame_Update
pub(super) fn uaa10(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xAA10); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA10 LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // AA12 JSR $E5E2
    m.push(0xAA); m.push(0x14);
    return bank7::ue5e2(m, left - 9, a, x, y, n | f & !NZ);
}

/// Mode13WinGame_Update_Sub0Flash
pub(super) fn uaa23(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAA23); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA23 JSR $E5F7
    m.push(0xAA); m.push(0x25);
    return bank7::ue5f7(m, left - 6, a, x, y, f);
}

pub(super) fn uaa26(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xAA26); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA26 INC $0506
    let i = 0x506; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // AA29 LDA $0506
    let t = m.w(0x506);
    a = t; n = t;
    // AA2C CMP #$C0
    let t = 0xC0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AA2E BEQ $AA50
    if n & 0xFF == 0 { return uaa50(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // AA30 JSR $AA62
    m.push(0xAA); m.push(0x32);
    return uaa62(m, left - 20, a, x, y, n | c << 16 | f & V);
}

/// Mode13WinGame_Update_Sub0Flash@ChangePalette
pub(super) fn uaa33(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xAA33); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA33 LDX $0506
    let t = m.w(0x506);
    x = t; n = t;
    // AA36 CPX #$40
    let t = 0x40;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // AA38 BCC $AA4F
    if c == 0 { return uaa4f(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // AA3A LDY #$23
    let t = 0x23;
    y = t; n = t;
    return uaa3c(m, left - 10, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uaa3c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0xAA3C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA3C LDA $6B7E,Y
    let t = m.s(y + 0x0B7E); left -= (y + 0x7E >> 8) as i32;
    a = t; n = t;
    // AA3F STA $0302,Y
    m.set_w(y + 0x0302, a);
    // AA42 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // AA43 BPL $AA3C
    if n & N == 0 { return uaa3c(m, left - 14, a, x, y, n | f & !NZ); }
    // AA45 TXA
    a = x; n = a;
    // AA46 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // AA48 TAX
    x = a; n = x;
    // AA49 LDA $AA1F,X
    let t = m.p(x + 0x0AA1F); left -= (x + 0x1F >> 8) as i32;
    a = t; n = t;
    // AA4C STA $0315
    m.set_w(0x315, a);
    return uaa4f(m, left - 27, a, x, y, n | f & !NZ);
}

/// Mode13WinGame_Update_Sub0Flash@Exit
pub(super) fn uaa4f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAA4F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA4F RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xAA4F) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode13WinGame_Update_Sub0Flash@AdvanceSubmode
pub(super) fn uaa50(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xAA50); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA50 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // AA52 STA $0600
    m.set_w(0x600, a);
    // AA55 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // AA57 STA $28
    m.set_w(0x28, a);
    // AA59 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // AA5B STA $4D
    m.set_w(0x4D, a);
    // AA5D INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // AA5F JMP $AA33
    return uaa33(m, left - 24, a, x, y, n | f & !NZ);
}

/// Ending_DrawLinkZeldaTriforces
pub(super) fn uaa62(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xAA62); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA62 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // AA64 STA $83
    m.set_w(0x83, a);
    // AA66 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // AA68 SEC
    c = 1;
    // AA69 SBC #$10
    let t = 0x10;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AA6B STA $97
    m.set_w(0x97, a);
    // AA6D LDX #$00
    let t = 0x00;
    x = t; n = t;
    // AA6F JSR $FA93
    m.push(0xAA); m.push(0x71);
    return bank7::ufa93(m, left - 24, a, x, y, n | c << 16 | v);
}

pub(super) fn uaa72(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAA72); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA72 JSR $7988
    m.push(0xAA); m.push(0x74);
    return to(m, left - 6, a, x, y, f, 0x7988);
}

pub(super) fn uaa75(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xAA75); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA75 STA $0C
    m.set_w(0x0C, a);
    // AA77 LDA #$48
    let t = 0x48;
    a = t; n = t;
    // AA79 STA $0343
    m.set_w(0x343, a);
    // AA7C LDA #$4C
    let t = 0x4C;
    a = t; n = t;
    // AA7E STA $0344
    m.set_w(0x344, a);
    // AA81 LDY #$21
    let t = 0x21;
    y = t; n = t;
    // AA83 JSR $792C
    m.push(0xAA); m.push(0x85);
    return to(m, left - 23, a, x, y, n | f & !NZ, 0x792C);
}

pub(super) fn uaa86(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xAA86); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA86 LDA #$1B
    let t = 0x1B;
    a = t; n = t;
    // AA88 LDX #$13
    let t = 0x13;
    x = t; n = t;
    // AA8A JSR $E70E
    m.push(0xAA); m.push(0x8C);
    return bank7::ue70e(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn uaa8d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xAA8D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA8D LDX #$01
    let t = 0x01;
    x = t; n = t;
    // AA8F JSR $FA93
    m.push(0xAA); m.push(0x91);
    return bank7::ufa93(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn uaa92(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xAA92); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA92 TXA
    a = x; n = a;
    // AA93 JSR $77DB
    m.push(0xAA); m.push(0x95);
    return to(m, left - 8, a, x, y, n | f & !NZ, 0x77DB);
}

pub(super) fn uaa96(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0xAA96); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA96 LDA $71
    let t = m.w(0x71);
    a = t; n = t;
    // AA98 STA $72
    m.set_w(0x72, a);
    // AA9A LDA $85
    let t = m.w(0x85);
    a = t; n = t;
    // AA9C SEC
    c = 1;
    // AA9D SBC #$10
    let t = 0x10;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AA9F STA $86
    m.set_w(0x86, a);
    // AAA1 LDX #$02
    let t = 0x02;
    x = t; n = t;
    // AAA3 LDA #$1B
    let t = 0x1B;
    a = t; n = t;
    // AAA5 JSR $E70E
    m.push(0xAA); m.push(0xA7);
    return bank7::ue70e(m, left - 26, a, x, y, n | c << 16 | v);
}

pub(super) fn uaaa8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAAA8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AAA8 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xAAA8) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode13WinGame_Update_Sub1PeaceText
pub(super) fn uaaa9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xAAA9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AAA9 LDA $4D
    let t = m.w(0x4D);
    a = t; n = t;
    // AAAB BEQ $AAC7
    if n & 0xFF == 0 { return uaac7(m, left - 6, a, x, y, n | f & !NZ); }
    // AAAD JSR $E5F7
    m.push(0xAA); m.push(0xAF);
    return bank7::ue5f7(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn uaab0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xAAB0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AAB0 LDA $4D
    let t = m.w(0x4D);
    a = t; n = t;
    // AAB2 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AAB4 BCC $AAC6
    if c == 0 { return uaac6(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // AAB6 JSR $AA62
    m.push(0xAA); m.push(0xB8);
    return uaa62(m, left - 13, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uaab9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xAAB9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AAB9 LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // AABB CMP #$01
    let t = 0x01;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AABD BNE $AAC6
    if n & 0xFF != 0 { return uaac6(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // AABF LDA $28
    let t = m.w(0x28);
    a = t; n = t;
    // AAC1 BNE $AAC6
    if n & 0xFF != 0 { return uaac6(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // AAC3 JSR $AB3C
    m.push(0xAA); m.push(0xC5);
    return uab3c(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Mode13WinGame_Update_Sub1PeaceText@Exit
pub(super) fn uaac6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAAC6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AAC6 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xAAC6) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode13WinGame_Update_Sub1PeaceText@AdvanceSubmode
pub(super) fn uaac7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xAAC7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AAC7 LDA #$6A
    let t = 0x6A;
    a = t; n = t;
    // AAC9 STA $14
    m.set_w(0x14, a);
    // AACB INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // AACD RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | f & !NZ, 0xAACD) }; return to(m, left - 16, a, x, y, n | f & !NZ, t);
}

/// Ending_UpdatePeaceTextbox
pub(super) fn uab3c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xAB3C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB3C INC $0412
    let i = 0x412; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // AB3F LDA $0412
    let t = m.w(0x412);
    a = t; n = t;
    // AB42 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // AB44 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AB46 BNE $AB7B
    if n & 0xFF != 0 { return uab7b(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // AB48 LDY #$04
    let t = 0x04;
    y = t; n = t;
    return uab4a(m, left - 18, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uab4a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 41 { return out(m, left, a, x, y, f, 0xAB4A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB4A LDA $AACE,Y
    let t = m.p(y + 0x0AACE); left -= (y + 0xCE >> 8) as i32;
    a = t; n = t;
    // AB4D STA $0302,Y
    m.set_w(y + 0x0302, a);
    // AB50 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // AB51 BPL $AB4A
    if n & N == 0 { return uab4a(m, left - 14, a, x, y, n | f & !NZ); }
    // AB53 LDY $0413
    let t = m.w(0x413);
    y = t; n = t;
    // AB56 LDA $AB07,Y
    let t = m.p(y + 0x0AB07); left -= (y + 0x07 >> 8) as i32;
    a = t; n = t;
    // AB59 CMP #$FF
    let t = 0xFF;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AB5B BEQ $AB7C
    if n & 0xFF == 0 { return uab7c(m, left - 26, a, x, y, n | c << 16 | f & V); }
    // AB5D STA $0305
    m.set_w(0x305, a);
    // AB60 CMP #$24
    let t = 0x24;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AB62 BEQ $AB69
    if n & 0xFF == 0 { return uab69(m, left - 34, a, x, y, n | c << 16 | f & V); }
    // AB64 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // AB66 STA $0604
    m.set_w(0x604, a);
    return uab69(m, left - 39, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uab69(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0xAB69); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB69 INC $0413
    let i = 0x413; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // AB6C LDA $AAD3,Y
    let t = m.p(y + 0x0AAD3); left -= (y + 0xD3 >> 8) as i32;
    a = t; n = t;
    // AB6F STA $0303
    m.set_w(0x303, a);
    // AB72 CMP #$A0
    let t = 0xA0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AB74 BCS $AB7B
    if c != 0 { return uab7b(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // AB76 LDA #$23
    let t = 0x23;
    a = t; n = t;
    // AB78 STA $0302
    m.set_w(0x302, a);
    return uab7b(m, left - 24, a, x, y, n | c << 16 | f & V);
}

/// Ending_UpdatePeaceTextbox@Exit
pub(super) fn uab7b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAB7B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB7B RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xAB7B) }; return to(m, left - 6, a, x, y, f, t);
}

/// Ending_UpdatePeaceTextbox@AdvanceSubmode
pub(super) fn uab7c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xAB7C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB7C INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return uab7e(m, left - 5, a, x, y, n | f & !NZ);
}

/// Ending_UpdatePeaceTextbox_Return
pub(super) fn uab7e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAB7E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB7E RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xAB7E) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode13WinGame_Update_Sub4WaitStart
pub(super) fn uab7f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAB7F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB7F JSR $E5F7
    m.push(0xAB); m.push(0x81);
    return bank7::ue5f7(m, left - 6, a, x, y, f);
}

pub(super) fn uab82(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xAB82); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB82 LDX #$02
    let t = 0x02;
    x = t; n = t;
    // AB84 LDA #$78
    let t = 0x78;
    a = t; n = t;
    // AB86 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // AB88 LDA #$88
    let t = 0x88;
    a = t; n = t;
    // AB8A STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // AB8C LDA #$0E
    let t = 0x0E;
    a = t; n = t;
    // AB8E JSR $E70E
    m.push(0xAB); m.push(0x90);
    return bank7::ue70e(m, left - 22, a, x, y, n | f & !NZ);
}

pub(super) fn uab91(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xAB91); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB91 LDX #$02
    let t = 0x02;
    x = t; n = t;
    // AB93 LDA #$3E
    let t = 0x3E;
    a = t; n = t;
    // AB95 STA $034F,X
    m.set_w(x + 0x034F, a);
    // AB98 JSR $ABB8
    m.push(0xAB); m.push(0x9A);
    return uabb8(m, left - 15, a, x, y, n | f & !NZ);
}

pub(super) fn uab9b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xAB9B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB9B LDA $28
    let t = m.w(0x28);
    a = t; n = t;
    // AB9D BNE $AB7E
    if n & 0xFF != 0 { return uab7e(m, left - 6, a, x, y, n | f & !NZ); }
    // AB9F LDA $F8
    let t = m.w(0xF8);
    a = t; n = t;
    // ABA1 AND #$10
    let t = 0x10;
    a &= t; n = a;
    // ABA3 BEQ $AB7E
    if n & 0xFF == 0 { return uab7e(m, left - 13, a, x, y, n | f & !NZ); }
    // ABA5 JSR $EBA3
    m.push(0xAB); m.push(0xA7);
    return bank7::ueba3(m, left - 18, a, x, y, n | f & !NZ);
}

pub(super) fn uaba8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xABA8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABA8 LDA #$0D
    let t = 0x0D;
    a = t; n = t;
    // ABAA STA $12
    m.set_w(0x12, a);
    // ABAC JSR $E625
    m.push(0xAB); m.push(0xAE);
    return bank7::ue625(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn uabaf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xABAF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABAF JSR $E46D
    m.push(0xAB); m.push(0xB1);
    return bank7::ue46d(m, left - 6, a, x, y, f);
}

pub(super) fn uabb2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xABB2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABB2 JSR $6EE9
    m.push(0xAB); m.push(0xB4);
    return to(m, left - 6, a, x, y, f, 0x6EE9);
}

pub(super) fn uabb5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xABB5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABB5 JMP $AF5A
    return uaf5a(m, left - 3, a, x, y, f);
}

/// Ending_DrawAshPile
pub(super) fn uabb8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xABB8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABB8 JSR $FA93
    m.push(0xAB); m.push(0xBA);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn uabbb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xABBB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABBB LDA #$0B
    let t = 0x0B;
    a = t; n = t;
    // ABBD JMP $77DF
    return to(m, left - 5, a, x, y, n | f & !NZ, 0x77DF);
}

/// Mode13WinGame_Update_Sub3Credits
pub(super) fn uabc4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xABC4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABC4 LDA $050B
    let t = m.w(0x50B);
    a = t; n = t;
    // ABC7 CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // ABC9 BMI $ABD6
    if n & N != 0 { return uabd6(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // ABCB LDA $050B
    let t = m.w(0x50B);
    a = t; n = t;
    // ABCE SBC #$08
    let t = 0x08;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // ABD0 STA $050B
    m.set_w(0x50B, a);
    // ABD3 JSR $AE13
    m.push(0xAB); m.push(0xD5);
    return uae13(m, left - 24, a, x, y, n | c << 16 | v);
}

pub(super) fn uabd6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xABD6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABD6 LDA $58
    let t = m.w(0x58);
    a = t; n = t;
    // ABD8 CLC
    c = 0;
    // ABD9 ADC #$80
    let t = 0x80;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // ABDB STA $58
    m.set_w(0x58, a);
    // ABDD BCC $ABE2
    if c == 0 { return uabe2(m, left - 13, a, x, y, n | c << 16 | v); }
    // ABDF INC $050B
    let i = 0x50B; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return uabe2(m, left - 18, a, x, y, n | c << 16 | v);
}

pub(super) fn uabe2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xABE2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABE2 LDA $FC
    let t = m.w(0xFC);
    a = t; n = t;
    // ABE4 ADC #$00
    let t = 0x00;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // ABE6 STA $FC
    m.set_w(0xFC, a);
    // ABE8 CMP #$F0
    let t = 0xF0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // ABEA LDA #$00
    let t = 0x00;
    a = t; n = t;
    // ABEC BCC $ABF3
    if c == 0 { return uabf3(m, left - 15, a, x, y, n | c << 16 | v); }
    // ABEE STA $FC
    m.set_w(0xFC, a);
    // ABF0 INC $00E2
    let i = 0x0E2; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return uabf3(m, left - 23, a, x, y, n | c << 16 | v);
}

pub(super) fn uabf3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xABF3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABF3 ROL A
    let t = a; let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; a = t; n = t;
    // ABF4 STA $5C
    m.set_w(0x5C, a);
    // ABF6 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // ABF8 LDX $16
    let t = m.w(0x16);
    x = t; n = t;
    // ABFA LDA $062D,X
    let t = m.w(x + 0x062D); left -= (x + 0x2D >> 8) as i32;
    a = t; n = t;
    // ABFD BEQ $AC00
    if n & 0xFF == 0 { return uac00(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // ABFF INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return uac00(m, left - 18, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uac00(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0xAC00); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC00 LDA $00E2
    let t = m.w(0x0E2);
    a = t; n = t;
    // AC03 CMP $ABC0,Y
    let t = m.p(y + 0x0ABC0); left -= (y + 0xC0 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AC06 BCC $AC15
    if c == 0 { return uac15(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // AC08 LDA $FC
    let t = m.w(0xFC);
    a = t; n = t;
    // AC0A CMP $ABC2,Y
    let t = m.p(y + 0x0ABC2); left -= (y + 0xC2 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AC0D BCC $AC15
    if c == 0 { return uac15(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // AC0F INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // AC11 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // AC13 STA $28
    m.set_w(0x28, a);
    return uac15(m, left - 29, a, x, y, n | c << 16 | f & V);
}

/// Mode13WinGame_Update_Sub3Credits@Exit
pub(super) fn uac15(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAC15); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC15 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xAC15) }; return to(m, left - 6, a, x, y, f, t);
}

/// Credits_DrawRow
pub(super) fn uae13(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xAE13); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE13 LDY #$1F
    let t = 0x1F;
    y = t; n = t;
    // AE15 LDA #$24
    let t = 0x24;
    a = t; n = t;
    return uae17(m, left - 4, a, x, y, n | f & !NZ);
}

pub(super) fn uae17(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0xAE17); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE17 STA $0305,Y
    m.set_w(y + 0x0305, a);
    // AE1A DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // AE1B BPL $AE17
    if n & N == 0 { return uae17(m, left - 10, a, x, y, n | f & !NZ); }
    // AE1D LDA $050A
    let t = m.w(0x50A);
    a = t; n = t;
    // AE20 BEQ $AE3E
    if n & 0xFF == 0 { return uae3e(m, left - 16, a, x, y, n | f & !NZ); }
    // AE22 CMP #$01
    let t = 0x01;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AE24 BEQ $AE2C
    if n & 0xFF == 0 { return uae2c(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // AE26 CMP #$2E
    let t = 0x2E;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AE28 BCC $AE36
    if c == 0 { return uae36(m, left - 24, a, x, y, n | c << 16 | f & V); }
    // AE2A BNE $AE3E
    if n & 0xFF != 0 { return uae3e(m, left - 26, a, x, y, n | c << 16 | f & V); }
    return uae2c(m, left - 25, a, x, y, n | c << 16 | f & V);
}

/// Credits_DrawRow@WriteHorizontalWalls
pub(super) fn uae2c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xAE2C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE2C LDY #$19
    let t = 0x19;
    y = t; n = t;
    // AE2E LDA #$FA
    let t = 0xFA;
    a = t; n = t;
    return uae30(m, left - 4, a, x, y, n | f & !NZ);
}

pub(super) fn uae30(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xAE30); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE30 STA $0308,Y
    m.set_w(y + 0x0308, a);
    // AE33 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // AE34 BPL $AE30
    if n & N == 0 { return uae30(m, left - 10, a, x, y, n | f & !NZ); }
    return uae36(m, left - 9, a, x, y, n | f & !NZ);
}

/// Credits_DrawRow@WriteSideWalls
pub(super) fn uae36(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xAE36); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE36 LDA #$FA
    let t = 0xFA;
    a = t; n = t;
    // AE38 STA $0308
    m.set_w(0x308, a);
    // AE3B STA $0321
    m.set_w(0x321, a);
    return uae3e(m, left - 10, a, x, y, n | f & !NZ);
}

/// Credits_DrawRow@TerminateRecords
pub(super) fn uae3e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 54 { return out(m, left, a, x, y, f, 0xAE3E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE3E LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // AE40 STA $0325
    m.set_w(0x325, a);
    // AE43 STA $0330
    m.set_w(0x330, a);
    // AE46 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // AE48 STA $0304
    m.set_w(0x304, a);
    // AE4B LDX $050C
    let t = m.w(0x50C);
    x = t; n = t;
    // AE4E LDA $AC16,X
    let t = m.p(x + 0x0AC16); left -= (x + 0x16 >> 8) as i32;
    a = t; n = t;
    // AE51 STA $0302
    m.set_w(0x302, a);
    // AE54 LDA $050D
    let t = m.w(0x50D);
    a = t; n = t;
    // AE57 TAY
    y = a; n = y;
    // AE58 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AE59 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AE5A ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AE5B ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AE5C ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AE5D STA $0303
    m.set_w(0x303, a);
    // AE60 LDA $AC22,X
    let t = m.p(x + 0x0AC22); left -= (x + 0x22 >> 8) as i32;
    a = t; n = t;
    return uae63(m, left - 52, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uae63(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0xAE63); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE63 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AE64 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // AE65 BPL $AE63
    if n & N == 0 { return uae63(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // AE67 BCC $AEE2
    if c == 0 { return uaee2(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // AE69 LDY $050E
    let t = m.w(0x50E);
    y = t; n = t;
    // AE6C CPY #$17
    let t = 0x17;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // AE6E BCS $AEE2
    if c != 0 { return uaee2(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // AE70 LDX $16
    let t = m.w(0x16);
    x = t; n = t;
    // AE72 LDA $062D,X
    let t = m.w(x + 0x062D); left -= (x + 0x2D >> 8) as i32;
    a = t; n = t;
    // AE75 BNE $AE7B
    if n & 0xFF != 0 { return uae7b(m, left - 26, a, x, y, n | c << 16 | f & V); }
    // AE77 CPY #$10
    let t = 0x10;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // AE79 BCS $AEDF
    if c != 0 { return uaedf(m, left - 30, a, x, y, n | c << 16 | f & V); }
    return uae7b(m, left - 29, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uae7b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xAE7B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE7B LDX $16
    let t = m.w(0x16);
    x = t; n = t;
    // AE7D LDA $062D,X
    let t = m.w(x + 0x062D); left -= (x + 0x2D >> 8) as i32;
    a = t; n = t;
    // AE80 BEQ $AE8A
    if n & 0xFF == 0 { return uae8a(m, left - 10, a, x, y, n | f & !NZ); }
    // AE82 CPY #$0C
    let t = 0x0C;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // AE84 BCC $AE8A
    if c == 0 { return uae8a(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // AE86 CPY #$10
    let t = 0x10;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // AE88 BCC $AEDF
    if c == 0 { return uaedf(m, left - 18, a, x, y, n | c << 16 | f & V); }
    return uae8a(m, left - 17, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uae8a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 39 { return out(m, left, a, x, y, f, 0xAE8A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE8A LDA $AC2E,Y
    let t = m.p(y + 0x0AC2E); left -= (y + 0x2E >> 8) as i32;
    a = t; n = t;
    // AE8D STA $00
    m.set_w(0x00, a);
    // AE8F LDA $AC45,Y
    let t = m.p(y + 0x0AC45); left -= (y + 0x45 >> 8) as i32;
    a = t; n = t;
    // AE92 STA $01
    m.set_w(0x01, a);
    // AE94 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // AE96 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 16, a, x, y, n | f & !NZ, 0xAE96) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // AE98 STA $02
    m.set_w(0x02, a);
    // AE9A INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // AE9B LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 26, a, x, y, n | f & !NZ, 0xAE9B) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // AE9D TAX
    x = a; n = x;
    // AE9E INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return uae9f(m, left - 35, a, x, y, n | f & !NZ);
}

pub(super) fn uae9f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 47 { return out(m, left, a, x, y, f, 0xAE9F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE9F LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xAE9F) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // AEA1 STA $0305,X
    m.set_w(x + 0x0305, a);
    // AEA4 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // AEA5 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // AEA6 DEC $02
    let i = 0x02; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // AEA8 BNE $AE9F
    if n & 0xFF != 0 { return uae9f(m, left - 22, a, x, y, n | f & !NZ); }
    // AEAA LDY $050E
    let t = m.w(0x50E);
    y = t; n = t;
    // AEAD CPY #$0C
    let t = 0x0C;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // AEAF BCC $AEDF
    if c == 0 { return uaedf(m, left - 30, a, x, y, n | c << 16 | f & V); }
    // AEB1 CPY #$11
    let t = 0x11;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // AEB3 BNE $AEDF
    if n & 0xFF != 0 { return uaedf(m, left - 34, a, x, y, n | c << 16 | f & V); }
    // AEB5 LDA $16
    let t = m.w(0x16);
    a = t; n = t;
    // AEB7 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AEB8 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AEB9 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AEBA TAY
    y = a; n = y;
    // AEBB LDX #$00
    let t = 0x00;
    x = t; n = t;
    return uaebd(m, left - 46, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uaebd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0xAEBD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AEBD LDA $0638,Y
    let t = m.w(y + 0x0638); left -= (y + 0x38 >> 8) as i32;
    a = t; n = t;
    // AEC0 STA $030E,X
    m.set_w(x + 0x030E, a);
    // AEC3 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // AEC4 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // AEC5 CPX #$08
    let t = 0x08;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // AEC7 BCC $AEBD
    if c == 0 { return uaebd(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // AEC9 LDY $0016
    let t = m.w(0x016);
    y = t; n = t;
    // AECC LDA $0630,Y
    let t = m.w(y + 0x0630); left -= (y + 0x30 >> 8) as i32;
    a = t; n = t;
    // AECF JSR $6E55
    m.push(0xAE); m.push(0xD1);
    return to(m, left - 31, a, x, y, n | c << 16 | f & V, 0x6E55);
}

pub(super) fn uaed2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xAED2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AED2 LDX #$02
    let t = 0x02;
    x = t; n = t;
    return uaed4(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn uaed4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xAED4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AED4 LDA $01,X
    let t = m.w(x + 0x01 & 0xFF);
    a = t; n = t;
    // AED6 STA $0318,X
    m.set_w(x + 0x0318, a);
    // AED9 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // AEDA BPL $AED4
    if n & N == 0 { return uaed4(m, left - 14, a, x, y, n | f & !NZ); }
    // AEDC LDY $050E
    let t = m.w(0x50E);
    y = t; n = t;
    return uaedf(m, left - 17, a, x, y, n | f & !NZ);
}

/// Credits_DrawRow@IncLine
pub(super) fn uaedf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAEDF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AEDF INC $050E
    let i = 0x50E; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return uaee2(m, left - 6, a, x, y, n | f & !NZ);
}

/// Credits_DrawRow@IncVramLine
pub(super) fn uaee2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xAEE2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AEE2 INC $050D
    let i = 0x50D; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // AEE5 LDA $050C
    let t = m.w(0x50C);
    a = t; n = t;
    // AEE8 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // AEEA CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AEEC LDA #$08
    let t = 0x08;
    a = t; n = t;
    // AEEE BCC $AEF2
    if c == 0 { return uaef2(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // AEF0 LDA #$06
    let t = 0x06;
    a = t; n = t;
    return uaef2(m, left - 20, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uaef2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xAEF2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AEF2 CMP $050D
    let t = m.w(0x50D);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AEF5 BNE $AF08
    if n & 0xFF != 0 { return uaf08(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // AEF7 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // AEF9 STA $050D
    m.set_w(0x50D, a);
    // AEFC LDY $050C
    let t = m.w(0x50C);
    y = t; n = t;
    // AEFF INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // AF00 CPY #$0C
    let t = 0x0C;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // AF02 BCC $AF05
    if c == 0 { return uaf05(m, left - 23, a, x, y, n | c << 16 | f & V); }
    // AF04 TAY
    y = a; n = y;
    return uaf05(m, left - 24, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uaf05(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xAF05); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF05 STY $050C
    m.set_w(0x50C, y);
    return uaf08(m, left - 4, a, x, y, f);
}

/// Credits_DrawRow@WriteAttributes
pub(super) fn uaf08(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0xAF08); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF08 LDA $050A
    let t = m.w(0x50A);
    a = t; n = t;
    // AF0B LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // AF0C BCS $AF43
    if c != 0 { return uaf43(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // AF0E LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // AF0F BCS $AF43
    if c != 0 { return uaf43(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // AF11 LDX #$00
    let t = 0x00;
    x = t; n = t;
    // AF13 STX $0328
    m.set_w(0x328, x);
    // AF16 STX $032F
    m.set_w(0x32F, x);
    // AF19 TAY
    y = a; n = y;
    // AF1A LDA $ADFA,Y
    let t = m.p(y + 0x0ADFA); left -= (y + 0xFA >> 8) as i32;
    a = t; n = t;
    // AF1D LDY #$05
    let t = 0x05;
    y = t; n = t;
    return uaf1f(m, left - 30, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uaf1f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xAF1F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF1F STA $0329,Y
    m.set_w(y + 0x0329, a);
    // AF22 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // AF23 BPL $AF1F
    if n & N == 0 { return uaf1f(m, left - 10, a, x, y, n | f & !NZ); }
    // AF25 LDY #$23
    let t = 0x23;
    y = t; n = t;
    // AF27 LDA $0302
    let t = m.w(0x302);
    a = t; n = t;
    // AF2A AND #$08
    let t = 0x08;
    a &= t; n = a;
    // AF2C BEQ $AF30
    if n & 0xFF == 0 { return uaf30(m, left - 20, a, x, y, n | f & !NZ); }
    // AF2E LDY #$2B
    let t = 0x2B;
    y = t; n = t;
    return uaf30(m, left - 21, a, x, y, n | f & !NZ);
}

pub(super) fn uaf30(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xAF30); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF30 STY $0325
    m.set_w(0x325, y);
    // AF33 LDA $050A
    let t = m.w(0x50A);
    a = t; n = t;
    // AF36 AND #$1F
    let t = 0x1F;
    a &= t; n = a;
    // AF38 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AF39 ADC #$C0
    let t = 0xC0;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AF3B STA $0326
    m.set_w(0x326, a);
    // AF3E LDA #$08
    let t = 0x08;
    a = t; n = t;
    // AF40 STA $0327
    m.set_w(0x327, a);
    return uaf43(m, left - 24, a, x, y, n | c << 16 | v);
}

/// Credits_DrawRow@IncRow
pub(super) fn uaf43(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xAF43); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF43 LDY $050A
    let t = m.w(0x50A);
    y = t; n = t;
    // AF46 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // AF47 TYA
    a = y; n = a;
    // AF48 AND #$1F
    let t = 0x1F;
    a &= t; n = a;
    // AF4A CMP #$1E
    let t = 0x1E;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AF4C BCC $AF50
    if c == 0 { return uaf50(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // AF4E INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // AF4F INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return uaf50(m, left - 18, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uaf50(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xAF50); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF50 STY $050A
    m.set_w(0x50A, y);
    // AF53 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, f, 0xAF53) }; return to(m, left - 10, a, x, y, f, t);
}

/// Profile_SwitchToSecondQuest
pub(super) fn uaf5a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xAF5A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF5A LDX #$04
    let t = 0x04;
    x = t; n = t;
    return uaf5c(m, left - 2, a, x, y, n | f & !NZ);
}

/// Profile_SwitchToSecondQuest@ClearBlock
pub(super) fn uaf5c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xAF5C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF5C LDA $AF54,X
    let t = m.p(x + 0x0AF54); left -= (x + 0x54 >> 8) as i32;
    a = t; n = t;
    // AF5F STA $00
    m.set_w(0x00, a);
    // AF61 LDA $AF55,X
    let t = m.p(x + 0x0AF55); left -= (x + 0x55 >> 8) as i32;
    a = t; n = t;
    // AF64 STA $01
    m.set_w(0x01, a);
    // AF66 LDY #$7F
    let t = 0x7F;
    y = t; n = t;
    // AF68 LDA #$00
    let t = 0x00;
    a = t; n = t;
    return uaf6a(m, left - 18, a, x, y, n | f & !NZ);
}

pub(super) fn uaf6a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xAF6A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF6A STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left, a, x, y, f, 0xAF6A) }
    // AF6C DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // AF6D BPL $AF6A
    if n & N == 0 { return uaf6a(m, left - 11, a, x, y, n | f & !NZ); }
    // AF6F DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // AF70 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // AF71 BPL $AF5C
    if n & N == 0 { return uaf5c(m, left - 17, a, x, y, n | f & !NZ); }
    // AF73 LDY #$27
    let t = 0x27;
    y = t; n = t;
    return uaf75(m, left - 18, a, x, y, n | f & !NZ);
}

pub(super) fn uaf75(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 43 { return out(m, left, a, x, y, f, 0xAF75); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF75 STA $0657,Y
    m.set_w(y + 0x0657, a);
    // AF78 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // AF79 BPL $AF75
    if n & N == 0 { return uaf75(m, left - 10, a, x, y, n | f & !NZ); }
    // AF7B LDA #$22
    let t = 0x22;
    a = t; n = t;
    // AF7D STA $066F
    m.set_w(0x66F, a);
    // AF80 DEC $0670
    let i = 0x670; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // AF83 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // AF85 STA $067C
    m.set_w(0x67C, a);
    // AF88 LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // AF8A LDA #$01
    let t = 0x01;
    a = t; n = t;
    // AF8C STA $062D,Y
    m.set_w(y + 0x062D, a);
    // AF8F RTS
    let Some(t) = m.pull_return() else { return out(m, left - 37, a, x, y, n | f & !NZ, 0xAF8F) }; return to(m, left - 43, a, x, y, n | f & !NZ, t);
}

pub(super) fn ubfaf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xBFAF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // BFAF LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    return out(m, left - 2, a, x, y, n | c << 16 | f & V, 0xBFB0);
}

pub(super) fn ubfb3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xBFB3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // BFB3 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    return out(m, left - 2, a, x, y, n | c << 16 | f & V, 0xBFB4);
}

pub(super) fn ubfb7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xBFB7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // BFB7 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    return out(m, left - 2, a, x, y, n | c << 16 | f & V, 0xBFB8);
}

pub(super) fn ubfbb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xBFBB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // BFBB LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    return out(m, left - 2, a, x, y, n | c << 16 | f & V, 0xBFBC);
}

pub(super) fn ubfbf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xBFBF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // BFBF RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xBFBF) }; return to(m, left - 6, a, x, y, f, t);
}
