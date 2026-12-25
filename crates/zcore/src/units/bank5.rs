// Written by `cargo run -p units -- write` from the ROM and zelda-asm's labels; never edited. See `zcore::units`.
use super::*;

/// Submenu_UpdateAndDrawMeters
pub(super) fn u8000(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8000); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8000 JSR $8006
    m.push(0x80); m.push(0x02);
    return u8006(m, left - 6, a, x, y, f);
}

pub(super) fn u8003(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8003); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8003 JMP $ED89
    return bank7::ued89(m, left - 3, a, x, y, f);
}

/// Submenu_Update
pub(super) fn u8006(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x8006); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8006 LDA $E1
    let t = m.w(0xE1);
    a = t; n = t;
    // 8008 LDY $10
    let t = m.w(0x10);
    y = t; n = t;
    // 800A BEQ $8021
    if n & 0xFF == 0 { return u8021(m, left - 9, a, x, y, n | f & !NZ); }
    // 800C JSR $E5E2
    m.push(0x80); m.push(0x0E);
    return bank7::ue5e2(m, left - 14, a, x, y, n | f & !NZ);
}

pub(super) fn u8021(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8021); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8021 JSR $E5E2
    m.push(0x80); m.push(0x23);
    return bank7::ue5e2(m, left - 6, a, x, y, f);
}

/// Submenu_BeginScrollDown
pub(super) fn u8038(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8038); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8038 JSR $E5F7
    m.push(0x80); m.push(0x3A);
    return bank7::ue5f7(m, left - 6, a, x, y, f);
}

pub(super) fn u803b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x803B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 803B JSR $71DE
    m.push(0x80); m.push(0x3D);
    return to(m, left - 6, a, x, y, f, 0x71DE);
}

pub(super) fn u803e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x803E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 803E JSR $E679
    m.push(0x80); m.push(0x40);
    return bank7::ue679(m, left - 6, a, x, y, f);
}

pub(super) fn u8041(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x8041); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8041 LDA #$EF
    let t = 0xEF;
    a = t; n = t;
    // 8043 STA $FC
    m.set_w(0xFC, a);
    // 8045 STA $5C
    m.set_w(0x5C, a);
    // 8047 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 8049 JSR $8130
    m.push(0x80); m.push(0x4B);
    return u8130(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn u804c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x804C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 804C INC $E1
    let i = 0xE1; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 804E LDA #$2B
    let t = 0x2B;
    a = t; n = t;
    // 8050 STA $5E
    m.set_w(0x5E, a);
    // 8052 LDA #$7F
    let t = 0x7F;
    a = t; n = t;
    // 8054 STA $5D
    m.set_w(0x5D, a);
    return u8056(m, left - 15, a, x, y, n | f & !NZ);
}

/// Submenu_Update_Return
pub(super) fn u8056(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8056); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8056 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8056) }; return to(m, left - 6, a, x, y, f, t);
}

/// Submenu_CueAttrs1
pub(super) fn u8057(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x8057); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8057 LDA #$48
    let t = 0x48;
    a = t; n = t;
    return u8059(m, left - 2, a, x, y, n | f & !NZ);
}

/// Submenu_SelectTransferBufAndIncState
pub(super) fn u8059(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8059); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8059 STA $14
    m.set_w(0x14, a);
    return u805b(m, left - 3, a, x, y, f);
}

pub(super) fn u805b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x805B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 805B INC $E1
    let i = 0xE1; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 805D RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0x805D) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// Submenu_CueAttrs2
pub(super) fn u805e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x805E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 805E LDA #$4A
    let t = 0x4A;
    a = t; n = t;
    // 8060 BNE $8059
    if n & 0xFF != 0 { return u8059(m, left - 5, a, x, y, n | f & !NZ); }
    return u8062(m, left - 4, a, x, y, n | f & !NZ);
}

/// Submenu_CueBlankBottomRow
pub(super) fn u8062(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8062); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8062 LDA #$4C
    let t = 0x4C;
    a = t; n = t;
    // 8064 BNE $8059
    if n & 0xFF != 0 { return u8059(m, left - 5, a, x, y, n | f & !NZ); }
    return u8066(m, left - 4, a, x, y, n | f & !NZ);
}

/// Submenu_CueFirstRowUW
pub(super) fn u8066(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8066); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8066 JSR $B23A
    m.push(0x80); m.push(0x68);
    return ub23a(m, left - 6, a, x, y, f);
}

pub(super) fn u8069(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8069); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8069 JMP $805B
    return u805b(m, left - 3, a, x, y, f);
}

/// Submenu_CueTriforceText
pub(super) fn u806c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x806C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 806C LDA #$5C
    let t = 0x5C;
    a = t; n = t;
    // 806E BNE $8059
    if n & 0xFF != 0 { return u8059(m, left - 5, a, x, y, n | f & !NZ); }
    return u8070(m, left - 4, a, x, y, n | f & !NZ);
}

/// Submenu_ScrollDownOW
pub(super) fn u8070(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8070); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8070 JSR $B282
    m.push(0x80); m.push(0x72);
    return ub282(m, left - 6, a, x, y, f);
}

pub(super) fn u8073(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8073); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8073 JMP $8079
    return u8079(m, left - 3, a, x, y, f);
}

/// Submenu_ScrollDownUW
pub(super) fn u8076(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8076); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8076 JSR $B23A
    m.push(0x80); m.push(0x78);
    return ub23a(m, left - 6, a, x, y, f);
}

pub(super) fn u8079(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8079); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8079 LDA #$03
    let t = 0x03;
    a = t; n = t;
    // 807B JSR $8130
    m.push(0x80); m.push(0x7D);
    return u8130(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u807e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 71 { return out(m, left, a, x, y, f, 0x807E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 807E LDA $FC
    let t = m.w(0xFC);
    a = t; n = t;
    // 8080 SEC
    c = 1;
    // 8081 SBC #$03
    let t = 0x03;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8083 STA $FC
    m.set_w(0xFC, a);
    // 8085 CMP #$41
    let t = 0x41;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8087 BNE $80D3
    if n & 0xFF != 0 { return u80d3(m, left - 15, a, x, y, n | c << 16 | v); }
    // 8089 INC $E1
    let i = 0xE1; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 808B LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // 808D BEQ $80D3
    if n & 0xFF == 0 { return u80d3(m, left - 25, a, x, y, n | c << 16 | v); }
    // 808F LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // 8091 CMP #$09
    let t = 0x09;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8093 BEQ $80D3
    if n & 0xFF == 0 { return u80d3(m, left - 32, a, x, y, n | c << 16 | v); }
    // 8095 LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    // 8097 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 8099 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 809A ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 809B ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 809C STA $00
    m.set_w(0x00, a);
    // 809E LDA $6BAB
    let t = m.s(0x0BAB);
    a = t; n = t;
    // 80A1 CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 80A3 BCC $80B3
    if c == 0 { return u80b3(m, left - 54, a, x, y, n | c << 16 | v); }
    // 80A5 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 80A7 SBC $6BAB
    let t = m.s(0x0BAB);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 80AA ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 80AB ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 80AC ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 80AD JSR $7021
    m.push(0x80); m.push(0xAF);
    return to(m, left - 71, a, x, y, n | c << 16 | v, 0x7021);
}

pub(super) fn u80b0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x80B0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80B0 JMP $80B6
    return u80b6(m, left - 3, a, x, y, f);
}

/// Submenu_ScrollDownUW@ShortRotation
pub(super) fn u80b3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x80B3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80B3 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 80B4 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 80B5 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    return u80b6(m, left - 6, a, x, y, n | c << 16 | f & V);
}

/// Submenu_ScrollDownUW@SumMarkerX
pub(super) fn u80b6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0x80B6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80B6 CLC
    c = 0;
    // 80B7 ADC $00
    let t = m.w(0x00);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 80B9 CLC
    c = 0;
    // 80BA ADC #$62
    let t = 0x62;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 80BC STA $0253
    m.set_w(0x253, a);
    // 80BF LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    // 80C1 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 80C3 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 80C4 ADC #$69
    let t = 0x69;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 80C6 STA $0250
    m.set_w(0x250, a);
    // 80C9 LDA #$3E
    let t = 0x3E;
    a = t; n = t;
    // 80CB STA $0251
    m.set_w(0x251, a);
    // 80CE LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 80D0 STA $0252
    m.set_w(0x252, a);
    return u80d3(m, left - 38, a, x, y, n | c << 16 | v);
}

/// Submenu_ScrollDownUW@Exit
pub(super) fn u80d3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x80D3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80D3 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x80D3) }; return to(m, left - 6, a, x, y, f, t);
}

/// Submenu_UpdateActive
pub(super) fn u80d4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x80D4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80D4 JSR $B6A7
    m.push(0x80); m.push(0xD6);
    return ub6a7(m, left - 6, a, x, y, f);
}

pub(super) fn u80d7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x80D7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80D7 JSR $B726
    m.push(0x80); m.push(0xD9);
    return ub726(m, left - 6, a, x, y, f);
}

pub(super) fn u80da(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x80DA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80DA LDA $FB
    let t = m.w(0xFB);
    a = t; n = t;
    // 80DC AND #$88
    let t = 0x88;
    a &= t; n = a;
    // 80DE CMP #$88
    let t = 0x88;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 80E0 BNE $80F3
    if n & 0xFF != 0 { return u80f3(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 80E2 JSR $EBA3
    m.push(0x80); m.push(0xE4);
    return bank7::ueba3(m, left - 15, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u80e5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x80E5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80E5 STA $E1
    m.set_w(0xE1, a);
    // 80E7 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 80E9 STA $12
    m.set_w(0x12, a);
    // 80EB LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 80ED STA $0619
    m.set_w(0x619, a);
    // 80F0 JMP $8A8E
    return u8a8e(m, left - 17, a, x, y, n | f & !NZ);
}

/// Submenu_UpdateActive@CheckStart
pub(super) fn u80f3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x80F3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80F3 LDA $F8
    let t = m.w(0xF8);
    a = t; n = t;
    // 80F5 AND #$10
    let t = 0x10;
    a &= t; n = a;
    // 80F7 BEQ $8151
    if n & 0xFF == 0 { return u8151(m, left - 9, a, x, y, n | f & !NZ); }
    // 80F9 LDA $0254
    let t = m.w(0x254);
    a = t; n = t;
    // 80FC PHA
    m.push(a);
    // 80FD LDA $0258
    let t = m.w(0x258);
    a = t; n = t;
    // 8100 PHA
    m.push(a);
    // 8101 JSR $E5F7
    m.push(0x81); m.push(0x03);
    return bank7::ue5f7(m, left - 27, a, x, y, n | f & !NZ);
}

pub(super) fn u8104(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x8104); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8104 PLA
    a = m.pull(); n = a;
    // 8105 STA $0258
    m.set_w(0x258, a);
    // 8108 PLA
    a = m.pull(); n = a;
    // 8109 STA $0254
    m.set_w(0x254, a);
    // 810C INC $E1
    let i = 0xE1; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 810E RTS
    let Some(t) = m.pull_return() else { return out(m, left - 21, a, x, y, n | f & !NZ, 0x810E) }; return to(m, left - 27, a, x, y, n | f & !NZ, t);
}

/// Submenu_ScrollUp
pub(super) fn u810f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x810F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 810F LDA #$FD
    let t = 0xFD;
    a = t; n = t;
    // 8111 JSR $8130
    m.push(0x81); m.push(0x13);
    return u8130(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u8114(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x8114); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8114 LDA $FC
    let t = m.w(0xFC);
    a = t; n = t;
    // 8116 CLC
    c = 0;
    // 8117 ADC #$03
    let t = 0x03;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8119 STA $FC
    m.set_w(0xFC, a);
    // 811B CMP #$F0
    let t = 0xF0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 811D BCC $8151
    if c == 0 { return u8151(m, left - 15, a, x, y, n | c << 16 | v); }
    // 811F STA $5C
    m.set_w(0x5C, a);
    // 8121 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // 8123 BEQ $8128
    if n & 0xFF == 0 { return u8128(m, left - 23, a, x, y, n | c << 16 | v); }
    // 8125 JSR $7512
    m.push(0x81); m.push(0x27);
    return to(m, left - 28, a, x, y, n | c << 16 | v, 0x7512);
}

pub(super) fn u8128(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8128); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8128 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 812A STA $FC
    m.set_w(0xFC, a);
    // 812C STA $E1
    m.set_w(0xE1, a);
    // 812E LDA #$02
    let t = 0x02;
    a = t; n = t;
    return u8130(m, left - 10, a, x, y, n | f & !NZ);
}

/// Submenu_MovePositionMarkers
pub(super) fn u8130(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x8130); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8130 STA $00
    m.set_w(0x00, a);
    // 8132 LDA $0254
    let t = m.w(0x254);
    a = t; n = t;
    // 8135 CMP #$F8
    let t = 0xF8;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8137 BEQ $813F
    if n & 0xFF == 0 { return u813f(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 8139 CLC
    c = 0;
    // 813A ADC $00
    let t = m.w(0x00);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 813C STA $0254
    m.set_w(0x254, a);
    return u813f(m, left - 20, a, x, y, n | c << 16 | v);
}

pub(super) fn u813f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x813F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 813F LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // 8141 BEQ $8151
    if n & 0xFF == 0 { return u8151(m, left - 6, a, x, y, n | f & !NZ); }
    // 8143 JSR $B5EB
    m.push(0x81); m.push(0x45);
    return ub5eb(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn u8146(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x8146); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8146 BEQ $8151
    if n & 0xFF == 0 { return u8151(m, left - 3, a, x, y, f); }
    // 8148 LDA $0258
    let t = m.w(0x258);
    a = t; n = t;
    // 814B CLC
    c = 0;
    // 814C ADC $00
    let t = m.w(0x00);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 814E STA $0258
    m.set_w(0x258, a);
    return u8151(m, left - 15, a, x, y, n | c << 16 | v);
}

/// Submenu_Return
pub(super) fn u8151(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8151); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8151 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8151) }; return to(m, left - 6, a, x, y, f, t);
}

/// Submenu_BuildTriforceOW
pub(super) fn u819a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x819A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 819A LDY #$17
    let t = 0x17;
    y = t; n = t;
    return u819c(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn u819c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x819C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 819C LDX $8152,Y
    let t = m.p(y + 0x14152); left -= (y + 0x52 >> 8) as i32;
    x = t; n = t;
    // 819F LDA $8182,Y
    let t = m.p(y + 0x14182); left -= (y + 0x82 >> 8) as i32;
    a = t; n = t;
    // 81A2 STA $684B,X
    m.set_s(x + 0x084B, a);
    // 81A5 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 81A6 BPL $819C
    if n & N == 0 { return u819c(m, left - 18, a, x, y, n | f & !NZ); }
    // 81A8 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 81A9 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 81AB STA $06
    m.set_w(0x06, a);
    return u81ad(m, left - 24, a, x, y, n | f & !NZ);
}

/// Submenu_BuildTriforceOW@LoopPiece
pub(super) fn u81ad(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x81AD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 81AD LDA #$03
    let t = 0x03;
    a = t; n = t;
    // 81AF STA $07
    m.set_w(0x07, a);
    return u81b1(m, left - 5, a, x, y, n | f & !NZ);
}

/// Submenu_BuildTriforceOW@LoopTile
pub(super) fn u81b1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0x81B1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 81B1 LDX $8152,Y
    let t = m.p(y + 0x14152); left -= (y + 0x52 >> 8) as i32;
    x = t; n = t;
    // 81B4 LDA $06
    let t = m.w(0x06);
    a = t; n = t;
    // 81B6 BIT $0671
    let t = m.w(0x671);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // 81B9 BEQ $81D1
    if n & 0xFF == 0 { return u81d1(m, left - 14, a, x, y, n | c << 16 | v); }
    // 81BB LDA $684B,X
    let t = m.s(x + 0x084B); left -= (x + 0x4B >> 8) as i32;
    a = t; n = t;
    // 81BE CMP #$E5
    let t = 0xE5;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 81C0 BEQ $81CC
    if n & 0xFF == 0 { return u81cc(m, left - 22, a, x, y, n | c << 16 | v); }
    // 81C2 CMP #$E6
    let t = 0xE6;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 81C4 BEQ $81CC
    if n & 0xFF == 0 { return u81cc(m, left - 26, a, x, y, n | c << 16 | v); }
    // 81C6 LDA $816A,Y
    let t = m.p(y + 0x1416A); left -= (y + 0x6A >> 8) as i32;
    a = t; n = t;
    // 81C9 JMP $81CE
    return u81ce(m, left - 32, a, x, y, n | c << 16 | v);
}

/// Submenu_BuildTriforceOW@ReplaceWithF5
pub(super) fn u81cc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x81CC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 81CC LDA #$F5
    let t = 0xF5;
    a = t; n = t;
    return u81ce(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn u81ce(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x81CE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 81CE STA $684B,X
    m.set_s(x + 0x084B, a);
    return u81d1(m, left - 5, a, x, y, f);
}

/// Submenu_BuildTriforceOW@NextLoopTile
pub(super) fn u81d1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x81D1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 81D1 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 81D2 DEC $07
    let i = 0x07; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 81D4 BNE $81B1
    if n & 0xFF != 0 { return u81b1(m, left - 10, a, x, y, n | f & !NZ); }
    // 81D6 ASL $06
    let i = 0x06; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    // 81D8 BNE $81AD
    if n & 0xFF != 0 { return u81ad(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // 81DA INC $E1
    let i = 0xE1; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 81DC RTS
    let Some(t) = m.pull_return() else { return out(m, left - 21, a, x, y, n | c << 16 | f & V, 0x81DC) }; return to(m, left - 27, a, x, y, n | c << 16 | f & V, t);
}

/// Mode7Scroll_ScrollWorld
pub(super) fn u81dd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x81DD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 81DD LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 81DF AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 81E1 LDY $10
    let t = m.w(0x10);
    y = t; n = t;
    // 81E3 BNE $81E7
    if n & 0xFF != 0 { return u81e7(m, left - 11, a, x, y, n | f & !NZ); }
    // 81E5 AND #$01
    let t = 0x01;
    a &= t; n = a;
    return u81e7(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u81e7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0x81E7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 81E7 CMP $E6
    let t = m.w(0xE6);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 81E9 BNE $8255
    if n & 0xFF != 0 { return u8255(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // 81EB LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 81ED BIT $98
    let t = m.w(0x98);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // 81EF BEQ $8228
    if n & 0xFF == 0 { return u8228(m, left - 14, a, x, y, n | c << 16 | v); }
    // 81F1 DEC $E9
    let i = 0xE9; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 81F3 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 81F5 CMP #$DD
    let t = 0xDD;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 81F7 BCS $81FD
    if c != 0 { return u81fd(m, left - 25, a, x, y, n | c << 16 | v); }
    // 81F9 ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 81FB STA $84
    m.set_w(0x84, a);
    return u81fd(m, left - 29, a, x, y, n | c << 16 | v);
}

pub(super) fn u81fd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x81FD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 81FD LDA $E2
    let t = m.w(0xE2);
    a = t; n = t;
    // 81FF SEC
    c = 1;
    // 8200 SBC #$20
    let t = 0x20;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8202 STA $E2
    m.set_w(0xE2, a);
    // 8204 BCS $8208
    if c != 0 { return u8208(m, left - 13, a, x, y, n | c << 16 | v); }
    // 8206 DEC $58
    let i = 0x58; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return u8208(m, left - 17, a, x, y, n | c << 16 | v);
}

pub(super) fn u8208(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x8208); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8208 CMP #$E0
    let t = 0xE0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 820A BNE $821E
    if n & 0xFF != 0 { return u821e(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 820C LDA $58
    let t = m.w(0x58);
    a = t; n = t;
    // 820E CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8210 BEQ $821F
    if n & 0xFF == 0 { return u821f(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 8212 CMP #$27
    let t = 0x27;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8214 BNE $821E
    if n & 0xFF != 0 { return u821e(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // 8216 LDA #$23
    let t = 0x23;
    a = t; n = t;
    // 8218 STA $58
    m.set_w(0x58, a);
    // 821A LDA #$A0
    let t = 0xA0;
    a = t; n = t;
    // 821C STA $E2
    m.set_w(0xE2, a);
    return u821e(m, left - 25, a, x, y, n | c << 16 | f & V);
}

/// Mode7Scroll_ScrollWorld@Exit
pub(super) fn u821e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x821E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 821E RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x821E) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode7Scroll_ScrollWorld@LimitLow
pub(super) fn u821f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x821F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 821F INC $58
    let i = 0x58; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u8221(m, left - 5, a, x, y, n | f & !NZ);
}

/// Mode7Scroll_ResetVScrollLo
pub(super) fn u8221(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8221); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8221 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8223 STA $E2
    m.set_w(0xE2, a);
    return u8225(m, left - 5, a, x, y, n | f & !NZ);
}

/// Mode7Scroll_ScrollWorld_IncSubmode
pub(super) fn u8225(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8225); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8225 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8227 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0x8227) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// Mode7Scroll_ScrollWorldDownOrH
pub(super) fn u8228(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x8228); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8228 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 8229 BIT $98
    let t = m.w(0x98);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // 822B BEQ $8255
    if n & 0xFF == 0 { return u8255(m, left - 8, a, x, y, n | c << 16 | v); }
    // 822D INC $E9
    let i = 0xE9; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 822F LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 8231 CMP #$3E
    let t = 0x3E;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8233 BCC $8239
    if c == 0 { return u8239(m, left - 20, a, x, y, n | c << 16 | v); }
    // 8235 SBC #$08
    let t = 0x08;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8237 STA $84
    m.set_w(0x84, a);
    return u8239(m, left - 24, a, x, y, n | c << 16 | v);
}

pub(super) fn u8239(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x8239); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8239 LDA $E2
    let t = m.w(0xE2);
    a = t; n = t;
    // 823B CLC
    c = 0;
    // 823C ADC #$20
    let t = 0x20;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 823E STA $E2
    m.set_w(0xE2, a);
    // 8240 BCC $8244
    if c == 0 { return u8244(m, left - 13, a, x, y, n | c << 16 | v); }
    // 8242 INC $58
    let i = 0x58; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u8244(m, left - 17, a, x, y, n | c << 16 | v);
}

pub(super) fn u8244(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x8244); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8244 CMP #$C0
    let t = 0xC0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8246 BNE $8287
    if n & 0xFF != 0 { return u8287(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 8248 LDA $58
    let t = m.w(0x58);
    a = t; n = t;
    // 824A CMP #$23
    let t = 0x23;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 824C BNE $8287
    if n & 0xFF != 0 { return u8287(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 824E LDA #$28
    let t = 0x28;
    a = t; n = t;
    // 8250 STA $58
    m.set_w(0x58, a);
    // 8252 JMP $8221
    return u8221(m, left - 19, a, x, y, n | c << 16 | f & V);
}

/// Mode7Scroll_ScrollWorldH
pub(super) fn u8255(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8255); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8255 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 8257 LDX #$FE
    let t = 0xFE;
    x = t; n = t;
    // 8259 LDY $10
    let t = m.w(0x10);
    y = t; n = t;
    // 825B BNE $8260
    if n & 0xFF != 0 { return u8260(m, left - 10, a, x, y, n | f & !NZ); }
    // 825D ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 825E LDX #$FC
    let t = 0xFC;
    x = t; n = t;
    return u8260(m, left - 13, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8260(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0x8260); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8260 STA $00
    m.set_w(0x00, a);
    // 8262 STX $01
    m.set_w(0x01, x);
    // 8264 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 8266 BIT $98
    let t = m.w(0x98);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // 8268 BEQ $8288
    if n & 0xFF == 0 { return u8288(m, left - 14, a, x, y, n | c << 16 | v); }
    // 826A DEC $E8
    let i = 0xE8; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 826C LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 826E CMP #$F0
    let t = 0xF0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8270 BCS $8276
    if c != 0 { return u8276(m, left - 26, a, x, y, n | c << 16 | v); }
    // 8272 ADC $00
    let t = m.w(0x00);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8274 STA $70
    m.set_w(0x70, a);
    return u8276(m, left - 31, a, x, y, n | c << 16 | v);
}

pub(super) fn u8276(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x8276); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8276 LDA $FD
    let t = m.w(0xFD);
    a = t; n = t;
    // 8278 SEC
    c = 1;
    // 8279 SBC $00
    let t = m.w(0x00);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 827B STA $FD
    m.set_w(0xFD, a);
    // 827D BEQ $8225
    if n & 0xFF == 0 { return u8225(m, left - 14, a, x, y, n | c << 16 | v); }
    // 827F CMP $01
    let t = m.w(0x01);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8281 BNE $8287
    if n & 0xFF != 0 { return u8287(m, left - 19, a, x, y, n | c << 16 | v); }
    return u8283(m, left - 18, a, x, y, n | c << 16 | v);
}

/// Mode7Scroll_SwitchToNT1
pub(super) fn u8283(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8283); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8283 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 8285 STA $5F
    m.set_w(0x5F, a);
    return u8287(m, left - 5, a, x, y, n | f & !NZ);
}

/// Mode7Scroll_ScrollWorld_Return
pub(super) fn u8287(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8287); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8287 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8287) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode7Scroll_ScrollWorldRight
pub(super) fn u8288(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x8288); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8288 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 8289 BIT $98
    let t = m.w(0x98);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // 828B BEQ $8287
    if n & 0xFF == 0 { return u8287(m, left - 8, a, x, y, n | c << 16 | v); }
    // 828D INC $E8
    let i = 0xE8; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 828F LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 8291 CMP #$01
    let t = 0x01;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8293 BCC $8299
    if c == 0 { return u8299(m, left - 20, a, x, y, n | c << 16 | v); }
    // 8295 SBC $00
    let t = m.w(0x00);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8297 STA $70
    m.set_w(0x70, a);
    return u8299(m, left - 25, a, x, y, n | c << 16 | v);
}

pub(super) fn u8299(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x8299); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8299 LDA $FD
    let t = m.w(0xFD);
    a = t; n = t;
    // 829B CLC
    c = 0;
    // 829C ADC $00
    let t = m.w(0x00);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 829E STA $FD
    m.set_w(0xFD, a);
    // 82A0 BNE $8287
    if n & 0xFF != 0 { return u8287(m, left - 14, a, x, y, n | c << 16 | v); }
    // 82A2 JSR $8283
    m.push(0x82); m.push(0xA4);
    return u8283(m, left - 19, a, x, y, n | c << 16 | v);
}

pub(super) fn u82a5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x82A5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 82A5 JMP $8225
    return u8225(m, left - 3, a, x, y, f);
}

/// Mode7Scroll_InitSubmodes
pub(super) fn u82a8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x82A8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 82A8 LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // 82AA JSR $E5E2
    m.push(0x82); m.push(0xAC);
    return bank7::ue5e2(m, left - 9, a, x, y, n | f & !NZ);
}

/// Mode7Scroll_Init_Sub1
pub(super) fn u82bb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x82BB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 82BB JSR $EA3D
    m.push(0x82); m.push(0xBD);
    return bank7::uea3d(m, left - 6, a, x, y, f);
}

pub(super) fn u82be(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x82BE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 82BE JSR $F238
    m.push(0x82); m.push(0xC0);
    return bank7::uf238(m, left - 6, a, x, y, f);
}

pub(super) fn u82c1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x82C1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 82C1 LDA $EE
    let t = m.w(0xEE);
    a = t; n = t;
    // 82C3 STA $0521
    m.set_w(0x521, a);
    // 82C6 JSR $83C2
    m.push(0x82); m.push(0xC8);
    return u83c2(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn u82c9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x82C9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 82C9 DEC $ED
    let i = 0xED; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 82CB INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 82CD JSR $E68F
    m.push(0x82); m.push(0xCF);
    return bank7::ue68f(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn u82d0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x82D0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 82D0 LDA $EC
    let t = m.w(0xEC);
    a = t; n = t;
    // 82D2 BMI $82F4
    if n & N != 0 { return u82f4(m, left - 6, a, x, y, n | f & !NZ); }
    // 82D4 LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    // 82D6 PHA
    m.push(a);
    // 82D7 LDY $98
    let t = m.w(0x98);
    y = t; n = t;
    // 82D9 CPY #$08
    let t = 0x08;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 82DB BEQ $82E1
    if n & 0xFF == 0 { return u82e1(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // 82DD LDA $EC
    let t = m.w(0xEC);
    a = t; n = t;
    // 82DF STA $EB
    m.set_w(0xEB, a);
    return u82e1(m, left - 24, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u82e1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x82E1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 82E1 JSR $83D7
    m.push(0x82); m.push(0xE3);
    return u83d7(m, left - 6, a, x, y, f);
}

pub(super) fn u82e4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x82E4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 82E4 LDA #$15
    let t = 0x15;
    a = t; n = t;
    // 82E6 STA $E9
    m.set_w(0xE9, a);
    // 82E8 LDY $98
    let t = m.w(0x98);
    y = t; n = t;
    // 82EA CPY #$08
    let t = 0x08;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 82EC BEQ $82F5
    if n & 0xFF == 0 { return u82f5(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 82EE JSR $A8C4
    m.push(0x82); m.push(0xF0);
    return ua8c4(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Mode7Scroll_Init_Sub1@RestoreRoomId
pub(super) fn u82f1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x82F1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 82F1 PLA
    a = m.pull(); n = a;
    // 82F2 STA $EB
    m.set_w(0xEB, a);
    return u82f4(m, left - 7, a, x, y, n | f & !NZ);
}

/// Mode7Scroll_Init_Sub1@Exit
pub(super) fn u82f4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x82F4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 82F4 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x82F4) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode7Scroll_Init_Sub1@GoingUp
pub(super) fn u82f5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x82F5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 82F5 JSR $82FB
    m.push(0x82); m.push(0xF7);
    return u82fb(m, left - 6, a, x, y, f);
}

pub(super) fn u82f8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x82F8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 82F8 JMP $82F1
    return u82f1(m, left - 3, a, x, y, f);
}

/// Door_LayOutWithPrevOpened
pub(super) fn u82fb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x82FB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 82FB LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // 82FD BEQ $830D
    if n & 0xFF == 0 { return u830d(m, left - 7, a, x, y, n | f & !NZ); }
    // 82FF LDA $EE
    let t = m.w(0xEE);
    a = t; n = t;
    // 8301 PHA
    m.push(a);
    // 8302 LDA $0521
    let t = m.w(0x521);
    a = t; n = t;
    // 8305 STA $EE
    m.set_w(0xEE, a);
    // 8307 JSR $A4F6
    m.push(0x83); m.push(0x09);
    return ua4f6(m, left - 24, a, x, y, n | f & !NZ);
}

pub(super) fn u830a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x830A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 830A PLA
    a = m.pull(); n = a;
    // 830B STA $EE
    m.set_w(0xEE, a);
    return u830d(m, left - 7, a, x, y, n | f & !NZ);
}

pub(super) fn u830d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x830D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 830D RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x830D) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode7Scroll_Init_Sub0
pub(super) fn u830e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x830E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 830E LDA $0522
    let t = m.w(0x522);
    a = t; n = t;
    // 8311 BEQ $8317
    if n & 0xFF == 0 { return u8317(m, left - 7, a, x, y, n | f & !NZ); }
    // 8313 LDA $EA
    let t = m.w(0xEA);
    a = t; n = t;
    // 8315 STA $EB
    m.set_w(0xEB, a);
    return u8317(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u8317(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8317); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8317 LDA $051A
    let t = m.w(0x51A);
    a = t; n = t;
    // 831A BEQ $833A
    if n & 0xFF == 0 { return u833a(m, left - 7, a, x, y, n | f & !NZ); }
    // 831C JMP $FF34
    return bank7::uff34(m, left - 9, a, x, y, n | f & !NZ);
}

/// Mode7Scroll_Init_Sub2
pub(super) fn u831f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x831F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 831F JSR $A924
    m.push(0x83); m.push(0x21);
    return ua924(m, left - 6, a, x, y, f);
}

pub(super) fn u8322(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x8322); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8322 LDA $0302
    let t = m.w(0x302);
    a = t; n = t;
    // 8325 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 8327 CLC
    c = 0;
    // 8328 ADC #$27
    let t = 0x27;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 832A STA $0302
    m.set_w(0x302, a);
    // 832D LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 832F CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8331 BCS $8336
    if c != 0 { return u8336(m, left - 22, a, x, y, n | c << 16 | v); }
    // 8333 INC $0302
    let i = 0x302; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u8336(m, left - 27, a, x, y, n | c << 16 | v);
}

pub(super) fn u8336(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8336); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8336 DEC $E9
    let i = 0xE9; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 8338 BPL $833C
    if n & N == 0 { return u833c(m, left - 8, a, x, y, n | f & !NZ); }
    return u833a(m, left - 7, a, x, y, n | f & !NZ);
}

/// Mode7Scroll_Init_IncSubmode
pub(super) fn u833a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x833A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 833A INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u833c(m, left - 5, a, x, y, n | f & !NZ);
}

pub(super) fn u833c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x833C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 833C RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x833C) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode7Scroll_Init_Sub3And4_TransferAttrsToNT2
pub(super) fn u833d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x833D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 833D LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 833F BIT $98
    let t = m.w(0x98);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // 8341 BNE $8348
    if n & 0xFF != 0 { return u8348(m, left - 8, a, x, y, n | c << 16 | v); }
    // 8343 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 8344 BIT $98
    let t = m.w(0x98);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // 8346 BEQ $8358
    if n & 0xFF == 0 { return u8358(m, left - 15, a, x, y, n | c << 16 | v); }
    return u8348(m, left - 14, a, x, y, n | c << 16 | v);
}

/// Mode7Scroll_Init_Sub3And4_TransferAttrsToNT2@Vertical
pub(super) fn u8348(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x8348); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8348 LDA #$C0
    let t = 0xC0;
    a = t; n = t;
    return u834a(m, left - 2, a, x, y, n | f & !NZ);
}

/// Mode7Scroll_Init_Sub3And4_TransferAttrsToNT2@TransferHalfPlayAreaAttrs
pub(super) fn u834a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x834A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 834A LDY #$17
    let t = 0x17;
    y = t; n = t;
    // 834C LDX $13
    let t = m.w(0x13);
    x = t; n = t;
    // 834E CPX #$03
    let t = 0x03;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 8350 BEQ $8355
    if n & 0xFF == 0 { return u8355(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 8352 JSR $848C
    m.push(0x83); m.push(0x54);
    return u848c(m, left - 15, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8355(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8355); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8355 JMP $8CA4
    return u8ca4(m, left - 3, a, x, y, f);
}

/// Mode7Scroll_Init_Sub3And4_TransferAttrsToNT2@Horizontal
pub(super) fn u8358(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8358); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8358 LDA #$D0
    let t = 0xD0;
    a = t; n = t;
    // 835A BNE $834A
    if n & 0xFF != 0 { return u834a(m, left - 5, a, x, y, n | f & !NZ); }
    return u835c(m, left - 4, a, x, y, n | f & !NZ);
}

/// Mode7Scroll_Init_Sub5
pub(super) fn u835c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x835C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 835C LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 835E STA $051C
    m.set_w(0x51C, a);
    // 8361 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 8363 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8365 BCS $836B
    if c != 0 { return u836b(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // 8367 LDY #$4E
    let t = 0x4E;
    y = t; n = t;
    // 8369 STY $14
    m.set_w(0x14, y);
    return u836b(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Mode7Scroll_Init_Sub5@Vertical
pub(super) fn u836b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x836B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 836B CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 836D BNE $837C
    if n & 0xFF != 0 { return u837c(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 836F LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    // 8371 PHA
    m.push(a);
    // 8372 LDA $EC
    let t = m.w(0xEC);
    a = t; n = t;
    // 8374 STA $EB
    m.set_w(0xEB, a);
    // 8376 JSR $A8C4
    m.push(0x83); m.push(0x78);
    return ua8c4(m, left - 22, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8379(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x8379); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8379 PLA
    a = m.pull(); n = a;
    // 837A STA $EB
    m.set_w(0xEB, a);
    return u837c(m, left - 7, a, x, y, n | f & !NZ);
}

/// Mode7Scroll_Init_Sub5@CheckDark
pub(super) fn u837c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x837C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 837C LDY $EC
    let t = m.w(0xEC);
    y = t; n = t;
    // 837E JSR $B68D
    m.push(0x83); m.push(0x80);
    return ub68d(m, left - 9, a, x, y, n | f & !NZ);
}

pub(super) fn u8381(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8381); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8381 BEQ $83A3
    if n & 0xFF == 0 { return u83a3(m, left - 3, a, x, y, f); }
    // 8383 LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // 8385 JSR $B68D
    m.push(0x83); m.push(0x87);
    return ub68d(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn u8388(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8388); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8388 BNE $8397
    if n & 0xFF != 0 { return u8397(m, left - 3, a, x, y, f); }
    return u838a(m, left - 2, a, x, y, f);
}

/// Mode7Scroll_Init_Sub5@DarkenRoom
pub(super) fn u838a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x838A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 838A LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 838C STA $051F
    m.set_w(0x51F, a);
    // 838F LDA #$40
    let t = 0x40;
    a = t; n = t;
    // 8391 STA $051C
    m.set_w(0x51C, a);
    // 8394 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8396 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 17, a, x, y, n | f & !NZ, 0x8396) }; return to(m, left - 23, a, x, y, n | f & !NZ, t);
}

/// Mode7Scroll_Init_Sub5@CheckIfLit
pub(super) fn u8397(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8397); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8397 LDA $051F
    let t = m.w(0x51F);
    a = t; n = t;
    // 839A BNE $838A
    if n & 0xFF != 0 { return u838a(m, left - 7, a, x, y, n | f & !NZ); }
    // 839C BEQ $83A3
    if n & 0xFF == 0 { return u83a3(m, left - 9, a, x, y, n | f & !NZ); }
    return u839e(m, left - 8, a, x, y, n | f & !NZ);
}

/// Mode7Scroll_Init_Sub6
pub(super) fn u839e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x839E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 839E JSR $74B7
    m.push(0x83); m.push(0xA0);
    return to(m, left - 6, a, x, y, f, 0x74B7);
}

pub(super) fn u83a1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x83A1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 83A1 BNE $83AD
    if n & 0xFF != 0 { return u83ad(m, left - 3, a, x, y, f); }
    return u83a3(m, left - 2, a, x, y, f);
}

/// Mode7Scroll_Init_Finish
pub(super) fn u83a3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x83A3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 83A3 LDA $EC
    let t = m.w(0xEC);
    a = t; n = t;
    // 83A5 STA $EB
    m.set_w(0xEB, a);
    // 83A7 JSR $83B2
    m.push(0x83); m.push(0xA9);
    return u83b2(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u83aa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x83AA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 83AA JSR $6C90
    m.push(0x83); m.push(0xAC);
    return to(m, left - 6, a, x, y, f, 0x6C90);
}

/// Mode7Scroll_Init_Return
pub(super) fn u83ad(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x83AD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 83AD RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x83AD) }; return to(m, left - 6, a, x, y, f, t);
}

/// Scroll_WriteAndEnableSprite0
pub(super) fn u83b2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x83B2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 83B2 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 83B4 STA $E3
    m.set_w(0xE3, a);
    // 83B6 LDY #$03
    let t = 0x03;
    y = t; n = t;
    return u83b8(m, left - 7, a, x, y, n | f & !NZ);
}

pub(super) fn u83b8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x83B8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 83B8 LDA $83AE,Y
    let t = m.p(y + 0x143AE); left -= (y + 0xAE >> 8) as i32;
    a = t; n = t;
    // 83BB STA $0200,Y
    m.set_w(y + 0x0200, a);
    // 83BE DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 83BF BPL $83B8
    if n & N == 0 { return u83b8(m, left - 14, a, x, y, n | f & !NZ); }
    // 83C1 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 13, a, x, y, n | f & !NZ, 0x83C1) }; return to(m, left - 19, a, x, y, n | f & !NZ, t);
}

/// Door_SetEnteringDoorwayOpened
pub(super) fn u83c2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0x83C2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 83C2 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 83C4 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 83C5 AND #$05
    let t = 0x05;
    a &= t; n = a;
    // 83C7 STA $00
    m.set_w(0x00, a);
    // 83C9 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 83CB ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 83CC AND #$0A
    let t = 0x0A;
    a &= t; n = a;
    // 83CE ORA $00
    let t = m.w(0x00);
    a |= t; n = a;
    // 83D0 STA $EE
    m.set_w(0xEE, a);
    // 83D2 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 23, a, x, y, n | c << 16 | f & V, 0x83D2) }; return to(m, left - 29, a, x, y, n | c << 16 | f & V, t);
}

/// Room_FillPlayAreaAttrs
pub(super) fn u83d7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x83D7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 83D7 TAY
    y = a; n = y;
    // 83D8 LDA $687E,Y
    let t = m.s(y + 0x087E); left -= (y + 0x7E >> 8) as i32;
    a = t; n = t;
    // 83DB AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 83DD TAX
    x = a; n = x;
    // 83DE LDA $83D3,X
    let t = m.p(x + 0x143D3); left -= (x + 0xD3 >> 8) as i32;
    a = t; n = t;
    // 83E1 LDX #$2F
    let t = 0x2F;
    x = t; n = t;
    return u83e3(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn u83e3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x83E3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 83E3 STA $0530,X
    m.set_w(x + 0x0530, a);
    // 83E6 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 83E7 BPL $83E3
    if n & N == 0 { return u83e3(m, left - 10, a, x, y, n | f & !NZ); }
    // 83E9 LDA $68FE,Y
    let t = m.s(y + 0x08FE); left -= (y + 0xFE >> 8) as i32;
    a = t; n = t;
    // 83EC AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 83EE TAX
    x = a; n = x;
    // 83EF LDY #$09
    let t = 0x09;
    y = t; n = t;
    return u83f1(m, left - 19, a, x, y, n | f & !NZ);
}

/// Room_FillPlayAreaAttrs@LoopRow
pub(super) fn u83f1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x83F1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 83F1 TYA
    a = y; n = a;
    // 83F2 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // 83F4 BEQ $8404
    if n & 0xFF == 0 { return u8404(m, left - 8, a, x, y, n | f & !NZ); }
    // 83F6 CMP #$07
    let t = 0x07;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 83F8 BEQ $8404
    if n & 0xFF == 0 { return u8404(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 83FA CPY #$21
    let t = 0x21;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 83FC BCS $840A
    if c != 0 { return u840a(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // 83FE LDA $83D3,X
    let t = m.p(x + 0x143D3); left -= (x + 0xD3 >> 8) as i32;
    a = t; n = t;
    // 8401 STA $0530,Y
    m.set_w(y + 0x0530, a);
    return u8404(m, left - 23, a, x, y, n | c << 16 | f & V);
}

/// Room_FillPlayAreaAttrs@NextLoopRow
pub(super) fn u8404(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8404); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8404 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 8405 CPY #$27
    let t = 0x27;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8407 BCC $83F1
    if c == 0 { return u83f1(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 8409 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | c << 16 | f & V, 0x8409) }; return to(m, left - 12, a, x, y, n | c << 16 | f & V, t);
}

/// Room_FillPlayAreaAttrs@CombineInnerOuter
pub(super) fn u840a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x840A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 840A LDA $83D3,X
    let t = m.p(x + 0x143D3); left -= (x + 0xD3 >> 8) as i32;
    a = t; n = t;
    // 840D AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 840F STA $00
    m.set_w(0x00, a);
    // 8411 LDA $0530,Y
    let t = m.w(y + 0x0530); left -= (y + 0x30 >> 8) as i32;
    a = t; n = t;
    // 8414 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 8416 ORA $00
    let t = m.w(0x00);
    a |= t; n = a;
    // 8418 STA $0530,Y
    m.set_w(y + 0x0530, a);
    // 841B JMP $8404
    return u8404(m, left - 26, a, x, y, n | f & !NZ);
}

/// Mode7Scroll_UpdateSubmodeAndDrawLink
pub(super) fn u841e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x841E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 841E JSR $8424
    m.push(0x84); m.push(0x20);
    return u8424(m, left - 6, a, x, y, f);
}

pub(super) fn u8421(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8421); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8421 JMP $F238
    return bank7::uf238(m, left - 3, a, x, y, f);
}

/// Mode7Scroll_UpdateSubmode
pub(super) fn u8424(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8424); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8424 LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // 8426 JSR $E5E2
    m.push(0x84); m.push(0x28);
    return bank7::ue5e2(m, left - 9, a, x, y, n | f & !NZ);
}

/// Mode7Scroll_Update_Sub0
pub(super) fn u8439(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 32 { return out(m, left, a, x, y, f, 0x8439); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8439 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 843B STA $E2
    m.set_w(0xE2, a);
    // 843D STA $FD
    m.set_w(0xFD, a);
    // 843F LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 8441 BIT $98
    let t = m.w(0x98);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // 8443 BNE $8471
    if n & 0xFF != 0 { return u8471(m, left - 16, a, x, y, n | c << 16 | v); }
    // 8445 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 8446 BIT $98
    let t = m.w(0x98);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // 8448 BEQ $8457
    if n & 0xFF == 0 { return u8457(m, left - 23, a, x, y, n | c << 16 | v); }
    // 844A LDA #$21
    let t = 0x21;
    a = t; n = t;
    // 844C STA $58
    m.set_w(0x58, a);
    // 844E LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 8450 STA $E9
    m.set_w(0xE9, a);
    return u8452(m, left - 32, a, x, y, n | c << 16 | v);
}

/// Mode7Scroll_Inc2Submodes
pub(super) fn u8452(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x8452); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8452 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8454 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8456 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | f & !NZ, 0x8456) }; return to(m, left - 16, a, x, y, n | f & !NZ, t);
}

/// Mode7Scroll_Update_Sub0_Horizontal
pub(super) fn u8457(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8457); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8457 LDY #$A0
    let t = 0xA0;
    y = t; n = t;
    // 8459 LDX $10
    let t = m.w(0x10);
    x = t; n = t;
    // 845B BNE $845F
    if n & 0xFF != 0 { return u845f(m, left - 8, a, x, y, n | f & !NZ); }
    // 845D LDY #$E0
    let t = 0xE0;
    y = t; n = t;
    return u845f(m, left - 9, a, x, y, n | f & !NZ);
}

pub(super) fn u845f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x845F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 845F LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 8460 BIT $98
    let t = m.w(0x98);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // 8462 BEQ $846C
    if n & 0xFF == 0 { return u846c(m, left - 8, a, x, y, n | c << 16 | v); }
    // 8464 LDY #$81
    let t = 0x81;
    y = t; n = t;
    // 8466 LDX $10
    let t = m.w(0x10);
    x = t; n = t;
    // 8468 BNE $846C
    if n & 0xFF != 0 { return u846c(m, left - 15, a, x, y, n | c << 16 | v); }
    // 846A LDY #$41
    let t = 0x41;
    y = t; n = t;
    return u846c(m, left - 16, a, x, y, n | c << 16 | v);
}

/// Mode7Scroll_Update_Sub0_Horizontal@SetColumn
pub(super) fn u846c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x846C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 846C STY $E8
    m.set_w(0xE8, y);
    // 846E JMP $8452
    return u8452(m, left - 6, a, x, y, f);
}

/// Mode7Scroll_Update_Sub0_Up
pub(super) fn u8471(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x8471); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8471 LDA #$28
    let t = 0x28;
    a = t; n = t;
    // 8473 STA $58
    m.set_w(0x58, a);
    // 8475 LDA #$16
    let t = 0x16;
    a = t; n = t;
    // 8477 STA $E9
    m.set_w(0xE9, a);
    // 8479 LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    // 847B JSR $83D7
    m.push(0x84); m.push(0x7D);
    return u83d7(m, left - 19, a, x, y, n | f & !NZ);
}

/// Mode7Scroll_Update_Sub1
pub(super) fn u847e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x847E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 847E JSR $8484
    m.push(0x84); m.push(0x80);
    return u8484(m, left - 6, a, x, y, f);
}

pub(super) fn u8481(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8481); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8481 JMP $8501
    return u8501(m, left - 3, a, x, y, f);
}

/// Transfer_ChoosePlayAreaAttrsHalfBySubmode
pub(super) fn u8484(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8484); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8484 LDA #$D0
    let t = 0xD0;
    a = t; n = t;
    // 8486 LDY #$17
    let t = 0x17;
    y = t; n = t;
    // 8488 LDX $13
    let t = m.w(0x13);
    x = t; n = t;
    // 848A BEQ $8491
    if n & 0xFF == 0 { return u8491(m, left - 10, a, x, y, n | f & !NZ); }
    return u848c(m, left - 9, a, x, y, n | f & !NZ);
}

/// Transfer_GetPlayAreaAttrsBottomHalf
pub(super) fn u848c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x848C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 848C LDY #$2F
    let t = 0x2F;
    y = t; n = t;
    // 848E CLC
    c = 0;
    // 848F ADC #$18
    let t = 0x18;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return u8491(m, left - 6, a, x, y, n | c << 16 | v);
}

pub(super) fn u8491(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8491); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8491 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8491) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode7Scroll_Update_Sub2
pub(super) fn u8492(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x8492); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8492 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8494 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 8496 CLC
    c = 0;
    // 8497 ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8499 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 849B LDY $10
    let t = m.w(0x10);
    y = t; n = t;
    // 849D BNE $84A1
    if n & 0xFF != 0 { return u84a1(m, left - 20, a, x, y, n | c << 16 | v); }
    // 849F AND #$01
    let t = 0x01;
    a &= t; n = a;
    return u84a1(m, left - 21, a, x, y, n | c << 16 | v);
}

pub(super) fn u84a1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x84A1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84A1 STA $E6
    m.set_w(0xE6, a);
    // 84A3 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 3, a, x, y, f, 0x84A3) }; return to(m, left - 9, a, x, y, f, t);
}

/// Mode7Scroll_Update_Sub3
pub(super) fn u84a4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x84A4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84A4 JSR $81DD
    m.push(0x84); m.push(0xA6);
    return u81dd(m, left - 6, a, x, y, f);
}

pub(super) fn u84a7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x84A7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84A7 JSR $8506
    m.push(0x84); m.push(0xA9);
    return u8506(m, left - 6, a, x, y, f);
}

pub(super) fn u84aa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x84AA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84AA LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // 84AC CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 84AE BEQ $84B9
    if n & 0xFF == 0 { return u84b9(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 84B0 LDY #$FF
    let t = 0xFF;
    y = t; n = t;
    // 84B2 STY $E9
    m.set_w(0xE9, y);
    // 84B4 STY $ED
    m.set_w(0xED, y);
    // 84B6 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 84B7 STY $E8
    m.set_w(0xE8, y);
    return u84b9(m, left - 20, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u84b9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x84B9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84B9 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x84B9) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode7Scroll_Update_Sub6
pub(super) fn u84ba(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x84BA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84BA LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // 84BC BEQ $84CC
    if n & 0xFF == 0 { return u84cc(m, left - 6, a, x, y, n | f & !NZ); }
    // 84BE LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // 84C0 JSR $B68D
    m.push(0x84); m.push(0xC2);
    return ub68d(m, left - 14, a, x, y, n | f & !NZ);
}

pub(super) fn u84c3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x84C3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84C3 BEQ $84CC
    if n & 0xFF == 0 { return u84cc(m, left - 3, a, x, y, f); }
    // 84C5 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 84C7 STA $E9
    m.set_w(0xE9, a);
    // 84C9 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 84CB RTS
    let Some(t) = m.pull_return() else { return out(m, left - 12, a, x, y, n | f & !NZ, 0x84CB) }; return to(m, left - 18, a, x, y, n | f & !NZ, t);
}

/// Mode7Scroll_Update_Sub7
pub(super) fn u84cc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0x84CC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84CC LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 84CE STA $13
    m.set_w(0x13, a);
    // 84D0 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 84D1 STA $11
    m.set_w(0x11, a);
    // 84D3 STA $010C
    m.set_w(0x10C, a);
    // 84D6 STA $E7
    m.set_w(0xE7, a);
    // 84D8 STA $E3
    m.set_w(0xE3, a);
    // 84DA LDA #$04
    let t = 0x04;
    a = t; n = t;
    // 84DC STA $12
    m.set_w(0x12, a);
    // 84DE RTS
    let Some(t) = m.pull_return() else { return out(m, left - 25, a, x, y, n | c << 16 | f & V, 0x84DE) }; return to(m, left - 31, a, x, y, n | c << 16 | f & V, t);
}

/// Mode7Scroll_Update_Sub4
pub(super) fn u84df(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x84DF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84DF LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 84E1 BIT $98
    let t = m.w(0x98);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // 84E3 BEQ $84E8
    if n & 0xFF == 0 { return u84e8(m, left - 8, a, x, y, n | c << 16 | v); }
    // 84E5 JMP $8452
    return u8452(m, left - 10, a, x, y, n | c << 16 | v);
}

/// Mode7Scroll_Update_Sub4And5_TransferAttrs
pub(super) fn u84e8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x84E8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84E8 LDA #$D0
    let t = 0xD0;
    a = t; n = t;
    // 84EA LDY #$17
    let t = 0x17;
    y = t; n = t;
    // 84EC LDX $13
    let t = m.w(0x13);
    x = t; n = t;
    // 84EE CPX #$04
    let t = 0x04;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 84F0 BEQ $8501
    if n & 0xFF == 0 { return u8501(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 84F2 PHA
    m.push(a);
    // 84F3 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 84F5 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 84F7 BCS $84FD
    if c != 0 { return u84fd(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // 84F9 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 84FB STA $5F
    m.set_w(0x5F, a);
    return u84fd(m, left - 26, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u84fd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x84FD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84FD PLA
    a = m.pull(); n = a;
    // 84FE JSR $848C
    m.push(0x85); m.push(0x00);
    return u848c(m, left - 10, a, x, y, n | f & !NZ);
}

/// Transfer_CuePlayAreaAttrsHalfNT0AndAdvanceSubmode
pub(super) fn u8501(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8501); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8501 LDX #$23
    let t = 0x23;
    x = t; n = t;
    // 8503 JMP $8CA6
    return u8ca6(m, left - 5, a, x, y, n | f & !NZ);
}

/// Transfer_CopyColumnOrRowToTileBuf
pub(super) fn u8506(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x8506); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8506 LDA $E9
    let t = m.w(0xE9);
    a = t; n = t;
    // 8508 CMP #$16
    let t = 0x16;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 850A BCS $8515
    if c != 0 { return u8515(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 850C CMP $ED
    let t = m.w(0xED);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 850E BEQ $8520
    if n & 0xFF == 0 { return u8520(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 8510 STA $ED
    m.set_w(0xED, a);
    // 8512 JMP $A924
    return ua924(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Transfer_CopyColumnOrRowToTileBuf@CheckColumn
pub(super) fn u8515(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8515); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8515 LDA $E8
    let t = m.w(0xE8);
    a = t; n = t;
    // 8517 BEQ $8520
    if n & 0xFF == 0 { return u8520(m, left - 6, a, x, y, n | f & !NZ); }
    // 8519 CMP #$21
    let t = 0x21;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 851B BCS $8520
    if c != 0 { return u8520(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 851D JMP $A8DE
    return ua8de(m, left - 12, a, x, y, n | c << 16 | f & V);
}

/// Transfer_CopyColumnOrRowToTileBuf@Exit
pub(super) fn u8520(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8520); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8520 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8520) }; return to(m, left - 6, a, x, y, f, t);
}

/// Scroll_WaitSprite0AndSplit
pub(super) fn u8521(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x8521); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8521 LDA $2002
    let t; (left, t) = m.chip_read(left - 3, 0x2002);
    a = t; n = t;
    return u8524(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u8524(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8524); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8524 AND #$40
    let t = 0x40;
    a &= t; n = a;
    // 8526 BEQ $8521
    if n & 0xFF == 0 { left = m.pass_over(left - 5, 9, 0x40, a); return u8521(m, left, a, x, y, n | f & !NZ); }
    // 8528 LDA $2002
    let t; (left, t) = m.chip_read(left - 7, 0x2002);
    a = t; n = t;
    return u852b(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u852b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x852B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 852B LDY #$03
    let t = 0x03;
    y = t; n = t;
    return u852d(m, left - 2, a, x, y, n | f & !NZ);
}

/// Scroll_WaitSprite0AndSplit@DelayOuter
pub(super) fn u852d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x852D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 852D LDX #$30
    let t = 0x30;
    x = t; n = t;
    return u852f(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn u852f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 47 { return out(m, left, a, x, y, f, 0x852F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 852F DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 8530 BPL $852F
    if n & N == 0 { return u852f(m, left - 5, a, x, y, n | f & !NZ); }
    // 8532 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 8533 BPL $852D
    if n & N == 0 { return u852d(m, left - 9, a, x, y, n | f & !NZ); }
    // 8535 NOP
    // 8536 NOP
    // 8537 NOP
    // 8538 NOP
    // 8539 NOP
    // 853A NOP
    // 853B NOP
    // 853C NOP
    // 853D NOP
    // 853E LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // 8540 CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8542 BCS $858C
    if c != 0 { return u858c(m, left - 34, a, x, y, n | c << 16 | f & V); }
    // 8544 LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // 8546 BEQ $858B
    if n & 0xFF == 0 { return u858b(m, left - 39, a, x, y, n | c << 16 | f & V); }
    // 8548 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 854A CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 854C BCC $856D
    if c == 0 { return u856d(m, left - 46, a, x, y, n | c << 16 | f & V); }
    // 854E LDY #$5E
    let t = 0x5E;
    y = t; n = t;
    return u8550(m, left - 47, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8550(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x8550); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8550 NOP
    // 8551 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 8552 BPL $8550
    if n & N == 0 { return u8550(m, left - 7, a, x, y, n | f & !NZ); }
    // 8554 NOP
    // 8555 NOP
    // 8556 NOP
    // 8557 NOP
    // 8558 NOP
    // 8559 LDA $2002
    let t; (left, t) = m.chip_read(left - 19, 0x2002);
    a = t; n = t;
    return u855c(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u855c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x855C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 855C LDA $58
    let t = m.w(0x58);
    a = t; n = t;
    // 855E LDY $E2
    let t = m.w(0xE2);
    y = t; n = t;
    // 8560 STA $2006
    left = m.chip_write(left - 9, 0x2006, a);
    return u8563(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u8563(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x8563); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8563 STY $2006
    left = m.chip_write(left - 3, 0x2006, y);
    return u8566(m, left, a, x, y, f);
}

pub(super) fn u8566(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x8566); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8566 LDA $2007
    let t; (left, t) = m.chip_read(left - 3, 0x2007);
    a = t; n = t;
    return u8569(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u8569(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x8569); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8569 LDA $2007
    let t; (left, t) = m.chip_read(left - 3, 0x2007);
    a = t; n = t;
    return u856c(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u856c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x856C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 856C RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x856C) }; return to(m, left - 6, a, x, y, f, t);
}

/// Scroll_WaitSprite0AndSplit@HorizontalSplit
pub(super) fn u856d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x856D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 856D LDY #$5E
    let t = 0x5E;
    y = t; n = t;
    return u856f(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn u856f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x856F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 856F NOP
    // 8570 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 8571 BPL $856F
    if n & N == 0 { return u856f(m, left - 7, a, x, y, n | f & !NZ); }
    // 8573 NOP
    // 8574 NOP
    // 8575 NOP
    // 8576 LDA $FF
    let t = m.w(0xFF);
    a = t; n = t;
    // 8578 AND #$FE
    let t = 0xFE;
    a &= t; n = a;
    // 857A ORA $5F
    let t = m.w(0x5F);
    a |= t; n = a;
    // 857C STA $FF
    m.set_w(0xFF, a);
    // 857E STA $2000
    left = m.chip_write(left - 26, 0x2000, a);
    return u8581(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u8581(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x8581); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8581 LDA $FD
    let t = m.w(0xFD);
    a = t; n = t;
    // 8583 STA $2005
    left = m.chip_write(left - 6, 0x2005, a);
    return u8586(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u8586(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8586); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8586 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8588 STA $2005
    left = m.chip_write(left - 5, 0x2005, a);
    return u858b(m, left, a, x, y, n | f & !NZ);
}

/// Scroll_WaitSprite0AndSplit@Exit
pub(super) fn u858b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x858B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 858B RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x858B) }; return to(m, left - 6, a, x, y, f, t);
}

/// Scroll_WaitSprite0AndSplit@ModeAtLeast8
pub(super) fn u858c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x858C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 858C CMP #$11
    let t = 0x11;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 858E BCS $8593
    if c != 0 { return u8593(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 8590 JMP $E625
    return bank7::ue625(m, left - 7, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8593(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8593); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8593 LDA $FF
    let t = m.w(0xFF);
    a = t; n = t;
    // 8595 ORA #$01
    let t = 0x01;
    a |= t; n = a;
    // 8597 STA $FF
    m.set_w(0xFF, a);
    // 8599 STA $2000
    left = m.chip_write(left - 11, 0x2000, a);
    return u859c(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u859c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x859C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 859C RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x859C) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode8Continue_Init
pub(super) fn u8600(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8600); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8600 JSR $E625
    m.push(0x86); m.push(0x02);
    return bank7::ue625(m, left - 6, a, x, y, f);
}

pub(super) fn u8603(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x8603); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8603 LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // 8605 BNE $8613
    if n & 0xFF != 0 { return u8613(m, left - 6, a, x, y, n | f & !NZ); }
    // 8607 STA $005A
    m.set_w(0x05A, a);
    // 860A JSR $E46D
    m.push(0x86); m.push(0x0C);
    return bank7::ue46d(m, left - 15, a, x, y, n | f & !NZ);
}

pub(super) fn u860d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x860D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 860D JSR $EA2B
    m.push(0x86); m.push(0x0F);
    return bank7::uea2b(m, left - 6, a, x, y, f);
}

pub(super) fn u8610(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8610); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8610 JMP $EA00
    return bank7::uea00(m, left - 3, a, x, y, f);
}

pub(super) fn u8613(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8613); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8613 LDA #$04
    let t = 0x04;
    a = t; n = t;
    // 8615 STA $14
    m.set_w(0x14, a);
    // 8617 JMP $6C90
    return to(m, left - 8, a, x, y, n | f & !NZ, 0x6C90);
}

/// ModeDSave_Init
pub(super) fn u861a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x861A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 861A JSR $E46D
    m.push(0x86); m.push(0x1C);
    return bank7::ue46d(m, left - 6, a, x, y, f);
}

pub(super) fn u861d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x861D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 861D JSR $B4AC
    m.push(0x86); m.push(0x1F);
    return ub4ac(m, left - 6, a, x, y, f);
}

pub(super) fn u8620(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8620); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8620 BCS $8625
    if c != 0 { return u8625(m, left - 3, a, x, y, f); }
    // 8622 JMP $6C90
    return to(m, left - 5, a, x, y, f, 0x6C90);
}

pub(super) fn u8625(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8625); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8625 JMP $FF50
    return bank7::uff50(m, left - 3, a, x, y, f);
}

/// Mode10Stairs_Init
pub(super) fn u8628(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8628); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8628 LDX #$00
    let t = 0x00;
    x = t; n = t;
    // 862A JSR $EDF4
    m.push(0x86); m.push(0x2C);
    return bank7::uedf4(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u862d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x862D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 862D CMP #$24
    let t = 0x24;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 862F BNE $8643
    if n & 0xFF != 0 { return u8643(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 8631 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8633 STA $0619
    m.set_w(0x619, a);
    // 8636 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 8638 STA $0603
    m.set_w(0x603, a);
    // 863B LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 863D CLC
    c = 0;
    // 863E ADC #$10
    let t = 0x10;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8640 STA $0412
    m.set_w(0x412, a);
    return u8643(m, left - 27, a, x, y, n | c << 16 | v);
}

pub(super) fn u8643(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8643); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8643 INC $11
    let i = 0x11; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8645 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0x8645) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// Mode4Enter_Init
pub(super) fn u877b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x877B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 877B LDX $13
    let t = m.w(0x13);
    x = t; n = t;
    // 877D BEQ $87C6
    if n & 0xFF == 0 { return u87c6(m, left - 6, a, x, y, n | f & !NZ); }
    // 877F DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 8780 BNE $878E
    if n & 0xFF != 0 { return u878e(m, left - 10, a, x, y, n | f & !NZ); }
    // 8782 LDA $E9
    let t = m.w(0xE9);
    a = t; n = t;
    // 8784 BMI $878B
    if n & N != 0 { return u878b(m, left - 15, a, x, y, n | f & !NZ); }
    // 8786 JSR $AC16
    m.push(0x87); m.push(0x88);
    return uac16(m, left - 20, a, x, y, n | f & !NZ);
}

pub(super) fn u8789(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8789); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8789 BCC $878D
    if c == 0 { return u878d(m, left - 3, a, x, y, f); }
    return u878b(m, left - 2, a, x, y, f);
}

pub(super) fn u878b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x878B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 878B INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u878d(m, left - 5, a, x, y, n | f & !NZ);
}

/// Mode4Enter_Init@Exit
pub(super) fn u878d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x878D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 878D RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x878D) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode4Enter_Init@CheckSub2
pub(super) fn u878e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x878E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 878E DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 878F BNE $87B9
    if n & 0xFF != 0 { return u87b9(m, left - 5, a, x, y, n | f & !NZ); }
    // 8791 LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // 8793 JSR $B68D
    m.push(0x87); m.push(0x95);
    return ub68d(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn u8796(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8796); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8796 BNE $87BE
    if n & 0xFF != 0 { return u87be(m, left - 3, a, x, y, f); }
    // 8798 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 879A JSR $B560
    m.push(0x87); m.push(0x9C);
    return ub560(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn u879d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x879D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 879D SEC
    c = 1;
    // 879E SBC $EB
    let t = m.w(0xEB);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 87A0 JSR $7021
    m.push(0x87); m.push(0xA2);
    return to(m, left - 11, a, x, y, n | c << 16 | v, 0x7021);
}

pub(super) fn u87a3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x87A3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87A3 CLC
    c = 0;
    // 87A4 ADC $EB
    let t = m.w(0xEB);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 87A6 TAY
    y = a; n = y;
    // 87A7 JSR $B68D
    m.push(0x87); m.push(0xA9);
    return ub68d(m, left - 13, a, x, y, n | c << 16 | v);
}

pub(super) fn u87aa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x87AA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87AA BEQ $87BE
    if n & 0xFF == 0 { return u87be(m, left - 3, a, x, y, f); }
    // 87AC LDA $051F
    let t = m.w(0x51F);
    a = t; n = t;
    // 87AF BNE $87BE
    if n & 0xFF != 0 { return u87be(m, left - 9, a, x, y, n | f & !NZ); }
    // 87B1 LDA #$C0
    let t = 0xC0;
    a = t; n = t;
    return u87b3(m, left - 10, a, x, y, n | f & !NZ);
}

/// Palette_SetFadeCycleAndAdvanceSubmode
pub(super) fn u87b3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x87B3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87B3 STA $051C
    m.set_w(0x51C, a);
    // 87B6 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u87b8(m, left - 9, a, x, y, n | f & !NZ);
}

pub(super) fn u87b8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x87B8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87B8 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x87B8) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode4Enter_Init_Sub3
pub(super) fn u87b9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x87B9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87B9 JSR $74B7
    m.push(0x87); m.push(0xBB);
    return to(m, left - 6, a, x, y, f, 0x74B7);
}

pub(super) fn u87bc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x87BC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87BC BNE $87B8
    if n & 0xFF != 0 { return u87b8(m, left - 3, a, x, y, f); }
    return u87be(m, left - 2, a, x, y, f);
}

/// Mode4Enter_Init_GoToSub0
pub(super) fn u87be(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x87BE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87BE LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 87C0 STA $13
    m.set_w(0x13, a);
    // 87C2 STA $051F
    m.set_w(0x51F, a);
    // 87C5 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 9, a, x, y, n | f & !NZ, 0x87C5) }; return to(m, left - 15, a, x, y, n | f & !NZ, t);
}

/// Room_EnterCommon
pub(super) fn u87c6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x87C6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87C6 JSR $EA3D
    m.push(0x87); m.push(0xC8);
    return bank7::uea3d(m, left - 6, a, x, y, f);
}

pub(super) fn u87c9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x87C9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87C9 JSR $EA51
    m.push(0x87); m.push(0xCB);
    return bank7::uea51(m, left - 6, a, x, y, f);
}

pub(super) fn u87cc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x87CC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87CC LDA #$05
    let t = 0x05;
    a = t; n = t;
    // 87CE LDY #$1F
    let t = 0x1F;
    y = t; n = t;
    // 87D0 JSR $E608
    m.push(0x87); m.push(0xD2);
    return bank7::ue608(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn u87d3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x87D3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87D3 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 87D5 STA $54
    m.set_w(0x54, a);
    // 87D7 STA $55
    m.set_w(0x55, a);
    // 87D9 LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // 87DB LDA $6AFE,Y
    let t = m.s(y + 0x0AFE); left -= (y + 0xFE >> 8) as i32;
    a = t; n = t;
    // 87DE STA $04CD
    m.set_w(0x4CD, a);
    // 87E1 JSR $B0B6
    m.push(0x87); m.push(0xE3);
    return ub0b6(m, left - 25, a, x, y, n | f & !NZ);
}

pub(super) fn u87e4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 67 { return out(m, left, a, x, y, f, 0x87E4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87E4 LDA $5A
    let t = m.w(0x5A);
    a = t; n = t;
    // 87E6 BEQ $8820
    if n & 0xFF == 0 { return u8820(m, left - 7, a, x, y, n | f & !NZ); }
    // 87E8 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // 87EA BNE $8815
    if n & 0xFF != 0 { return u8815(m, left - 12, a, x, y, n | f & !NZ); }
    // 87EC LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // 87EE LDA $687E,Y
    let t = m.s(y + 0x087E); left -= (y + 0x7E >> 8) as i32;
    a = t; n = t;
    // 87F1 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 87F3 STA $70
    m.set_w(0x70, a);
    // 87F5 LDA $6AFE,Y
    let t = m.s(y + 0x0AFE); left -= (y + 0xFE >> 8) as i32;
    a = t; n = t;
    // 87F8 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // 87FA ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 87FB ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 87FC ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 87FD ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 87FE ADC #$4D
    let t = 0x4D;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8800 STA $84
    m.set_w(0x84, a);
    // 8802 LDY $65
    let t = m.w(0x65);
    y = t; n = t;
    // 8804 CPY #$24
    let t = 0x24;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8806 BNE $8815
    if n & 0xFF != 0 { return u8815(m, left - 49, a, x, y, n | c << 16 | v); }
    // 8808 STA $0412
    m.set_w(0x412, a);
    // 880B CLC
    c = 0;
    // 880C ADC #$10
    let t = 0x10;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 880E STA $84
    m.set_w(0x84, a);
    // 8810 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 8812 STA $0603
    m.set_w(0x603, a);
    return u8815(m, left - 65, a, x, y, n | c << 16 | v);
}

/// Room_EnterCommon@FaceDown
pub(super) fn u8815(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8815); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8815 LDA #$04
    let t = 0x04;
    a = t; n = t;
    // 8817 STA $98
    m.set_w(0x98, a);
    // 8819 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 881B STA $53
    m.set_w(0x53, a);
    // 881D JMP $8859
    return u8859(m, left - 13, a, x, y, n | f & !NZ);
}

/// Room_EnterCommon@Method2
pub(super) fn u8820(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8820); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8820 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 8822 STA $53
    m.set_w(0x53, a);
    // 8824 JSR $7013
    m.push(0x88); m.push(0x26);
    return to(m, left - 12, a, x, y, n | f & !NZ, 0x7013);
}

pub(super) fn u8827(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8827); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8827 AND $EE
    let t = m.w(0xEE);
    a &= t; n = a;
    // 8829 STA $55
    m.set_w(0x55, a);
    // 882B BEQ $8831
    if n & 0xFF == 0 { return u8831(m, left - 9, a, x, y, n | f & !NZ); }
    // 882D LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 882F STA $54
    m.set_w(0x54, a);
    return u8831(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn u8831(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x8831); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8831 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // 8833 BEQ $8859
    if n & 0xFF == 0 { return u8859(m, left - 6, a, x, y, n | f & !NZ); }
    // 8835 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 8837 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 8839 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 883B BEQ $8845
    if n & 0xFF == 0 { return u8845(m, left - 15, a, x, y, n | f & !NZ); }
    // 883D AND #$01
    let t = 0x01;
    a &= t; n = a;
    // 883F BNE $8843
    if n & 0xFF != 0 { return u8843(m, left - 19, a, x, y, n | f & !NZ); }
    // 8841 LDY #$F0
    let t = 0xF0;
    y = t; n = t;
    return u8843(m, left - 20, a, x, y, n | f & !NZ);
}

pub(super) fn u8843(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8843); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8843 STY $70
    m.set_w(0x70, y);
    return u8845(m, left - 3, a, x, y, f);
}

/// Room_EnterCommon@ChooseWalkDistance
pub(super) fn u8845(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8845); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8845 JSR $B0C3
    m.push(0x88); m.push(0x47);
    return ub0c3(m, left - 6, a, x, y, f);
}

pub(super) fn u8848(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x8848); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8848 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // 884A BEQ $8856
    if n & 0xFF == 0 { return u8856(m, left - 5, a, x, y, n | f & !NZ); }
    // 884C CMP #$05
    let t = 0x05;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 884E BEQ $8856
    if n & 0xFF == 0 { return u8856(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8850 CMP #$06
    let t = 0x06;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8852 BEQ $8856
    if n & 0xFF == 0 { return u8856(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 8854 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 8855 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return u8856(m, left - 16, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8856(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8856); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8856 LDA $8672,Y
    let t = m.p(y + 0x14672); left -= (y + 0x72 >> 8) as i32;
    a = t; n = t;
    return u8859(m, left - 4, a, x, y, n | f & !NZ);
}

/// Room_EnterCommon@PlaceObjects
pub(super) fn u8859(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8859); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8859 STA $0394
    m.set_w(0x394, a);
    // 885C JSR $B05E
    m.push(0x88); m.push(0x5E);
    return ub05e(m, left - 10, a, x, y, f);
}

pub(super) fn u885f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x885F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 885F LDX #$0B
    let t = 0x0B;
    x = t; n = t;
    // 8861 STX $0340
    m.set_w(0x340, x);
    return u8864(m, left - 6, a, x, y, n | f & !NZ);
}

/// Room_EnterCommon@ResetObjLoop
pub(super) fn u8864(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8864); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8864 DEC $0492,X
    let i = x + 0x0492; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 8867 JSR $EEE4
    m.push(0x88); m.push(0x69);
    return bank7::ueee4(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn u886a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 72 { return out(m, left, a, x, y, f, 0x886A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 886A STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // 886C STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 886E STA $3D,X
    m.set_w(x + 0x3D & 0xFF, a);
    // 8870 INC $03D0,X
    let i = x + 0x03D0; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8873 INC $0405,X
    let i = x + 0x0405; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8876 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 8878 STA $03BC,X
    m.set_w(x + 0x03BC, a);
    // 887B DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 887C BNE $8864
    if n & 0xFF != 0 { return u8864(m, left - 38, a, x, y, n | f & !NZ); }
    // 887E LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // 8880 LDA $697E,Y
    let t = m.s(y + 0x097E); left -= (y + 0x7E >> 8) as i32;
    a = t; n = t;
    // 8883 PHA
    m.push(a);
    // 8884 AND #$3F
    let t = 0x3F;
    a &= t; n = a;
    // 8886 STA $02
    m.set_w(0x02, a);
    // 8888 LDA $69FE,Y
    let t = m.s(y + 0x09FE); left -= (y + 0xFE >> 8) as i32;
    a = t; n = t;
    // 888B ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 888C BCC $8895
    if c == 0 { return u8895(m, left - 61, a, x, y, n | c << 16 | f & V); }
    // 888E LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 8890 CLC
    c = 0;
    // 8891 ADC #$40
    let t = 0x40;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8893 STA $02
    m.set_w(0x02, a);
    return u8895(m, left - 70, a, x, y, n | c << 16 | v);
}

pub(super) fn u8895(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0x8895); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8895 PLA
    a = m.pull(); n = a;
    // 8896 AND #$C0
    let t = 0xC0;
    a &= t; n = a;
    // 8898 CLC
    c = 0;
    // 8899 ROL A
    let t = a; let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; a = t; n = t;
    // 889A ROL A
    let t = a; let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; a = t; n = t;
    // 889B ROL A
    let t = a; let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; a = t; n = t;
    // 889C TAY
    y = a; n = y;
    // 889D LDA $6BA2,Y
    let t = m.s(y + 0x0BA2); left -= (y + 0xA2 >> 8) as i32;
    a = t; n = t;
    // 88A0 LDY $02
    let t = m.w(0x02);
    y = t; n = t;
    // 88A2 CPY #$62
    let t = 0x62;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 88A4 BCS $88AC
    if c != 0 { return u88ac(m, left - 28, a, x, y, n | c << 16 | f & V); }
    // 88A6 CPY #$32
    let t = 0x32;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 88A8 BCC $88AC
    if c == 0 { return u88ac(m, left - 32, a, x, y, n | c << 16 | f & V); }
    // 88AA LDA #$01
    let t = 0x01;
    a = t; n = t;
    return u88ac(m, left - 33, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u88ac(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x88AC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 88AC STA $03
    m.set_w(0x03, a);
    // 88AE LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // 88B0 BNE $88B8
    if n & 0xFF != 0 { return u88b8(m, left - 9, a, x, y, n | f & !NZ); }
    // 88B2 JSR $90AE
    m.push(0x88); m.push(0xB4);
    return u90ae(m, left - 14, a, x, y, n | f & !NZ);
}

pub(super) fn u88b5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x88B5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 88B5 JMP $88C7
    return u88c7(m, left - 3, a, x, y, f);
}

pub(super) fn u88b8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x88B8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 88B8 JSR $9293
    m.push(0x88); m.push(0xBA);
    return u9293(m, left - 6, a, x, y, f);
}

pub(super) fn u88bb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x88BB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 88BB LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // 88BD CMP #$09
    let t = 0x09;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 88BF BNE $88C7
    if n & 0xFF != 0 { return u88c7(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 88C1 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 88C3 STA $02
    m.set_w(0x02, a);
    // 88C5 STA $03
    m.set_w(0x03, a);
    return u88c7(m, left - 15, a, x, y, n | c << 16 | f & V);
}

/// Room_EnterCommon@StoreObjCount
pub(super) fn u88c7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x88C7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 88C7 LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // 88C9 STA $034E
    m.set_w(0x34E, a);
    // 88CC BEQ $8909
    if n & 0xFF == 0 { return u8909(m, left - 11, a, x, y, n | f & !NZ); }
    // 88CE LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 88D0 BEQ $8909
    if n & 0xFF == 0 { return u8909(m, left - 16, a, x, y, n | f & !NZ); }
    // 88D2 CMP #$62
    let t = 0x62;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 88D4 BCS $88E5
    if c != 0 { return u88e5(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // 88D6 LDX #$00
    let t = 0x00;
    x = t; n = t;
    return u88d8(m, left - 20, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u88d8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x88D8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 88D8 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 88DA STA $0350,X
    m.set_w(x + 0x0350, a);
    // 88DD INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 88DE DEC $03
    let i = 0x03; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 88E0 BNE $88D8
    if n & 0xFF != 0 { return u88d8(m, left - 18, a, x, y, n | f & !NZ); }
    // 88E2 JMP $8903
    return u8903(m, left - 20, a, x, y, n | f & !NZ);
}

/// Room_EnterCommon@PlaceList
pub(super) fn u88e5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0x88E5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 88E5 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 88E7 SEC
    c = 1;
    // 88E8 SBC #$62
    let t = 0x62;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 88EA ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 88EB TAY
    y = a; n = y;
    // 88EC LDA $873F,Y
    let t = m.p(y + 0x1473F); left -= (y + 0x3F >> 8) as i32;
    a = t; n = t;
    // 88EF STA $04
    m.set_w(0x04, a);
    // 88F1 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 88F2 LDA $873F,Y
    let t = m.p(y + 0x1473F); left -= (y + 0x3F >> 8) as i32;
    a = t; n = t;
    // 88F5 STA $05
    m.set_w(0x05, a);
    // 88F7 LDY #$00
    let t = 0x00;
    y = t; n = t;
    return u88f9(m, left - 29, a, x, y, n | c << 16 | v);
}

pub(super) fn u88f9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x88F9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 88F9 LDA ($04),Y
    let p = m.pointer(0x04); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0x88F9) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 88FB STA $0350,Y
    m.set_w(y + 0x0350, a);
    // 88FE INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 88FF CPY $03
    let t = m.w(0x03);
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8901 BNE $88F9
    if n & 0xFF != 0 { return u88f9(m, left - 19, a, x, y, n | c << 16 | f & V); }
    return u8903(m, left - 17, a, x, y, n | c << 16 | f & V);
}

/// Room_EnterCommon@StoreObjTemplate
pub(super) fn u8903(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8903); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8903 LDA $0350
    let t = m.w(0x350);
    a = t; n = t;
    // 8906 STA $035F
    m.set_w(0x35F, a);
    return u8909(m, left - 8, a, x, y, n | f & !NZ);
}

/// Room_EnterCommon@SkipObjects
pub(super) fn u8909(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8909); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8909 JSR $896E
    m.push(0x89); m.push(0x0B);
    return u896e(m, left - 6, a, x, y, f);
}

pub(super) fn u890c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x890C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 890C LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // 890E BNE $8913
    if n & 0xFF != 0 { return u8913(m, left - 6, a, x, y, n | f & !NZ); }
    // 8910 JSR $8941
    m.push(0x89); m.push(0x12);
    return u8941(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn u8913(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8913); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8913 JSR $71DE
    m.push(0x89); m.push(0x15);
    return to(m, left - 6, a, x, y, f, 0x71DE);
}

pub(super) fn u8916(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x8916); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8916 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8918 STA $3D
    m.set_w(0x3D, a);
    // 891A STA $C0
    m.set_w(0xC0, a);
    // 891C STA $D3
    m.set_w(0xD3, a);
    // 891E LDA #$04
    let t = 0x04;
    a = t; n = t;
    // 8920 STA $03D0
    m.set_w(0x3D0, a);
    // 8923 JSR $B366
    m.push(0x89); m.push(0x25);
    return ub366(m, left - 23, a, x, y, n | f & !NZ);
}

pub(super) fn u8926(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8926); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8926 JSR $EAD3
    m.push(0x89); m.push(0x28);
    return bank7::uead3(m, left - 6, a, x, y, f);
}

/// Link_DrawBetweenRooms
pub(super) fn u8929(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8929); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8929 JSR $6E40
    m.push(0x89); m.push(0x2B);
    return to(m, left - 6, a, x, y, f, 0x6E40);
}

pub(super) fn u892c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x892C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 892C LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // 892E CMP #$0B
    let t = 0x0B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8930 BEQ $8939
    if n & 0xFF == 0 { return u8939(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 8932 CMP #$0C
    let t = 0x0C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8934 BEQ $8939
    if n & 0xFF == 0 { return u8939(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 8936 JSR $F238
    m.push(0x89); m.push(0x38);
    return bank7::uf238(m, left - 17, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8939(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8939); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8939 LDA $5A
    let t = m.w(0x5A);
    a = t; n = t;
    // 893B BEQ $8940
    if n & 0xFF == 0 { return u8940(m, left - 6, a, x, y, n | f & !NZ); }
    // 893D JSR $8BAB
    m.push(0x89); m.push(0x3F);
    return u8bab(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn u8940(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8940); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8940 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8940) }; return to(m, left - 6, a, x, y, f, t);
}

/// Room_SetUpTileObjOW
pub(super) fn u8941(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8941); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8941 LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    // 8943 CMP #$3F
    let t = 0x3F;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8945 BEQ $894B
    if n & 0xFF == 0 { return u894b(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 8947 CMP #$55
    let t = 0x55;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8949 BNE $8950
    if n & 0xFF != 0 { return u8950(m, left - 12, a, x, y, n | c << 16 | f & V); }
    return u894b(m, left - 11, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u894b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x894B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 894B LDA #$61
    let t = 0x61;
    a = t; n = t;
    // 894D JMP $895D
    return u895d(m, left - 5, a, x, y, n | f & !NZ);
}

/// Room_SetUpTileObjOW@PlaceTileObj
pub(super) fn u8950(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x8950); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8950 LDA $052C
    let t = m.w(0x52C);
    a = t; n = t;
    // 8953 STA $7B
    m.set_w(0x7B, a);
    // 8955 LDA $052D
    let t = m.w(0x52D);
    a = t; n = t;
    // 8958 STA $8F
    m.set_w(0x8F, a);
    // 895A LDA $052B
    let t = m.w(0x52B);
    a = t; n = t;
    return u895d(m, left - 18, a, x, y, n | f & !NZ);
}

/// Room_SetUpTileObjOW@SetType
pub(super) fn u895d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x895D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 895D STA $035A
    m.set_w(0x35A, a);
    // 8960 JSR $6DB7
    m.push(0x89); m.push(0x62);
    return to(m, left - 10, a, x, y, f, 0x6DB7);
}

pub(super) fn u8963(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8963); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8963 STA $B7
    m.set_w(0xB7, a);
    // 8965 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 3, a, x, y, f, 0x8965) }; return to(m, left - 9, a, x, y, f, t);
}

/// Spawn_AssignPositions
pub(super) fn u896e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x896E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 896E LDY $034E
    let t = m.w(0x34E);
    y = t; n = t;
    // 8971 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 8973 BEQ $89C4
    if n & 0xFF == 0 { return u89c4(m, left - 10, a, x, y, n | f & !NZ); }
    // 8975 CMP #$37
    let t = 0x37;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8977 BEQ $89C4
    if n & 0xFF == 0 { return u89c4(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // 8979 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // 897B BNE $8984
    if n & 0xFF != 0 { return u8984(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // 897D LDA $04CD
    let t = m.w(0x4CD);
    a = t; n = t;
    // 8980 AND #$08
    let t = 0x08;
    a &= t; n = a;
    // 8982 BNE $89C4
    if n & 0xFF != 0 { return u89c4(m, left - 27, a, x, y, n | c << 16 | f & V); }
    return u8984(m, left - 26, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8984(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8984); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8984 LDA $034E
    let t = m.w(0x34E);
    a = t; n = t;
    // 8987 BEQ $89C4
    if n & 0xFF == 0 { return u89c4(m, left - 7, a, x, y, n | f & !NZ); }
    // 8989 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 898B LDY #$FF
    let t = 0xFF;
    y = t; n = t;
    return u898d(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn u898d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x898D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 898D INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 898E LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 898F BCC $898D
    if c == 0 { return u898d(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // 8991 LDA $8646,Y
    let t = m.p(y + 0x14646); left -= (y + 0x46 >> 8) as i32;
    a = t; n = t;
    // 8994 STA $06
    m.set_w(0x06, a);
    // 8996 LDA $864A,Y
    let t = m.p(y + 0x1464A); left -= (y + 0x4A >> 8) as i32;
    a = t; n = t;
    // 8999 STA $07
    m.set_w(0x07, a);
    // 899B LDY $0524
    let t = m.w(0x524);
    y = t; n = t;
    // 899E LDX #$01
    let t = 0x01;
    x = t; n = t;
    return u89a0(m, left - 26, a, x, y, n | c << 16 | f & V);
}

/// Spawn_AssignPositions@LoopSpawnSpot
pub(super) fn u89a0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 39 { return out(m, left, a, x, y, f, 0x89A0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89A0 LDA ($06),Y
    let p = m.pointer(0x06); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0x89A0) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 89A2 PHA
    m.push(a);
    // 89A3 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 89A4 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 89A5 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 89A6 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 89A7 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 89A9 PLA
    a = m.pull(); n = a;
    // 89AA AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 89AC ORA #$0D
    let t = 0x0D;
    a |= t; n = a;
    // 89AE STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 89B0 JSR $8A04
    m.push(0x89); m.push(0xB2);
    return u8a04(m, left - 38, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u89b3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x89B3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89B3 BCS $89B6
    if c != 0 { return u89b6(m, left - 3, a, x, y, f); }
    // 89B5 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    return u89b6(m, left - 4, a, x, y, n | f & !NZ);
}

pub(super) fn u89b6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x89B6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89B6 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 89B7 CPY #$09
    let t = 0x09;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 89B9 BCC $89BD
    if c == 0 { return u89bd(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // 89BB LDY #$00
    let t = 0x00;
    y = t; n = t;
    return u89bd(m, left - 8, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u89bd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x89BD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89BD CPX #$0A
    let t = 0x0A;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 89BF BCC $89A0
    if c == 0 { return u89a0(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 89C1 STY $0524
    m.set_w(0x524, y);
    return u89c4(m, left - 8, a, x, y, n | c << 16 | f & V);
}

/// Spawn_AssignPositions@AssignSpecialPositions
pub(super) fn u89c4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x89C4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89C4 LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // 89C6 CMP #$09
    let t = 0x09;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 89C8 BNE $89DF
    if n & 0xFF != 0 { return u89df(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 89CA LDX #$03
    let t = 0x03;
    x = t; n = t;
    return u89cc(m, left - 9, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u89cc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0x89CC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89CC LDA #$1B
    let t = 0x1B;
    a = t; n = t;
    // 89CE STA $0350,X
    m.set_w(x + 0x0350, a);
    // 89D1 LDA $8966,X
    let t = m.p(x + 0x14966); left -= (x + 0x66 >> 8) as i32;
    a = t; n = t;
    // 89D4 STA $71,X
    m.set_w(x + 0x71 & 0xFF, a);
    // 89D6 LDA $896A,Y
    let t = m.p(y + 0x1496A); left -= (y + 0x6A >> 8) as i32;
    a = t; n = t;
    // 89D9 STA $85,X
    m.set_w(x + 0x85 & 0xFF, a);
    // 89DB DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 89DC BPL $89CC
    if n & N == 0 { return u89cc(m, left - 28, a, x, y, n | f & !NZ); }
    // 89DE RTS
    let Some(t) = m.pull_return() else { return out(m, left - 27, a, x, y, n | f & !NZ, 0x89DE) }; return to(m, left - 33, a, x, y, n | f & !NZ, t);
}

/// Spawn_AssignPositions@CheckCaves
pub(super) fn u89df(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x89DF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89DF CMP #$0B
    let t = 0x0B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 89E1 BEQ $89E7
    if n & 0xFF == 0 { return u89e7(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 89E3 CMP #$0C
    let t = 0x0C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 89E5 BNE $8A03
    if n & 0xFF != 0 { return u8a03(m, left - 10, a, x, y, n | c << 16 | f & V); }
    return u89e7(m, left - 8, a, x, y, n | c << 16 | f & V);
}

/// Spawn_AssignPositions@InCave
pub(super) fn u89e7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x89E7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89E7 LDX #$07
    let t = 0x07;
    x = t; n = t;
    // 89E9 LDA #$00
    let t = 0x00;
    a = t; n = t;
    return u89eb(m, left - 4, a, x, y, n | f & !NZ);
}

pub(super) fn u89eb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0x89EB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89EB STA $0350,X
    m.set_w(x + 0x0350, a);
    // 89EE DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 89EF BPL $89EB
    if n & N == 0 { return u89eb(m, left - 10, a, x, y, n | f & !NZ); }
    // 89F1 LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // 89F3 LDA $68FE,Y
    let t = m.s(y + 0x08FE); left -= (y + 0xFE >> 8) as i32;
    a = t; n = t;
    // 89F6 AND #$FC
    let t = 0xFC;
    a &= t; n = a;
    // 89F8 SEC
    c = 1;
    // 89F9 SBC #$40
    let t = 0x40;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 89FB LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 89FC LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 89FD CLC
    c = 0;
    // 89FE ADC #$6A
    let t = 0x6A;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8A00 STA $0350
    m.set_w(0x350, a);
    return u8a03(m, left - 34, a, x, y, n | c << 16 | v);
}

/// Spawn_AssignPositions@Exit
pub(super) fn u8a03(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8A03); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A03 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8A03) }; return to(m, left - 6, a, x, y, f, t);
}

/// Spawn_IsSafeSpot
pub(super) fn u8a04(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8A04); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A04 TYA
    a = y; n = a;
    // 8A05 PHA
    m.push(a);
    // 8A06 JSR $EDF4
    m.push(0x8A); m.push(0x08);
    return bank7::uedf4(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn u8a09(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x8A09); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A09 PLA
    a = m.pull(); n = a;
    // 8A0A TAY
    y = a; n = y;
    // 8A0B LDA $049E,X
    let t = m.w(x + 0x049E); left -= (x + 0x9E >> 8) as i32;
    a = t; n = t;
    // 8A0E CMP $034A
    let t = m.w(0x34A);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8A11 BCS $8A2D
    if c != 0 { return u8a2d(m, left - 17, a, x, y, n | c << 16 | f & V); }
    return u8a13(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Spawn_IsFarFromLink
pub(super) fn u8a13(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x8A13); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A13 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 8A15 SEC
    c = 1;
    // 8A16 SBC $70,X
    let t = m.w(x + 0x70 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8A18 JSR $701F
    m.push(0x8A); m.push(0x1A);
    return to(m, left - 15, a, x, y, n | c << 16 | v, 0x701F);
}

pub(super) fn u8a1b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x8A1B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A1B CMP #$22
    let t = 0x22;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8A1D BCS $8A2B
    if c != 0 { return u8a2b(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 8A1F LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 8A21 SEC
    c = 1;
    // 8A22 SBC $84,X
    let t = m.w(x + 0x84 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8A24 JSR $701F
    m.push(0x8A); m.push(0x26);
    return to(m, left - 19, a, x, y, n | c << 16 | v, 0x701F);
}

pub(super) fn u8a27(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8A27); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A27 CMP #$22
    let t = 0x22;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8A29 BCC $8A2D
    if c == 0 { return u8a2d(m, left - 5, a, x, y, n | c << 16 | f & V); }
    return u8a2b(m, left - 4, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8a2b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8A2B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A2B CLC
    c = 0;
    // 8A2C RTS
    let Some(t) = m.pull_return() else { return out(m, left - 2, a, x, y, f & !C | c << 16, 0x8A2C) }; return to(m, left - 8, a, x, y, f & !C | c << 16, t);
}

/// Spawn_ReturnUnsafe
pub(super) fn u8a2d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8A2D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A2D SEC
    c = 1;
    // 8A2E RTS
    let Some(t) = m.pull_return() else { return out(m, left - 2, a, x, y, f & !C | c << 16, 0x8A2E) }; return to(m, left - 8, a, x, y, f & !C | c << 16, t);
}

/// Mode11Death_Init
pub(super) fn u8a2f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8A2F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A2F LDX #$00
    let t = 0x00;
    x = t; n = t;
    // 8A31 JSR $FE98
    m.push(0x8A); m.push(0x33);
    return bank7::ufe98(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u8a34(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8A34); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A34 JSR $F23C
    m.push(0x8A); m.push(0x36);
    return bank7::uf23c(m, left - 6, a, x, y, f);
}

pub(super) fn u8a37(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8A37); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A37 LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // 8A39 BNE $8A60
    if n & 0xFF != 0 { return u8a60(m, left - 6, a, x, y, n | f & !NZ); }
    // 8A3B JSR $E5F7
    m.push(0x8A); m.push(0x3D);
    return bank7::ue5f7(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn u8a3e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8A3E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A3E JSR $E679
    m.push(0x8A); m.push(0x40);
    return bank7::ue679(m, left - 6, a, x, y, f);
}

pub(super) fn u8a41(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8A41); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A41 JSR $8929
    m.push(0x8A); m.push(0x43);
    return u8929(m, left - 6, a, x, y, f);
}

pub(super) fn u8a44(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8A44); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A44 JSR $E78A
    m.push(0x8A); m.push(0x46);
    return bank7::ue78a(m, left - 6, a, x, y, f);
}

pub(super) fn u8a47(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8A47); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A47 JSR $B559
    m.push(0x8A); m.push(0x49);
    return ub559(m, left - 6, a, x, y, f);
}

pub(super) fn u8a4a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x8A4A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A4A LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8A4C STA $E0
    m.set_w(0xE0, a);
    // 8A4E STA $0670
    m.set_w(0x670, a);
    // 8A51 JSR $6D00
    m.push(0x8A); m.push(0x53);
    return to(m, left - 15, a, x, y, n | f & !NZ, 0x6D00);
}

pub(super) fn u8a54(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x8A54); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A54 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8A56 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 8A58 STA $04F0
    m.set_w(0x4F0, a);
    // 8A5B LDA #$21
    let t = 0x21;
    a = t; n = t;
    // 8A5D STA $28
    m.set_w(0x28, a);
    // 8A5F RTS
    let Some(t) = m.pull_return() else { return out(m, left - 16, a, x, y, n | f & !NZ, 0x8A5F) }; return to(m, left - 22, a, x, y, n | f & !NZ, t);
}

/// Mode11Death_Init_Sub1
pub(super) fn u8a60(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8A60); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A60 LDA $28
    let t = m.w(0x28);
    a = t; n = t;
    // 8A62 BNE $8A96
    if n & 0xFF != 0 { return u8a96(m, left - 6, a, x, y, n | f & !NZ); }
    // 8A64 JSR $E85A
    m.push(0x8A); m.push(0x66);
    return bank7::ue85a(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn u8a67(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x8A67); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A67 AND #$3E
    let t = 0x3E;
    a &= t; n = a;
    // 8A69 CMP #$3E
    let t = 0x3E;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8A6B BEQ $8A75
    if n & 0xFF == 0 { return u8a75(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // 8A6D LDA $EE
    let t = m.w(0xEE);
    a = t; n = t;
    // 8A6F STA $0521
    m.set_w(0x521, a);
    // 8A72 JSR $82FB
    m.push(0x8A); m.push(0x74);
    return u82fb(m, left - 19, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8a75(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0x8A75); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A75 LDA #$60
    let t = 0x60;
    a = t; n = t;
    // 8A77 STA $051C
    m.set_w(0x51C, a);
    // 8A7A LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 8A7C STA $32
    m.set_w(0x32, a);
    // 8A7E LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8A80 STA $13
    m.set_w(0x13, a);
    // 8A82 STA $E9
    m.set_w(0xE9, a);
    // 8A84 STA $AC
    m.set_w(0xAC, a);
    // 8A86 LDA #$04
    let t = 0x04;
    a = t; n = t;
    // 8A88 STA $E5
    m.set_w(0xE5, a);
    // 8A8A STA $98
    m.set_w(0x98, a);
    // 8A8C INC $11
    let i = 0x11; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u8a8e(m, left - 35, a, x, y, n | f & !NZ);
}

/// Audio_SilenceSongTune1AndSample
pub(super) fn u8a8e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8A8E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A8E LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 8A90 STA $0604
    m.set_w(0x604, a);
    // 8A93 STA $0603
    m.set_w(0x603, a);
    return u8a96(m, left - 10, a, x, y, n | f & !NZ);
}

/// Mode11Death_Init_Return
pub(super) fn u8a96(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8A96); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A96 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8A96) }; return to(m, left - 6, a, x, y, f, t);
}

/// RoomFlags_SetDoorOpened
pub(super) fn u8a97(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8A97); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A97 JSR $E6CE
    m.push(0x8A); m.push(0x99);
    return bank7::ue6ce(m, left - 6, a, x, y, f);
}

pub(super) fn u8a9a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x8A9A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A9A ORA $E6BE,X
    let t = m.p(x + 0x1E6BE); left -= (x + 0xBE >> 8) as i32;
    a |= t; n = a;
    // 8A9D STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 4, a, x, y, n | f & !NZ, 0x8A9D) }
    // 8A9F RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | f & !NZ, 0x8A9F) }; return to(m, left - 16, a, x, y, n | f & !NZ, t);
}

/// RoomFlags_ClearDoorOpened
pub(super) fn u8aa0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8AA0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AA0 JSR $E6CE
    m.push(0x8A); m.push(0xA2);
    return bank7::ue6ce(m, left - 6, a, x, y, f);
}

pub(super) fn u8aa3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x8AA3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AA3 LDA $E6BE,X
    let t = m.p(x + 0x1E6BE); left -= (x + 0xBE >> 8) as i32;
    a = t; n = t;
    // 8AA6 EOR #$FF
    let t = 0xFF;
    a ^= t; n = a;
    // 8AA8 AND ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 6, a, x, y, n | f & !NZ, 0x8AA8) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a &= t; n = a;
    // 8AAA STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 11, a, x, y, n | f & !NZ, 0x8AAA) }
    // 8AAC RTS
    let Some(t) = m.pull_return() else { return out(m, left - 17, a, x, y, n | f & !NZ, 0x8AAC) }; return to(m, left - 23, a, x, y, n | f & !NZ, t);
}

/// Shutter_OpenTriggered
pub(super) fn u8aad(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8AAD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AAD LDA $04CE
    let t = m.w(0x4CE);
    a = t; n = t;
    // 8AB0 BEQ $8AC2
    if n & 0xFF == 0 { return u8ac2(m, left - 7, a, x, y, n | f & !NZ); }
    // 8AB2 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 8AB4 STA $0E
    m.set_w(0x0E, a);
    return u8ab6(m, left - 11, a, x, y, n | f & !NZ);
}

/// Shutter_OpenTriggered@LoopOpenedDoorBit
pub(super) fn u8ab6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8AB6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AB6 LDA $0E
    let t = m.w(0x0E);
    a = t; n = t;
    // 8AB8 AND $EE
    let t = m.w(0xEE);
    a &= t; n = a;
    // 8ABA BEQ $8AC8
    if n & 0xFF == 0 { return u8ac8(m, left - 9, a, x, y, n | f & !NZ); }
    return u8abc(m, left - 8, a, x, y, n | f & !NZ);
}

/// Shutter_OpenTriggered@NextLoopOpenedDoorBit
pub(super) fn u8abc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8ABC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8ABC LSR $0E
    let i = 0x0E; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    // 8ABE LDA $0E
    let t = m.w(0x0E);
    a = t; n = t;
    // 8AC0 BNE $8AB6
    if n & 0xFF != 0 { return u8ab6(m, left - 11, a, x, y, n | c << 16 | f & V); }
    return u8ac2(m, left - 10, a, x, y, n | c << 16 | f & V);
}

/// Shutter_OpenTriggered@ClearTrigger
pub(super) fn u8ac2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8AC2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AC2 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8AC4 STA $04CE
    m.set_w(0x4CE, a);
    // 8AC7 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | f & !NZ, 0x8AC7) }; return to(m, left - 12, a, x, y, n | f & !NZ, t);
}

/// Shutter_OpenTriggered@TriggerIfShutter
pub(super) fn u8ac8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8AC8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AC8 LDA $0E
    let t = m.w(0x0E);
    a = t; n = t;
    // 8ACA STA $02
    m.set_w(0x02, a);
    // 8ACC JSR $A3F6
    m.push(0x8A); m.push(0xCE);
    return ua3f6(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u8acf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8ACF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8ACF CMP #$07
    let t = 0x07;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8AD1 BNE $8ABC
    if n & 0xFF != 0 { return u8abc(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 8AD3 LDA $0054
    let t = m.w(0x054);
    a = t; n = t;
    // 8AD6 BNE $8AE2
    if n & 0xFF != 0 { return u8ae2(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 8AD8 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    return u8ada(m, left - 13, a, x, y, n | c << 16 | f & V);
}

/// Door_TriggerOpen
pub(super) fn u8ada(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8ADA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8ADA STA $0055
    m.set_w(0x055, a);
    // 8ADD LDA #$06
    let t = 0x06;
    a = t; n = t;
    // 8ADF STA $0054
    m.set_w(0x054, a);
    return u8ae2(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn u8ae2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8AE2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AE2 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8AE2) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode8Continue_Update_Full
pub(super) fn u8af4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 44 { return out(m, left, a, x, y, f, 0x8AF4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AF4 LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // 8AF6 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 8AF7 BCS $8B35
    if c != 0 { return u8b35(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8AF9 LDA $F8
    let t = m.w(0xF8);
    a = t; n = t;
    // 8AFB AND #$10
    let t = 0x10;
    a &= t; n = a;
    // 8AFD BNE $8B2A
    if n & 0xFF != 0 { return u8b2a(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // 8AFF LDA $F8
    let t = m.w(0xF8);
    a = t; n = t;
    // 8B01 AND #$20
    let t = 0x20;
    a &= t; n = a;
    // 8B03 BEQ $8B16
    if n & 0xFF == 0 { return u8b16(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // 8B05 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 8B07 STA $0604
    m.set_w(0x604, a);
    // 8B0A INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8B0C LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // 8B0E CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8B10 BNE $8B16
    if n & 0xFF != 0 { return u8b16(m, left - 40, a, x, y, n | c << 16 | f & V); }
    // 8B12 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8B14 STA $13
    m.set_w(0x13, a);
    return u8b16(m, left - 44, a, x, y, n | c << 16 | f & V);
}

/// Mode8Continue_Update_Full@DrawCursor
pub(super) fn u8b16(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x8B16); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B16 LDY #$02
    let t = 0x02;
    y = t; n = t;
    return u8b18(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn u8b18(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 32 { return out(m, left, a, x, y, f, 0x8B18); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B18 LDA $8AE3,Y
    let t = m.p(y + 0x14AE3); left -= (y + 0xE3 >> 8) as i32;
    a = t; n = t;
    // 8B1B STA $0201,Y
    m.set_w(y + 0x0201, a);
    // 8B1E DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 8B1F BPL $8B18
    if n & N == 0 { return u8b18(m, left - 14, a, x, y, n | f & !NZ); }
    // 8B21 LDY $13
    let t = m.w(0x13);
    y = t; n = t;
    // 8B23 LDA $8AE6,Y
    let t = m.p(y + 0x14AE6); left -= (y + 0xE6 >> 8) as i32;
    a = t; n = t;
    // 8B26 STA $0200
    m.set_w(0x200, a);
    // 8B29 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 24, a, x, y, n | f & !NZ, 0x8B29) }; return to(m, left - 30, a, x, y, n | f & !NZ, t);
}

/// Mode8Continue_Update_Full@ActivateOption
pub(super) fn u8b2a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x8B2A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B2A LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // 8B2C ORA #$80
    let t = 0x80;
    a |= t; n = a;
    // 8B2E STA $13
    m.set_w(0x13, a);
    // 8B30 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // 8B32 STA $29
    m.set_w(0x29, a);
    // 8B34 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 13, a, x, y, n | f & !NZ, 0x8B34) }; return to(m, left - 19, a, x, y, n | f & !NZ, t);
}

/// Mode8Continue_Update_Full@AnimateSelection
pub(super) fn u8b35(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x8B35); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B35 LDA $29
    let t = m.w(0x29);
    a = t; n = t;
    // 8B37 BEQ $8B5D
    if n & 0xFF == 0 { return u8b5d(m, left - 6, a, x, y, n | f & !NZ); }
    // 8B39 LDY #$04
    let t = 0x04;
    y = t; n = t;
    return u8b3b(m, left - 7, a, x, y, n | f & !NZ);
}

pub(super) fn u8b3b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 41 { return out(m, left, a, x, y, f, 0x8B3B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B3B LDA $8AEC,Y
    let t = m.p(y + 0x14AEC); left -= (y + 0xEC >> 8) as i32;
    a = t; n = t;
    // 8B3E STA $0302,Y
    m.set_w(y + 0x0302, a);
    // 8B41 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 8B42 BPL $8B3B
    if n & N == 0 { return u8b3b(m, left - 14, a, x, y, n | f & !NZ); }
    // 8B44 LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // 8B46 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 8B48 TAY
    y = a; n = y;
    // 8B49 LDA $8AF1,Y
    let t = m.p(y + 0x14AF1); left -= (y + 0xF1 >> 8) as i32;
    a = t; n = t;
    // 8B4C STA $0303
    m.set_w(0x303, a);
    // 8B4F LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 8B51 LDA $29
    let t = m.w(0x29);
    a = t; n = t;
    // 8B53 AND #$04
    let t = 0x04;
    a &= t; n = a;
    // 8B55 BEQ $8B59
    if n & 0xFF == 0 { return u8b59(m, left - 38, a, x, y, n | f & !NZ); }
    // 8B57 LDY #$55
    let t = 0x55;
    y = t; n = t;
    return u8b59(m, left - 39, a, x, y, n | f & !NZ);
}

pub(super) fn u8b59(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8B59); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B59 STY $0305
    m.set_w(0x305, y);
    // 8B5C RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, f, 0x8B5C) }; return to(m, left - 10, a, x, y, f, t);
}

/// Mode8Continue_Update_Full@HandleActivated
pub(super) fn u8b5d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x8B5D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B5D LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // 8B5F AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 8B61 STA $13
    m.set_w(0x13, a);
    // 8B63 JSR $EA51
    m.push(0x8B); m.push(0x65);
    return bank7::uea51(m, left - 14, a, x, y, n | f & !NZ);
}

pub(super) fn u8b66(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0x8B66); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B66 LDY $13
    let t = m.w(0x13);
    y = t; n = t;
    // 8B68 LDA $8AE9,Y
    let t = m.p(y + 0x14AE9); left -= (y + 0xE9 >> 8) as i32;
    a = t; n = t;
    // 8B6B STA $12
    m.set_w(0x12, a);
    // 8B6D LDA $066F
    let t = m.w(0x66F);
    a = t; n = t;
    // 8B70 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 8B72 ORA #$02
    let t = 0x02;
    a |= t; n = a;
    // 8B74 STA $066F
    m.set_w(0x66F, a);
    // 8B77 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 8B79 STA $0670
    m.set_w(0x670, a);
    // 8B7C JSR $EBA3
    m.push(0x8B); m.push(0x7E);
    return bank7::ueba3(m, left - 34, a, x, y, n | f & !NZ);
}

pub(super) fn u8b7f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x8B7F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B7F CPY #$02
    let t = 0x02;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8B81 BNE $8B88
    if n & 0xFF != 0 { return u8b88(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 8B83 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 8B84 STY $13
    m.set_w(0x13, y);
    // 8B86 INC $11
    let i = 0x11; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u8b88(m, left - 14, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8b88(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8B88); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B88 JMP $6EE9
    return to(m, left - 3, a, x, y, f, 0x6EE9);
}

/// Mode10Stairs_Update_Full
pub(super) fn u8b8b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0x8B8B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B8B LDA $049E
    let t = m.w(0x49E);
    a = t; n = t;
    // 8B8E CMP #$24
    let t = 0x24;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8B90 BNE $8BA1
    if n & 0xFF != 0 { return u8ba1(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8B92 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 8B94 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 8B96 BNE $8BA8
    if n & 0xFF != 0 { return u8ba8(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // 8B98 INC $84
    let i = 0x84; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8B9A LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 8B9C CMP $0412
    let t = m.w(0x412);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8B9F BNE $8BA8
    if n & 0xFF != 0 { return u8ba8(m, left - 30, a, x, y, n | c << 16 | f & V); }
    return u8ba1(m, left - 29, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8ba1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8BA1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BA1 LDA $5B
    let t = m.w(0x5B);
    a = t; n = t;
    // 8BA3 STA $12
    m.set_w(0x12, a);
    // 8BA5 JSR $EBA3
    m.push(0x8B); m.push(0xA7);
    return bank7::ueba3(m, left - 12, a, x, y, n | f & !NZ);
}

/// Link_AnimateAndDrawBehindBackground
pub(super) fn u8ba8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8BA8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BA8 JSR $F23C
    m.push(0x8B); m.push(0xAA);
    return bank7::uf23c(m, left - 6, a, x, y, f);
}

/// Link_PutSpritesBehindBackground
pub(super) fn u8bab(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x8BAB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BAB LDA $024A
    let t = m.w(0x24A);
    a = t; n = t;
    // 8BAE ORA #$20
    let t = 0x20;
    a |= t; n = a;
    // 8BB0 STA $024A
    m.set_w(0x24A, a);
    // 8BB3 LDA $024E
    let t = m.w(0x24E);
    a = t; n = t;
    // 8BB6 ORA #$20
    let t = 0x20;
    a |= t; n = a;
    // 8BB8 STA $024E
    m.set_w(0x24E, a);
    // 8BBB RTS
    let Some(t) = m.pull_return() else { return out(m, left - 20, a, x, y, n | f & !NZ, 0x8BBB) }; return to(m, left - 26, a, x, y, n | f & !NZ, t);
}

/// Secret_CheckUnderworld
pub(super) fn u8bbc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8BBC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BBC JSR $8BFA
    m.push(0x8B); m.push(0xBE);
    return u8bfa(m, left - 6, a, x, y, f);
}

pub(super) fn u8bbf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x8BBF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BBF LDA $04CD
    let t = m.w(0x4CD);
    a = t; n = t;
    // 8BC2 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // 8BC4 BEQ $8BE6
    if n & 0xFF == 0 { return u8be6(m, left - 9, a, x, y, n | f & !NZ); }
    // 8BC6 JSR $8BE7
    m.push(0x8B); m.push(0xC8);
    return u8be7(m, left - 14, a, x, y, n | f & !NZ);
}

pub(super) fn u8bc9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x8BC9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BC9 BCC $8BE6
    if c == 0 { return u8be6(m, left - 3, a, x, y, f); }
    // 8BCB LDA $04CD
    let t = m.w(0x4CD);
    a = t; n = t;
    // 8BCE AND #$07
    let t = 0x07;
    a &= t; n = a;
    // 8BD0 CMP #$07
    let t = 0x07;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8BD2 BNE $8BE6
    if n & 0xFF != 0 { return u8be6(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 8BD4 LDA $BF
    let t = m.w(0xBF);
    a = t; n = t;
    // 8BD6 BEQ $8BE6
    if n & 0xFF == 0 { return u8be6(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // 8BD8 JSR $7314
    m.push(0x8B); m.push(0xDA);
    return to(m, left - 23, a, x, y, n | c << 16 | f & V, 0x7314);
}

pub(super) fn u8bdb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8BDB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BDB BNE $8BE6
    if n & 0xFF != 0 { return u8be6(m, left - 3, a, x, y, f); }
    // 8BDD LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8BDF STA $BF
    m.set_w(0xBF, a);
    // 8BE1 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 8BE3 STA $0602
    m.set_w(0x602, a);
    return u8be6(m, left - 13, a, x, y, n | f & !NZ);
}

/// Secret_Trigger0None
pub(super) fn u8be6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8BE6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BE6 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8BE6) }; return to(m, left - 6, a, x, y, f, t);
}

/// Secret_RunTrigger
pub(super) fn u8be7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8BE7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BE7 JSR $E5E2
    m.push(0x8B); m.push(0xE9);
    return bank7::ue5e2(m, left - 6, a, x, y, f);
}

/// Secret_UpdateRoomAllDead
pub(super) fn u8bfa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x8BFA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BFA LDY $0340
    let t = m.w(0x340);
    y = t; n = t;
    return u8bfd(m, left - 4, a, x, y, n | f & !NZ);
}

/// Secret_UpdateRoomAllDead@Loop
pub(super) fn u8bfd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x8BFD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BFD LDA $0350,Y
    let t = m.w(y + 0x0350); left -= (y + 0x50 >> 8) as i32;
    a = t; n = t;
    // 8C00 BEQ $8C0E
    if n & 0xFF == 0 { return u8c0e(m, left - 7, a, x, y, n | f & !NZ); }
    // 8C02 CMP #$2B
    let t = 0x2B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8C04 BCC $8C19
    if c == 0 { return u8c19(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 8C06 CMP #$2E
    let t = 0x2E;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8C08 BCC $8C0E
    if c == 0 { return u8c0e(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 8C0A CMP #$49
    let t = 0x49;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8C0C BCC $8C19
    if c == 0 { return u8c19(m, left - 19, a, x, y, n | c << 16 | f & V); }
    return u8c0e(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Secret_UpdateRoomAllDead@Next
pub(super) fn u8c0e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x8C0E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C0E DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 8C0F BPL $8BFD
    if n & N == 0 { return u8bfd(m, left - 6, a, x, y, n | f & !NZ); }
    // 8C11 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8C13 STA $0512
    m.set_w(0x512, a);
    // 8C16 INC $034D
    let i = 0x34D; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u8c19(m, left - 16, a, x, y, n | f & !NZ);
}

/// Secret_UpdateRoomAllDead@Exit
pub(super) fn u8c19(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8C19); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C19 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8C19) }; return to(m, left - 6, a, x, y, f, t);
}

/// Secret_Trigger1AllDead
pub(super) fn u8c1a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x8C1A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C1A LDA $034D
    let t = m.w(0x34D);
    a = t; n = t;
    // 8C1D BEQ $8C26
    if n & 0xFF == 0 { return u8c26(m, left - 7, a, x, y, n | f & !NZ); }
    return u8c1f(m, left - 6, a, x, y, n | f & !NZ);
}

/// Shutter_SetTrigger
pub(super) fn u8c1f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x8C1F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C1F LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 8C21 STA $04CE
    m.set_w(0x4CE, a);
    // 8C24 SEC
    c = 1;
    // 8C25 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 8, a, x, y, n | c << 16 | f & V, 0x8C25) }; return to(m, left - 14, a, x, y, n | c << 16 | f & V, t);
}

/// Secret_ReturnNotMet
pub(super) fn u8c26(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8C26); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C26 CLC
    c = 0;
    // 8C27 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 2, a, x, y, f & !C | c << 16, 0x8C27) }; return to(m, left - 8, a, x, y, f & !C | c << 16, t);
}

/// Secret_Trigger2Ringleader
pub(super) fn u8c28(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8C28); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C28 LDA $0350
    let t = m.w(0x350);
    a = t; n = t;
    // 8C2B BEQ $8C31
    if n & 0xFF == 0 { return u8c31(m, left - 7, a, x, y, n | f & !NZ); }
    // 8C2D CMP #$53
    let t = 0x53;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8C2F BCC $8C26
    if c == 0 { return u8c26(m, left - 11, a, x, y, n | c << 16 | f & V); }
    return u8c31(m, left - 10, a, x, y, n | c << 16 | f & V);
}

/// Secret_Trigger2Ringleader@KillMonsters
pub(super) fn u8c31(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x8C31); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C31 LDY $0340
    let t = m.w(0x340);
    y = t; n = t;
    return u8c34(m, left - 4, a, x, y, n | f & !NZ);
}

/// Secret_Trigger2Ringleader@Loop
pub(super) fn u8c34(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x8C34); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C34 LDA $0350,Y
    let t = m.w(y + 0x0350); left -= (y + 0x50 >> 8) as i32;
    a = t; n = t;
    // 8C37 BEQ $8C47
    if n & 0xFF == 0 { return u8c47(m, left - 7, a, x, y, n | f & !NZ); }
    // 8C39 CMP #$53
    let t = 0x53;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8C3B BCS $8C47
    if c != 0 { return u8c47(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 8C3D LDA $0406,Y
    let t = m.w(y + 0x0406); left -= (y + 0x06 >> 8) as i32;
    a = t; n = t;
    // 8C40 BNE $8C47
    if n & 0xFF != 0 { return u8c47(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // 8C42 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 8C44 STA $0406,Y
    m.set_w(y + 0x0406, a);
    return u8c47(m, left - 23, a, x, y, n | c << 16 | f & V);
}

/// Secret_Trigger2Ringleader@Next
pub(super) fn u8c47(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8C47); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C47 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 8C48 BPL $8C34
    if n & N == 0 { return u8c34(m, left - 5, a, x, y, n | f & !NZ); }
    // 8C4A SEC
    c = 1;
    // 8C4B RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | c << 16 | f & V, 0x8C4B) }; return to(m, left - 12, a, x, y, n | c << 16 | f & V, t);
}

/// Secret_Trigger4BlockShutters
pub(super) fn u8c4c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8C4C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C4C LDA $04CF
    let t = m.w(0x4CF);
    a = t; n = t;
    // 8C4F BEQ $8C26
    if n & 0xFF == 0 { return u8c26(m, left - 7, a, x, y, n | f & !NZ); }
    // 8C51 BNE $8C1F
    if n & 0xFF != 0 { return u8c1f(m, left - 9, a, x, y, n | f & !NZ); }
    return u8c53(m, left - 8, a, x, y, n | f & !NZ);
}

/// Secret_Trigger5BlockStairs
pub(super) fn u8c53(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0x8C53); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C53 LDA $04CF
    let t = m.w(0x4CF);
    a = t; n = t;
    // 8C56 BEQ $8C26
    if n & 0xFF == 0 { return u8c26(m, left - 7, a, x, y, n | f & !NZ); }
    // 8C58 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 8C59 BCC $8C26
    if c == 0 { return u8c26(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 8C5B INC $04CF
    let i = 0x4CF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8C5E LDX #$0B
    let t = 0x0B;
    x = t; n = t;
    // 8C60 LDA #$D0
    let t = 0xD0;
    a = t; n = t;
    // 8C62 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 8C64 LDA #$60
    let t = 0x60;
    a = t; n = t;
    // 8C66 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 8C68 LDA #$70
    let t = 0x70;
    a = t; n = t;
    // 8C6A JSR $E862
    m.push(0x8C); m.push(0x6C);
    return bank7::ue862(m, left - 38, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8c6d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8C6D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C6D SEC
    c = 1;
    // 8C6E RTS
    let Some(t) = m.pull_return() else { return out(m, left - 2, a, x, y, f & !C | c << 16, 0x8C6E) }; return to(m, left - 8, a, x, y, f & !C | c << 16, t);
}

/// Secret_Trigger3PowerTriforce
pub(super) fn u8c6f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x8C6F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C6F LDA $0672
    let t = m.w(0x672);
    a = t; n = t;
    // 8C72 BNE $8C1F
    if n & 0xFF != 0 { return u8c1f(m, left - 7, a, x, y, n | f & !NZ); }
    // 8C74 CLC
    c = 0;
    // 8C75 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 8, a, x, y, n | c << 16 | f & V, 0x8C75) }; return to(m, left - 14, a, x, y, n | c << 16 | f & V, t);
}

/// Secret_Trigger6LifeOrMoney
pub(super) fn u8c76(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x8C76); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C76 LDA $0350
    let t = m.w(0x350);
    a = t; n = t;
    // 8C79 BEQ $8C1F
    if n & 0xFF == 0 { return u8c1f(m, left - 7, a, x, y, n | f & !NZ); }
    // 8C7B CLC
    c = 0;
    // 8C7C RTS
    let Some(t) = m.pull_return() else { return out(m, left - 8, a, x, y, n | c << 16 | f & V, 0x8C7C) }; return to(m, left - 14, a, x, y, n | c << 16 | f & V, t);
}

/// Mode11Death_Update_Full
pub(super) fn u8c7d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8C7D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C7D LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // 8C7F JSR $E5E2
    m.push(0x8C); m.push(0x81);
    return bank7::ue5e2(m, left - 9, a, x, y, n | f & !NZ);
}

/// Mode11Death_Update_Sub1
pub(super) fn u8c9c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8C9C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C9C LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 8C9E STA $0602
    m.set_w(0x602, a);
    return u8ca1(m, left - 6, a, x, y, n | f & !NZ);
}

/// Mode11Death_Update_Sub0
pub(super) fn u8ca1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8CA1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CA1 JSR $8484
    m.push(0x8C); m.push(0xA3);
    return u8484(m, left - 6, a, x, y, f);
}

/// Transfer_CuePlayAreaAttrsHalfNT2AndAdvanceSubmode
pub(super) fn u8ca4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x8CA4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CA4 LDX #$2B
    let t = 0x2B;
    x = t; n = t;
    return u8ca6(m, left - 2, a, x, y, n | f & !NZ);
}

/// Transfer_CuePlayAreaAttrsHalfAndAdvanceSubmode
pub(super) fn u8ca6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8CA6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CA6 JSR $B0E1
    m.push(0x8C); m.push(0xA8);
    return ub0e1(m, left - 6, a, x, y, f);
}

pub(super) fn u8ca9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8CA9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CA9 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8CAB RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0x8CAB) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// Mode11Death_Update_Sub2
pub(super) fn u8cac(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8CAC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CAC JSR $AC10
    m.push(0x8C); m.push(0xAE);
    return uac10(m, left - 6, a, x, y, f);
}

pub(super) fn u8caf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8CAF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CAF BCC $8CB4
    if c == 0 { return u8cb4(m, left - 3, a, x, y, f); }
    // 8CB1 JSR $83B2
    m.push(0x8C); m.push(0xB3);
    return u83b2(m, left - 8, a, x, y, f);
}

pub(super) fn u8cb4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x8CB4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CB4 LDA $0302
    let t = m.w(0x302);
    a = t; n = t;
    // 8CB7 CLC
    c = 0;
    // 8CB8 ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8CBA STA $0302
    m.set_w(0x302, a);
    // 8CBD RTS
    let Some(t) = m.pull_return() else { return out(m, left - 12, a, x, y, n | c << 16 | v, 0x8CBD) }; return to(m, left - 18, a, x, y, n | c << 16 | v, t);
}

/// Mode11Death_Update_Sub3
pub(super) fn u8cbe(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x8CBE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CBE LDA #$60
    let t = 0x60;
    a = t; n = t;
    return u8cc0(m, left - 2, a, x, y, n | f & !NZ);
}

/// Mode11Death_SelectTransferBufAndAdvanceSubmode
pub(super) fn u8cc0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8CC0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CC0 JMP $B12E
    return ub12e(m, left - 3, a, x, y, f);
}

/// Mode11Death_Update_Sub4
pub(super) fn u8cc3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8CC3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CC3 LDA #$62
    let t = 0x62;
    a = t; n = t;
    // 8CC5 JMP $8CC0
    return u8cc0(m, left - 5, a, x, y, n | f & !NZ);
}

/// Mode11Death_Update_Sub5
pub(super) fn u8cc8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8CC8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CC8 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8CCA STA $E3
    m.set_w(0xE3, a);
    // 8CCC LDA #$5E
    let t = 0x5E;
    a = t; n = t;
    // 8CCE JMP $8CC0
    return u8cc0(m, left - 10, a, x, y, n | f & !NZ);
}

/// Mode11Death_Update_Sub6
pub(super) fn u8cd1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8CD1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CD1 LDA $FF
    let t = m.w(0xFF);
    a = t; n = t;
    // 8CD3 AND #$FE
    let t = 0xFE;
    a &= t; n = a;
    // 8CD5 STA $FF
    m.set_w(0xFF, a);
    return u8cd7(m, left - 8, a, x, y, n | f & !NZ);
}

/// Mode11Death_AdvanceSubmode
pub(super) fn u8cd7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8CD7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CD7 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8CD9 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0x8CD9) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// Mode11Death_Update_Sub7Spin
pub(super) fn u8cda(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0x8CDA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CDA LDA $E5
    let t = m.w(0xE5);
    a = t; n = t;
    // 8CDC BEQ $8CD7
    if n & 0xFF == 0 { return u8cd7(m, left - 6, a, x, y, n | f & !NZ); }
    // 8CDE LDA $33
    let t = m.w(0x33);
    a = t; n = t;
    // 8CE0 BNE $8CF2
    if n & 0xFF != 0 { return u8cf2(m, left - 11, a, x, y, n | f & !NZ); }
    // 8CE2 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // 8CE4 STA $33
    m.set_w(0x33, a);
    // 8CE6 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 8CE8 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 8CE9 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 8CEA BCC $8CF5
    if c == 0 { return u8cf5(m, left - 25, a, x, y, n | c << 16 | f & V); }
    // 8CEC DEC $E5
    let i = 0xE5; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 8CEE LDA #$04
    let t = 0x04;
    a = t; n = t;
    return u8cf0(m, left - 31, a, x, y, n | c << 16 | f & V);
}

/// Mode11Death_Update_Sub7Spin@SetLinkDirAndDraw
pub(super) fn u8cf0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8CF0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CF0 STA $98
    m.set_w(0x98, a);
    return u8cf2(m, left - 3, a, x, y, f);
}

/// Mode11Death_Update_Sub7Spin@DrawLink
pub(super) fn u8cf2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8CF2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CF2 JMP $F23C
    return bank7::uf23c(m, left - 3, a, x, y, f);
}

/// Mode11Death_Update_Sub7Spin@CheckOtherDirs
pub(super) fn u8cf5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x8CF5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CF5 BNE $8CF0
    if n & 0xFF != 0 { return u8cf0(m, left - 3, a, x, y, f); }
    // 8CF7 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 8CF9 BNE $8CF0
    if n & 0xFF != 0 { return u8cf0(m, left - 7, a, x, y, n | f & !NZ); }
    return u8cfb(m, left - 6, a, x, y, n | f & !NZ);
}

/// Mode11Death_Update_Sub8Fade
pub(super) fn u8cfb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8CFB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CFB JSR $74B7
    m.push(0x8C); m.push(0xFD);
    return to(m, left - 6, a, x, y, f, 0x74B7);
}

pub(super) fn u8cfe(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8CFE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CFE BEQ $8CD7
    if n & 0xFF == 0 { return u8cd7(m, left - 4, a, x, y, f); }
    // 8D00 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 2, a, x, y, f, 0x8D00) }; return to(m, left - 8, a, x, y, f, t);
}

/// Mode11Death_Update_Sub9GreyLink
pub(super) fn u8d01(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x8D01); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D01 LDA #$2C
    let t = 0x2C;
    a = t; n = t;
    // 8D03 STA $14
    m.set_w(0x14, a);
    // 8D05 LDA #$0F
    let t = 0x0F;
    a = t; n = t;
    // 8D07 STA $E5
    m.set_w(0xE5, a);
    // 8D09 LDA #$18
    let t = 0x18;
    a = t; n = t;
    // 8D0B BNE $8D51
    if n & 0xFF != 0 { return u8d51(m, left - 15, a, x, y, n | f & !NZ); }
    return u8d0d(m, left - 14, a, x, y, n | f & !NZ);
}

/// Mode11Death_Update_SubASpark
pub(super) fn u8d0d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x8D0D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D0D LDA $33
    let t = m.w(0x33);
    a = t; n = t;
    // 8D0F BNE $8D55
    if n & 0xFF != 0 { return u8d55(m, left - 6, a, x, y, n | f & !NZ); }
    // 8D11 LDX #$62
    let t = 0x62;
    x = t; n = t;
    // 8D13 LDA $E5
    let t = m.w(0xE5);
    a = t; n = t;
    // 8D15 CMP #$06
    let t = 0x06;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8D17 BCS $8D1B
    if c != 0 { return u8d1b(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 8D19 LDX #$64
    let t = 0x64;
    x = t; n = t;
    return u8d1b(m, left - 16, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8d1b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 71 { return out(m, left, a, x, y, f, 0x8D1B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D1B LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 8D1D STA $0248
    m.set_w(0x248, a);
    // 8D20 STA $024C
    m.set_w(0x24C, a);
    // 8D23 STX $0249
    m.set_w(0x249, x);
    // 8D26 STX $024D
    m.set_w(0x24D, x);
    // 8D29 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 8D2B STA $024A
    m.set_w(0x24A, a);
    // 8D2E LDA #$41
    let t = 0x41;
    a = t; n = t;
    // 8D30 STA $024E
    m.set_w(0x24E, a);
    // 8D33 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 8D35 STA $024B
    m.set_w(0x24B, a);
    // 8D38 CLC
    c = 0;
    // 8D39 ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8D3B STA $024F
    m.set_w(0x24F, a);
    // 8D3E DEC $E5
    let i = 0xE5; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 8D40 BNE $8D55
    if n & 0xFF != 0 { return u8d55(m, left - 54, a, x, y, n | c << 16 | v); }
    // 8D42 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 8D44 STA $0604
    m.set_w(0x604, a);
    // 8D47 LDA #$F8
    let t = 0xF8;
    a = t; n = t;
    // 8D49 STA $0248
    m.set_w(0x248, a);
    // 8D4C STA $024C
    m.set_w(0x24C, a);
    // 8D4F LDA #$2E
    let t = 0x2E;
    a = t; n = t;
    return u8d51(m, left - 71, a, x, y, n | c << 16 | v);
}

/// Mode11Death_SetTimerAndAdvanceSubmode
pub(super) fn u8d51(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8D51); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D51 STA $33
    m.set_w(0x33, a);
    // 8D53 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u8d55(m, left - 8, a, x, y, n | f & !NZ);
}

/// Mode11Death_Update_Return
pub(super) fn u8d55(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8D55); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D55 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8D55) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode11Death_Update_SubBGameOver
pub(super) fn u8d56(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x8D56); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D56 LDA $33
    let t = m.w(0x33);
    a = t; n = t;
    // 8D58 BNE $8D55
    if n & 0xFF != 0 { return u8d55(m, left - 6, a, x, y, n | f & !NZ); }
    // 8D5A LDA #$60
    let t = 0x60;
    a = t; n = t;
    // 8D5C STA $33
    m.set_w(0x33, a);
    // 8D5E LDA #$46
    let t = 0x46;
    a = t; n = t;
    // 8D60 JMP $8CC0
    return u8cc0(m, left - 15, a, x, y, n | f & !NZ);
}

/// Mode11Death_Update_SubCEnd
pub(super) fn u8d63(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8D63); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D63 LDA $33
    let t = m.w(0x33);
    a = t; n = t;
    // 8D65 BNE $8D7F
    if n & 0xFF != 0 { return u8d7f(m, left - 6, a, x, y, n | f & !NZ); }
    // 8D67 JSR $EBA3
    m.push(0x8D); m.push(0x69);
    return bank7::ueba3(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn u8d6a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0x8D6A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D6A LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 8D6C STA $12
    m.set_w(0x12, a);
    // 8D6E LDA #$40
    let t = 0x40;
    a = t; n = t;
    // 8D70 STA $0602
    m.set_w(0x602, a);
    // 8D73 LDX $16
    let t = m.w(0x16);
    x = t; n = t;
    // 8D75 LDA $0630,X
    let t = m.w(x + 0x0630); left -= (x + 0x30 >> 8) as i32;
    a = t; n = t;
    // 8D78 CMP #$FF
    let t = 0xFF;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8D7A BEQ $8D7F
    if n & 0xFF == 0 { return u8d7f(m, left - 23, a, x, y, n | c << 16 | f & V); }
    // 8D7C INC $0630,X
    let i = x + 0x0630; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u8d7f(m, left - 29, a, x, y, n | c << 16 | f & V);
}

/// Mode11Death_Update_SubCEnd@Exit
pub(super) fn u8d7f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8D7F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D7F RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8D7F) }; return to(m, left - 6, a, x, y, f, t);
}

/// Link_FilterInput
pub(super) fn u8d8c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8D8C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D8C LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 8D8E JSR $7013
    m.push(0x8D); m.push(0x90);
    return to(m, left - 9, a, x, y, n | f & !NZ, 0x7013);
}

pub(super) fn u8d91(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8D91); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D91 STA $00
    m.set_w(0x00, a);
    // 8D93 JSR $7013
    m.push(0x8D); m.push(0x95);
    return to(m, left - 9, a, x, y, f, 0x7013);
}

pub(super) fn u8d96(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8D96); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D96 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 8D98 CPY #$02
    let t = 0x02;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8D9A BCS $8D9E
    if c != 0 { return u8d9e(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 8D9C LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    return u8d9e(m, left - 10, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8d9e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x8D9E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D9E STA $02
    m.set_w(0x02, a);
    // 8DA0 TYA
    a = y; n = a;
    // 8DA1 PHA
    m.push(a);
    // 8DA2 CLC
    c = 0;
    // 8DA3 ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8DA5 TAY
    y = a; n = y;
    // 8DA6 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 8DA8 JSR $8DC5
    m.push(0x8D); m.push(0xAA);
    return u8dc5(m, left - 22, a, x, y, n | c << 16 | v);
}

pub(super) fn u8dab(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x8DAB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8DAB PLA
    a = m.pull(); n = a;
    // 8DAC TAY
    y = a; n = y;
    // 8DAD LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // 8DAF CMP #$FF
    let t = 0xFF;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8DB1 BNE $8DBA
    if n & 0xFF != 0 { return u8dba(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // 8DB3 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 8DB5 STA $00
    m.set_w(0x00, a);
    // 8DB7 JSR $7013
    m.push(0x8D); m.push(0xB9);
    return to(m, left - 25, a, x, y, n | c << 16 | f & V, 0x7013);
}

pub(super) fn u8dba(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8DBA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8DBA LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // 8DBC BEQ $8DC3
    if n & 0xFF == 0 { return u8dc3(m, left - 6, a, x, y, n | f & !NZ); }
    // 8DBE TYA
    a = y; n = a;
    // 8DBF CLC
    c = 0;
    // 8DC0 ADC #$04
    let t = 0x04;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8DC2 TAY
    y = a; n = y;
    return u8dc3(m, left - 13, a, x, y, n | c << 16 | v);
}

pub(super) fn u8dc3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x8DC3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8DC3 LDA #$00
    let t = 0x00;
    a = t; n = t;
    return u8dc5(m, left - 2, a, x, y, n | f & !NZ);
}

/// Link_MaskInputInBorder
pub(super) fn u8dc5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x8DC5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8DC5 STA $01
    m.set_w(0x01, a);
    // 8DC7 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 8DC9 AND #$0A
    let t = 0x0A;
    a &= t; n = a;
    // 8DCB BEQ $8DF4
    if n & 0xFF == 0 { return u8df4(m, left - 11, a, x, y, n | f & !NZ); }
    // 8DCD LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 8DCF CMP $8D80,Y
    let t = m.p(y + 0x14D80); left -= (y + 0x80 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8DD2 BCC $8DFB
    if c == 0 { return u8dfb(m, left - 20, a, x, y, n | c << 16 | f & V); }
    return u8dd4(m, left - 19, a, x, y, n | c << 16 | f & V);
}

/// Link_MaskInputInBorder@MaskButtons
pub(super) fn u8dd4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0x8DD4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8DD4 LDA $F8
    let t = m.w(0xF8);
    a = t; n = t;
    // 8DD6 AND $01
    let t = m.w(0x01);
    a &= t; n = a;
    // 8DD8 STA $F8
    m.set_w(0xF8, a);
    // 8DDA LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // 8DDC BEQ $8DF3
    if n & 0xFF == 0 { return u8df3(m, left - 15, a, x, y, n | f & !NZ); }
    // 8DDE LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // 8DE0 BNE $8DF3
    if n & 0xFF != 0 { return u8df3(m, left - 20, a, x, y, n | f & !NZ); }
    // 8DE2 LDY #$0C
    let t = 0x0C;
    y = t; n = t;
    // 8DE4 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 8DE6 AND #$0C
    let t = 0x0C;
    a &= t; n = a;
    // 8DE8 BNE $8DEC
    if n & 0xFF != 0 { return u8dec(m, left - 29, a, x, y, n | f & !NZ); }
    // 8DEA LDY #$03
    let t = 0x03;
    y = t; n = t;
    return u8dec(m, left - 30, a, x, y, n | f & !NZ);
}

pub(super) fn u8dec(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8DEC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8DEC TYA
    a = y; n = a;
    // 8DED AND $03F8
    let t = m.w(0x3F8);
    a &= t; n = a;
    // 8DF0 STA $03F8
    m.set_w(0x3F8, a);
    return u8df3(m, left - 10, a, x, y, n | f & !NZ);
}

/// Link_MaskInputInBorder@Exit
pub(super) fn u8df3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8DF3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8DF3 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8DF3) }; return to(m, left - 6, a, x, y, f, t);
}

/// Link_MaskInputInBorder@PositiveDir
pub(super) fn u8df4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8DF4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8DF4 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 8DF6 CMP $8D80,Y
    let t = m.p(y + 0x14D80); left -= (y + 0x80 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8DF9 BCC $8DD4
    if c == 0 { return u8dd4(m, left - 10, a, x, y, n | c << 16 | f & V); }
    return u8dfb(m, left - 9, a, x, y, n | c << 16 | f & V);
}

/// Link_MaskInputInBorder@ExcludeNone
pub(super) fn u8dfb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8DFB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8DFB LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 8DFD STA $01
    m.set_w(0x01, a);
    return u8dff(m, left - 5, a, x, y, n | f & !NZ);
}

/// Link_MaskInputInBorder_Return
pub(super) fn u8dff(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8DFF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8DFF RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8DFF) }; return to(m, left - 6, a, x, y, f, t);
}

/// Sword_Wield
pub(super) fn u8e00(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0x8E00); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E00 LDA $0657
    let t = m.w(0x657);
    a = t; n = t;
    // 8E03 BEQ $8DFF
    if n & 0xFF == 0 { return u8dff(m, left - 8, a, x, y, n | f & !NZ); }
    // 8E05 LDX #$0D
    let t = 0x0D;
    x = t; n = t;
    // 8E07 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 8E09 BNE $8DFF
    if n & 0xFF != 0 { return u8dff(m, left - 16, a, x, y, n | f & !NZ); }
    // 8E0B LDA #$05
    let t = 0x05;
    a = t; n = t;
    // 8E0D STA $03D0,X
    m.set_w(x + 0x03D0, a);
    // 8E10 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 8E12 JSR $8E8F
    m.push(0x8E); m.push(0x14);
    return u8e8f(m, left - 29, a, x, y, n | f & !NZ);
}

pub(super) fn u8e15(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8E15); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E15 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 8E17 JMP $6D80
    return to(m, left - 5, a, x, y, n | f & !NZ, 0x6D80);
}

/// Link_WieldItem
pub(super) fn u8e1c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x8E1C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E1C LDA $0656
    let t = m.w(0x656);
    a = t; n = t;
    // 8E1F CMP #$0F
    let t = 0x0F;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8E21 BEQ $8E71
    if n & 0xFF == 0 { return u8e71(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8E23 JSR $E5E2
    m.push(0x8E); m.push(0x25);
    return bank7::ue5e2(m, left - 14, a, x, y, n | c << 16 | f & V);
}

/// Boomerang_Wield
pub(super) fn u8e38(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x8E38); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E38 LDA $0674
    let t = m.w(0x674);
    a = t; n = t;
    // 8E3B ORA $0675
    let t = m.w(0x675);
    a |= t; n = a;
    // 8E3E BEQ $8E71
    if n & 0xFF == 0 { return u8e71(m, left - 11, a, x, y, n | f & !NZ); }
    // 8E40 LDX #$0F
    let t = 0x0F;
    x = t; n = t;
    // 8E42 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 8E44 BEQ $8E49
    if n & 0xFF == 0 { return u8e49(m, left - 19, a, x, y, n | f & !NZ); }
    // 8E46 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 8E47 BCC $8E71
    if c == 0 { return u8e71(m, left - 23, a, x, y, n | c << 16 | f & V); }
    return u8e49(m, left - 22, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8e49(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x8E49); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E49 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 8E4B STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // 8E4D LDY $0675
    let t = m.w(0x675);
    y = t; n = t;
    // 8E50 LDA $8E1A,Y
    let t = m.p(y + 0x14E1A); left -= (y + 0x1A >> 8) as i32;
    a = t; n = t;
    // 8E53 STA $0380,X
    m.set_w(x + 0x0380, a);
    // 8E56 JSR $711B
    m.push(0x8E); m.push(0x58);
    return to(m, left - 25, a, x, y, n | f & !NZ, 0x711B);
}

pub(super) fn u8e59(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0x8E59); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E59 LDA #$C0
    let t = 0xC0;
    a = t; n = t;
    // 8E5B STA $03BC,X
    m.set_w(x + 0x03BC, a);
    // 8E5E LDA #$03
    let t = 0x03;
    a = t; n = t;
    // 8E60 STA $03D0,X
    m.set_w(x + 0x03D0, a);
    // 8E63 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 8E65 STA $03D0
    m.set_w(0x3D0, a);
    // 8E68 LDA $03F8
    let t = m.w(0x3F8);
    a = t; n = t;
    // 8E6B BNE $8E6F
    if n & 0xFF != 0 { return u8e6f(m, left - 27, a, x, y, n | f & !NZ); }
    // 8E6D LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    return u8e6f(m, left - 29, a, x, y, n | f & !NZ);
}

pub(super) fn u8e6f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x8E6F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E6F STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    return u8e71(m, left - 4, a, x, y, f);
}

/// Boomerang_Wield_Return
pub(super) fn u8e71(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8E71); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E71 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8E71) }; return to(m, left - 6, a, x, y, f, t);
}

/// Arrow_Wield
pub(super) fn u8e72(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x8E72); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E72 LDA $065A
    let t = m.w(0x65A);
    a = t; n = t;
    // 8E75 BEQ $8EA6
    if n & 0xFF == 0 { return u8ea6(m, left - 7, a, x, y, n | f & !NZ); }
    // 8E77 LDX #$12
    let t = 0x12;
    x = t; n = t;
    // 8E79 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 8E7B BEQ $8E80
    if n & 0xFF == 0 { return u8e80(m, left - 15, a, x, y, n | f & !NZ); }
    // 8E7D ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 8E7E BCC $8EA6
    if c == 0 { return u8ea6(m, left - 19, a, x, y, n | c << 16 | f & V); }
    return u8e80(m, left - 18, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8e80(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x8E80); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E80 LDA $066D
    let t = m.w(0x66D);
    a = t; n = t;
    // 8E83 BEQ $8EA6
    if n & 0xFF == 0 { return u8ea6(m, left - 7, a, x, y, n | f & !NZ); }
    // 8E85 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 8E87 JSR $6D80
    m.push(0x8E); m.push(0x89);
    return to(m, left - 14, a, x, y, n | f & !NZ, 0x6D80);
}

pub(super) fn u8e8a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8E8A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E8A INC $067E
    let i = 0x67E; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8E8D LDA #$10
    let t = 0x10;
    a = t; n = t;
    return u8e8f(m, left - 8, a, x, y, n | f & !NZ);
}

/// Link_WieldWeapon
pub(super) fn u8e8f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x8E8F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E8F STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // 8E91 LDA #$C0
    let t = 0xC0;
    a = t; n = t;
    // 8E93 STA $03BC,X
    m.set_w(x + 0x03BC, a);
    // 8E96 JSR $7116
    m.push(0x8E); m.push(0x98);
    return to(m, left - 17, a, x, y, n | f & !NZ, 0x7116);
}

pub(super) fn u8e99(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x8E99); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E99 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8E9B AND #$0C
    let t = 0x0C;
    a &= t; n = a;
    // 8E9D BEQ $8EA6
    if n & 0xFF == 0 { return u8ea6(m, left - 9, a, x, y, n | f & !NZ); }
    // 8E9F LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 8EA1 CLC
    c = 0;
    // 8EA2 ADC #$03
    let t = 0x03;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8EA4 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    return u8ea6(m, left - 20, a, x, y, n | c << 16 | v);
}

/// Link_WieldNothing
pub(super) fn u8ea6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8EA6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8EA6 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8EA6) }; return to(m, left - 6, a, x, y, f, t);
}

/// Food_Wield
pub(super) fn u8ea7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x8EA7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8EA7 LDX #$0F
    let t = 0x0F;
    x = t; n = t;
    // 8EA9 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 8EAB BNE $8EC6
    if n & 0xFF != 0 { return u8ec6(m, left - 9, a, x, y, n | f & !NZ); }
    // 8EAD LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 8EAF STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // 8EB1 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 8EB3 JMP $7114
    return to(m, left - 19, a, x, y, n | f & !NZ, 0x7114);
}

/// Potion_Wield
pub(super) fn u8eb6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x8EB6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8EB6 LDA $065E
    let t = m.w(0x65E);
    a = t; n = t;
    // 8EB9 BEQ $8EC6
    if n & 0xFF == 0 { return u8ec6(m, left - 7, a, x, y, n | f & !NZ); }
    // 8EBB DEC $065E
    let i = 0x65E; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 8EBE LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 8EC0 STA $63
    m.set_w(0x63, a);
    // 8EC2 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 8EC4 STA $E0
    m.set_w(0xE0, a);
    return u8ec6(m, left - 22, a, x, y, n | f & !NZ);
}

/// Potion_Wield_Return
pub(super) fn u8ec6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8EC6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8EC6 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8EC6) }; return to(m, left - 6, a, x, y, f, t);
}

/// Rod_Wield
pub(super) fn u8ec7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x8EC7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8EC7 LDX #$12
    let t = 0x12;
    x = t; n = t;
    // 8EC9 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 8ECB BNE $8EC6
    if n & 0xFF != 0 { return u8ec6(m, left - 9, a, x, y, n | f & !NZ); }
    // 8ECD LDA #$05
    let t = 0x05;
    a = t; n = t;
    // 8ECF STA $03D0,X
    m.set_w(x + 0x03D0, a);
    // 8ED2 LDA #$31
    let t = 0x31;
    a = t; n = t;
    // 8ED4 JMP $8E8F
    return u8e8f(m, left - 20, a, x, y, n | f & !NZ);
}

/// Warp_CheckSubroomExit
pub(super) fn u8ed7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0x8ED7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8ED7 LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // 8ED9 CMP #$09
    let t = 0x09;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8EDB BNE $8F1C
    if n & 0xFF != 0 { return u8f1c(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8EDD LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 8EDF CMP #$40
    let t = 0x40;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8EE1 BCS $8EC6
    if c != 0 { return u8ec6(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 8EE3 LDA $03F8
    let t = m.w(0x3F8);
    a = t; n = t;
    // 8EE6 AND #$08
    let t = 0x08;
    a &= t; n = a;
    // 8EE8 BEQ $8EC6
    if n & 0xFF == 0 { return u8ec6(m, left - 23, a, x, y, n | c << 16 | f & V); }
    // 8EEA LDY #$06
    let t = 0x06;
    y = t; n = t;
    // 8EEC LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    // 8EEE PHA
    m.push(a);
    return u8eef(m, left - 30, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8eef(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x8EEF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8EEF DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 8EF0 CMP $6BB2,Y
    let t = m.s(y + 0x0BB2); left -= (y + 0xB2 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8EF3 BNE $8EEF
    if n & 0xFF != 0 { return u8eef(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8EF5 TAY
    y = a; n = y;
    // 8EF6 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 8EF8 CMP #$80
    let t = 0x80;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8EFA BCS $8F02
    if c != 0 { return u8f02(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // 8EFC LDA $687E,Y
    let t = m.s(y + 0x087E); left -= (y + 0x7E >> 8) as i32;
    a = t; n = t;
    // 8EFF JMP $8F05
    return u8f05(m, left - 24, a, x, y, n | c << 16 | f & V);
}

/// Warp_CheckSubroomExit@GetRightSideRoom
pub(super) fn u8f02(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8F02); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F02 LDA $68FE,Y
    let t = m.s(y + 0x08FE); left -= (y + 0xFE >> 8) as i32;
    a = t; n = t;
    return u8f05(m, left - 4, a, x, y, n | f & !NZ);
}

pub(super) fn u8f05(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8F05); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F05 JSR $8F58
    m.push(0x8F); m.push(0x07);
    return u8f58(m, left - 6, a, x, y, f);
}

pub(super) fn u8f08(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 42 { return out(m, left, a, x, y, f, 0x8F08); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F08 PLA
    a = m.pull(); n = a;
    // 8F09 TAY
    y = a; n = y;
    // 8F0A LDA $697E,Y
    let t = m.s(y + 0x097E); left -= (y + 0x7E >> 8) as i32;
    a = t; n = t;
    // 8F0D PHA
    m.push(a);
    // 8F0E AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 8F10 STA $70
    m.set_w(0x70, a);
    // 8F12 PLA
    a = m.pull(); n = a;
    // 8F13 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 8F14 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 8F15 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 8F16 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 8F17 ORA #$0D
    let t = 0x0D;
    a |= t; n = a;
    // 8F19 STA $84
    m.set_w(0x84, a);
    // 8F1B RTS
    let Some(t) = m.pull_return() else { return out(m, left - 35, a, x, y, n | c << 16 | f & V, 0x8F1B) }; return to(m, left - 41, a, x, y, n | c << 16 | f & V, t);
}

/// Warp_CheckSubroomExit@InCave
pub(super) fn u8f1c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8F1C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F1C PHA
    m.push(a);
    // 8F1D JSR $6E46
    m.push(0x8F); m.push(0x1F);
    return to(m, left - 9, a, x, y, f, 0x6E46);
}

pub(super) fn u8f20(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 43 { return out(m, left, a, x, y, f, 0x8F20); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F20 PLA
    a = m.pull(); n = a;
    // 8F21 CMP #$0C
    let t = 0x0C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8F23 BNE $8F73
    if n & 0xFF != 0 { return u8f73(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8F25 LDA $0394
    let t = m.w(0x394);
    a = t; n = t;
    // 8F28 BNE $8F72
    if n & 0xFF != 0 { return u8f72(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 8F2A LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 8F2C CMP #$9D
    let t = 0x9D;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8F2E BNE $8F73
    if n & 0xFF != 0 { return u8f73(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // 8F30 LDY #$01
    let t = 0x01;
    y = t; n = t;
    // 8F32 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 8F34 CMP #$50
    let t = 0x50;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8F36 BEQ $8F42
    if n & 0xFF == 0 { return u8f42(m, left - 31, a, x, y, n | c << 16 | f & V); }
    // 8F38 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 8F39 CMP #$80
    let t = 0x80;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8F3B BEQ $8F42
    if n & 0xFF == 0 { return u8f42(m, left - 37, a, x, y, n | c << 16 | f & V); }
    // 8F3D INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 8F3E CMP #$B0
    let t = 0xB0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8F40 BNE $8F72
    if n & 0xFF != 0 { return u8f72(m, left - 43, a, x, y, n | c << 16 | f & V); }
    return u8f42(m, left - 42, a, x, y, n | c << 16 | f & V);
}

/// Warp_CheckSubroomExit@FoundStairs
pub(super) fn u8f42(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8F42); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F42 STY $00
    m.set_w(0x00, y);
    // 8F44 LDY #$FF
    let t = 0xFF;
    y = t; n = t;
    // 8F46 LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    return u8f48(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u8f48(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x8F48); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F48 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 8F49 CMP $6BB2,Y
    let t = m.s(y + 0x0BB2); left -= (y + 0xB2 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8F4C BNE $8F48
    if n & 0xFF != 0 { return u8f48(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8F4E TYA
    a = y; n = a;
    // 8F4F CLC
    c = 0;
    // 8F50 ADC $00
    let t = m.w(0x00);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8F52 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 8F54 TAY
    y = a; n = y;
    // 8F55 LDA $6BB2,Y
    let t = m.s(y + 0x0BB2); left -= (y + 0xB2 >> 8) as i32;
    a = t; n = t;
    return u8f58(m, left - 23, a, x, y, n | c << 16 | v);
}

/// ModeALeaveCellar_GoFromCellar
pub(super) fn u8f58(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8F58); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F58 STA $EB
    m.set_w(0xEB, a);
    // 8F5A JSR $E6C6
    m.push(0x8F); m.push(0x5C);
    return bank7::ue6c6(m, left - 9, a, x, y, f);
}

/// ModeALeaveCellar_GoFromCave
pub(super) fn u8f5d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8F5D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F5D LDA #$0A
    let t = 0x0A;
    a = t; n = t;
    // 8F5F STA $12
    m.set_w(0x12, a);
    return u8f61(m, left - 5, a, x, y, n | f & !NZ);
}

/// Mode_EndPrepareMode
pub(super) fn u8f61(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x8F61); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F61 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8F63 STA $13
    m.set_w(0x13, a);
    // 8F65 STA $11
    m.set_w(0x11, a);
    // 8F67 STA $0F
    m.set_w(0x0F, a);
    // 8F69 STA $AC
    m.set_w(0xAC, a);
    // 8F6B STA $C0
    m.set_w(0xC0, a);
    // 8F6D STA $D3
    m.set_w(0xD3, a);
    // 8F6F STA $04F0
    m.set_w(0x4F0, a);
    return u8f72(m, left - 24, a, x, y, n | f & !NZ);
}

/// Mode_EndPrepareMode_Return
pub(super) fn u8f72(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8F72); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F72 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8F72) }; return to(m, left - 6, a, x, y, f, t);
}

/// Warp_CheckCaveEdgeExit
pub(super) fn u8f73(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8F73); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F73 JSR $F161
    m.push(0x8F); m.push(0x75);
    return bank7::uf161(m, left - 6, a, x, y, f);
}

pub(super) fn u8f76(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8F76); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F76 LDA $11
    let t = m.w(0x11);
    a = t; n = t;
    // 8F78 BEQ $8F5D
    if n & 0xFF == 0 { return u8f5d(m, left - 6, a, x, y, n | f & !NZ); }
    // 8F7A RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0x8F7A) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// Ladder_CheckAndDraw
pub(super) fn u8f7b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 44 { return out(m, left, a, x, y, f, 0x8F7B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F7B LDX $64
    let t = m.w(0x64);
    x = t; n = t;
    // 8F7D BEQ $8FC8
    if n & 0xFF == 0 { return u8fc8(m, left - 6, a, x, y, n | f & !NZ); }
    // 8F7F LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 8F81 BEQ $8FC1
    if n & 0xFF == 0 { return u8fc1(m, left - 12, a, x, y, n | f & !NZ); }
    // 8F83 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8F85 AND #$0C
    let t = 0x0C;
    a &= t; n = a;
    // 8F87 BEQ $8F9A
    if n & 0xFF == 0 { return u8f9a(m, left - 20, a, x, y, n | f & !NZ); }
    // 8F89 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 8F8B CMP $70,X
    let t = m.w(x + 0x70 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8F8D BNE $8FC1
    if n & 0xFF != 0 { return u8fc1(m, left - 29, a, x, y, n | c << 16 | f & V); }
    // 8F8F LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 8F91 CLC
    c = 0;
    // 8F92 ADC #$03
    let t = 0x03;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8F94 SEC
    c = 1;
    // 8F95 SBC $84,X
    let t = m.w(x + 0x84 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8F97 JMP $8FA8
    return u8fa8(m, left - 44, a, x, y, n | c << 16 | v);
}

/// Ladder_CheckAndDraw@Horizontal
pub(super) fn u8f9a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x8F9A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F9A LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 8F9C CLC
    c = 0;
    // 8F9D ADC #$03
    let t = 0x03;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8F9F CMP $84,X
    let t = m.w(x + 0x84 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8FA1 BNE $8FC1
    if n & 0xFF != 0 { return u8fc1(m, left - 14, a, x, y, n | c << 16 | v); }
    // 8FA3 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 8FA5 SEC
    c = 1;
    // 8FA6 SBC $70,X
    let t = m.w(x + 0x70 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return u8fa8(m, left - 22, a, x, y, n | c << 16 | v);
}

/// Ladder_CheckAndDraw@CheckDistanceToLadder
pub(super) fn u8fa8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8FA8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8FA8 JSR $701F
    m.push(0x8F); m.push(0xAA);
    return to(m, left - 6, a, x, y, f, 0x701F);
}

pub(super) fn u8fab(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0x8FAB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8FAB STA $00
    m.set_w(0x00, a);
    // 8FAD CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8FAF BCC $8FC9
    if c == 0 { return u8fc9(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 8FB1 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8FB3 BNE $8FC1
    if n & 0xFF != 0 { return u8fc1(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 8FB5 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 8FB7 CMP $98,X
    let t = m.w(x + 0x98 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8FB9 BNE $8FC1
    if n & 0xFF != 0 { return u8fc1(m, left - 21, a, x, y, n | c << 16 | f & V); }
    // 8FBB LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 8FBD CMP #$01
    let t = 0x01;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8FBF BEQ $8FCD
    if n & 0xFF == 0 { return u8fcd(m, left - 29, a, x, y, n | c << 16 | f & V); }
    return u8fc1(m, left - 28, a, x, y, n | c << 16 | f & V);
}

/// Ladder_CheckAndDraw@StashLadder
pub(super) fn u8fc1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8FC1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8FC1 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8FC3 STA $64
    m.set_w(0x64, a);
    // 8FC5 JSR $FEB1
    m.push(0x8F); m.push(0xC7);
    return bank7::ufeb1(m, left - 11, a, x, y, n | f & !NZ);
}

/// Ladder_CheckAndDraw@Exit
pub(super) fn u8fc8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8FC8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8FC8 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8FC8) }; return to(m, left - 6, a, x, y, f, t);
}

/// Ladder_CheckAndDraw@SetState2
pub(super) fn u8fc9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8FC9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8FC9 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 8FCB STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    return u8fcd(m, left - 6, a, x, y, n | f & !NZ);
}

/// Ladder_CheckAndDraw@HandleInput
pub(super) fn u8fcd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x8FCD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8FCD LDA $03F8
    let t = m.w(0x3F8);
    a = t; n = t;
    // 8FD0 BEQ $9011
    if n & 0xFF == 0 { return u9011(m, left - 8, a, x, y, n | f & !NZ); }
    // 8FD2 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 8FD4 LDY $00
    let t = m.w(0x00);
    y = t; n = t;
    // 8FD6 BEQ $8FDC
    if n & 0xFF == 0 { return u8fdc(m, left - 15, a, x, y, n | f & !NZ); }
    // 8FD8 CMP $98,X
    let t = m.w(x + 0x98 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8FDA BEQ $9011
    if n & 0xFF == 0 { return u9011(m, left - 22, a, x, y, n | c << 16 | f & V); }
    return u8fdc(m, left - 20, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8fdc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x8FDC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8FDC LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8FDE CMP $0F
    let t = m.w(0x0F);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8FE0 BEQ $9011
    if n & 0xFF == 0 { return u9011(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 8FE2 JSR $7013
    m.push(0x8F); m.push(0xE4);
    return to(m, left - 15, a, x, y, n | c << 16 | f & V, 0x7013);
}

pub(super) fn u8fe5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x8FE5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8FE5 CMP $98
    let t = m.w(0x98);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8FE7 BEQ $9011
    if n & 0xFF == 0 { return u9011(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // 8FE9 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8FEB BNE $900F
    if n & 0xFF != 0 { return u900f(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 8FED LDA $03F8
    let t = m.w(0x3F8);
    a = t; n = t;
    // 8FF0 CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8FF2 BNE $900F
    if n & 0xFF != 0 { return u900f(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // 8FF4 JSR $901F
    m.push(0x8F); m.push(0xF6);
    return u901f(m, left - 23, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8ff7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x8FF7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8FF7 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 8FF9 PHA
    m.push(a);
    // 8FFA SEC
    c = 1;
    // 8FFB SBC #$08
    let t = 0x08;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8FFD STA $84
    m.set_w(0x84, a);
    // 8FFF JSR $EDFA
    m.push(0x90); m.push(0x01);
    return bank7::uedfa(m, left - 19, a, x, y, n | c << 16 | v);
}

pub(super) fn u9002(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x9002); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9002 PLA
    a = m.pull(); n = a;
    // 9003 STA $84
    m.set_w(0x84, a);
    // 9005 LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // 9007 LDY $049E
    let t = m.w(0x49E);
    y = t; n = t;
    // 900A CPY $034A
    let t = m.w(0x34A);
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 900D BCC $8FCD
    if c == 0 { return u8fcd(m, left - 22, a, x, y, n | c << 16 | f & V); }
    return u900f(m, left - 20, a, x, y, n | c << 16 | f & V);
}

/// Ladder_CheckAndDraw@StopMoving
pub(super) fn u900f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x900F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 900F LDA #$00
    let t = 0x00;
    a = t; n = t;
    return u9011(m, left - 2, a, x, y, n | f & !NZ);
}

/// Ladder_CheckAndDraw@DrawLadder
pub(super) fn u9011(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x9011); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9011 PHA
    m.push(a);
    // 9012 LDX $64
    let t = m.w(0x64);
    x = t; n = t;
    // 9014 JSR $FA93
    m.push(0x90); m.push(0x16);
    return bank7::ufa93(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u9017(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9017); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9017 LDY #$0C
    let t = 0x0C;
    y = t; n = t;
    // 9019 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 901B JSR $790C
    m.push(0x90); m.push(0x1D);
    return to(m, left - 10, a, x, y, n | f & !NZ, 0x790C);
}

pub(super) fn u901e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x901E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 901E PLA
    a = m.pull(); n = a;
    return u901f(m, left - 4, a, x, y, n | f & !NZ);
}

/// Ladder_SetMovingDirAndSelectLink
pub(super) fn u901f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x901F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 901F STA $0F
    m.set_w(0x0F, a);
    // 9021 LDX #$00
    let t = 0x00;
    x = t; n = t;
    // 9023 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0x9023) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// EdgeSpawn_FindNextCell
pub(super) fn u9024(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x9024); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9024 LDA $0525
    let t = m.w(0x525);
    a = t; n = t;
    // 9027 STA $0A
    m.set_w(0x0A, a);
    return u9029(m, left - 7, a, x, y, n | f & !NZ);
}

/// EdgeSpawn_FindNextCell@LoopEdgeCell
pub(super) fn u9029(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x9029); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9029 LDY #$10
    let t = 0x10;
    y = t; n = t;
    // 902B LDA $0A
    let t = m.w(0x0A);
    a = t; n = t;
    // 902D AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 902F BEQ $9037
    if n & 0xFF == 0 { return u9037(m, left - 10, a, x, y, n | f & !NZ); }
    // 9031 LDY #$F0
    let t = 0xF0;
    y = t; n = t;
    // 9033 CMP #$0F
    let t = 0x0F;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9035 BNE $903D
    if n & 0xFF != 0 { return u903d(m, left - 16, a, x, y, n | c << 16 | f & V); }
    return u9037(m, left - 15, a, x, y, n | c << 16 | f & V);
}

/// EdgeSpawn_FindNextCell@HandleLeftOrRight
pub(super) fn u9037(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9037); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9037 TYA
    a = y; n = a;
    // 9038 CLC
    c = 0;
    // 9039 ADC $0A
    let t = m.w(0x0A);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 903B STA $0A
    m.set_w(0x0A, a);
    return u903d(m, left - 10, a, x, y, n | c << 16 | v);
}

/// EdgeSpawn_FindNextCell@CheckTopOrBottom
pub(super) fn u903d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x903D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 903D LDA $0A
    let t = m.w(0x0A);
    a = t; n = t;
    // 903F AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 9041 CMP #$E0
    let t = 0xE0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9043 BNE $904A
    if n & 0xFF != 0 { return u904a(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 9045 INC $0A
    let i = 0x0A; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9047 JMP $9050
    return u9050(m, left - 17, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u904a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x904A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 904A CMP #$40
    let t = 0x40;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 904C BNE $9050
    if n & 0xFF != 0 { return u9050(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 904E DEC $0A
    let i = 0x0A; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return u9050(m, left - 9, a, x, y, n | c << 16 | f & V);
}

/// EdgeSpawn_FindNextCell@PointToColumn
pub(super) fn u9050(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9050); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9050 JSR $AC07
    m.push(0x90); m.push(0x52);
    return uac07(m, left - 6, a, x, y, f);
}

pub(super) fn u9053(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9053); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9053 LDA $0A
    let t = m.w(0x0A);
    a = t; n = t;
    // 9055 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 9057 TAY
    y = a; n = y;
    // 9058 BEQ $9062
    if n & 0xFF == 0 { return u9062(m, left - 10, a, x, y, n | f & !NZ); }
    return u905a(m, left - 9, a, x, y, n | f & !NZ);
}

pub(super) fn u905a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x905A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 905A LDA #$2C
    let t = 0x2C;
    a = t; n = t;
    // 905C JSR $7276
    m.push(0x90); m.push(0x5E);
    return to(m, left - 8, a, x, y, n | f & !NZ, 0x7276);
}

pub(super) fn u905f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x905F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 905F DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 9060 BNE $905A
    if n & 0xFF != 0 { return u905a(m, left - 5, a, x, y, n | f & !NZ); }
    return u9062(m, left - 4, a, x, y, n | f & !NZ);
}

/// EdgeSpawn_FindNextCell@GetRowOffset
pub(super) fn u9062(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 37 { return out(m, left, a, x, y, f, 0x9062); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9062 LDA $0A
    let t = m.w(0x0A);
    a = t; n = t;
    // 9064 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 9066 SEC
    c = 1;
    // 9067 SBC #$40
    let t = 0x40;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9069 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 906A LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 906B LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 906C TAY
    y = a; n = y;
    // 906D LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 17, a, x, y, n | c << 16 | v, 0x906D) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 906F CMP #$84
    let t = 0x84;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9071 BCC $907A
    if c == 0 { return u907a(m, left - 27, a, x, y, n | c << 16 | v); }
    // 9073 LDA $0A
    let t = m.w(0x0A);
    a = t; n = t;
    // 9075 CMP $0525
    let t = m.w(0x525);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9078 BNE $9029
    if n & 0xFF != 0 { return u9029(m, left - 36, a, x, y, n | c << 16 | v); }
    return u907a(m, left - 35, a, x, y, n | c << 16 | v);
}

/// EdgeSpawn_FindNextCell@SetSpawnCell
pub(super) fn u907a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x907A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 907A LDA $0A
    let t = m.w(0x0A);
    a = t; n = t;
    // 907C STA $0525
    m.set_w(0x525, a);
    // 907F RTS
    let Some(t) = m.pull_return() else { return out(m, left - 7, a, x, y, n | f & !NZ, 0x907F) }; return to(m, left - 13, a, x, y, n | f & !NZ, t);
}

/// ModeBCave_Init
pub(super) fn u9080(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x9080); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9080 LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // 9082 JSR $E5E2
    m.push(0x90); m.push(0x84);
    return bank7::ue5e2(m, left - 9, a, x, y, n | f & !NZ);
}

/// ModeCShortcut_Init
pub(super) fn u9097(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x9097); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9097 LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // 9099 JSR $E5E2
    m.push(0x90); m.push(0x9B);
    return bank7::ue5e2(m, left - 9, a, x, y, n | f & !NZ);
}

/// RoomHistory_ModifyObjCountOW
pub(super) fn u90ae(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x90AE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 90AE LDY #$05
    let t = 0x05;
    y = t; n = t;
    // 90B0 LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    return u90b2(m, left - 5, a, x, y, n | f & !NZ);
}

pub(super) fn u90b2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x90B2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 90B2 CMP $0621,Y
    let t = m.w(y + 0x0621); left -= (y + 0x21 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 90B5 BEQ $90CA
    if n & 0xFF == 0 { return u90ca(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // 90B7 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 90B8 BPL $90B2
    if n & N == 0 { return u90b2(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 90BA JSR $E6CE
    m.push(0x90); m.push(0xBC);
    return bank7::ue6ce(m, left - 16, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u90bd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x90BD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 90BD AND #$07
    let t = 0x07;
    a &= t; n = a;
    // 90BF CMP #$07
    let t = 0x07;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 90C1 BNE $90CA
    if n & 0xFF != 0 { return u90ca(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // 90C3 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 6, a, x, y, n | c << 16 | f & V, 0x90C3) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 90C5 AND #$F8
    let t = 0xF8;
    a &= t; n = a;
    // 90C7 STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 13, a, x, y, n | c << 16 | f & V, 0x90C7) }
    return u90c9(m, left - 19, a, x, y, n | c << 16 | f & V);
}

/// RoomHistory_ModifyObjCountOW@Exit
pub(super) fn u90c9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x90C9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 90C9 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x90C9) }; return to(m, left - 6, a, x, y, f, t);
}

/// RoomHistory_ModifyObjCountOW@CheckKillCount
pub(super) fn u90ca(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x90CA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 90CA JSR $E6CE
    m.push(0x90); m.push(0xCC);
    return bank7::ue6ce(m, left - 6, a, x, y, f);
}

pub(super) fn u90cd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x90CD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 90CD AND #$07
    let t = 0x07;
    a &= t; n = a;
    // 90CF BEQ $90C9
    if n & 0xFF == 0 { return u90c9(m, left - 5, a, x, y, n | f & !NZ); }
    // 90D1 CMP #$07
    let t = 0x07;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 90D3 BEQ $90DE
    if n & 0xFF == 0 { return u90de(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 90D5 STA $04
    m.set_w(0x04, a);
    // 90D7 LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // 90D9 SEC
    c = 1;
    // 90DA SBC $04
    let t = m.w(0x04);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 90DC BPL $90E2
    if n & N == 0 { return u90e2(m, left - 22, a, x, y, n | c << 16 | v); }
    return u90de(m, left - 21, a, x, y, n | c << 16 | v);
}

/// RoomHistory_ModifyObjCountOW@ResetObjList
pub(super) fn u90de(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x90DE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 90DE LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 90E0 STA $02
    m.set_w(0x02, a);
    return u90e2(m, left - 5, a, x, y, n | f & !NZ);
}

pub(super) fn u90e2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x90E2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 90E2 STA $03
    m.set_w(0x03, a);
    // 90E4 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 3, a, x, y, f, 0x90E4) }; return to(m, left - 9, a, x, y, f, t);
}

/// RoomHistory_SaveKillCountOW
pub(super) fn u90e5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x90E5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 90E5 JSR $E6CE
    m.push(0x90); m.push(0xE7);
    return bank7::ue6ce(m, left - 6, a, x, y, f);
}

pub(super) fn u90e8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 41 { return out(m, left, a, x, y, f, 0x90E8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 90E8 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // 90EA STA $02
    m.set_w(0x02, a);
    // 90EC LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 5, a, x, y, n | f & !NZ, 0x90EC) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 90EE AND #$F8
    let t = 0xF8;
    a &= t; n = a;
    // 90F0 STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 12, a, x, y, n | f & !NZ, 0x90F0) }
    // 90F2 LDA $034F
    let t = m.w(0x34F);
    a = t; n = t;
    // 90F5 CMP $034E
    let t = m.w(0x34E);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 90F8 BCS $9103
    if c != 0 { return u9103(m, left - 30, a, x, y, n | c << 16 | f & V); }
    // 90FA AND #$07
    let t = 0x07;
    a &= t; n = a;
    // 90FC CLC
    c = 0;
    // 90FD ADC $02
    let t = m.w(0x02);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 90FF CMP #$07
    let t = 0x07;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9101 BCC $9105
    if c == 0 { return u9105(m, left - 40, a, x, y, n | c << 16 | v); }
    return u9103(m, left - 39, a, x, y, n | c << 16 | v);
}

/// RoomHistory_SaveKillCountOW@LimitCount
pub(super) fn u9103(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x9103); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9103 LDA #$07
    let t = 0x07;
    a = t; n = t;
    return u9105(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn u9105(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x9105); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9105 ORA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0x9105) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a |= t; n = a;
    // 9107 STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 5, a, x, y, n | f & !NZ, 0x9107) }
    // 9109 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 11, a, x, y, n | f & !NZ, 0x9109) }; return to(m, left - 17, a, x, y, n | f & !NZ, t);
}

/// Mode9Cellar_Init
pub(super) fn u910a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x910A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 910A LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // 910C JSR $E5E2
    m.push(0x91); m.push(0x0E);
    return bank7::ue5e2(m, left - 9, a, x, y, n | f & !NZ);
}

/// Unused_DrawObjectNotMirroredOverLink_Bank5
pub(super) fn u9123(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9123); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9123 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 9125 BEQ $9129
    if n & 0xFF == 0 { return u9129(m, left - 5, a, x, y, n | f & !NZ); }
    // 9127 LDY #$01
    let t = 0x01;
    y = t; n = t;
    return u9129(m, left - 6, a, x, y, n | f & !NZ);
}

/// Unused_DrawObjectOverLinkTail_Bank5
pub(super) fn u9129(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0x9129); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9129 STY $0C
    m.set_w(0x0C, y);
    // 912B LDY $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    y = t; n = t;
    // 912E INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 912F STA $0D
    m.set_w(0x0D, a);
    // 9131 STY $0E
    m.set_w(0x0E, y);
    // 9133 STX $08
    m.set_w(0x08, x);
    // 9135 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // 9137 STA $0343
    m.set_w(0x343, a);
    // 913A LDA #$44
    let t = 0x44;
    a = t; n = t;
    // 913C JMP $7804
    return to(m, left - 29, a, x, y, n | f & !NZ, 0x7804);
}

/// Link_ModifyDirInDoorway
pub(super) fn u913f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0x913F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 913F LDA $53
    let t = m.w(0x53);
    a = t; n = t;
    // 9141 BEQ $915E
    if n & 0xFF == 0 { return u915e(m, left - 6, a, x, y, n | f & !NZ); }
    // 9143 LDY $03F8
    let t = m.w(0x3F8);
    y = t; n = t;
    // 9146 BEQ $915E
    if n & 0xFF == 0 { return u915e(m, left - 12, a, x, y, n | f & !NZ); }
    // 9148 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 914A AND $03F8
    let t = m.w(0x3F8);
    a &= t; n = a;
    // 914D BNE $915B
    if n & 0xFF != 0 { return u915b(m, left - 21, a, x, y, n | f & !NZ); }
    // 914F LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 9151 JSR $7013
    m.push(0x91); m.push(0x53);
    return to(m, left - 29, a, x, y, n | f & !NZ, 0x7013);
}

pub(super) fn u9154(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x9154); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9154 AND $03F8
    let t = m.w(0x3F8);
    a &= t; n = a;
    // 9157 BNE $915B
    if n & 0xFF != 0 { return u915b(m, left - 7, a, x, y, n | f & !NZ); }
    // 9159 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    return u915b(m, left - 9, a, x, y, n | f & !NZ);
}

pub(super) fn u915b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x915B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 915B STA $03F8
    m.set_w(0x3F8, a);
    return u915e(m, left - 4, a, x, y, f);
}

/// Link_ModifyDirInDoorway@Exit
pub(super) fn u915e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x915E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 915E RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x915E) }; return to(m, left - 6, a, x, y, f, t);
}

/// Unused_HideSpritesOverLink_Bank5
pub(super) fn u915f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x915F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 915F LDA #$F8
    let t = 0xF8;
    a = t; n = t;
    // 9161 STA $0240
    m.set_w(0x240, a);
    // 9164 STA $0244
    m.set_w(0x244, a);
    // 9167 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | f & !NZ, 0x9167) }; return to(m, left - 16, a, x, y, n | f & !NZ, t);
}

/// Doorway_CheckLink
pub(super) fn u917c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x917C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 917C LDA $53
    let t = m.w(0x53);
    a = t; n = t;
    // 917E BNE $91A2
    if n & 0xFF != 0 { return u91a2(m, left - 6, a, x, y, n | f & !NZ); }
    return u9180(m, left - 5, a, x, y, n | f & !NZ);
}

/// Doorway_CheckLink@SearchWideSpans
pub(super) fn u9180(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x9180); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9180 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 9182 JSR $920F
    m.push(0x91); m.push(0x84);
    return u920f(m, left - 9, a, x, y, n | f & !NZ);
}

pub(super) fn u9185(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x9185); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9185 LDY #$03
    let t = 0x03;
    y = t; n = t;
    return u9187(m, left - 2, a, x, y, n | f & !NZ);
}

/// Doorway_CheckLink@LoopWideSpans
pub(super) fn u9187(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x9187); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9187 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 9189 CMP $9168,Y
    let t = m.p(y + 0x15168); left -= (y + 0x68 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 918C BNE $919A
    if n & 0xFF != 0 { return u919a(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 918E LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // 9190 CMP $916C,Y
    let t = m.p(y + 0x1516C); left -= (y + 0x6C >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9193 BCC $919A
    if c == 0 { return u919a(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // 9195 CMP $9170,Y
    let t = m.p(y + 0x15170); left -= (y + 0x70 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9198 BCC $91D6
    if c == 0 { return u91d6(m, left - 25, a, x, y, n | c << 16 | f & V); }
    return u919a(m, left - 24, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u919a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x919A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 919A DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 919B BPL $9187
    if n & N == 0 { return u9187(m, left - 5, a, x, y, n | f & !NZ); }
    return u919d(m, left - 4, a, x, y, n | f & !NZ);
}

/// Doorway_CheckLink@NotInDoorway
pub(super) fn u919d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x919D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 919D LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 919F STA $53
    m.set_w(0x53, a);
    // 91A1 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0x91A1) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// Doorway_CheckLink@InDoorway
pub(super) fn u91a2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x91A2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 91A2 PHA
    m.push(a);
    // 91A3 JSR $920F
    m.push(0x91); m.push(0xA5);
    return u920f(m, left - 9, a, x, y, f);
}

pub(super) fn u91a6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x91A6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 91A6 PLA
    a = m.pull(); n = a;
    // 91A7 JSR $7013
    m.push(0x91); m.push(0xA9);
    return to(m, left - 10, a, x, y, n | f & !NZ, 0x7013);
}

pub(super) fn u91aa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x91AA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 91AA LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // 91AC CMP $916C,Y
    let t = m.p(y + 0x1516C); left -= (y + 0x6C >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 91AF BCC $91BC
    if c == 0 { return u91bc(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 91B1 CMP $9170,Y
    let t = m.p(y + 0x15170); left -= (y + 0x70 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 91B4 BCS $91BC
    if c != 0 { return u91bc(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // 91B6 LDA $53
    let t = m.w(0x53);
    a = t; n = t;
    // 91B8 CMP $98
    let t = m.w(0x98);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 91BA BEQ $9180
    if n & 0xFF == 0 { return u9180(m, left - 24, a, x, y, n | c << 16 | f & V); }
    return u91bc(m, left - 23, a, x, y, n | c << 16 | f & V);
}

/// Doorway_CheckLink@SearchNarrowSpans
pub(super) fn u91bc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x91BC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 91BC LDY #$03
    let t = 0x03;
    y = t; n = t;
    return u91be(m, left - 2, a, x, y, n | f & !NZ);
}

/// Doorway_CheckLink@LoopNarrowSpans
pub(super) fn u91be(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x91BE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 91BE LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 91C0 CMP $9168,Y
    let t = m.p(y + 0x15168); left -= (y + 0x68 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 91C3 BNE $91D1
    if n & 0xFF != 0 { return u91d1(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 91C5 LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // 91C7 CMP $9174,Y
    let t = m.p(y + 0x15174); left -= (y + 0x74 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 91CA BCC $91D1
    if c == 0 { return u91d1(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // 91CC CMP $9178,Y
    let t = m.p(y + 0x15178); left -= (y + 0x78 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 91CF BCC $91D6
    if c == 0 { return u91d6(m, left - 25, a, x, y, n | c << 16 | f & V); }
    return u91d1(m, left - 24, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u91d1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x91D1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 91D1 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 91D2 BPL $91BE
    if n & N == 0 { return u91be(m, left - 5, a, x, y, n | f & !NZ); }
    // 91D4 BMI $919D
    if n & N != 0 { return u919d(m, left - 7, a, x, y, n | f & !NZ); }
    return u91d6(m, left - 6, a, x, y, n | f & !NZ);
}

/// Doorway_CheckLink@TestDoorwayDoor
pub(super) fn u91d6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x91D6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 91D6 STY $0E
    m.set_w(0x0E, y);
    // 91D8 LDA $03F8
    let t = m.w(0x3F8);
    a = t; n = t;
    // 91DB AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 91DD STA $02
    m.set_w(0x02, a);
    // 91DF STA $0C
    m.set_w(0x0C, a);
    // 91E1 CMP $6DC3,Y
    let t = m.s(y + 0x0DC3); left -= (y + 0xC3 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 91E4 BNE $920B
    if n & 0xFF != 0 { return u920b(m, left - 23, a, x, y, n | c << 16 | f & V); }
    // 91E6 JSR $A3F6
    m.push(0x91); m.push(0xE8);
    return ua3f6(m, left - 27, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u91e9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x91E9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 91E9 STA $0D
    m.set_w(0x0D, a);
    // 91EB JSR $9220
    m.push(0x91); m.push(0xED);
    return u9220(m, left - 9, a, x, y, f);
}

pub(super) fn u91ee(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 37 { return out(m, left, a, x, y, f, 0x91EE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 91EE LDY $0E
    let t = m.w(0x0E);
    y = t; n = t;
    // 91F0 BMI $920B
    if n & N != 0 { return u920b(m, left - 7, a, x, y, n | f & !NZ); }
    // 91F2 LDA $6DC3,Y
    let t = m.s(y + 0x0DC3); left -= (y + 0xC3 >> 8) as i32;
    a = t; n = t;
    // 91F5 STA $98
    m.set_w(0x98, a);
    // 91F7 STA $0F
    m.set_w(0x0F, a);
    // 91F9 STA $53
    m.set_w(0x53, a);
    // 91FB LDA $0D
    let t = m.w(0x0D);
    a = t; n = t;
    // 91FD AND #$07
    let t = 0x07;
    a &= t; n = a;
    // 91FF CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9201 BEQ $920C
    if n & 0xFF == 0 { return u920c(m, left - 28, a, x, y, n | c << 16 | f & V); }
    // 9203 CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9205 BEQ $920C
    if n & 0xFF == 0 { return u920c(m, left - 32, a, x, y, n | c << 16 | f & V); }
    // 9207 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9209 BEQ $920C
    if n & 0xFF == 0 { return u920c(m, left - 36, a, x, y, n | c << 16 | f & V); }
    return u920b(m, left - 35, a, x, y, n | c << 16 | f & V);
}

/// Doorway_CheckLink@Exit
pub(super) fn u920b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x920B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 920B RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x920B) }; return to(m, left - 6, a, x, y, f, t);
}

pub(super) fn u920c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x920C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 920C JMP $F182
    return bank7::uf182(m, left - 3, a, x, y, f);
}

/// Doorway_GetLinkCoordsForDir
pub(super) fn u920f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x920F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 920F LDX $70
    let t = m.w(0x70);
    x = t; n = t;
    // 9211 LDY $84
    let t = m.w(0x84);
    y = t; n = t;
    // 9213 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 9215 BEQ $921B
    if n & 0xFF == 0 { return u921b(m, left - 11, a, x, y, n | f & !NZ); }
    // 9217 LDY $70
    let t = m.w(0x70);
    y = t; n = t;
    // 9219 LDX $84
    let t = m.w(0x84);
    x = t; n = t;
    return u921b(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn u921b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x921B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 921B STX $00
    m.set_w(0x00, x);
    // 921D STY $01
    m.set_w(0x01, y);
    // 921F RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, f, 0x921F) }; return to(m, left - 12, a, x, y, f, t);
}

/// Door_Touch
pub(super) fn u9220(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9220); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9220 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // 9222 JSR $E5E2
    m.push(0x92); m.push(0x24);
    return bank7::ue5e2(m, left - 8, a, x, y, n | f & !NZ);
}

/// Door_TouchWall
pub(super) fn u9235(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x9235); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9235 LDY #$FF
    let t = 0xFF;
    y = t; n = t;
    // 9237 STY $0E
    m.set_w(0x0E, y);
    return u9239(m, left - 5, a, x, y, n | f & !NZ);
}

/// Door_TouchOpen
pub(super) fn u9239(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9239); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9239 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9239) }; return to(m, left - 6, a, x, y, f, t);
}

/// Door_TouchFalseWall
pub(super) fn u923a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x923A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 923A LDA $28
    let t = m.w(0x28);
    a = t; n = t;
    // 923C BEQ $9243
    if n & 0xFF == 0 { return u9243(m, left - 6, a, x, y, n | f & !NZ); }
    // 923E CMP #$01
    let t = 0x01;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9240 BNE $9247
    if n & 0xFF != 0 { return u9247(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 9242 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 9, a, x, y, n | c << 16 | f & V, 0x9242) }; return to(m, left - 15, a, x, y, n | c << 16 | f & V, t);
}

/// Door_TouchFalseWall@SetTimer
pub(super) fn u9243(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x9243); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9243 LDA #$18
    let t = 0x18;
    a = t; n = t;
    // 9245 STA $28
    m.set_w(0x28, a);
    return u9247(m, left - 5, a, x, y, n | f & !NZ);
}

/// Door_TouchFalseWall@BlockMovement
pub(super) fn u9247(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x9247); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9247 JMP $9235
    return u9235(m, left - 3, a, x, y, f);
}

/// Door_TouchBombable
pub(super) fn u924a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x924A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 924A LDA $0C
    let t = m.w(0x0C);
    a = t; n = t;
    // 924C AND $EE
    let t = m.w(0xEE);
    a &= t; n = a;
    // 924E BEQ $9235
    if n & 0xFF == 0 { return u9235(m, left - 9, a, x, y, n | f & !NZ); }
    // 9250 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 8, a, x, y, n | f & !NZ, 0x9250) }; return to(m, left - 14, a, x, y, n | f & !NZ, t);
}

/// Door_TouchShutter
pub(super) fn u9251(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x9251); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9251 LDA $54
    let t = m.w(0x54);
    a = t; n = t;
    // 9253 BNE $9235
    if n & 0xFF != 0 { return u9235(m, left - 6, a, x, y, n | f & !NZ); }
    // 9255 LDA $0C
    let t = m.w(0x0C);
    a = t; n = t;
    // 9257 AND $EE
    let t = m.w(0xEE);
    a &= t; n = a;
    // 9259 BEQ $9235
    if n & 0xFF == 0 { return u9235(m, left - 14, a, x, y, n | f & !NZ); }
    // 925B AND $0519
    let t = m.w(0x519);
    a &= t; n = a;
    // 925E BEQ $9262
    if n & 0xFF == 0 { return u9262(m, left - 20, a, x, y, n | f & !NZ); }
    // 9260 BNE $928E
    if n & 0xFF != 0 { return u928e(m, left - 22, a, x, y, n | f & !NZ); }
    return u9262(m, left - 21, a, x, y, n | f & !NZ);
}

pub(super) fn u9262(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x9262); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9262 LDA $0519
    let t = m.w(0x519);
    a = t; n = t;
    // 9265 ORA $0C
    let t = m.w(0x0C);
    a |= t; n = a;
    // 9267 STA $0519
    m.set_w(0x519, a);
    // 926A RTS
    let Some(t) = m.pull_return() else { return out(m, left - 11, a, x, y, n | f & !NZ, 0x926A) }; return to(m, left - 17, a, x, y, n | f & !NZ, t);
}

/// Door_TouchKey
pub(super) fn u926b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0x926B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 926B LDA $0C
    let t = m.w(0x0C);
    a = t; n = t;
    // 926D AND $EE
    let t = m.w(0xEE);
    a &= t; n = a;
    // 926F BNE $9292
    if n & 0xFF != 0 { return u9292(m, left - 9, a, x, y, n | f & !NZ); }
    // 9271 LDA $54
    let t = m.w(0x54);
    a = t; n = t;
    // 9273 BNE $928E
    if n & 0xFF != 0 { return u928e(m, left - 14, a, x, y, n | f & !NZ); }
    // 9275 LDA $0664
    let t = m.w(0x664);
    a = t; n = t;
    // 9278 BNE $9282
    if n & 0xFF != 0 { return u9282(m, left - 20, a, x, y, n | f & !NZ); }
    // 927A LDA $066E
    let t = m.w(0x66E);
    a = t; n = t;
    // 927D BEQ $928B
    if n & 0xFF == 0 { return u928b(m, left - 26, a, x, y, n | f & !NZ); }
    // 927F DEC $066E
    let i = 0x66E; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return u9282(m, left - 31, a, x, y, n | f & !NZ);
}

/// Door_TouchKey@TriggerDoor
pub(super) fn u9282(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x9282); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9282 LDA $0C
    let t = m.w(0x0C);
    a = t; n = t;
    // 9284 JSR $8ADA
    m.push(0x92); m.push(0x86);
    return u8ada(m, left - 9, a, x, y, n | f & !NZ);
}

pub(super) fn u9287(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x9287); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9287 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 9289 STA $28
    m.set_w(0x28, a);
    return u928b(m, left - 5, a, x, y, n | f & !NZ);
}

/// Door_Touch_BlockAtWall
pub(super) fn u928b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x928B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 928B JMP $9235
    return u9235(m, left - 3, a, x, y, f);
}

/// Door_Touch_BlockWhileTimer
pub(super) fn u928e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x928E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 928E LDA $28
    let t = m.w(0x28);
    a = t; n = t;
    // 9290 BNE $928B
    if n & 0xFF != 0 { return u928b(m, left - 6, a, x, y, n | f & !NZ); }
    return u9292(m, left - 5, a, x, y, n | f & !NZ);
}

/// Door_Touch_Return
pub(super) fn u9292(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9292); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9292 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9292) }; return to(m, left - 6, a, x, y, f, t);
}

/// RoomHistory_ModifyObjCountUW
pub(super) fn u9293(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x9293); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9293 LDY #$05
    let t = 0x05;
    y = t; n = t;
    // 9295 LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    return u9297(m, left - 5, a, x, y, n | f & !NZ);
}

pub(super) fn u9297(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x9297); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9297 CMP $0621,Y
    let t = m.w(y + 0x0621); left -= (y + 0x21 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 929A BEQ $92C6
    if n & 0xFF == 0 { return u92c6(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // 929C DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 929D BPL $9297
    if n & N == 0 { return u9297(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 929F JSR $E6CE
    m.push(0x92); m.push(0xA1);
    return bank7::ue6ce(m, left - 16, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u92a2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x92A2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 92A2 AND #$C0
    let t = 0xC0;
    a &= t; n = a;
    // 92A4 CMP #$C0
    let t = 0xC0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 92A6 BNE $92C6
    if n & 0xFF != 0 { return u92c6(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // 92A8 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 92AA CMP #$32
    let t = 0x32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 92AC BCC $92BA
    if c == 0 { return u92ba(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // 92AE CMP #$3A
    let t = 0x3A;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 92B0 BEQ $92BA
    if n & 0xFF == 0 { return u92ba(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // 92B2 CMP #$3B
    let t = 0x3B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 92B4 BEQ $92BA
    if n & 0xFF == 0 { return u92ba(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // 92B6 CMP #$49
    let t = 0x49;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 92B8 BCC $92D0
    if c == 0 { return u92d0(m, left - 26, a, x, y, n | c << 16 | f & V); }
    return u92ba(m, left - 25, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u92ba(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x92BA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 92BA LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0x92BA) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 92BC AND #$3F
    let t = 0x3F;
    a &= t; n = a;
    // 92BE STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 7, a, x, y, n | f & !NZ, 0x92BE) }
    // 92C0 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 92C2 STA $0560,Y
    m.set_w(y + 0x0560, a);
    // 92C5 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 20, a, x, y, n | f & !NZ, 0x92C5) }; return to(m, left - 26, a, x, y, n | f & !NZ, t);
}

/// RoomHistory_ModifyObjCountUW@CalcObjCount
pub(super) fn u92c6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x92C6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 92C6 LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // 92C8 LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // 92CA SEC
    c = 1;
    // 92CB SBC $0560,Y
    let t = m.w(y + 0x0560); left -= (y + 0x60 >> 8) as i32;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 92CE BPL $92D4
    if n & N == 0 { return u92d4(m, left - 15, a, x, y, n | c << 16 | v); }
    return u92d0(m, left - 14, a, x, y, n | c << 16 | v);
}

/// RoomHistory_ModifyObjCountUW@ResetObjCount
pub(super) fn u92d0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x92D0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 92D0 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 92D2 STA $02
    m.set_w(0x02, a);
    return u92d4(m, left - 5, a, x, y, n | f & !NZ);
}

pub(super) fn u92d4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x92D4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 92D4 STA $03
    m.set_w(0x03, a);
    // 92D6 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 3, a, x, y, f, 0x92D6) }; return to(m, left - 9, a, x, y, f, t);
}

/// RoomHistory_SaveKillCountUW
pub(super) fn u92d7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x92D7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 92D7 JSR $E6CE
    m.push(0x92); m.push(0xD9);
    return bank7::ue6ce(m, left - 6, a, x, y, f);
}

pub(super) fn u92da(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 42 { return out(m, left, a, x, y, f, 0x92DA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 92DA AND #$3F
    let t = 0x3F;
    a &= t; n = a;
    // 92DC STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 2, a, x, y, n | f & !NZ, 0x92DC) }
    // 92DE LDA $034E
    let t = m.w(0x34E);
    a = t; n = t;
    // 92E1 BEQ $9316
    if n & 0xFF == 0 { return u9316(m, left - 16, a, x, y, n | f & !NZ); }
    // 92E3 LDA $034F
    let t = m.w(0x34F);
    a = t; n = t;
    // 92E6 BEQ $92FB
    if n & 0xFF == 0 { return u92fb(m, left - 21, a, x, y, n | f & !NZ); }
    // 92E8 LDY $035F
    let t = m.w(0x35F);
    y = t; n = t;
    // 92EB CPY #$32
    let t = 0x32;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 92ED BCC $92FB
    if c == 0 { return u92fb(m, left - 29, a, x, y, n | c << 16 | f & V); }
    // 92EF CPY #$3A
    let t = 0x3A;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 92F1 BEQ $92FB
    if n & 0xFF == 0 { return u92fb(m, left - 33, a, x, y, n | c << 16 | f & V); }
    // 92F3 CPY #$3B
    let t = 0x3B;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 92F5 BEQ $92FB
    if n & 0xFF == 0 { return u92fb(m, left - 37, a, x, y, n | c << 16 | f & V); }
    // 92F7 CPY #$49
    let t = 0x49;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 92F9 BCC $9316
    if c == 0 { return u9316(m, left - 42, a, x, y, n | c << 16 | f & V); }
    return u92fb(m, left - 40, a, x, y, n | c << 16 | f & V);
}

/// RoomHistory_SaveKillCountUW@CompareCounts
pub(super) fn u92fb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x92FB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 92FB CMP $034E
    let t = m.w(0x34E);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 92FE BCS $9316
    if c != 0 { return u9316(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // 9300 LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // 9302 CLC
    c = 0;
    // 9303 ADC $0560,Y
    let t = m.w(y + 0x0560); left -= (y + 0x60 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9306 STA $0560,Y
    m.set_w(y + 0x0560, a);
    // 9309 CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 930B BCC $930F
    if c == 0 { return u930f(m, left - 25, a, x, y, n | c << 16 | v); }
    // 930D LDA #$02
    let t = 0x02;
    a = t; n = t;
    return u930f(m, left - 26, a, x, y, n | c << 16 | v);
}

pub(super) fn u930f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x930F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 930F CLC
    c = 0;
    // 9310 ROR A
    let t = a; let k = c; c = t & 1; let t = t >> 1 | k << 7; a = t; n = t;
    // 9311 ROR A
    let t = a; let k = c; c = t & 1; let t = t >> 1 | k << 7; a = t; n = t;
    // 9312 ROR A
    let t = a; let k = c; c = t & 1; let t = t >> 1 | k << 7; a = t; n = t;
    // 9313 JMP $931F
    return u931f(m, left - 11, a, x, y, n | c << 16 | f & V);
}

/// RoomHistory_SaveKillCountUW@StoreMax
pub(super) fn u9316(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x9316); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9316 LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // 9318 LDA #$0F
    let t = 0x0F;
    a = t; n = t;
    // 931A STA $0560,Y
    m.set_w(y + 0x0560, a);
    // 931D LDA #$C0
    let t = 0xC0;
    a = t; n = t;
    return u931f(m, left - 12, a, x, y, n | f & !NZ);
}

/// RoomHistory_SaveKillCountUW@CombineWithFlags
pub(super) fn u931f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x931F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 931F ORA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0x931F) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a |= t; n = a;
    // 9321 STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 5, a, x, y, n | f & !NZ, 0x9321) }
    // 9323 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 11, a, x, y, n | f & !NZ, 0x9323) }; return to(m, left - 17, a, x, y, n | f & !NZ, t);
}

/// Sample_SetBossRoarUW
pub(super) fn u9328(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9328); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9328 JSR $E6CE
    m.push(0x93); m.push(0x2A);
    return bank7::ue6ce(m, left - 6, a, x, y, f);
}

pub(super) fn u932b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 55 { return out(m, left, a, x, y, f, 0x932B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 932B LDY $6BBC
    let t = m.s(0x0BBC);
    y = t; n = t;
    // 932E LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 4, a, x, y, n | f & !NZ, 0x932E) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 9330 AND #$C0
    let t = 0xC0;
    a &= t; n = a;
    // 9332 CMP #$C0
    let t = 0xC0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9334 BEQ $934D
    if n & 0xFF == 0 { return u934d(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // 9336 LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // 9338 LDA $6A7E,Y
    let t = m.s(y + 0x0A7E); left -= (y + 0x7E >> 8) as i32;
    a = t; n = t;
    // 933B AND #$60
    let t = 0x60;
    a &= t; n = a;
    // 933D ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 933E ROL A
    let t = a; let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; a = t; n = t;
    // 933F ROL A
    let t = a; let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; a = t; n = t;
    // 9340 ROL A
    let t = a; let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; a = t; n = t;
    // 9341 TAX
    x = a; n = x;
    // 9342 LDA $9324,X
    let t = m.p(x + 0x15324); left -= (x + 0x24 >> 8) as i32;
    a = t; n = t;
    // 9345 BEQ $934D
    if n & 0xFF == 0 { return u934d(m, left - 41, a, x, y, n | c << 16 | f & V); }
    // 9347 ORA #$80
    let t = 0x80;
    a |= t; n = a;
    // 9349 STA $0601
    m.set_w(0x601, a);
    // 934C RTS
    let Some(t) = m.pull_return() else { return out(m, left - 46, a, x, y, n | c << 16 | f & V, 0x934C) }; return to(m, left - 52, a, x, y, n | c << 16 | f & V, t);
}

pub(super) fn u934d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x934D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 934D LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 934F JMP $6D80
    return to(m, left - 5, a, x, y, n | f & !NZ, 0x6D80);
}

/// Door_WriteFaceTileHorizontally
pub(super) fn u9400(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 51 { return out(m, left, a, x, y, f, 0x9400); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9400 LDY $09
    let t = m.w(0x09);
    y = t; n = t;
    // 9402 LDA $A5E3,Y
    let t = m.p(y + 0x165E3); left -= (y + 0xE3 >> 8) as i32;
    a = t; n = t;
    // 9405 CLC
    c = 0;
    // 9406 ADC $07
    let t = m.w(0x07);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9408 TAY
    y = a; n = y;
    // 9409 LDA $A5D5,Y
    let t = m.p(y + 0x165D5); left -= (y + 0xD5 >> 8) as i32;
    a = t; n = t;
    // 940C TAY
    y = a; n = y;
    // 940D LDA ($02),Y
    let p = m.pointer(0x02); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 20, a, x, y, n | c << 16 | v, 0x940D) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 940F STA $0302,X
    m.set_w(x + 0x0302, a);
    // 9412 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 9413 INC $07
    let i = 0x07; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9415 DEC $04
    let i = 0x04; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 9417 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 42, a, x, y, n | c << 16 | v, 0x9417) }; return to(m, left - 48, a, x, y, n | c << 16 | v, t);
}

/// Door_FindTypeByDirBit
pub(super) fn ua3f6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA3F6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3F6 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // A3F8 STA $01
    m.set_w(0x01, a);
    // A3FA LDA #$03
    let t = 0x03;
    a = t; n = t;
    // A3FC STA $03
    m.set_w(0x03, a);
    return ua3fe(m, left - 10, a, x, y, n | f & !NZ);
}

/// Door_FindTypeByDirBit@LoopDoorBit
pub(super) fn ua3fe(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xA3FE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3FE LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // A400 LDA $687E,Y
    let t = m.s(y + 0x087E); left -= (y + 0x7E >> 8) as i32;
    a = t; n = t;
    // A403 LDY $03
    let t = m.w(0x03);
    y = t; n = t;
    // A405 CPY #$02
    let t = 0x02;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // A407 BCC $A40E
    if c == 0 { return ua40e(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // A409 LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // A40B LDA $68FE,Y
    let t = m.s(y + 0x08FE); left -= (y + 0xFE >> 8) as i32;
    a = t; n = t;
    return ua40e(m, left - 21, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua40e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0xA40E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A40E STA $00
    m.set_w(0x00, a);
    // A410 LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // A412 AND #$01
    let t = 0x01;
    a &= t; n = a;
    // A414 BNE $A41C
    if n & 0xFF != 0 { return ua41c(m, left - 11, a, x, y, n | f & !NZ); }
    // A416 LSR $00
    let i = 0x00; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    // A418 LSR $00
    let i = 0x00; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    // A41A LSR $00
    let i = 0x00; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    return ua41c(m, left - 25, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua41c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0xA41C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A41C LSR $00
    let i = 0x00; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    // A41E LSR $00
    let i = 0x00; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    // A420 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // A422 BIT $01
    let t = m.w(0x01);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // A424 BNE $A42F
    if n & 0xFF != 0 { return ua42f(m, left - 19, a, x, y, n | c << 16 | v); }
    // A426 ASL $01
    let i = 0x01; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    // A428 DEC $03
    let i = 0x03; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A42A BPL $A3FE
    if n & N == 0 { return ua3fe(m, left - 32, a, x, y, n | c << 16 | v); }
    // A42C LDA #$08
    let t = 0x08;
    a = t; n = t;
    // A42E RTS
    let Some(t) = m.pull_return() else { return out(m, left - 32, a, x, y, n | c << 16 | v, 0xA42E) }; return to(m, left - 38, a, x, y, n | c << 16 | v, t);
}

/// Door_FindTypeByDirBit@Found
pub(super) fn ua42f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA42F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A42F LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // A431 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // A433 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0xA433) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// RoomLayout_FillWalls_EndTopWallColumn
pub(super) fn ua434(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA434); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A434 LDA #$13
    let t = 0x13;
    a = t; n = t;
    // A436 STA $06
    m.set_w(0x06, a);
    // A438 LDX #$19
    let t = 0x19;
    x = t; n = t;
    // A43A BNE $A484
    if n & 0xFF != 0 { return ua484(m, left - 10, a, x, y, n | f & !NZ); }
    return ua43c(m, left - 9, a, x, y, n | f & !NZ);
}

/// RoomLayout_FillWalls_DecBottomPtr
pub(super) fn ua43c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA43C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A43C JSR $7298
    m.push(0xA4); m.push(0x3E);
    return to(m, left - 6, a, x, y, f, 0x7298);
}

pub(super) fn ua43f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA43F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A43F JMP $A48E
    return ua48e(m, left - 3, a, x, y, f);
}

/// RoomLayout_FillWalls
pub(super) fn ua442(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 37 { return out(m, left, a, x, y, f, 0xA442); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A442 LDA #$A0
    let t = 0xA0;
    a = t; n = t;
    // A444 STA $00
    m.set_w(0x00, a);
    // A446 LDA #$9F
    let t = 0x9F;
    a = t; n = t;
    // A448 STA $01
    m.set_w(0x01, a);
    // A44A LDA #$47
    let t = 0x47;
    a = t; n = t;
    // A44C STA $02
    m.set_w(0x02, a);
    // A44E LDA #$65
    let t = 0x65;
    a = t; n = t;
    // A450 STA $03
    m.set_w(0x03, a);
    // A452 LDA #$5A
    let t = 0x5A;
    a = t; n = t;
    // A454 STA $04
    m.set_w(0x04, a);
    // A456 LDA #$65
    let t = 0x65;
    a = t; n = t;
    // A458 STA $05
    m.set_w(0x05, a);
    // A45A LDA #$0A
    let t = 0x0A;
    a = t; n = t;
    // A45C STA $06
    m.set_w(0x06, a);
    // A45E LDY #$00
    let t = 0x00;
    y = t; n = t;
    return ua460(m, left - 37, a, x, y, n | f & !NZ);
}

/// RoomLayout_FillWalls_LoopTile
pub(super) fn ua460(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 36 { return out(m, left, a, x, y, f, 0xA460); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A460 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA460) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A462 BEQ $A434
    if n & 0xFF == 0 { return ua434(m, left - 8, a, x, y, n | f & !NZ); }
    // A464 STA ($02),Y
    if !m.write_at(m.pointer(0x02) + y & 0xFFFF, a) { return out(m, left - 7, a, x, y, n | f & !NZ, 0xA464) }
    // A466 STA ($04),Y
    if !m.write_at(m.pointer(0x04) + y & 0xFFFF, a) { return out(m, left - 13, a, x, y, n | f & !NZ, 0xA466) }
    // A468 CMP #$DE
    let t = 0xDE;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A46A BEQ $A474
    if n & 0xFF == 0 { return ua474(m, left - 24, a, x, y, n | c << 16 | f & V); }
    // A46C CMP #$E2
    let t = 0xE2;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A46E BCS $A474
    if c != 0 { return ua474(m, left - 28, a, x, y, n | c << 16 | f & V); }
    // A470 ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A472 STA ($04),Y
    if !m.write_at(m.pointer(0x04) + y & 0xFFFF, a) { return out(m, left - 29, a, x, y, n | c << 16 | v, 0xA472) }
    return ua474(m, left - 35, a, x, y, n | c << 16 | v);
}

pub(super) fn ua474(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xA474); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A474 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // A476 LDX #$01
    let t = 0x01;
    x = t; n = t;
    // A478 DEC $06
    let i = 0x06; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A47A BNE $A484
    if n & 0xFF != 0 { return ua484(m, left - 12, a, x, y, n | f & !NZ); }
    // A47C LDA #$0A
    let t = 0x0A;
    a = t; n = t;
    // A47E STA $06
    m.set_w(0x06, a);
    // A480 LDA #$0D
    let t = 0x0D;
    a = t; n = t;
    // A482 LDX #$1F
    let t = 0x1F;
    x = t; n = t;
    return ua484(m, left - 20, a, x, y, n | f & !NZ);
}

/// RoomLayout_FillWalls_MovePtrs
pub(super) fn ua484(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA484); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A484 JSR $7282
    m.push(0xA4); m.push(0x86);
    return to(m, left - 6, a, x, y, f, 0x7282);
}

pub(super) fn ua487(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA487); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A487 TXA
    a = x; n = a;
    // A488 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // A489 BEQ $A43C
    if n & 0xFF == 0 { return ua43c(m, left - 7, a, x, y, n | f & !NZ); }
    // A48B JSR $728E
    m.push(0xA4); m.push(0x8D);
    return to(m, left - 12, a, x, y, n | f & !NZ, 0x728E);
}

/// RoomLayout_FillWalls_NextTile
pub(super) fn ua48e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA48E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A48E JSR $7274
    m.push(0xA4); m.push(0x90);
    return to(m, left - 6, a, x, y, f, 0x7274);
}

pub(super) fn ua491(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xA491); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A491 CMP #$EE
    let t = 0xEE;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A493 BNE $A460
    if n & 0xFF != 0 { return ua460(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A495 LDA #$30
    let t = 0x30;
    a = t; n = t;
    // A497 STA $02
    m.set_w(0x02, a);
    // A499 LDA #$65
    let t = 0x65;
    a = t; n = t;
    // A49B STA $03
    m.set_w(0x03, a);
    // A49D LDA #$EF
    let t = 0xEF;
    a = t; n = t;
    // A49F STA $04
    m.set_w(0x04, a);
    // A4A1 LDA #$67
    let t = 0x67;
    a = t; n = t;
    // A4A3 STA $05
    m.set_w(0x05, a);
    return ua4a5(m, left - 24, a, x, y, n | c << 16 | f & V);
}

/// RoomLayout_FillWalls_NextTile@LoopRotate
pub(super) fn ua4a5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 32 { return out(m, left, a, x, y, f, 0xA4A5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4A5 LDA ($02),Y
    let p = m.pointer(0x02); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA4A5) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A4A7 STA ($04),Y
    if !m.write_at(m.pointer(0x04) + y & 0xFFFF, a) { return out(m, left - 5, a, x, y, n | f & !NZ, 0xA4A7) }
    // A4A9 CMP #$DD
    let t = 0xDD;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A4AB BEQ $A4CF
    if n & 0xFF == 0 { return ua4cf(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // A4AD CMP #$E0
    let t = 0xE0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A4AF BCS $A4BE
    if c != 0 { return ua4be(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // A4B1 CMP #$DC
    let t = 0xDC;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A4B3 BCS $A4B9
    if c != 0 { return ua4b9(m, left - 24, a, x, y, n | c << 16 | f & V); }
    // A4B5 ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A4B7 STA ($04),Y
    if !m.write_at(m.pointer(0x04) + y & 0xFFFF, a) { return out(m, left - 25, a, x, y, n | c << 16 | v, 0xA4B7) }
    return ua4b9(m, left - 31, a, x, y, n | c << 16 | v);
}

pub(super) fn ua4b9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xA4B9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4B9 CLC
    c = 0;
    // A4BA ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return ua4bc(m, left - 4, a, x, y, n | c << 16 | v);
}

/// RoomLayout_FillWalls_NextTile@SetRotatedTile
pub(super) fn ua4bc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA4BC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4BC STA ($04),Y
    if !m.write_at(m.pointer(0x04) + y & 0xFFFF, a) { return out(m, left, a, x, y, f, 0xA4BC) }
    return ua4be(m, left - 6, a, x, y, f);
}

/// RoomLayout_FillWalls_NextTile@NextLoopRotate
pub(super) fn ua4be(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA4BE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4BE JSR $7298
    m.push(0xA4); m.push(0xC0);
    return to(m, left - 6, a, x, y, f, 0x7298);
}

pub(super) fn ua4c1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA4C1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4C1 JSR $7280
    m.push(0xA4); m.push(0xC3);
    return to(m, left - 6, a, x, y, f, 0x7280);
}

pub(super) fn ua4c4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xA4C4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4C4 CMP #$90
    let t = 0x90;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A4C6 BNE $A4A5
    if n & 0xFF != 0 { return ua4a5(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A4C8 LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // A4CA CMP #$66
    let t = 0x66;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A4CC BNE $A4A5
    if n & 0xFF != 0 { return ua4a5(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // A4CE RTS
    let Some(t) = m.pull_return() else { return out(m, left - 11, a, x, y, n | c << 16 | f & V, 0xA4CE) }; return to(m, left - 17, a, x, y, n | c << 16 | f & V, t);
}

/// RoomLayout_FillWalls_NextTile@UseTopEdgeLine
pub(super) fn ua4cf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA4CF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4CF LDA #$DC
    let t = 0xDC;
    a = t; n = t;
    // A4D1 BNE $A4BC
    if n & 0xFF != 0 { return ua4bc(m, left - 5, a, x, y, n | f & !NZ); }
    // A4D3 ORA ($02,X)
    let Some(t) = m.read_at(m.pointer(x + 0x02 & 0xFF)) else { return out(m, left - 4, a, x, y, n | f & !NZ, 0xA4D3) };
    a |= t; n = a;
    return out(m, left - 10, a, x, y, n | f & !NZ, 0xA4D5);
}

/// Door_LayOut
pub(super) fn ua4f6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xA4F6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4F6 LDX #$03
    let t = 0x03;
    x = t; n = t;
    return ua4f8(m, left - 2, a, x, y, n | f & !NZ);
}

/// Door_LayOut_LoopDoors
pub(super) fn ua4f8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xA4F8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4F8 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // A4FA STA $06
    m.set_w(0x06, a);
    return ua4fc(m, left - 5, a, x, y, n | f & !NZ);
}

/// Door_LayOut_LoopHalves
pub(super) fn ua4fc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xA4FC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4FC TXA
    a = x; n = a;
    // A4FD PHA
    m.push(a);
    // A4FE STA $0B
    m.set_w(0x0B, a);
    // A500 LDA $A4D3,X
    let t = m.p(x + 0x164D3); left -= (x + 0xD3 >> 8) as i32;
    a = t; n = t;
    // A503 STA $02
    m.set_w(0x02, a);
    // A505 JSR $A3F6
    m.push(0xA5); m.push(0x07);
    return ua3f6(m, left - 21, a, x, y, n | f & !NZ);
}

pub(super) fn ua508(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xA508); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A508 CMP #$05
    let t = 0x05;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A50A BCS $A528
    if c != 0 { return ua528(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A50C CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A50E BNE $A518
    if n & 0xFF != 0 { return ua518(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // A510 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // A512 BNE $A528
    if n & 0xFF != 0 { return ua528(m, left - 13, a, x, y, n | c << 16 | f & V); }
    return ua514(m, left - 12, a, x, y, n | c << 16 | f & V);
}

/// Door_LayOut_LoopHalves@UseHoleFace
pub(super) fn ua514(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xA514); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A514 LDA #$09
    let t = 0x09;
    a = t; n = t;
    // A516 BNE $A547
    if n & 0xFF != 0 { return ua547(m, left - 5, a, x, y, n | f & !NZ); }
    return ua518(m, left - 4, a, x, y, n | f & !NZ);
}

/// Door_LayOut_LoopHalves@ClearFromOpenedMask
pub(super) fn ua518(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xA518); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A518 PHA
    m.push(a);
    // A519 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // A51B EOR #$FF
    let t = 0xFF;
    a ^= t; n = a;
    // A51D AND $EE
    let t = m.w(0xEE);
    a &= t; n = a;
    // A51F STA $EE
    m.set_w(0xEE, a);
    // A521 PLA
    a = m.pull(); n = a;
    // A522 CMP #$01
    let t = 0x01;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A524 BCS $A528
    if c != 0 { return ua528(m, left - 23, a, x, y, n | c << 16 | f & V); }
    // A526 LDA #$04
    let t = 0x04;
    a = t; n = t;
    return ua528(m, left - 24, a, x, y, n | c << 16 | f & V);
}

/// Door_LayOut_LoopHalves@HaveClosedFace
pub(super) fn ua528(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 46 { return out(m, left, a, x, y, f, 0xA528); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A528 PHA
    m.push(a);
    // A529 LDA $EE
    let t = m.w(0xEE);
    a = t; n = t;
    // A52B AND $02
    let t = m.w(0x02);
    a &= t; n = a;
    // A52D TAX
    x = a; n = x;
    // A52E PLA
    a = m.pull(); n = a;
    // A52F CPX $02
    let t = m.w(0x02);
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A531 BNE $A547
    if n & 0xFF != 0 { return ua547(m, left - 21, a, x, y, n | c << 16 | f & V); }
    // A533 TAY
    y = a; n = y;
    // A534 PLA
    a = m.pull(); n = a;
    // A535 PHA
    m.push(a);
    // A536 TAX
    x = a; n = x;
    // A537 TYA
    a = y; n = a;
    // A538 CMP #$07
    let t = 0x07;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A53A BEQ $A545
    if n & 0xFF == 0 { return ua545(m, left - 38, a, x, y, n | c << 16 | f & V); }
    // A53C PHA
    m.push(a);
    // A53D JSR $8A97
    m.push(0xA5); m.push(0x3F);
    return u8a97(m, left - 46, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua540(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xA540); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A540 PLA
    a = m.pull(); n = a;
    // A541 CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A543 BEQ $A514
    if n & 0xFF == 0 { return ua514(m, left - 9, a, x, y, n | c << 16 | f & V); }
    return ua545(m, left - 8, a, x, y, n | c << 16 | f & V);
}

/// Door_LayOut_LoopHalves@UseOpenFace
pub(super) fn ua545(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xA545); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A545 LDA #$04
    let t = 0x04;
    a = t; n = t;
    return ua547(m, left - 2, a, x, y, n | f & !NZ);
}

/// Door_LayOut_LoopHalves@HaveFace
pub(super) fn ua547(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xA547); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A547 LDX $06
    let t = m.w(0x06);
    x = t; n = t;
    // A549 BEQ $A555
    if n & 0xFF == 0 { return ua555(m, left - 6, a, x, y, n | f & !NZ); }
    // A54B LDX $0B
    let t = m.w(0x0B);
    x = t; n = t;
    // A54D PHA
    m.push(a);
    // A54E JSR $A3F6
    m.push(0xA5); m.push(0x50);
    return ua3f6(m, left - 17, a, x, y, n | f & !NZ);
}

pub(super) fn ua551(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA551); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A551 JSR $B641
    m.push(0xA5); m.push(0x53);
    return ub641(m, left - 6, a, x, y, f);
}

pub(super) fn ua554(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xA554); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A554 PLA
    a = m.pull(); n = a;
    return ua555(m, left - 4, a, x, y, n | f & !NZ);
}

pub(super) fn ua555(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA555); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A555 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A557 BCC $A5A5
    if c == 0 { return ua5a5(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A559 SEC
    c = 1;
    // A55A SBC #$03
    let t = 0x03;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A55C TAY
    y = a; n = y;
    // A55D CPY #$03
    let t = 0x03;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // A55F BCC $A562
    if c == 0 { return ua562(m, left - 15, a, x, y, n | c << 16 | v); }
    // A561 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    return ua562(m, left - 16, a, x, y, n | c << 16 | v);
}

pub(super) fn ua562(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xA562); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A562 PLA
    a = m.pull(); n = a;
    // A563 PHA
    m.push(a);
    // A564 JSR $A5B4
    m.push(0xA5); m.push(0x66);
    return ua5b4(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn ua567(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA567); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A567 LDA $06
    let t = m.w(0x06);
    a = t; n = t;
    // A569 BNE $A576
    if n & 0xFF != 0 { return ua576(m, left - 6, a, x, y, n | f & !NZ); }
    // A56B LDA $A4EA,X
    let t = m.p(x + 0x164EA); left -= (x + 0xEA >> 8) as i32;
    a = t; n = t;
    // A56E JSR $7276
    m.push(0xA5); m.push(0x70);
    return to(m, left - 15, a, x, y, n | f & !NZ, 0x7276);
}

pub(super) fn ua571(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA571); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A571 LDA #$06
    let t = 0x06;
    a = t; n = t;
    // A573 JSR $7282
    m.push(0xA5); m.push(0x75);
    return to(m, left - 8, a, x, y, n | f & !NZ, 0x7282);
}

pub(super) fn ua576(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA576); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A576 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // A578 LDA $A4EE,X
    let t = m.p(x + 0x164EE); left -= (x + 0xEE >> 8) as i32;
    a = t; n = t;
    // A57B STA $05
    m.set_w(0x05, a);
    return ua57d(m, left - 9, a, x, y, n | f & !NZ);
}

/// Door_LayOut_LoopHalves@LoopColumn
pub(super) fn ua57d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA57D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A57D PLA
    a = m.pull(); n = a;
    // A57E PHA
    m.push(a);
    // A57F TAX
    x = a; n = x;
    // A580 LDA $A4F2,X
    let t = m.p(x + 0x164F2); left -= (x + 0xF2 >> 8) as i32;
    a = t; n = t;
    // A583 TAX
    x = a; n = x;
    return ua584(m, left - 15, a, x, y, n | f & !NZ);
}

/// Door_LayOut_LoopHalves@LoopRowTile
pub(super) fn ua584(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xA584); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A584 LDA ($02),Y
    let p = m.pointer(0x02); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA584) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A586 STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 5, a, x, y, n | f & !NZ, 0xA586) }
    // A588 JSR $7280
    m.push(0xA5); m.push(0x8A);
    return to(m, left - 17, a, x, y, n | f & !NZ, 0x7280);
}

pub(super) fn ua58b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA58B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A58B LDA $A4E7,X
    let t = m.p(x + 0x164E7); left -= (x + 0xE7 >> 8) as i32;
    a = t; n = t;
    // A58E JSR $7276
    m.push(0xA5); m.push(0x90);
    return to(m, left - 10, a, x, y, n | f & !NZ, 0x7276);
}

pub(super) fn ua591(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xA591); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A591 CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A593 BNE $A59E
    if n & 0xFF != 0 { return ua59e(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A595 PLA
    a = m.pull(); n = a;
    // A596 PHA
    m.push(a);
    // A597 CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A599 BCS $A59E
    if c != 0 { return ua59e(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // A59B JSR $7274
    m.push(0xA5); m.push(0x9D);
    return to(m, left - 21, a, x, y, n | c << 16 | f & V, 0x7274);
}

pub(super) fn ua59e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA59E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A59E DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // A59F BPL $A584
    if n & N == 0 { return ua584(m, left - 5, a, x, y, n | f & !NZ); }
    // A5A1 DEC $05
    let i = 0x05; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A5A3 BNE $A57D
    if n & 0xFF != 0 { return ua57d(m, left - 12, a, x, y, n | f & !NZ); }
    return ua5a5(m, left - 11, a, x, y, n | f & !NZ);
}

/// Door_LayOut_LoopHalves@NextLoopDoorHalf
pub(super) fn ua5a5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA5A5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5A5 PLA
    a = m.pull(); n = a;
    // A5A6 TAX
    x = a; n = x;
    // A5A7 DEC $06
    let i = 0x06; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A5A9 BMI $A5AE
    if n & N != 0 { return ua5ae(m, left - 14, a, x, y, n | f & !NZ); }
    // A5AB JMP $A4FC
    return ua4fc(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn ua5ae(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xA5AE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5AE DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // A5AF BMI $A5D4
    if n & N != 0 { return ua5d4(m, left - 5, a, x, y, n | f & !NZ); }
    // A5B1 JMP $A4F8
    return ua4f8(m, left - 7, a, x, y, n | f & !NZ);
}

/// Door_FetchFaceTilesAndPlayAreaAddrs
pub(super) fn ua5b4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0xA5B4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5B4 TAX
    x = a; n = x;
    // A5B5 LDA $A4D7,X
    let t = m.p(x + 0x164D7); left -= (x + 0xD7 >> 8) as i32;
    a = t; n = t;
    // A5B8 STA $02
    m.set_w(0x02, a);
    // A5BA LDA $A4DB,X
    let t = m.p(x + 0x164DB); left -= (x + 0xDB >> 8) as i32;
    a = t; n = t;
    // A5BD STA $03
    m.set_w(0x03, a);
    // A5BF LDA $A4DF,X
    let t = m.p(x + 0x164DF); left -= (x + 0xDF >> 8) as i32;
    a = t; n = t;
    // A5C2 STA $00
    m.set_w(0x00, a);
    // A5C4 LDA $A4E3,X
    let t = m.p(x + 0x164E3); left -= (x + 0xE3 >> 8) as i32;
    a = t; n = t;
    // A5C7 STA $01
    m.set_w(0x01, a);
    return ua5c9(m, left - 30, a, x, y, n | f & !NZ);
}

pub(super) fn ua5c9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA5C9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5C9 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A5CA BEQ $A5D4
    if n & 0xFF == 0 { return ua5d4(m, left - 5, a, x, y, n | f & !NZ); }
    // A5CC LDA #$0C
    let t = 0x0C;
    a = t; n = t;
    // A5CE JSR $7282
    m.push(0xA5); m.push(0xD0);
    return to(m, left - 12, a, x, y, n | f & !NZ, 0x7282);
}

pub(super) fn ua5d1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA5D1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5D1 JMP $A5C9
    return ua5c9(m, left - 3, a, x, y, f);
}

/// Door_Return
pub(super) fn ua5d4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA5D4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5D4 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xA5D4) }; return to(m, left - 6, a, x, y, f, t);
}

/// Door_Update
pub(super) fn ua5f3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0xA5F3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5F3 LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // A5F5 CMP #$12
    let t = 0x12;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A5F7 BEQ $A5D4
    if n & 0xFF == 0 { return ua5d4(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // A5F9 LDA $27
    let t = m.w(0x27);
    a = t; n = t;
    // A5FB BNE $A5D4
    if n & 0xFF != 0 { return ua5d4(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // A5FD LDA $54
    let t = m.w(0x54);
    a = t; n = t;
    // A5FF BEQ $A5D4
    if n & 0xFF == 0 { return ua5d4(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // A601 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // A603 LDY #$01
    let t = 0x01;
    y = t; n = t;
    // A605 STY $02
    m.set_w(0x02, y);
    // A607 BIT $02
    let t = m.w(0x02);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // A609 BEQ $A60C
    if n & 0xFF == 0 { return ua60c(m, left - 30, a, x, y, n | c << 16 | v); }
    // A60B LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    return ua60c(m, left - 31, a, x, y, n | c << 16 | v);
}

pub(super) fn ua60c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xA60C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A60C CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A60E BNE $A614
    if n & 0xFF != 0 { return ua614(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A610 LDY #$30
    let t = 0x30;
    y = t; n = t;
    // A612 STY $28
    m.set_w(0x28, y);
    return ua614(m, left - 9, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua614(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xA614); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A614 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // A616 SEC
    c = 1;
    // A617 SBC #$01
    let t = 0x01;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A619 AND #$02
    let t = 0x02;
    a &= t; n = a;
    // A61B STA $08
    m.set_w(0x08, a);
    // A61D LDA $54
    let t = m.w(0x54);
    a = t; n = t;
    // A61F CMP #$05
    let t = 0x05;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A621 BCS $A631
    if c != 0 { return ua631(m, left - 19, a, x, y, n | c << 16 | v); }
    // A623 LDA $55
    let t = m.w(0x55);
    a = t; n = t;
    // A625 STA $02
    m.set_w(0x02, a);
    // A627 JSR $A3F6
    m.push(0xA6); m.push(0x29);
    return ua3f6(m, left - 30, a, x, y, n | c << 16 | v);
}

pub(super) fn ua62a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xA62A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A62A CMP #$07
    let t = 0x07;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A62C BEQ $A631
    if n & 0xFF == 0 { return ua631(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A62E JMP $A682
    return ua682(m, left - 7, a, x, y, n | c << 16 | f & V);
}

/// Door_Update@WriteTiles
pub(super) fn ua631(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA631); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A631 JSR $A6B1
    m.push(0xA6); m.push(0x33);
    return ua6b1(m, left - 6, a, x, y, f);
}

/// Door_Update@LoopTransferRec
pub(super) fn ua634(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 36 { return out(m, left, a, x, y, f, 0xA634); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A634 LDA $06
    let t = m.w(0x06);
    a = t; n = t;
    // A636 STA $04
    m.set_w(0x04, a);
    // A638 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // A63A STA $0302,X
    m.set_w(x + 0x0302, a);
    // A63D INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // A63E LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // A640 STA $0302,X
    m.set_w(x + 0x0302, a);
    // A643 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // A644 LDA $06
    let t = m.w(0x06);
    a = t; n = t;
    // A646 STA $0302,X
    m.set_w(x + 0x0302, a);
    // A649 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    return ua64a(m, left - 36, a, x, y, n | f & !NZ);
}

pub(super) fn ua64a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA64A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A64A JSR $9400
    m.push(0xA6); m.push(0x4C);
    return u9400(m, left - 6, a, x, y, f);
}

pub(super) fn ua64d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 53 { return out(m, left, a, x, y, f, 0xA64D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A64D BNE $A64A
    if n & 0xFF != 0 { return ua64a(m, left - 3, a, x, y, f); }
    // A64F LDA #$20
    let t = 0x20;
    a = t; n = t;
    // A651 ORA $01
    let t = m.w(0x01);
    a |= t; n = a;
    // A653 STA $01
    m.set_w(0x01, a);
    // A655 DEC $05
    let i = 0x05; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A657 BNE $A634
    if n & 0xFF != 0 { return ua634(m, left - 18, a, x, y, n | f & !NZ); }
    // A659 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // A65B STA $0302,X
    m.set_w(x + 0x0302, a);
    // A65E TXA
    a = x; n = a;
    // A65F STA $0301
    m.set_w(0x301, a);
    // A662 INC $54
    let i = 0x54; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A664 LDA $54
    let t = m.w(0x54);
    a = t; n = t;
    // A666 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // A668 BEQ $A66F
    if n & 0xFF == 0 { return ua66f(m, left - 43, a, x, y, n | f & !NZ); }
    // A66A LDA #$08
    let t = 0x08;
    a = t; n = t;
    // A66C STA $27
    m.set_w(0x27, a);
    // A66E RTS
    let Some(t) = m.pull_return() else { return out(m, left - 47, a, x, y, n | f & !NZ, 0xA66E) }; return to(m, left - 53, a, x, y, n | f & !NZ, t);
}

pub(super) fn ua66f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA66F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A66F LDA $54
    let t = m.w(0x54);
    a = t; n = t;
    // A671 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A673 BNE $A689
    if n & 0xFF != 0 { return ua689(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // A675 LDX $09
    let t = m.w(0x09);
    x = t; n = t;
    // A677 JSR $8AA0
    m.push(0xA6); m.push(0x79);
    return u8aa0(m, left - 16, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua67a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA67A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A67A LDA $55
    let t = m.w(0x55);
    a = t; n = t;
    // A67C EOR #$0F
    let t = 0x0F;
    a ^= t; n = a;
    // A67E AND $EE
    let t = m.w(0xEE);
    a &= t; n = a;
    return ua680(m, left - 8, a, x, y, n | f & !NZ);
}

/// Door_Update_SetOpenedMaskAndFinish
pub(super) fn ua680(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA680); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A680 STA $EE
    m.set_w(0xEE, a);
    return ua682(m, left - 3, a, x, y, f);
}

/// Door_Update_ResetCmdAndLayOut
pub(super) fn ua682(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA682); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A682 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A684 STA $54
    m.set_w(0x54, a);
    // A686 JMP $A4F6
    return ua4f6(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ua689(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA689); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A689 LDA $55
    let t = m.w(0x55);
    a = t; n = t;
    // A68B STA $02
    m.set_w(0x02, a);
    // A68D JSR $A3F6
    m.push(0xA6); m.push(0x8F);
    return ua3f6(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn ua690(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xA690); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A690 CMP #$07
    let t = 0x07;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A692 BEQ $A6AA
    if n & 0xFF == 0 { return ua6aa(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A694 LDX $09
    let t = m.w(0x09);
    x = t; n = t;
    // A696 JSR $8A97
    m.push(0xA6); m.push(0x98);
    return u8a97(m, left - 13, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua699(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0xA699); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A699 TYA
    a = y; n = a;
    // A69A CLC
    c = 0;
    // A69B ADC $A5EF,X
    let t = m.p(x + 0x165EF); left -= (x + 0xEF >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A69E TAY
    y = a; n = y;
    // A69F TXA
    a = x; n = a;
    // A6A0 EOR #$01
    let t = 0x01;
    a ^= t; n = a;
    // A6A2 TAX
    x = a; n = x;
    // A6A3 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 16, a, x, y, n | c << 16 | v, 0xA6A3) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A6A5 ORA $E6BE,X
    let t = m.p(x + 0x1E6BE); left -= (x + 0xBE >> 8) as i32;
    a |= t; n = a;
    // A6A8 STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 25, a, x, y, n | c << 16 | v, 0xA6A8) }
    return ua6aa(m, left - 31, a, x, y, n | c << 16 | v);
}

/// Door_Update_ResetCmdAndLayOut@AddToOpenedMask
pub(super) fn ua6aa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xA6AA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6AA LDA $55
    let t = m.w(0x55);
    a = t; n = t;
    // A6AC ORA $EE
    let t = m.w(0xEE);
    a |= t; n = a;
    // A6AE JMP $A680
    return ua680(m, left - 9, a, x, y, n | f & !NZ);
}

/// Door_PrepareTransferRecords
pub(super) fn ua6b1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA6B1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6B1 LDA $55
    let t = m.w(0x55);
    a = t; n = t;
    // A6B3 STA $02
    m.set_w(0x02, a);
    // A6B5 JSR $A3F6
    m.push(0xA6); m.push(0xB7);
    return ua3f6(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn ua6b8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xA6B8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6B8 CMP #$05
    let t = 0x05;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A6BA BCC $A6C3
    if c == 0 { return ua6c3(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A6BC PHA
    m.push(a);
    // A6BD LDA #$04
    let t = 0x04;
    a = t; n = t;
    // A6BF JSR $6D7C
    m.push(0xA6); m.push(0xC1);
    return to(m, left - 15, a, x, y, n | c << 16 | f & V, 0x6D7C);
}

pub(super) fn ua6c2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xA6C2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6C2 PLA
    a = m.pull(); n = a;
    return ua6c3(m, left - 4, a, x, y, n | f & !NZ);
}

pub(super) fn ua6c3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA6C3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6C3 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A6C5 BNE $A6C9
    if n & 0xFF != 0 { return ua6c9(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A6C7 LDA #$08
    let t = 0x08;
    a = t; n = t;
    return ua6c9(m, left - 6, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua6c9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA6C9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6C9 CMP #$01
    let t = 0x01;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A6CB BNE $A6CF
    if n & 0xFF != 0 { return ua6cf(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A6CD LDA #$04
    let t = 0x04;
    a = t; n = t;
    return ua6cf(m, left - 6, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua6cf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xA6CF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6CF SEC
    c = 1;
    // A6D0 SBC #$03
    let t = 0x03;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A6D2 TAY
    y = a; n = y;
    // A6D3 LDA $08
    let t = m.w(0x08);
    a = t; n = t;
    // A6D5 BEQ $A6DD
    if n & 0xFF == 0 { return ua6dd(m, left - 12, a, x, y, n | c << 16 | v); }
    // A6D7 CPY #$05
    let t = 0x05;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // A6D9 BEQ $A6E2
    if n & 0xFF == 0 { return ua6e2(m, left - 16, a, x, y, n | c << 16 | v); }
    // A6DB LDY #$01
    let t = 0x01;
    y = t; n = t;
    return ua6dd(m, left - 17, a, x, y, n | c << 16 | v);
}

pub(super) fn ua6dd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA6DD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6DD CPY #$03
    let t = 0x03;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // A6DF BCC $A6E2
    if c == 0 { return ua6e2(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A6E1 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    return ua6e2(m, left - 6, a, x, y, n | c << 16 | f & V);
}

/// Door_PrepareTransferRecords@MakeForwardIndex
pub(super) fn ua6e2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xA6E2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6E2 LDA #$03
    let t = 0x03;
    a = t; n = t;
    // A6E4 SEC
    c = 1;
    // A6E5 SBC $03
    let t = m.w(0x03);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A6E7 JSR $A5B4
    m.push(0xA6); m.push(0xE9);
    return ua5b4(m, left - 13, a, x, y, n | c << 16 | v);
}

pub(super) fn ua6ea(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 42 { return out(m, left, a, x, y, f, 0xA6EA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6EA LDA $A5E7,X
    let t = m.p(x + 0x165E7); left -= (x + 0xE7 >> 8) as i32;
    a = t; n = t;
    // A6ED STA $00
    m.set_w(0x00, a);
    // A6EF LDA $A5EB,X
    let t = m.p(x + 0x165EB); left -= (x + 0xEB >> 8) as i32;
    a = t; n = t;
    // A6F2 STA $01
    m.set_w(0x01, a);
    // A6F4 STX $09
    m.set_w(0x09, x);
    // A6F6 LDX $0301
    let t = m.w(0x301);
    x = t; n = t;
    // A6F9 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A6FB STA $07
    m.set_w(0x07, a);
    // A6FD LDA #$02
    let t = 0x02;
    a = t; n = t;
    // A6FF STA $06
    m.set_w(0x06, a);
    // A701 STA $05
    m.set_w(0x05, a);
    // A703 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 34, a, x, y, n | f & !NZ, 0xA703) }; return to(m, left - 40, a, x, y, n | f & !NZ, t);
}

/// RoomLayout_LayOutUWFloor
pub(super) fn ua720(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA720); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A720 JSR $E85A
    m.push(0xA7); m.push(0x22);
    return bank7::ue85a(m, left - 6, a, x, y, f);
}

pub(super) fn ua723(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xA723); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A723 PHA
    m.push(a);
    // A724 LDA #$DE
    let t = 0xDE;
    a = t; n = t;
    // A726 STA $02
    m.set_w(0x02, a);
    // A728 LDA #$A0
    let t = 0xA0;
    a = t; n = t;
    // A72A STA $03
    m.set_w(0x03, a);
    // A72C PLA
    a = m.pull(); n = a;
    // A72D ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A72E ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A72F STA $00
    m.set_w(0x00, a);
    // A731 JSR $7282
    m.push(0xA7); m.push(0x33);
    return to(m, left - 30, a, x, y, n | c << 16 | f & V, 0x7282);
}

pub(super) fn ua734(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xA734); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A734 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // A736 JSR $7282
    m.push(0xA7); m.push(0x38);
    return to(m, left - 9, a, x, y, n | f & !NZ, 0x7282);
}

pub(super) fn ua739(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xA739); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A739 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // A73B JSR $7282
    m.push(0xA7); m.push(0x3D);
    return to(m, left - 9, a, x, y, n | f & !NZ, 0x7282);
}

pub(super) fn ua73e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xA73E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A73E LDA #$8C
    let t = 0x8C;
    a = t; n = t;
    // A740 STA $00
    m.set_w(0x00, a);
    // A742 LDA #$65
    let t = 0x65;
    a = t; n = t;
    // A744 STA $01
    m.set_w(0x01, a);
    // A746 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // A748 STY $06
    m.set_w(0x06, y);
    return ua74a(m, left - 15, a, x, y, n | f & !NZ);
}

/// RoomLayout_LayOutUWFloor@LoopColumnUW
pub(super) fn ua74a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 47 { return out(m, left, a, x, y, f, 0xA74A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A74A LDY $06
    let t = m.w(0x06);
    y = t; n = t;
    // A74C LDA ($02),Y
    let p = m.pointer(0x02); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 3, a, x, y, n | f & !NZ, 0xA74C) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A74E AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // A750 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A751 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A752 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A753 TAX
    x = a; n = x;
    // A754 LDA $A704,X
    let t = m.p(x + 0x16704); left -= (x + 0x04 >> 8) as i32;
    a = t; n = t;
    // A757 STA $04
    m.set_w(0x04, a);
    // A759 LDA $A705,X
    let t = m.p(x + 0x16705); left -= (x + 0x05 >> 8) as i32;
    a = t; n = t;
    // A75C STA $05
    m.set_w(0x05, a);
    // A75E LDA ($02),Y
    let p = m.pointer(0x02); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 32, a, x, y, n | c << 16 | f & V, 0xA75E) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A760 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // A762 TAX
    x = a; n = x;
    // A763 LDY #$00
    let t = 0x00;
    y = t; n = t;
    return ua765(m, left - 43, a, x, y, n | c << 16 | f & V);
}

/// RoomLayout_LayOutUWFloor@FindSquare
pub(super) fn ua765(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xA765); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A765 LDA ($04),Y
    let p = m.pointer(0x04); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA765) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A767 BPL $A76C
    if n & N == 0 { return ua76c(m, left - 8, a, x, y, n | f & !NZ); }
    // A769 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // A76A BMI $A770
    if n & N != 0 { return ua770(m, left - 12, a, x, y, n | f & !NZ); }
    return ua76c(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ua76c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xA76C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A76C INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A76D JMP $A765
    return ua765(m, left - 5, a, x, y, n | f & !NZ);
}

/// RoomLayout_LayOutUWFloor@FoundColumn
pub(super) fn ua770(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA770); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A770 TYA
    a = y; n = a;
    // A771 JSR $728E
    m.push(0xA7); m.push(0x73);
    return to(m, left - 8, a, x, y, n | f & !NZ, 0x728E);
}

pub(super) fn ua774(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA774); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A774 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A776 STA $07
    m.set_w(0x07, a);
    // A778 STA $08
    m.set_w(0x08, a);
    return ua77a(m, left - 8, a, x, y, n | f & !NZ);
}

/// RoomLayout_LayOutUWFloor@LoopSquareRow
pub(super) fn ua77a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0xA77A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A77A LDY #$00
    let t = 0x00;
    y = t; n = t;
    // A77C LDA ($04),Y
    let p = m.pointer(0x04); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 2, a, x, y, n | f & !NZ, 0xA77C) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A77E AND #$07
    let t = 0x07;
    a &= t; n = a;
    // A780 TAX
    x = a; n = x;
    // A781 LDA $A718,X
    let t = m.p(x + 0x16718); left -= (x + 0x18 >> 8) as i32;
    a = t; n = t;
    // A784 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // A786 JSR $A7C1
    m.push(0xA7); m.push(0x88);
    return ua7c1(m, left - 23, a, x, y, n | f & !NZ);
}

pub(super) fn ua789(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA789); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A789 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // A78B JSR $7276
    m.push(0xA7); m.push(0x8D);
    return to(m, left - 8, a, x, y, n | f & !NZ, 0x7276);
}

pub(super) fn ua78e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0xA78E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A78E LDY #$00
    let t = 0x00;
    y = t; n = t;
    // A790 LDA ($04),Y
    let p = m.pointer(0x04); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 2, a, x, y, n | f & !NZ, 0xA790) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A792 AND #$70
    let t = 0x70;
    a &= t; n = a;
    // A794 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A795 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A796 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A797 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A798 CMP $08
    let t = m.w(0x08);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A79A BEQ $A7A1
    if n & 0xFF == 0 { return ua7a1(m, left - 23, a, x, y, n | c << 16 | f & V); }
    // A79C INC $08
    let i = 0x08; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A79E JMP $A7A8
    return ua7a8(m, left - 30, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua7a1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA7A1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A7A1 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A7A3 STA $08
    m.set_w(0x08, a);
    // A7A5 JSR $728C
    m.push(0xA7); m.push(0xA7);
    return to(m, left - 11, a, x, y, n | f & !NZ, 0x728C);
}

/// RoomLayout_LayOutUWFloor@NextLoopSquareRow
pub(super) fn ua7a8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xA7A8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A7A8 INC $07
    let i = 0x07; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A7AA LDA $07
    let t = m.w(0x07);
    a = t; n = t;
    // A7AC CMP #$07
    let t = 0x07;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A7AE BCC $A77A
    if c == 0 { return ua77a(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // A7B0 LDA #$1E
    let t = 0x1E;
    a = t; n = t;
    // A7B2 JSR $7276
    m.push(0xA7); m.push(0xB4);
    return to(m, left - 20, a, x, y, n | c << 16 | f & V, 0x7276);
}

pub(super) fn ua7b5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xA7B5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A7B5 INC $06
    let i = 0x06; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A7B7 LDA $06
    let t = m.w(0x06);
    a = t; n = t;
    // A7B9 CMP #$0C
    let t = 0x0C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A7BB BCS $A7C0
    if c != 0 { return ua7c0(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // A7BD JMP $A74A
    return ua74a(m, left - 15, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua7c0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA7C0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A7C0 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xA7C0) }; return to(m, left - 6, a, x, y, f, t);
}

/// RoomLayout_WriteSquareUW
pub(super) fn ua7c1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 50 { return out(m, left, a, x, y, f, 0xA7C1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A7C1 CMP #$70
    let t = 0x70;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A7C3 BCC $A7E0
    if c == 0 { return ua7e0(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A7C5 CMP #$F3
    let t = 0xF3;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A7C7 BCS $A7E0
    if c != 0 { return ua7e0(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // A7C9 TAX
    x = a; n = x;
    // A7CA STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 10, a, x, y, n | c << 16 | f & V, 0xA7CA) }
    // A7CC INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A7CD INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // A7CE TXA
    a = x; n = a;
    // A7CF STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 22, a, x, y, n | c << 16 | f & V, 0xA7CF) }
    // A7D1 TYA
    a = y; n = a;
    // A7D2 CLC
    c = 0;
    // A7D3 ADC #$15
    let t = 0x15;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A7D5 TAY
    y = a; n = y;
    // A7D6 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // A7D7 TXA
    a = x; n = a;
    // A7D8 STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 40, a, x, y, n | c << 16 | v, 0xA7D8) }
    // A7DA INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // A7DB TXA
    a = x; n = a;
    return ua7dc(m, left - 50, a, x, y, n | c << 16 | v);
}

/// RoomLayout_WriteSquareUW@WriteLastTile
pub(super) fn ua7dc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xA7DC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A7DC INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A7DD STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 2, a, x, y, n | f & !NZ, 0xA7DD) }
    // A7DF RTS
    let Some(t) = m.pull_return() else { return out(m, left - 8, a, x, y, n | f & !NZ, 0xA7DF) }; return to(m, left - 14, a, x, y, n | f & !NZ, t);
}

/// RoomLayout_WriteSquareUW@WriteType2
pub(super) fn ua7e0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0xA7E0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A7E0 STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left, a, x, y, f, 0xA7E0) }
    // A7E2 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A7E3 STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 8, a, x, y, n | f & !NZ, 0xA7E3) }
    // A7E5 PHA
    m.push(a);
    // A7E6 TYA
    a = y; n = a;
    // A7E7 CLC
    c = 0;
    // A7E8 ADC #$15
    let t = 0x15;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A7EA TAY
    y = a; n = y;
    // A7EB PLA
    a = m.pull(); n = a;
    // A7EC STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 29, a, x, y, n | c << 16 | v, 0xA7EC) }
    // A7EE JMP $A7DC
    return ua7dc(m, left - 38, a, x, y, n | c << 16 | v);
}

/// PushBlock_FindAndCreate
pub(super) fn ua7f1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xA7F1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A7F1 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A7F3 STA $B7
    m.set_w(0xB7, a);
    // A7F5 STA $A3
    m.set_w(0xA3, a);
    // A7F7 JSR $E85A
    m.push(0xA7); m.push(0xF9);
    return bank7::ue85a(m, left - 14, a, x, y, n | f & !NZ);
}

pub(super) fn ua7fa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xA7FA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A7FA CMP #$21
    let t = 0x21;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A7FC BNE $A808
    if n & 0xFF != 0 { return ua808(m, left - 6, a, x, y, n | c << 16 | f & V); }
    // A7FE LDA #$40
    let t = 0x40;
    a = t; n = t;
    // A800 STA $7B
    m.set_w(0x7B, a);
    // A802 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A803 STA $8F
    m.set_w(0x8F, a);
    // A805 JMP $A82D
    return ua82d(m, left - 17, a, x, y, n | c << 16 | f & V);
}

/// PushBlock_FindAndCreate@FindBlockTile
pub(super) fn ua808(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xA808); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A808 LDX #$08
    let t = 0x08;
    x = t; n = t;
    // A80A LDY #$0A
    let t = 0x0A;
    y = t; n = t;
    return ua80c(m, left - 4, a, x, y, n | f & !NZ);
}

/// PushBlock_FindAndCreate@LoopColumn
pub(super) fn ua80c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0xA80C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A80C LDA $E400,X
    let t = m.p(x + 0x1E400);
    a = t; n = t;
    // A80F STA $00
    m.set_w(0x00, a);
    // A811 LDA $E401,X
    let t = m.p(x + 0x1E401); left -= (x + 0x01 >> 8) as i32;
    a = t; n = t;
    // A814 STA $01
    m.set_w(0x01, a);
    // A816 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 14, a, x, y, n | f & !NZ, 0xA816) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A818 CMP #$B0
    let t = 0xB0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A81A BEQ $A824
    if n & 0xFF == 0 { return ua824(m, left - 24, a, x, y, n | c << 16 | f & V); }
    // A81C INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // A81D INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // A81E INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // A81F INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // A820 CPX #$34
    let t = 0x34;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A822 BNE $A80C
    if n & 0xFF != 0 { return ua80c(m, left - 36, a, x, y, n | c << 16 | f & V); }
    return ua824(m, left - 35, a, x, y, n | c << 16 | f & V);
}

/// PushBlock_FindAndCreate@Found
pub(super) fn ua824(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xA824); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A824 TXA
    a = x; n = a;
    // A825 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A826 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A827 STA $7B
    m.set_w(0x7B, a);
    // A829 LDA #$90
    let t = 0x90;
    a = t; n = t;
    // A82B STA $8F
    m.set_w(0x8F, a);
    return ua82d(m, left - 14, a, x, y, n | c << 16 | f & V);
}

/// PushBlock_FindAndCreate@SetType
pub(super) fn ua82d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA82D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A82D LDA #$68
    let t = 0x68;
    a = t; n = t;
    // A82F STA $035A
    m.set_w(0x35A, a);
    // A832 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | f & !NZ, 0xA832) }; return to(m, left - 12, a, x, y, n | f & !NZ, t);
}

/// Mode12EndLevel_Init
pub(super) fn ua833(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 32 { return out(m, left, a, x, y, f, 0xA833); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A833 LDA #$04
    let t = 0x04;
    a = t; n = t;
    // A835 STA $0600
    m.set_w(0x600, a);
    // A838 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // A83A STA $7C
    m.set_w(0x7C, a);
    // A83C LDA #$01
    let t = 0x01;
    a = t; n = t;
    // A83E STA $7D
    m.set_w(0x7D, a);
    // A840 LDA #$30
    let t = 0x30;
    a = t; n = t;
    // A842 STA $28
    m.set_w(0x28, a);
    // A844 LDA #$24
    let t = 0x24;
    a = t; n = t;
    // A846 STA $0A
    m.set_w(0x0A, a);
    // A848 JSR $E8D8
    m.push(0xA8); m.push(0x4A);
    return bank7::ue8d8(m, left - 32, a, x, y, n | f & !NZ);
}

pub(super) fn ua84b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA84B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A84B INC $11
    let i = 0x11; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A84D JSR $6E1D
    m.push(0xA8); m.push(0x4F);
    return to(m, left - 11, a, x, y, n | f & !NZ, 0x6E1D);
}

pub(super) fn ua850(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xA850); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A850 LDA #$1B
    let t = 0x1B;
    a = t; n = t;
    // A852 STA $0505
    m.set_w(0x505, a);
    // A855 JMP $E80C
    return bank7::ue80c(m, left - 9, a, x, y, n | f & !NZ);
}

/// Mode12EndLevel_Update_Full
pub(super) fn ua858(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA858); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A858 JSR $6E1D
    m.push(0xA8); m.push(0x5A);
    return to(m, left - 6, a, x, y, f, 0x6E1D);
}

pub(super) fn ua85b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA85B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A85B JSR $E817
    m.push(0xA8); m.push(0x5D);
    return bank7::ue817(m, left - 6, a, x, y, f);
}

pub(super) fn ua85e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xA85E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A85E LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // A860 JSR $E5E2
    m.push(0xA8); m.push(0x62);
    return bank7::ue5e2(m, left - 9, a, x, y, n | f & !NZ);
}

/// Mode12EndLevel_Update_Sub0Wait
pub(super) fn ua86d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xA86D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A86D LDA $28
    let t = m.w(0x28);
    a = t; n = t;
    // A86F BNE $A887
    if n & 0xFF != 0 { return ua887(m, left - 6, a, x, y, n | f & !NZ); }
    // A871 LDA #$30
    let t = 0x30;
    a = t; n = t;
    // A873 STA $28
    m.set_w(0x28, a);
    // A875 BNE $A88C
    if n & 0xFF != 0 { return ua88c(m, left - 13, a, x, y, n | f & !NZ); }
    return ua877(m, left - 12, a, x, y, n | f & !NZ);
}

/// Mode12EndLevel_Update_Sub1Flash
pub(super) fn ua877(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xA877); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A877 LDY #$18
    let t = 0x18;
    y = t; n = t;
    // A879 LDA $28
    let t = m.w(0x28);
    a = t; n = t;
    // A87B BEQ $A888
    if n & 0xFF == 0 { return ua888(m, left - 8, a, x, y, n | f & !NZ); }
    // A87D AND #$07
    let t = 0x07;
    a &= t; n = a;
    // A87F CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A881 BCC $A885
    if c == 0 { return ua885(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // A883 LDY #$78
    let t = 0x78;
    y = t; n = t;
    return ua885(m, left - 15, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua885(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA885); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A885 STY $14
    m.set_w(0x14, y);
    return ua887(m, left - 3, a, x, y, f);
}

/// Mode12EndLevel_Return
pub(super) fn ua887(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA887); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A887 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xA887) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode12EndLevel_StartFillingHearts
pub(super) fn ua888(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xA888); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A888 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // A88A STA $63
    m.set_w(0x63, a);
    return ua88c(m, left - 5, a, x, y, n | f & !NZ);
}

/// Mode12EndLevel_IncSubmode
pub(super) fn ua88c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA88C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A88C INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A88E RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0xA88E) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// Mode12EndLevel_Update_Sub2FillHearts
pub(super) fn ua88f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA88F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A88F JSR $ED89
    m.push(0xA8); m.push(0x91);
    return bank7::ued89(m, left - 6, a, x, y, f);
}

pub(super) fn ua892(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA892); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A892 LDA $63
    let t = m.w(0x63);
    a = t; n = t;
    // A894 BEQ $A8A4
    if n & 0xFF == 0 { return ua8a4(m, left - 6, a, x, y, n | f & !NZ); }
    // A896 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0xA896) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// Mode12EndLevel_Update_Sub3CloseCurtain
pub(super) fn ua897(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA897); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A897 LDA $28
    let t = m.w(0x28);
    a = t; n = t;
    // A899 BNE $A8AA
    if n & 0xFF != 0 { return ua8aa(m, left - 6, a, x, y, n | f & !NZ); }
    // A89B JSR $7248
    m.push(0xA8); m.push(0x9D);
    return to(m, left - 11, a, x, y, n | f & !NZ, 0x7248);
}

pub(super) fn ua89e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA89E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A89E LDA $7C
    let t = m.w(0x7C);
    a = t; n = t;
    // A8A0 CMP #$11
    let t = 0x11;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A8A2 BCS $A8AA
    if c != 0 { return ua8aa(m, left - 8, a, x, y, n | c << 16 | f & V); }
    return ua8a4(m, left - 7, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua8a4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA8A4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A8A4 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // A8A6 STA $28
    m.set_w(0x28, a);
    // A8A8 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua8aa(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn ua8aa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA8AA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A8AA RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xA8AA) }; return to(m, left - 6, a, x, y, f, t);
}

/// Mode12EndLevel_Update_Sub4LeaveLevel
pub(super) fn ua8ab(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA8AB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A8AB LDA $28
    let t = m.w(0x28);
    a = t; n = t;
    // A8AD BNE $A8AA
    if n & 0xFF != 0 { return ua8aa(m, left - 6, a, x, y, n | f & !NZ); }
    // A8AF JSR $E5F7
    m.push(0xA8); m.push(0xB1);
    return bank7::ue5f7(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ua8b2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA8B2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A8B2 LDA $FF
    let t = m.w(0xFF);
    a = t; n = t;
    // A8B4 AND #$FB
    let t = 0xFB;
    a &= t; n = a;
    // A8B6 STA $FF
    m.set_w(0xFF, a);
    // A8B8 STA $2000
    left = m.chip_write(left - 11, 0x2000, a);
    return ua8bb(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn ua8bb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA8BB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A8BB JMP $B547
    return ub547(m, left - 3, a, x, y, f);
}

pub(super) fn ua8be(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA8BE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A8BE JSR $A9F4
    m.push(0xA8); m.push(0xC0);
    return ua9f4(m, left - 6, a, x, y, f);
}

pub(super) fn ua8c1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA8C1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A8C1 JMP $AB73
    return uab73(m, left - 3, a, x, y, f);
}

/// RoomLayout_LayOutRoom
pub(super) fn ua8c4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA8C4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A8C4 JSR $AB30
    m.push(0xA8); m.push(0xC6);
    return uab30(m, left - 6, a, x, y, f);
}

pub(super) fn ua8c7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA8C7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A8C7 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // A8C9 BEQ $A8BE
    if n & 0xFF == 0 { return ua8be(m, left - 6, a, x, y, n | f & !NZ); }
    // A8CB LDA #$F6
    let t = 0xF6;
    a = t; n = t;
    // A8CD STA $0A
    m.set_w(0x0A, a);
    // A8CF JSR $E8D8
    m.push(0xA8); m.push(0xD1);
    return bank7::ue8d8(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn ua8d2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA8D2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A8D2 JSR $B66C
    m.push(0xA8); m.push(0xD4);
    return ub66c(m, left - 6, a, x, y, f);
}

pub(super) fn ua8d5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA8D5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A8D5 JSR $A442
    m.push(0xA8); m.push(0xD7);
    return ua442(m, left - 6, a, x, y, f);
}

pub(super) fn ua8d8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA8D8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A8D8 JSR $A4F6
    m.push(0xA8); m.push(0xDA);
    return ua4f6(m, left - 6, a, x, y, f);
}

pub(super) fn ua8db(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA8DB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A8DB JMP $A720
    return ua720(m, left - 3, a, x, y, f);
}

/// Transfer_CopyColumnToTileBuf
pub(super) fn ua8de(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0xA8DE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A8DE LDA #$1A
    let t = 0x1A;
    a = t; n = t;
    // A8E0 STA $00
    m.set_w(0x00, a);
    // A8E2 LDA #$65
    let t = 0x65;
    a = t; n = t;
    // A8E4 STA $01
    m.set_w(0x01, a);
    // A8E6 LDX $E8
    let t = m.w(0xE8);
    x = t; n = t;
    // A8E8 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // A8E9 TXA
    a = x; n = a;
    // A8EA LDY $0301
    let t = m.w(0x301);
    y = t; n = t;
    // A8ED STA $0303,Y
    m.set_w(y + 0x0303, a);
    // A8F0 LDA #$21
    let t = 0x21;
    a = t; n = t;
    // A8F2 STA $0302,Y
    m.set_w(y + 0x0302, a);
    return ua8f5(m, left - 33, a, x, y, n | f & !NZ);
}

pub(super) fn ua8f5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA8F5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A8F5 LDA #$16
    let t = 0x16;
    a = t; n = t;
    // A8F7 JSR $7276
    m.push(0xA8); m.push(0xF9);
    return to(m, left - 8, a, x, y, n | f & !NZ, 0x7276);
}

pub(super) fn ua8fa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0xA8FA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A8FA DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // A8FB BPL $A8F5
    if n & N == 0 { return ua8f5(m, left - 5, a, x, y, n | f & !NZ); }
    // A8FD LDA #$96
    let t = 0x96;
    a = t; n = t;
    // A8FF STA $0304,Y
    m.set_w(y + 0x0304, a);
    // A902 TXA
    a = x; n = a;
    // A903 STA $031B,Y
    m.set_w(y + 0x031B, a);
    // A906 TYA
    a = y; n = a;
    // A907 TAX
    x = a; n = x;
    // A908 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // A90A STY $06
    m.set_w(0x06, y);
    return ua90c(m, left - 27, a, x, y, n | f & !NZ);
}

pub(super) fn ua90c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xA90C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A90C LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA90C) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A90E STA $0305,X
    m.set_w(x + 0x0305, a);
    // A911 JSR $7274
    m.push(0xA9); m.push(0x13);
    return to(m, left - 16, a, x, y, n | f & !NZ, 0x7274);
}

pub(super) fn ua914(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xA914); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A914 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // A915 INC $06
    let i = 0x06; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A917 LDA $06
    let t = m.w(0x06);
    a = t; n = t;
    // A919 CMP #$16
    let t = 0x16;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A91B BCC $A90C
    if c == 0 { return ua90c(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // A91D INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // A91E INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // A91F INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // A920 STX $0301
    m.set_w(0x301, x);
    // A923 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 24, a, x, y, n | c << 16 | f & V, 0xA923) }; return to(m, left - 30, a, x, y, n | c << 16 | f & V, t);
}

/// Transfer_CopyRowToTileBuf
pub(super) fn ua924(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xA924); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A924 LDA #$65
    let t = 0x65;
    a = t; n = t;
    // A926 STA $01
    m.set_w(0x01, a);
    // A928 LDA $E9
    let t = m.w(0xE9);
    a = t; n = t;
    // A92A TAX
    x = a; n = x;
    // A92B CLC
    c = 0;
    // A92C ADC #$30
    let t = 0x30;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A92E STA $00
    m.set_w(0x00, a);
    // A930 BCC $A934
    if c == 0 { return ua934(m, left - 20, a, x, y, n | c << 16 | v); }
    // A932 INC $01
    let i = 0x01; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua934(m, left - 24, a, x, y, n | c << 16 | v);
}

pub(super) fn ua934(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA934); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A934 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // A936 STA $0302
    m.set_w(0x302, a);
    // A939 LDA #$E0
    let t = 0xE0;
    a = t; n = t;
    // A93B STA $0303
    m.set_w(0x303, a);
    return ua93e(m, left - 12, a, x, y, n | f & !NZ);
}

/// Transfer_CopyRowToTileBuf@Add20H
pub(super) fn ua93e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xA93E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A93E LDA $0303
    let t = m.w(0x303);
    a = t; n = t;
    // A941 CLC
    c = 0;
    // A942 ADC #$20
    let t = 0x20;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A944 STA $0303
    m.set_w(0x303, a);
    // A947 BCC $A94C
    if c == 0 { return ua94c(m, left - 15, a, x, y, n | c << 16 | v); }
    // A949 INC $0302
    let i = 0x302; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua94c(m, left - 20, a, x, y, n | c << 16 | v);
}

pub(super) fn ua94c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xA94C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A94C DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // A94D BPL $A93E
    if n & N == 0 { return ua93e(m, left - 5, a, x, y, n | f & !NZ); }
    // A94F LDA #$20
    let t = 0x20;
    a = t; n = t;
    // A951 STA $0304
    m.set_w(0x304, a);
    // A954 STX $0325
    m.set_w(0x325, x);
    // A957 LDX #$00
    let t = 0x00;
    x = t; n = t;
    // A959 LDY #$00
    let t = 0x00;
    y = t; n = t;
    return ua95b(m, left - 18, a, x, y, n | f & !NZ);
}

pub(super) fn ua95b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xA95B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A95B LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA95B) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A95D STA $0305,X
    m.set_w(x + 0x0305, a);
    // A960 LDA #$16
    let t = 0x16;
    a = t; n = t;
    // A962 JSR $7276
    m.push(0xA9); m.push(0x64);
    return to(m, left - 18, a, x, y, n | f & !NZ, 0x7276);
}

pub(super) fn ua965(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xA965); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A965 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // A966 CPX #$20
    let t = 0x20;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A968 BCC $A95B
    if c == 0 { return ua95b(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // A96A LDA #$23
    let t = 0x23;
    a = t; n = t;
    // A96C STA $0301
    m.set_w(0x301, a);
    // A96F RTS
    let Some(t) = m.pull_return() else { return out(m, left - 12, a, x, y, n | c << 16 | f & V, 0xA96F) }; return to(m, left - 18, a, x, y, n | c << 16 | f & V, t);
}

/// RoomLayout_LayOutRoomOW
pub(super) fn ua9f4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 65 { return out(m, left, a, x, y, f, 0xA9F4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A9F4 LDA $9F9C
    let t = m.p(0x15F9C);
    a = t; n = t;
    // A9F7 STA $02
    m.set_w(0x02, a);
    // A9F9 LDA $9F9D
    let t = m.p(0x15F9D);
    a = t; n = t;
    // A9FC STA $03
    m.set_w(0x03, a);
    // A9FE LDA #$00
    let t = 0x00;
    a = t; n = t;
    // AA00 STA $06
    m.set_w(0x06, a);
    // AA02 LDX $EB
    let t = m.w(0xEB);
    x = t; n = t;
    // AA04 LDA $69FE,X
    let t = m.s(x + 0x09FE); left -= (x + 0xFE >> 8) as i32;
    a = t; n = t;
    // AA07 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AA08 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AA09 ROL $06
    let i = 0x06; let t = m.w(i); let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; m.set_w(i, t); n = t;
    // AA0B ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AA0C ROL $06
    let i = 0x06; let t = m.w(i); let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; m.set_w(i, t); n = t;
    // AA0E ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AA0F ROL $06
    let i = 0x06; let t = m.w(i); let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; m.set_w(i, t); n = t;
    // AA11 ADC $02
    let t = m.w(0x02);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AA13 STA $02
    m.set_w(0x02, a);
    // AA15 LDA $06
    let t = m.w(0x06);
    a = t; n = t;
    // AA17 ADC $03
    let t = m.w(0x03);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AA19 STA $03
    m.set_w(0x03, a);
    return uaa1b(m, left - 64, a, x, y, n | c << 16 | v);
}

/// RoomLayout_LayOutRoomOrCaveOW
pub(super) fn uaa1b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xAA1B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA1B LDA $6BAF
    let t = m.s(0x0BAF);
    a = t; n = t;
    // AA1E STA $08
    m.set_w(0x08, a);
    // AA20 LDA $6BB0
    let t = m.s(0x0BB0);
    a = t; n = t;
    // AA23 STA $09
    m.set_w(0x09, a);
    // AA25 JSR $AC07
    m.push(0xAA); m.push(0x27);
    return uac07(m, left - 20, a, x, y, n | f & !NZ);
}

pub(super) fn uaa28(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xAA28); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA28 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // AA2A STA $0C
    m.set_w(0x0C, a);
    // AA2C STA $06
    m.set_w(0x06, a);
    return uaa2e(m, left - 8, a, x, y, n | f & !NZ);
}

/// RoomLayout_LayOutRoomOrCaveOW@LoopColumnOW
pub(super) fn uaa2e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 47 { return out(m, left, a, x, y, f, 0xAA2E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA2E LDY $06
    let t = m.w(0x06);
    y = t; n = t;
    // AA30 LDA ($02),Y
    let p = m.pointer(0x02); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 3, a, x, y, n | f & !NZ, 0xAA30) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // AA32 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // AA34 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // AA35 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // AA36 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // AA37 TAX
    x = a; n = x;
    // AA38 LDA $6827,X
    let t = m.s(x + 0x0827); left -= (x + 0x27 >> 8) as i32;
    a = t; n = t;
    // AA3B STA $04
    m.set_w(0x04, a);
    // AA3D LDA $6828,X
    let t = m.s(x + 0x0828); left -= (x + 0x28 >> 8) as i32;
    a = t; n = t;
    // AA40 STA $05
    m.set_w(0x05, a);
    // AA42 LDA ($02),Y
    let p = m.pointer(0x02); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 32, a, x, y, n | c << 16 | f & V, 0xAA42) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // AA44 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // AA46 TAX
    x = a; n = x;
    // AA47 LDY #$FF
    let t = 0xFF;
    y = t; n = t;
    return uaa49(m, left - 43, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uaa49(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xAA49); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA49 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // AA4A LDA ($04),Y
    let p = m.pointer(0x04); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 2, a, x, y, n | f & !NZ, 0xAA4A) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // AA4C BPL $AA49
    if n & N == 0 { return uaa49(m, left - 10, a, x, y, n | f & !NZ); }
    // AA4E DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // AA4F BPL $AA49
    if n & N == 0 { return uaa49(m, left - 14, a, x, y, n | f & !NZ); }
    // AA51 TYA
    a = y; n = a;
    // AA52 JSR $728E
    m.push(0xAA); m.push(0x54);
    return to(m, left - 21, a, x, y, n | f & !NZ, 0x728E);
}

pub(super) fn uaa55(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xAA55); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA55 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // AA57 STA $07
    m.set_w(0x07, a);
    return uaa59(m, left - 5, a, x, y, n | f & !NZ);
}

/// RoomLayout_LayOutRoomOrCaveOW@LoopSquareOW
pub(super) fn uaa59(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 53 { return out(m, left, a, x, y, f, 0xAA59); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA59 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // AA5B LDA ($04),Y
    let p = m.pointer(0x04); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 2, a, x, y, n | f & !NZ, 0xAA5B) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // AA5D AND #$3F
    let t = 0x3F;
    a &= t; n = a;
    // AA5F STA $0D
    m.set_w(0x0D, a);
    // AA61 TAX
    x = a; n = x;
    // AA62 LDA $A97C,X
    let t = m.p(x + 0x1697C); left -= (x + 0x7C >> 8) as i32;
    a = t; n = t;
    // AA65 PHA
    m.push(a);
    // AA66 LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // AA68 LDA ($08),Y
    let p = m.pointer(0x08); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 24, a, x, y, n | f & !NZ, 0xAA68) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // AA6A AND #$80
    let t = 0x80;
    a &= t; n = a;
    // AA6C BEQ $AA88
    if n & 0xFF == 0 { return uaa88(m, left - 34, a, x, y, n | f & !NZ); }
    // AA6E PLA
    a = m.pull(); n = a;
    // AA6F CMP #$E7
    let t = 0xE7;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AA71 BEQ $AA7B
    if n & 0xFF == 0 { return uaa7b(m, left - 42, a, x, y, n | c << 16 | f & V); }
    // AA73 CMP #$E6
    let t = 0xE6;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AA75 BEQ $AA83
    if n & 0xFF == 0 { return uaa83(m, left - 46, a, x, y, n | c << 16 | f & V); }
    // AA77 CMP #$EA
    let t = 0xEA;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AA79 BNE $AA87
    if n & 0xFF != 0 { return uaa87(m, left - 50, a, x, y, n | c << 16 | f & V); }
    return uaa7b(m, left - 49, a, x, y, n | c << 16 | f & V);
}

/// RoomLayout_LayOutRoomOrCaveOW@MakeStairs
pub(super) fn uaa7b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xAA7B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA7B LDA #$10
    let t = 0x10;
    a = t; n = t;
    // AA7D STA $0D
    m.set_w(0x0D, a);
    // AA7F LDA #$70
    let t = 0x70;
    a = t; n = t;
    // AA81 BNE $AA87
    if n & 0xFF != 0 { return uaa87(m, left - 10, a, x, y, n | f & !NZ); }
    return uaa83(m, left - 9, a, x, y, n | f & !NZ);
}

/// RoomLayout_LayOutRoomOrCaveOW@MakeCave
pub(super) fn uaa83(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xAA83); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA83 LDA #$0C
    let t = 0x0C;
    a = t; n = t;
    // AA85 STA $0D
    m.set_w(0x0D, a);
    return uaa87(m, left - 5, a, x, y, n | f & !NZ);
}

/// RoomLayout_LayOutRoomOrCaveOW@RestoreSquare
pub(super) fn uaa87(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xAA87); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA87 PHA
    m.push(a);
    return uaa88(m, left - 3, a, x, y, f);
}

/// RoomLayout_LayOutRoomOrCaveOW@SkipSecret
pub(super) fn uaa88(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xAA88); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA88 PLA
    a = m.pull(); n = a;
    // AA89 JSR $AABF
    m.push(0xAA); m.push(0x8B);
    return uaabf(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn uaa8c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xAA8C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA8C LDY #$00
    let t = 0x00;
    y = t; n = t;
    // AA8E JSR $AAF1
    m.push(0xAA); m.push(0x90);
    return uaaf1(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn uaa91(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xAA91); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA91 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // AA93 JSR $7276
    m.push(0xAA); m.push(0x95);
    return to(m, left - 8, a, x, y, n | f & !NZ, 0x7276);
}

pub(super) fn uaa96(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xAA96); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA96 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // AA98 LDA ($04),Y
    let p = m.pointer(0x04); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 2, a, x, y, n | f & !NZ, 0xAA98) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // AA9A AND #$40
    let t = 0x40;
    a &= t; n = a;
    // AA9C BEQ $AAA4
    if n & 0xFF == 0 { return uaaa4(m, left - 12, a, x, y, n | f & !NZ); }
    // AA9E EOR $0C
    let t = m.w(0x0C);
    a ^= t; n = a;
    // AAA0 STA $0C
    m.set_w(0x0C, a);
    // AAA2 BNE $AAA7
    if n & 0xFF != 0 { return uaaa7(m, left - 20, a, x, y, n | f & !NZ); }
    return uaaa4(m, left - 19, a, x, y, n | f & !NZ);
}

/// RoomLayout_LayOutRoomOrCaveOW@NextSquare
pub(super) fn uaaa4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAAA4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AAA4 JSR $728C
    m.push(0xAA); m.push(0xA6);
    return to(m, left - 6, a, x, y, f, 0x728C);
}

pub(super) fn uaaa7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xAAA7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AAA7 INC $07
    let i = 0x07; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // AAA9 LDA $07
    let t = m.w(0x07);
    a = t; n = t;
    // AAAB CMP #$0B
    let t = 0x0B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AAAD BNE $AA59
    if n & 0xFF != 0 { return uaa59(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // AAAF LDA #$16
    let t = 0x16;
    a = t; n = t;
    // AAB1 JSR $7276
    m.push(0xAA); m.push(0xB3);
    return to(m, left - 20, a, x, y, n | c << 16 | f & V, 0x7276);
}

pub(super) fn uaab4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xAAB4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AAB4 INC $06
    let i = 0x06; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // AAB6 LDA $06
    let t = m.w(0x06);
    a = t; n = t;
    // AAB8 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AABA BCS $AAF0
    if c != 0 { return uaaf0(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // AABC JMP $AA2E
    return uaa2e(m, left - 15, a, x, y, n | c << 16 | f & V);
}

/// RoomLayout_CheckTileObj
pub(super) fn uaabf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xAABF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AABF LDX #$EA
    let t = 0xEA;
    x = t; n = t;
    // AAC1 STX $0A
    m.set_w(0x0A, x);
    // AAC3 LDX #$05
    let t = 0x05;
    x = t; n = t;
    return uaac5(m, left - 7, a, x, y, n | f & !NZ);
}

pub(super) fn uaac5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xAAC5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AAC5 CMP $0A
    let t = m.w(0x0A);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AAC7 BEQ $AAD0
    if n & 0xFF == 0 { return uaad0(m, left - 6, a, x, y, n | c << 16 | f & V); }
    // AAC9 DEC $0A
    let i = 0x0A; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // AACB DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // AACC BPL $AAC5
    if n & N == 0 { return uaac5(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // AACE BMI $AAF0
    if n & N != 0 { return uaaf0(m, left - 17, a, x, y, n | c << 16 | f & V); }
    return uaad0(m, left - 16, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uaad0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 55 { return out(m, left, a, x, y, f, 0xAAD0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AAD0 LDA $A976,X
    let t = m.p(x + 0x16976); left -= (x + 0x76 >> 8) as i32;
    a = t; n = t;
    // AAD3 PHA
    m.push(a);
    // AAD4 LDA $A970,X
    let t = m.p(x + 0x16970); left -= (x + 0x70 >> 8) as i32;
    a = t; n = t;
    // AAD7 STA $052B
    m.set_w(0x52B, a);
    // AADA LDA $06
    let t = m.w(0x06);
    a = t; n = t;
    // AADC ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AADD ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AADE ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AADF ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AAE0 STA $052C
    m.set_w(0x52C, a);
    // AAE3 LDA $07
    let t = m.w(0x07);
    a = t; n = t;
    // AAE5 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AAE6 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AAE7 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AAE8 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AAE9 CLC
    c = 0;
    // AAEA ADC #$40
    let t = 0x40;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AAEC STA $052D
    m.set_w(0x52D, a);
    // AAEF PLA
    a = m.pull(); n = a;
    return uaaf0(m, left - 53, a, x, y, n | c << 16 | v);
}

/// RoomLayout_CheckTileObj_Return
pub(super) fn uaaf0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAAF0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AAF0 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xAAF0) }; return to(m, left - 6, a, x, y, f, t);
}

/// RoomLayout_WriteSquareOW
pub(super) fn uaaf1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 49 { return out(m, left, a, x, y, f, 0xAAF1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AAF1 LDX $0D
    let t = m.w(0x0D);
    x = t; n = t;
    // AAF3 CPX #$10
    let t = 0x10;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // AAF5 BCC $AB0E
    if c == 0 { return uab0e(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // AAF7 TAX
    x = a; n = x;
    // AAF8 STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 9, a, x, y, n | c << 16 | f & V, 0xAAF8) }
    // AAFA INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // AAFB INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // AAFC TXA
    a = x; n = a;
    // AAFD STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 21, a, x, y, n | c << 16 | f & V, 0xAAFD) }
    // AAFF TYA
    a = y; n = a;
    // AB00 CLC
    c = 0;
    // AB01 ADC #$15
    let t = 0x15;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AB03 TAY
    y = a; n = y;
    // AB04 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // AB05 TXA
    a = x; n = a;
    // AB06 STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 39, a, x, y, n | c << 16 | v, 0xAB06) }
    // AB08 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // AB09 TXA
    a = x; n = a;
    return uab0a(m, left - 49, a, x, y, n | c << 16 | v);
}

/// RoomLayout_WriteSquareOW@WriteLastTile
pub(super) fn uab0a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xAB0A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB0A INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // AB0B STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 2, a, x, y, n | f & !NZ, 0xAB0B) }
    // AB0D RTS
    let Some(t) = m.pull_return() else { return out(m, left - 8, a, x, y, n | f & !NZ, 0xAB0D) }; return to(m, left - 14, a, x, y, n | f & !NZ, t);
}

/// RoomLayout_WriteSquareOW@WriteType3
pub(super) fn uab0e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 65 { return out(m, left, a, x, y, f, 0xAB0E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB0E TXA
    a = x; n = a;
    // AB0F ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AB10 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AB11 TAX
    x = a; n = x;
    // AB12 LDA $A9B4,X
    let t = m.p(x + 0x169B4); left -= (x + 0xB4 >> 8) as i32;
    a = t; n = t;
    // AB15 STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 12, a, x, y, n | c << 16 | f & V, 0xAB15) }
    // AB17 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // AB18 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // AB19 LDA $A9B4,X
    let t = m.p(x + 0x169B4); left -= (x + 0xB4 >> 8) as i32;
    a = t; n = t;
    // AB1C STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 26, a, x, y, n | c << 16 | f & V, 0xAB1C) }
    // AB1E TYA
    a = y; n = a;
    // AB1F CLC
    c = 0;
    // AB20 ADC #$15
    let t = 0x15;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AB22 TAY
    y = a; n = y;
    // AB23 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // AB24 LDA $A9B4,X
    let t = m.p(x + 0x169B4); left -= (x + 0xB4 >> 8) as i32;
    a = t; n = t;
    // AB27 STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 46, a, x, y, n | c << 16 | v, 0xAB27) }
    // AB29 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // AB2A LDA $A9B4,X
    let t = m.p(x + 0x169B4); left -= (x + 0xB4 >> 8) as i32;
    a = t; n = t;
    // AB2D JMP $AB0A
    return uab0a(m, left - 61, a, x, y, n | c << 16 | v);
}

/// RoomLayout_PatchColumnDirectoryForCellar
pub(super) fn uab30(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xAB30); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB30 LDA $9F9E
    let t = m.p(0x15F9E);
    a = t; n = t;
    // AB33 LDX $9F9F
    let t = m.p(0x15F9F);
    x = t; n = t;
    // AB36 LDY $10
    let t = m.w(0x10);
    y = t; n = t;
    // AB38 BEQ $AB3E
    if n & 0xFF == 0 { return uab3e(m, left - 14, a, x, y, n | f & !NZ); }
    // AB3A LDA #$D4
    let t = 0xD4;
    a = t; n = t;
    // AB3C LDX #$A3
    let t = 0xA3;
    x = t; n = t;
    return uab3e(m, left - 17, a, x, y, n | f & !NZ);
}

pub(super) fn uab3e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xAB3E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB3E STA $6827
    m.set_s(0x0827, a);
    // AB41 STX $6828
    m.set_s(0x0828, x);
    // AB44 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 8, a, x, y, f, 0xAB44) }; return to(m, left - 14, a, x, y, f, t);
}

/// ModeBCave_Init_LayOutCave
pub(super) fn uab4d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xAB4D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB4D LDX #$00
    let t = 0x00;
    x = t; n = t;
    return uab4f(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn uab4f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xAB4F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB4F LDA $AB45,X
    let t = m.p(x + 0x16B45); left -= (x + 0x45 >> 8) as i32;
    a = t; n = t;
    // AB52 STA $02
    m.set_w(0x02, a);
    // AB54 LDA $AB46,X
    let t = m.p(x + 0x16B46); left -= (x + 0x46 >> 8) as i32;
    a = t; n = t;
    // AB57 STA $03
    m.set_w(0x03, a);
    // AB59 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // AB5B JMP $AA1B
    return uaa1b(m, left - 22, a, x, y, n | f & !NZ);
}

/// ModeCShortcut_Init_LayOutShortcut
pub(super) fn uab5e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xAB5E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB5E LDX #$02
    let t = 0x02;
    x = t; n = t;
    // AB60 BNE $AB4F
    if n & 0xFF != 0 { return uab4f(m, left - 5, a, x, y, n | f & !NZ); }
    return uab62(m, left - 4, a, x, y, n | f & !NZ);
}

/// Mode9Cellar_Init_LayOutCellar
pub(super) fn uab62(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xAB62); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB62 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // AB64 STA $E9
    m.set_w(0xE9, a);
    // AB66 LDX #$04
    let t = 0x04;
    x = t; n = t;
    // AB68 JSR $E85A
    m.push(0xAB); m.push(0x6A);
    return bank7::ue85a(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn uab6b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xAB6B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB6B AND #$01
    let t = 0x01;
    a &= t; n = a;
    // AB6D BEQ $AB4F
    if n & 0xFF == 0 { return uab4f(m, left - 5, a, x, y, n | f & !NZ); }
    // AB6F LDX #$06
    let t = 0x06;
    x = t; n = t;
    // AB71 BNE $AB4F
    if n & 0xFF != 0 { return uab4f(m, left - 9, a, x, y, n | f & !NZ); }
    return uab73(m, left - 8, a, x, y, n | f & !NZ);
}

/// Secret_RestoreStairsOW
pub(super) fn uab73(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAB73); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB73 JSR $E6CE
    m.push(0xAB); m.push(0x75);
    return bank7::ue6ce(m, left - 6, a, x, y, f);
}

pub(super) fn uab76(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xAB76); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB76 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AB77 BCS $ABBB
    if c != 0 { return uabbb(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // AB79 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 4, a, x, y, n | c << 16 | f & V, 0xAB79) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // AB7B AND #$20
    let t = 0x20;
    a &= t; n = a;
    // AB7D BEQ $ABBB
    if n & 0xFF == 0 { return uabbb(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // AB7F JSR $AC07
    m.push(0xAB); m.push(0x81);
    return uac07(m, left - 19, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uab82(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAB82); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB82 JSR $718A
    m.push(0xAB); m.push(0x84);
    return to(m, left - 6, a, x, y, f, 0x718A);
}

pub(super) fn uab85(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 72 { return out(m, left, a, x, y, f, 0xAB85); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB85 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // AB86 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // AB87 TAX
    x = a; n = x;
    // AB88 LDA $E400,X
    let t = m.p(x + 0x1E400);
    a = t; n = t;
    // AB8B STA $00
    m.set_w(0x00, a);
    // AB8D LDA $E401,X
    let t = m.p(x + 0x1E401); left -= (x + 0x01 >> 8) as i32;
    a = t; n = t;
    // AB90 STA $01
    m.set_w(0x01, a);
    // AB92 TYA
    a = y; n = a;
    // AB93 SEC
    c = 1;
    // AB94 SBC #$40
    let t = 0x40;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AB96 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // AB97 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // AB98 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // AB99 TAY
    y = a; n = y;
    // AB9A LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 34, a, x, y, n | c << 16 | v, 0xAB9A) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // AB9C CMP #$C4
    let t = 0xC4;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AB9E BEQ $ABBC
    if n & 0xFF == 0 { return uabbc(m, left - 44, a, x, y, n | c << 16 | v); }
    // ABA0 CMP #$BC
    let t = 0xBC;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // ABA2 BEQ $ABBB
    if n & 0xFF == 0 { return uabbb(m, left - 48, a, x, y, n | c << 16 | v); }
    // ABA4 CMP #$D8
    let t = 0xD8;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // ABA6 BNE $ABBC
    if n & 0xFF != 0 { return uabbc(m, left - 52, a, x, y, n | c << 16 | v); }
    // ABA8 LDA $052B
    let t = m.w(0x52B);
    a = t; n = t;
    // ABAB CMP #$62
    let t = 0x62;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // ABAD BEQ $ABBC
    if n & 0xFF == 0 { return uabbc(m, left - 60, a, x, y, n | c << 16 | v); }
    // ABAF LDA #$00
    let t = 0x00;
    a = t; n = t;
    // ABB1 STA $052B
    m.set_w(0x52B, a);
    // ABB4 LDA #$0C
    let t = 0x0C;
    a = t; n = t;
    // ABB6 STA $0D
    m.set_w(0x0D, a);
    return uabb8(m, left - 70, a, x, y, n | c << 16 | v);
}

/// Secret_RestoreStairsOW@Write
pub(super) fn uabb8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xABB8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABB8 JSR $AAF1
    m.push(0xAB); m.push(0xBA);
    return uaaf1(m, left - 6, a, x, y, f);
}

/// Secret_RestoreStairsOW@Exit
pub(super) fn uabbb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xABBB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABBB RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xABBB) }; return to(m, left - 6, a, x, y, f, t);
}

/// Secret_RestoreStairsOW@WriteStairs
pub(super) fn uabbc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xABBC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABBC LDA #$10
    let t = 0x10;
    a = t; n = t;
    // ABBE STA $0D
    m.set_w(0x0D, a);
    // ABC0 LDA #$70
    let t = 0x70;
    a = t; n = t;
    // ABC2 BNE $ABB8
    if n & 0xFF != 0 { return uabb8(m, left - 10, a, x, y, n | f & !NZ); }
    return uabc4(m, left - 9, a, x, y, n | f & !NZ);
}

/// Tile_ChangePlayAreaSquare
pub(super) fn uabc4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 63 { return out(m, left, a, x, y, f, 0xABC4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABC4 TXA
    a = x; n = a;
    // ABC5 PHA
    m.push(a);
    // ABC6 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // ABC8 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // ABCA LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // ABCB LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // ABCC TAX
    x = a; n = x;
    // ABCD LDA $E400,X
    let t = m.p(x + 0x1E400);
    a = t; n = t;
    // ABD0 STA $00
    m.set_w(0x00, a);
    // ABD2 LDA $E401,X
    let t = m.p(x + 0x1E401); left -= (x + 0x01 >> 8) as i32;
    a = t; n = t;
    // ABD5 STA $01
    m.set_w(0x01, a);
    // ABD7 PLA
    a = m.pull(); n = a;
    // ABD8 PHA
    m.push(a);
    // ABD9 TAX
    x = a; n = x;
    // ABDA LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // ABDC AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // ABDE SEC
    c = 1;
    // ABDF SBC #$40
    let t = 0x40;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // ABE1 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // ABE2 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // ABE3 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // ABE4 JSR $7276
    m.push(0xAB); m.push(0xE6);
    return to(m, left - 62, a, x, y, n | c << 16 | v, 0x7276);
}

pub(super) fn uabe7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xABE7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABE7 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // ABE9 LDX #$10
    let t = 0x10;
    x = t; n = t;
    // ABEB LDA $05
    let t = m.w(0x05);
    a = t; n = t;
    // ABED CMP #$27
    let t = 0x27;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // ABEF BCC $ABF5
    if c == 0 { return uabf5(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // ABF1 CMP #$F3
    let t = 0xF3;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // ABF3 BCC $ABFF
    if c == 0 { return uabff(m, left - 16, a, x, y, n | c << 16 | f & V); }
    return uabf5(m, left - 15, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uabf5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xABF5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABF5 LDX #$0E
    let t = 0x0E;
    x = t; n = t;
    return uabf7(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn uabf7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xABF7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABF7 CMP $A97C,X
    let t = m.p(x + 0x1697C); left -= (x + 0x7C >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // ABFA BEQ $ABFF
    if n & 0xFF == 0 { return uabff(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // ABFC DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // ABFD BNE $ABF7
    if n & 0xFF != 0 { return uabf7(m, left - 11, a, x, y, n | c << 16 | f & V); }
    return uabff(m, left - 10, a, x, y, n | c << 16 | f & V);
}

/// Tile_ChangePlayAreaSquare@Write
pub(super) fn uabff(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xABFF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABFF STX $0D
    m.set_w(0x0D, x);
    // AC01 JSR $AAF1
    m.push(0xAC); m.push(0x03);
    return uaaf1(m, left - 9, a, x, y, f);
}

pub(super) fn uac04(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xAC04); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC04 PLA
    a = m.pull(); n = a;
    // AC05 TAX
    x = a; n = x;
    // AC06 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | f & !NZ, 0xAC06) }; return to(m, left - 12, a, x, y, n | f & !NZ, t);
}

/// Tile_FetchPlayAreaTilesAddr
pub(super) fn uac07(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xAC07); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC07 LDA #$30
    let t = 0x30;
    a = t; n = t;
    // AC09 STA $00
    m.set_w(0x00, a);
    // AC0B LDA #$65
    let t = 0x65;
    a = t; n = t;
    // AC0D STA $01
    m.set_w(0x01, a);
    // AC0F RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | f & !NZ, 0xAC0F) }; return to(m, left - 16, a, x, y, n | f & !NZ, t);
}

/// Mode_CopyNextRowAndAdvanceSubmodeWhenDone
pub(super) fn uac10(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAC10); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC10 JSR $AC16
    m.push(0xAC); m.push(0x12);
    return uac16(m, left - 6, a, x, y, f);
}

pub(super) fn uac13(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xAC13); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC13 BCS $AC27
    if c != 0 { return uac27(m, left - 3, a, x, y, f); }
    // AC15 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 2, a, x, y, f, 0xAC15) }; return to(m, left - 8, a, x, y, f, t);
}

/// Transfer_CopyNextPlayAreaRow
pub(super) fn uac16(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAC16); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC16 JSR $A924
    m.push(0xAC); m.push(0x18);
    return ua924(m, left - 6, a, x, y, f);
}

pub(super) fn uac19(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xAC19); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC19 INC $E9
    let i = 0xE9; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // AC1B LDA $E9
    let t = m.w(0xE9);
    a = t; n = t;
    // AC1D CMP #$16
    let t = 0x16;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AC1F RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | c << 16 | f & V, 0xAC1F) }; return to(m, left - 16, a, x, y, n | c << 16 | f & V, t);
}

/// ModeALeaveCellar_Init_Sub4_LayOutRoom
pub(super) fn uac20(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAC20); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC20 JSR $A8C4
    m.push(0xAC); m.push(0x22);
    return ua8c4(m, left - 6, a, x, y, f);
}

pub(super) fn uac23(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xAC23); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC23 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // AC25 STA $E9
    m.set_w(0xE9, a);
    return uac27(m, left - 5, a, x, y, n | f & !NZ);
}

pub(super) fn uac27(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xAC27); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC27 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // AC29 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0xAC29) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// Mode3Unfurl_Init_Sub2_FillAttrsCuePalettes
pub(super) fn ub000(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xB000); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B000 LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    // B002 JSR $83D7
    m.push(0xB0); m.push(0x04);
    return u83d7(m, left - 9, a, x, y, n | f & !NZ);
}

pub(super) fn ub005(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xB005); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B005 LDA #$18
    let t = 0x18;
    a = t; n = t;
    // B007 BNE $B018
    if n & 0xFF != 0 { return ub018(m, left - 5, a, x, y, n | f & !NZ); }
    return ub009(m, left - 4, a, x, y, n | f & !NZ);
}

/// Mode3Unfurl_Init_Sub3_TransferTopHalfAttrs
pub(super) fn ub009(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xB009); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B009 LDA #$D0
    let t = 0xD0;
    a = t; n = t;
    // B00B LDY #$17
    let t = 0x17;
    y = t; n = t;
    return ub00d(m, left - 4, a, x, y, n | f & !NZ);
}

pub(super) fn ub00d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xB00D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B00D JMP $8501
    return u8501(m, left - 3, a, x, y, f);
}

/// Mode3Unfurl_Init_Sub4_TransferBottomHalfAttrs
pub(super) fn ub010(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xB010); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B010 LDA #$E8
    let t = 0xE8;
    a = t; n = t;
    // B012 LDY #$2F
    let t = 0x2F;
    y = t; n = t;
    // B014 BNE $B00D
    if n & 0xFF != 0 { return ub00d(m, left - 7, a, x, y, n | f & !NZ); }
    return ub016(m, left - 6, a, x, y, n | f & !NZ);
}

/// Mode3Unfurl_Init_Sub5_CueStatusBar
pub(super) fn ub016(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xB016); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B016 LDA #$0E
    let t = 0x0E;
    a = t; n = t;
    return ub018(m, left - 2, a, x, y, n | f & !NZ);
}

/// Mode3Unfurl_Init_SelectTransferBuf
pub(super) fn ub018(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xB018); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B018 STA $14
    m.set_w(0x14, a);
    return ub01a(m, left - 3, a, x, y, f);
}

/// Mode3Unfurl_Init_AdvanceSubmode
pub(super) fn ub01a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB01A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B01A INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // B01C RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0xB01C) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// Mode3Unfurl_Init_Sub6_CueStatusBarMap
pub(super) fn ub01d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB01D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B01D LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // B01F BEQ $B026
    if n & 0xFF == 0 { return ub026(m, left - 6, a, x, y, n | f & !NZ); }
    // B021 JSR $B5EF
    m.push(0xB0); m.push(0x23);
    return ub5ef(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ub024(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xB024); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B024 BEQ $B01A
    if n & 0xFF == 0 { return ub01a(m, left - 3, a, x, y, f); }
    return ub026(m, left - 2, a, x, y, f);
}

pub(super) fn ub026(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xB026); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B026 LDA #$44
    let t = 0x44;
    a = t; n = t;
    // B028 BNE $B018
    if n & 0xFF != 0 { return ub018(m, left - 5, a, x, y, n | f & !NZ); }
    return ub02a(m, left - 4, a, x, y, n | f & !NZ);
}

/// Mode3Unfurl_Init_Sub7_CueLevelNumber
pub(super) fn ub02a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xB02A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B02A LDA $6BB1
    let t = m.s(0x0BB1);
    a = t; n = t;
    // B02D BEQ $B01A
    if n & 0xFF == 0 { return ub01a(m, left - 7, a, x, y, n | f & !NZ); }
    // B02F STA $6825
    m.set_s(0x0825, a);
    // B032 LDA #$0C
    let t = 0x0C;
    a = t; n = t;
    // B034 BNE $B018
    if n & 0xFF != 0 { return ub018(m, left - 15, a, x, y, n | f & !NZ); }
    return ub036(m, left - 14, a, x, y, n | f & !NZ);
}

/// Mode3Unfurl_Init_Sub8_LayOutRoomPlaceLink
pub(super) fn ub036(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB036); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B036 JSR $A8C4
    m.push(0xB0); m.push(0x38);
    return ua8c4(m, left - 6, a, x, y, f);
}

pub(super) fn ub039(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0xB039); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B039 LDY #$10
    let t = 0x10;
    y = t; n = t;
    // B03B STY $7C
    m.set_w(0x7C, y);
    // B03D INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // B03E STY $7D
    m.set_w(0x7D, y);
    // B040 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // B042 STA $17
    m.set_w(0x17, a);
    // B044 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // B046 STA $98
    m.set_w(0x98, a);
    // B048 LDA #$78
    let t = 0x78;
    a = t; n = t;
    // B04A STA $70
    m.set_w(0x70, a);
    // B04C LDA $6BA6
    let t = m.s(0x0BA6);
    a = t; n = t;
    // B04F STA $84
    m.set_w(0x84, a);
    // B051 JMP $6C90
    return to(m, left - 35, a, x, y, n | f & !NZ, 0x6C90);
}

/// Room_SetUpObjBounds
pub(super) fn ub05e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xB05E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B05E LDY #$05
    let t = 0x05;
    y = t; n = t;
    // B060 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // B062 BNE $B068
    if n & 0xFF != 0 { return ub068(m, left - 8, a, x, y, n | f & !NZ); }
    // B064 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // B066 STY $53
    m.set_w(0x53, y);
    return ub068(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn ub068(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xB068); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B068 LDX #$00
    let t = 0x00;
    x = t; n = t;
    return ub06a(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn ub06a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xB06A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B06A LDA $B054,Y
    let t = m.p(y + 0x17054); left -= (y + 0x54 >> 8) as i32;
    a = t; n = t;
    // B06D STA $0346,X
    m.set_w(x + 0x0346, a);
    // B070 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // B071 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // B072 CPX #$05
    let t = 0x05;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // B074 BNE $B06A
    if n & 0xFF != 0 { return ub06a(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // B076 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 17, a, x, y, n | c << 16 | f & V, 0xB076) }; return to(m, left - 23, a, x, y, n | c << 16 | f & V, t);
}

/// Mode6Leave_Init
pub(super) fn ub07a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB07A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B07A JSR $EA51
    m.push(0xB0); m.push(0x7C);
    return bank7::uea51(m, left - 6, a, x, y, f);
}

pub(super) fn ub07d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB07D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B07D JSR $EA3D
    m.push(0xB0); m.push(0x7F);
    return bank7::uea3d(m, left - 6, a, x, y, f);
}

pub(super) fn ub080(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB080); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B080 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // B082 BEQ $B087
    if n & 0xFF == 0 { return ub087(m, left - 6, a, x, y, n | f & !NZ); }
    // B084 JSR $7512
    m.push(0xB0); m.push(0x86);
    return to(m, left - 11, a, x, y, n | f & !NZ, 0x7512);
}

pub(super) fn ub087(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB087); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B087 JSR $F238
    m.push(0xB0); m.push(0x89);
    return bank7::uf238(m, left - 6, a, x, y, f);
}

pub(super) fn ub08a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB08A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B08A JSR $B464
    m.push(0xB0); m.push(0x8C);
    return ub464(m, left - 6, a, x, y, f);
}

pub(super) fn ub08d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB08D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B08D LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // B08F BEQ $B0AB
    if n & 0xFF == 0 { return ub0ab(m, left - 6, a, x, y, n | f & !NZ); }
    // B091 JSR $B0C3
    m.push(0xB0); m.push(0x93);
    return ub0c3(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ub094(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xB094); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B094 PHA
    m.push(a);
    // B095 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // B097 CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B099 BNE $B0A0
    if n & 0xFF != 0 { return ub0a0(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // B09B LDA #$04
    let t = 0x04;
    a = t; n = t;
    // B09D STA $0602
    m.set_w(0x602, a);
    return ub0a0(m, left - 15, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub0a0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xB0A0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B0A0 PLA
    a = m.pull(); n = a;
    // B0A1 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // B0A3 CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B0A5 BCC $B0AB
    if c == 0 { return ub0ab(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // B0A7 CMP #$05
    let t = 0x05;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B0A9 BCC $B0AD
    if c == 0 { return ub0ad(m, left - 15, a, x, y, n | c << 16 | f & V); }
    return ub0ab(m, left - 14, a, x, y, n | c << 16 | f & V);
}

/// Mode6Leave_Init@SetWalkDistance0
pub(super) fn ub0ab(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xB0AB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B0AB LDY #$02
    let t = 0x02;
    y = t; n = t;
    return ub0ad(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn ub0ad(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xB0AD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B0AD LDA $B077,Y
    let t = m.p(y + 0x17077); left -= (y + 0x77 >> 8) as i32;
    a = t; n = t;
    // B0B0 STA $0394
    m.set_w(0x394, a);
    // B0B3 JSR $EADD
    m.push(0xB0); m.push(0xB5);
    return bank7::ueadd(m, left - 14, a, x, y, n | f & !NZ);
}

/// Obj_ResetWeaponSlotsAndLadder
pub(super) fn ub0b6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xB0B6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B0B6 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // B0B8 STA $64
    m.set_w(0x64, a);
    // B0BA LDY #$05
    let t = 0x05;
    y = t; n = t;
    return ub0bc(m, left - 7, a, x, y, n | f & !NZ);
}

pub(super) fn ub0bc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xB0BC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B0BC STA $00B9,Y
    m.set_w(y + 0x00B9, a);
    // B0BF DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // B0C0 BPL $B0BC
    if n & N == 0 { return ub0bc(m, left - 10, a, x, y, n | f & !NZ); }
    // B0C2 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 9, a, x, y, n | f & !NZ, 0xB0C2) }; return to(m, left - 15, a, x, y, n | f & !NZ, t);
}

/// Door_GetPassedType
pub(super) fn ub0c3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB0C3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B0C3 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // B0C5 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // B0C7 AND #$05
    let t = 0x05;
    a &= t; n = a;
    // B0C9 BEQ $B0CC
    if n & 0xFF == 0 { return ub0cc(m, left - 10, a, x, y, n | f & !NZ); }
    // B0CB INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return ub0cc(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ub0cc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xB0CC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B0CC STY $0F
    m.set_w(0x0F, y);
    // B0CE LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // B0D0 LDY $12
    let t = m.w(0x12);
    y = t; n = t;
    // B0D2 CPY #$06
    let t = 0x06;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // B0D4 BEQ $B0D9
    if n & 0xFF == 0 { return ub0d9(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // B0D6 JSR $7013
    m.push(0xB0); m.push(0xD8);
    return to(m, left - 19, a, x, y, n | c << 16 | f & V, 0x7013);
}

pub(super) fn ub0d9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xB0D9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B0D9 STA $02
    m.set_w(0x02, a);
    // B0DB JSR $A3F6
    m.push(0xB0); m.push(0xDD);
    return ua3f6(m, left - 9, a, x, y, f);
}

pub(super) fn ub0de(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xB0DE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B0DE LDY $0F
    let t = m.w(0x0F);
    y = t; n = t;
    // B0E0 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 3, a, x, y, n | f & !NZ, 0xB0E0) }; return to(m, left - 9, a, x, y, n | f & !NZ, t);
}

/// Transfer_CopyPlayAreaAttrsHalf
pub(super) fn ub0e1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xB0E1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B0E1 STX $0302
    m.set_w(0x302, x);
    // B0E4 STA $0303
    m.set_w(0x303, a);
    // B0E7 LDX #$18
    let t = 0x18;
    x = t; n = t;
    // B0E9 STX $0304
    m.set_w(0x304, x);
    // B0EC LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // B0EE STA $0305,X
    m.set_w(x + 0x0305, a);
    return ub0f1(m, left - 21, a, x, y, n | f & !NZ);
}

pub(super) fn ub0f1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xB0F1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B0F1 LDA $0530,Y
    let t = m.w(y + 0x0530); left -= (y + 0x30 >> 8) as i32;
    a = t; n = t;
    // B0F4 STA $0304,X
    m.set_w(x + 0x0304, a);
    // B0F7 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // B0F8 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // B0F9 BNE $B0F1
    if n & 0xFF != 0 { return ub0f1(m, left - 16, a, x, y, n | f & !NZ); }
    // B0FB RTS
    let Some(t) = m.pull_return() else { return out(m, left - 15, a, x, y, n | f & !NZ, 0xB0FB) }; return to(m, left - 21, a, x, y, n | f & !NZ, t);
}

/// ModeALeaveCellar_Init
pub(super) fn ub0fc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xB0FC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B0FC LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // B0FE JSR $E5E2
    m.push(0xB1); m.push(0x00);
    return bank7::ue5e2(m, left - 9, a, x, y, n | f & !NZ);
}

/// Mode_InitSubroom_Sub0
pub(super) fn ub117(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xB117); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B117 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // B119 STA $E9
    m.set_w(0xE9, a);
    // B11B STA $EE
    m.set_w(0xEE, a);
    // B11D LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // B11F BNE $B127
    if n & 0xFF != 0 { return ub127(m, left - 14, a, x, y, n | f & !NZ); }
    // B121 JSR $B127
    m.push(0xB1); m.push(0x23);
    return ub127(m, left - 19, a, x, y, n | f & !NZ);
}

pub(super) fn ub124(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xB124); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B124 JMP $83B2
    return u83b2(m, left - 3, a, x, y, f);
}

/// Mode_InitSubroom_DrawSpritesAndAdvanceSubmode
pub(super) fn ub127(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xB127); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B127 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // B129 JMP $EA3D
    return bank7::uea3d(m, left - 8, a, x, y, n | f & !NZ);
}

/// Mode9Cellar_Init_Sub5_TransferAttrs
pub(super) fn ub12c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xB12C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B12C LDA #$26
    let t = 0x26;
    a = t; n = t;
    return ub12e(m, left - 2, a, x, y, n | f & !NZ);
}

/// Mode_InitSubroom_SelectTransferBuf
pub(super) fn ub12e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xB12E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B12E STA $14
    m.set_w(0x14, a);
    return ub130(m, left - 3, a, x, y, f);
}

/// Mode_InitSubroom_AdvanceSubmode
pub(super) fn ub130(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB130); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B130 INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // B132 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0xB132) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// Mode9Cellar_Init_Sub1_FadeOutLevel
pub(super) fn ub133(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xB133); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B133 LDA #$00
    let t = 0x00;
    a = t; n = t;
    return ub135(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn ub135(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB135); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B135 LDY $10
    let t = m.w(0x10);
    y = t; n = t;
    // B137 BEQ $B130
    if n & 0xFF == 0 { return ub130(m, left - 6, a, x, y, n | f & !NZ); }
    // B139 JSR $87B3
    m.push(0xB1); m.push(0x3B);
    return u87b3(m, left - 11, a, x, y, n | f & !NZ);
}

/// Mode_InitSubroom_AnimateFade
pub(super) fn ub13c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xB13C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B13C LDY $10
    let t = m.w(0x10);
    y = t; n = t;
    // B13E BEQ $B130
    if n & 0xFF == 0 { return ub130(m, left - 6, a, x, y, n | f & !NZ); }
    // B140 JMP $8CFB
    return u8cfb(m, left - 8, a, x, y, n | f & !NZ);
}

/// Mode9Cellar_Init_Sub6_FadeInCellar
pub(super) fn ub143(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xB143); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B143 LDA #$A0
    let t = 0xA0;
    a = t; n = t;
    // B145 BNE $B135
    if n & 0xFF != 0 { return ub135(m, left - 5, a, x, y, n | f & !NZ); }
    return ub147(m, left - 4, a, x, y, n | f & !NZ);
}

/// ModeALeaveCellar_Init_Sub2_FadeOutCellar
pub(super) fn ub147(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xB147); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B147 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // B149 BNE $B135
    if n & 0xFF != 0 { return ub135(m, left - 5, a, x, y, n | f & !NZ); }
    return ub14b(m, left - 4, a, x, y, n | f & !NZ);
}

/// ModeALeaveCellar_Init_Sub8_FadeInLevel
pub(super) fn ub14b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xB14B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B14B LDA #$80
    let t = 0x80;
    a = t; n = t;
    // B14D BNE $B135
    if n & 0xFF != 0 { return ub135(m, left - 5, a, x, y, n | f & !NZ); }
    return ub14f(m, left - 4, a, x, y, n | f & !NZ);
}

/// ModeBCave_Init_Sub1_CueCavePalettes
pub(super) fn ub14f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xB14F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B14F LDA #$3E
    let t = 0x3E;
    a = t; n = t;
    // B151 BNE $B12E
    if n & 0xFF != 0 { return ub12e(m, left - 5, a, x, y, n | f & !NZ); }
    return ub153(m, left - 4, a, x, y, n | f & !NZ);
}

/// ModeALeaveCellar_Init_Sub1_CueLevelPalettes
pub(super) fn ub153(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xB153); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B153 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // B155 BNE $B130
    if n & 0xFF != 0 { return ub130(m, left - 6, a, x, y, n | f & !NZ); }
    // B157 JMP $EA2B
    return bank7::uea2b(m, left - 8, a, x, y, n | f & !NZ);
}

/// ModeALeaveCellar_Init_SubA_GoToMode4
pub(super) fn ub15a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB15A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B15A JSR $B0B6
    m.push(0xB1); m.push(0x5C);
    return ub0b6(m, left - 6, a, x, y, f);
}

pub(super) fn ub15d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xB15D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B15D LDA #$00
    let t = 0x00;
    a = t; n = t;
    // B15F STA $13
    m.set_w(0x13, a);
    // B161 LDA #$04
    let t = 0x04;
    a = t; n = t;
    // B163 STA $12
    m.set_w(0x12, a);
    // B165 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | f & !NZ, 0xB165) }; return to(m, left - 16, a, x, y, n | f & !NZ, t);
}

/// ModeALeaveCellar_Init_Sub6_FillAttrsTransferTopHalf
pub(super) fn ub166(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB166); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B166 LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    // B168 JMP $B16D
    return ub16d(m, left - 6, a, x, y, n | f & !NZ);
}

/// ModeBCave_Init_Sub5_FillAttrsTransferTopHalf
pub(super) fn ub16b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xB16B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B16B LDA #$44
    let t = 0x44;
    a = t; n = t;
    return ub16d(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn ub16d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB16D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B16D JSR $83D7
    m.push(0xB1); m.push(0x6F);
    return u83d7(m, left - 6, a, x, y, f);
}

pub(super) fn ub170(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xB170); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B170 JMP $B009
    return ub009(m, left - 3, a, x, y, f);
}

/// Mode_InitSubroom_TransferBottomHalfAttrs
pub(super) fn ub173(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB173); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B173 JSR $B010
    m.push(0xB1); m.push(0x75);
    return ub010(m, left - 6, a, x, y, f);
}

pub(super) fn ub176(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xB176); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B176 JMP $B17B
    return ub17b(m, left - 3, a, x, y, f);
}

/// Mode_InitSubroom_TransferBottomHalfAttrs@DisableSprite0Check
pub(super) fn ub17b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB17B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B17B LDA #$00
    let t = 0x00;
    a = t; n = t;
    // B17D STA $E3
    m.set_w(0xE3, a);
    // B17F RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0xB17F) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// ModeBCave_Init_Sub8_WalkIn
pub(super) fn ub180(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xB180); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B180 LDA $0394
    let t = m.w(0x394);
    a = t; n = t;
    // B183 BEQ $B194
    if n & 0xFF == 0 { return ub194(m, left - 7, a, x, y, n | f & !NZ); }
    // B185 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // B187 STA $03F8
    m.set_w(0x3F8, a);
    // B18A STA $0F
    m.set_w(0x0F, a);
    // B18C LDX #$00
    let t = 0x00;
    x = t; n = t;
    // B18E JSR $F08D
    m.push(0xB1); m.push(0x90);
    return bank7::uf08d(m, left - 24, a, x, y, n | f & !NZ);
}

pub(super) fn ub191(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xB191); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B191 JMP $EDC5
    return bank7::uedc5(m, left - 3, a, x, y, f);
}

/// ModeBCave_Init_Sub8_WalkIn@StartUpdate
pub(super) fn ub194(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xB194); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B194 JMP $EADD
    return bank7::ueadd(m, left - 3, a, x, y, f);
}

/// Mode9Cellar_Init_Sub8_EnterCellar
pub(super) fn ub199(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xB199); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B199 LDA $13
    let t = m.w(0x13);
    a = t; n = t;
    // B19B PHA
    m.push(a);
    // B19C JSR $87C6
    m.push(0xB1); m.push(0x9E);
    return u87c6(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn ub19f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB19F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B19F JSR $B0B6
    m.push(0xB1); m.push(0xA1);
    return ub0b6(m, left - 6, a, x, y, f);
}

pub(super) fn ub1a2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0xB1A2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B1A2 PLA
    a = m.pull(); n = a;
    // B1A3 STA $13
    m.set_w(0x13, a);
    // B1A5 LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // B1A7 LDX #$00
    let t = 0x00;
    x = t; n = t;
    // B1A9 LDA $0527
    let t = m.w(0x527);
    a = t; n = t;
    // B1AC CMP $687E,Y
    let t = m.s(y + 0x087E); left -= (y + 0x7E >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B1AF BEQ $B1B2
    if n & 0xFF == 0 { return ub1b2(m, left - 23, a, x, y, n | c << 16 | f & V); }
    // B1B1 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    return ub1b2(m, left - 24, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub1b2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 43 { return out(m, left, a, x, y, f, 0xB1B2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B1B2 LDA $B197,X
    let t = m.p(x + 0x17197); left -= (x + 0x97 >> 8) as i32;
    a = t; n = t;
    // B1B5 STA $70
    m.set_w(0x70, a);
    // B1B7 LDA #$41
    let t = 0x41;
    a = t; n = t;
    // B1B9 STA $84
    m.set_w(0x84, a);
    // B1BB LDA #$04
    let t = 0x04;
    a = t; n = t;
    // B1BD STA $98
    m.set_w(0x98, a);
    // B1BF LDA #$E4
    let t = 0xE4;
    a = t; n = t;
    // B1C1 STA $0394
    m.set_w(0x394, a);
    // B1C4 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // B1C6 STA $11
    m.set_w(0x11, a);
    // B1C8 STA $53
    m.set_w(0x53, a);
    // B1CA INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // B1CC RTS
    let Some(t) = m.pull_return() else { return out(m, left - 36, a, x, y, n | f & !NZ, 0xB1CC) }; return to(m, left - 42, a, x, y, n | f & !NZ, t);
}

/// Mode9Cellar_Init_Sub9_WalkIn
pub(super) fn ub1cd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xB1CD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B1CD LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // B1CF STA $03F8
    m.set_w(0x3F8, a);
    // B1D2 JSR $EDA0
    m.push(0xB1); m.push(0xD4);
    return bank7::ueda0(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn ub1d5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xB1D5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B1D5 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // B1D7 CMP #$5D
    let t = 0x5D;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B1D9 BNE $B1E5
    if n & 0xFF != 0 { return ub1e5(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // B1DB LDA #$00
    let t = 0x00;
    a = t; n = t;
    // B1DD STA $AC
    m.set_w(0xAC, a);
    // B1DF LDA #$01
    let t = 0x01;
    a = t; n = t;
    // B1E1 STA $5A
    m.set_w(0x5A, a);
    // B1E3 STA $11
    m.set_w(0x11, a);
    return ub1e5(m, left - 20, a, x, y, n | c << 16 | f & V);
}

/// Mode9Cellar_Init_Sub9_WalkIn@Exit
pub(super) fn ub1e5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB1E5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B1E5 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB1E5) }; return to(m, left - 6, a, x, y, f, t);
}

/// World_FillHearts
pub(super) fn ub1e6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0xB1E6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B1E6 LDA $63
    let t = m.w(0x63);
    a = t; n = t;
    // B1E8 BEQ $B213
    if n & 0xFF == 0 { return ub213(m, left - 7, a, x, y, n | f & !NZ); }
    // B1EA LDA #$10
    let t = 0x10;
    a = t; n = t;
    // B1EC STA $0604
    m.set_w(0x604, a);
    // B1EF LDA $0670
    let t = m.w(0x670);
    a = t; n = t;
    // B1F2 CMP #$F8
    let t = 0xF8;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B1F4 BCS $B1FD
    if c != 0 { return ub1fd(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // B1F6 CLC
    c = 0;
    // B1F7 ADC #$06
    let t = 0x06;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B1F9 STA $0670
    m.set_w(0x670, a);
    // B1FC RTS
    let Some(t) = m.pull_return() else { return out(m, left - 27, a, x, y, n | c << 16 | v, 0xB1FC) }; return to(m, left - 33, a, x, y, n | c << 16 | v, t);
}

/// World_FillHearts@CompleteHeart
pub(super) fn ub1fd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xB1FD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B1FD LDA #$00
    let t = 0x00;
    a = t; n = t;
    // B1FF STA $0670
    m.set_w(0x670, a);
    // B202 JSR $746C
    m.push(0xB2); m.push(0x04);
    return to(m, left - 12, a, x, y, n | f & !NZ, 0x746C);
}

pub(super) fn ub205(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xB205); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B205 BNE $B214
    if n & 0xFF != 0 { return ub214(m, left - 3, a, x, y, f); }
    // B207 DEC $0670
    let i = 0x670; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // B20A LDA #$00
    let t = 0x00;
    a = t; n = t;
    // B20C STA $052E
    m.set_w(0x52E, a);
    // B20F STA $63
    m.set_w(0x63, a);
    // B211 STA $E0
    m.set_w(0xE0, a);
    return ub213(m, left - 20, a, x, y, n | f & !NZ);
}

/// World_FillHearts@Exit
pub(super) fn ub213(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB213); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B213 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB213) }; return to(m, left - 6, a, x, y, f, t);
}

/// World_FillHearts@IncHearts
pub(super) fn ub214(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xB214); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B214 INC $066F
    let i = 0x66F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // B217 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | f & !NZ, 0xB217) }; return to(m, left - 12, a, x, y, n | f & !NZ, t);
}

/// Submenu_CueTransferRowUW
pub(super) fn ub23a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xB23A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B23A LDA $5E
    let t = m.w(0x5E);
    a = t; n = t;
    // B23C BMI $B25A
    if n & N != 0 { return ub25a(m, left - 6, a, x, y, n | f & !NZ); }
    // B23E LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // B23F TAY
    y = a; n = y;
    // B240 BCS $B25B
    if c != 0 { return ub25b(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // B242 CMP #$0D
    let t = 0x0D;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B244 BCS $B24C
    if c != 0 { return ub24c(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // B246 LDA $B218,Y
    let t = m.p(y + 0x17218); left -= (y + 0x18 >> 8) as i32;
    a = t; n = t;
    return ub249(m, left - 19, a, x, y, n | c << 16 | f & V);
}

/// Submenu_CueTransferRowUW@SelectTransferBuf
pub(super) fn ub249(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xB249); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B249 JMP $B291
    return ub291(m, left - 3, a, x, y, f);
}

/// Submenu_CueTransferRowUW@CheckBottomEdge
pub(super) fn ub24c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xB24C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B24C CMP #$15
    let t = 0x15;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B24E BNE $B255
    if n & 0xFF != 0 { return ub255(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // B250 LDA #$42
    let t = 0x42;
    a = t; n = t;
    // B252 JMP $B249
    return ub249(m, left - 9, a, x, y, n | c << 16 | f & V);
}

/// Submenu_CueTransferRowUW@WriteMapRow
pub(super) fn ub255(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB255); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B255 JSR $B57F
    m.push(0xB2); m.push(0x57);
    return ub57f(m, left - 6, a, x, y, f);
}

/// Submenu_DecScrollProgress
pub(super) fn ub258(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xB258); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B258 DEC $5E
    let i = 0x5E; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return ub25a(m, left - 5, a, x, y, n | f & !NZ);
}

/// Submenu_CueTransferRowUW_Return
pub(super) fn ub25a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB25A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B25A RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB25A) }; return to(m, left - 6, a, x, y, f, t);
}

/// Submenu_WriteBlankRowTransferRecord
pub(super) fn ub25b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xB25B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B25B LDA #$28
    let t = 0x28;
    a = t; n = t;
    // B25D STA $0302
    m.set_w(0x302, a);
    // B260 LDA #$C0
    let t = 0xC0;
    a = t; n = t;
    return ub262(m, left - 8, a, x, y, n | f & !NZ);
}

/// Submenu_WriteBlankRowTransferRecord@Add20H
pub(super) fn ub262(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xB262); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B262 CLC
    c = 0;
    // B263 ADC #$20
    let t = 0x20;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B265 BCC $B26A
    if c == 0 { return ub26a(m, left - 7, a, x, y, n | c << 16 | v); }
    // B267 INC $0302
    let i = 0x302; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ub26a(m, left - 12, a, x, y, n | c << 16 | v);
}

pub(super) fn ub26a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0xB26A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B26A DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // B26B BPL $B262
    if n & N == 0 { return ub262(m, left - 5, a, x, y, n | f & !NZ); }
    // B26D STA $0303
    m.set_w(0x303, a);
    // B270 LDA #$60
    let t = 0x60;
    a = t; n = t;
    // B272 STA $0304
    m.set_w(0x304, a);
    // B275 LDA #$24
    let t = 0x24;
    a = t; n = t;
    // B277 STA $0305
    m.set_w(0x305, a);
    // B27A LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // B27C STA $0306
    m.set_w(0x306, a);
    // B27F JMP $B258
    return ub258(m, left - 29, a, x, y, n | f & !NZ);
}

/// Submenu_CueTransferRowOW
pub(super) fn ub282(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xB282); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B282 LDA $5E
    let t = m.w(0x5E);
    a = t; n = t;
    // B284 BMI $B295
    if n & N != 0 { return ub295(m, left - 6, a, x, y, n | f & !NZ); }
    // B286 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // B287 TAY
    y = a; n = y;
    // B288 BCS $B25B
    if c != 0 { return ub25b(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // B28A CMP #$15
    let t = 0x15;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B28C BCS $B293
    if c != 0 { return ub293(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // B28E LDA $B225,Y
    let t = m.p(y + 0x17225); left -= (y + 0x25 >> 8) as i32;
    a = t; n = t;
    return ub291(m, left - 19, a, x, y, n | c << 16 | f & V);
}

/// Submenu_SelectTransferBufAndDecScrollProgress
pub(super) fn ub291(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xB291); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B291 STA $14
    m.set_w(0x14, a);
    return ub293(m, left - 3, a, x, y, f);
}

pub(super) fn ub293(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xB293); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B293 DEC $5E
    let i = 0x5E; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return ub295(m, left - 5, a, x, y, n | f & !NZ);
}

/// Submenu_CueTransferRowOW_Return
pub(super) fn ub295(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB295); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B295 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB295) }; return to(m, left - 6, a, x, y, f, t);
}

/// Link_HandleInput
pub(super) fn ub29a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB29A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B29A LDA $AC
    let t = m.w(0xAC);
    a = t; n = t;
    // B29C BNE $B2BA
    if n & 0xFF != 0 { return ub2ba(m, left - 6, a, x, y, n | f & !NZ); }
    // B29E JSR $8D8C
    m.push(0xB2); m.push(0xA0);
    return u8d8c(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ub2a1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xB2A1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B2A1 LDA $4C
    let t = m.w(0x4C);
    a = t; n = t;
    // B2A3 ORA $052E
    let t = m.w(0x52E);
    a |= t; n = a;
    // B2A6 BNE $B2B1
    if n & 0xFF != 0 { return ub2b1(m, left - 10, a, x, y, n | f & !NZ); }
    // B2A8 LDA $F8
    let t = m.w(0xF8);
    a = t; n = t;
    // B2AA AND #$80
    let t = 0x80;
    a &= t; n = a;
    // B2AC BEQ $B2B1
    if n & 0xFF == 0 { return ub2b1(m, left - 17, a, x, y, n | f & !NZ); }
    // B2AE JSR $8E00
    m.push(0xB2); m.push(0xB0);
    return u8e00(m, left - 22, a, x, y, n | f & !NZ);
}

pub(super) fn ub2b1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xB2B1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B2B1 LDA $F8
    let t = m.w(0xF8);
    a = t; n = t;
    // B2B3 AND #$40
    let t = 0x40;
    a &= t; n = a;
    // B2B5 BEQ $B2BA
    if n & 0xFF == 0 { return ub2ba(m, left - 8, a, x, y, n | f & !NZ); }
    // B2B7 JSR $8E1C
    m.push(0xB2); m.push(0xB9);
    return u8e1c(m, left - 13, a, x, y, n | f & !NZ);
}

/// Link_HandleInput@CheckMovement
pub(super) fn ub2ba(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xB2BA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B2BA LDX #$00
    let t = 0x00;
    x = t; n = t;
    // B2BC LDA $C0
    let t = m.w(0xC0);
    a = t; n = t;
    // B2BE BNE $B2FC
    if n & 0xFF != 0 { return ub2fc(m, left - 8, a, x, y, n | f & !NZ); }
    // B2C0 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // B2C2 BEQ $B2C7
    if n & 0xFF == 0 { return ub2c7(m, left - 13, a, x, y, n | f & !NZ); }
    // B2C4 JSR $913F
    m.push(0xB2); m.push(0xC6);
    return u913f(m, left - 18, a, x, y, n | f & !NZ);
}

pub(super) fn ub2c7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xB2C7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B2C7 LDA $0394
    let t = m.w(0x394);
    a = t; n = t;
    // B2CA BEQ $B2CF
    if n & 0xFF == 0 { return ub2cf(m, left - 7, a, x, y, n | f & !NZ); }
    // B2CC JMP $B38D
    return ub38d(m, left - 9, a, x, y, n | f & !NZ);
}

/// Link_ModifyDirAtGridPoint
pub(super) fn ub2cf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB2CF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B2CF STA $0B
    m.set_w(0x0B, a);
    // B2D1 STA $0C
    m.set_w(0x0C, a);
    // B2D3 STA $57
    m.set_w(0x57, a);
    // B2D5 LDY #$03
    let t = 0x03;
    y = t; n = t;
    return ub2d7(m, left - 11, a, x, y, n | f & !NZ);
}

/// Link_ModifyDirAtGridPoint@LoopDir
pub(super) fn ub2d7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xB2D7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B2D7 LDA $03F8
    let t = m.w(0x3F8);
    a = t; n = t;
    // B2DA AND $6DC3,Y
    let t = m.s(y + 0x0DC3); left -= (y + 0xC3 >> 8) as i32;
    a &= t; n = a;
    // B2DD BEQ $B2F5
    if n & 0xFF == 0 { return ub2f5(m, left - 11, a, x, y, n | f & !NZ); }
    // B2DF STA $0F
    m.set_w(0x0F, a);
    // B2E1 TYA
    a = y; n = a;
    // B2E2 PHA
    m.push(a);
    // B2E3 INC $0B
    let i = 0x0B; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // B2E5 JSR $EDFA
    m.push(0xB2); m.push(0xE7);
    return bank7::uedfa(m, left - 29, a, x, y, n | f & !NZ);
}

pub(super) fn ub2e8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xB2E8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B2E8 CMP $034A
    let t = m.w(0x34A);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B2EB BCS $B2F3
    if c != 0 { return ub2f3(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // B2ED LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // B2EF STA $0D
    m.set_w(0x0D, a);
    // B2F1 INC $0C
    let i = 0x0C; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ub2f3(m, left - 17, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub2f3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB2F3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B2F3 PLA
    a = m.pull(); n = a;
    // B2F4 TAY
    y = a; n = y;
    return ub2f5(m, left - 6, a, x, y, n | f & !NZ);
}

/// Link_ModifyDirAtGridPoint@NextLoopDir
pub(super) fn ub2f5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xB2F5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B2F5 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // B2F6 BPL $B2D7
    if n & N == 0 { return ub2d7(m, left - 5, a, x, y, n | f & !NZ); }
    // B2F8 LDY $0B
    let t = m.w(0x0B);
    y = t; n = t;
    // B2FA BNE $B2FD
    if n & 0xFF != 0 { return ub2fd(m, left - 10, a, x, y, n | f & !NZ); }
    return ub2fc(m, left - 9, a, x, y, n | f & !NZ);
}

/// Link_HandleInput_Return
pub(super) fn ub2fc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB2FC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B2FC RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB2FC) }; return to(m, left - 6, a, x, y, f, t);
}

/// Link_ModifyDirAtGridPoint_HaveInput
pub(super) fn ub2fd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xB2FD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B2FD LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // B2FF CPY #$01
    let t = 0x01;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // B301 BEQ $B35F
    if n & 0xFF == 0 { return ub35f(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // B303 LDA $0C
    let t = m.w(0x0C);
    a = t; n = t;
    // B305 BNE $B30A
    if n & 0xFF != 0 { return ub30a(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // B307 JMP $B3AB
    return ub3ab(m, left - 15, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub30a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0xB30A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B30A TAY
    y = a; n = y;
    // B30B INC $57
    let i = 0x57; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // B30D LDX #$00
    let t = 0x00;
    x = t; n = t;
    // B30F LDA $0D
    let t = m.w(0x0D);
    a = t; n = t;
    // B311 CPY #$01
    let t = 0x01;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // B313 BEQ $B35F
    if n & 0xFF == 0 { return ub35f(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // B315 LDY $10
    let t = m.w(0x10);
    y = t; n = t;
    // B317 BEQ $B35F
    if n & 0xFF == 0 { return ub35f(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // B319 LDY $70
    let t = m.w(0x70);
    y = t; n = t;
    // B31B CPY #$20
    let t = 0x20;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // B31D BEQ $B323
    if n & 0xFF == 0 { return ub323(m, left - 29, a, x, y, n | c << 16 | f & V); }
    // B31F CPY #$D0
    let t = 0xD0;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // B321 BNE $B333
    if n & 0xFF != 0 { return ub333(m, left - 33, a, x, y, n | c << 16 | f & V); }
    return ub323(m, left - 32, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub323(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xB323); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B323 LDY $84
    let t = m.w(0x84);
    y = t; n = t;
    // B325 CPY #$85
    let t = 0x85;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // B327 BNE $B34D
    if n & 0xFF != 0 { return ub34d(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // B329 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // B32B AND #$04
    let t = 0x04;
    a &= t; n = a;
    // B32D BEQ $B34D
    if n & 0xFF == 0 { return ub34d(m, left - 15, a, x, y, n | c << 16 | f & V); }
    return ub32f(m, left - 14, a, x, y, n | c << 16 | f & V);
}

/// Link_ModifyDirAtGridPoint_HaveInput@SetLinkDirToObjDir
pub(super) fn ub32f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB32F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B32F LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // B331 BNE $B35F
    if n & 0xFF != 0 { return ub35f(m, left - 6, a, x, y, n | f & !NZ); }
    return ub333(m, left - 5, a, x, y, n | f & !NZ);
}

/// Link_ModifyDirAtGridPoint_HaveInput@CheckGoStraightFlag
pub(super) fn ub333(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 32 { return out(m, left, a, x, y, f, 0xB333); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B333 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // B335 LDX $56
    let t = m.w(0x56);
    x = t; n = t;
    // B337 BEQ $B34D
    if n & 0xFF == 0 { return ub34d(m, left - 9, a, x, y, n | f & !NZ); }
    // B339 LDY $10
    let t = m.w(0x10);
    y = t; n = t;
    // B33B BEQ $B35F
    if n & 0xFF == 0 { return ub35f(m, left - 14, a, x, y, n | f & !NZ); }
    // B33D LDY $70
    let t = m.w(0x70);
    y = t; n = t;
    // B33F CPY #$78
    let t = 0x78;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // B341 BNE $B35F
    if n & 0xFF != 0 { return ub35f(m, left - 21, a, x, y, n | c << 16 | f & V); }
    // B343 LDY $84
    let t = m.w(0x84);
    y = t; n = t;
    // B345 CPY #$5D
    let t = 0x5D;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // B347 BNE $B35F
    if n & 0xFF != 0 { return ub35f(m, left - 28, a, x, y, n | c << 16 | f & V); }
    // B349 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // B34B BEQ $B32F
    if n & 0xFF == 0 { return ub32f(m, left - 32, a, x, y, n | c << 16 | f & V); }
    return ub34d(m, left - 31, a, x, y, n | c << 16 | f & V);
}

/// Link_ModifyDirAtGridPoint_HaveInput@TurnPerpendicular
pub(super) fn ub34d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB34D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B34D LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // B34F INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // B350 JSR $7013
    m.push(0xB3); m.push(0x52);
    return to(m, left - 11, a, x, y, n | f & !NZ, 0x7013);
}

pub(super) fn ub353(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xB353); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B353 LDA $03F8
    let t = m.w(0x3F8);
    a = t; n = t;
    // B356 PHA
    m.push(a);
    // B357 AND $B296,Y
    let t = m.p(y + 0x17296); left -= (y + 0x96 >> 8) as i32;
    a &= t; n = a;
    // B35A STA $0C
    m.set_w(0x0C, a);
    // B35C PLA
    a = m.pull(); n = a;
    // B35D EOR $0C
    let t = m.w(0x0C);
    a ^= t; n = a;
    return ub35f(m, left - 21, a, x, y, n | f & !NZ);
}

/// Link_ModifyDirAtGridPoint_HaveInput@SetLinkDirAndSpeed
pub(super) fn ub35f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xB35F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B35F STX $56
    m.set_w(0x56, x);
    // B361 JSR $B3A9
    m.push(0xB3); m.push(0x63);
    return ub3a9(m, left - 9, a, x, y, f);
}

pub(super) fn ub364(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xB364); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B364 LDX #$00
    let t = 0x00;
    x = t; n = t;
    return ub366(m, left - 2, a, x, y, n | f & !NZ);
}

/// Link_InitSpeed
pub(super) fn ub366(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xB366); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B366 LDA #$60
    let t = 0x60;
    a = t; n = t;
    // B368 STA $00
    m.set_w(0x00, a);
    // B36A LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // B36C BNE $B387
    if n & 0xFF != 0 { return ub387(m, left - 11, a, x, y, n | f & !NZ); }
    // B36E LDA $049E
    let t = m.w(0x49E);
    a = t; n = t;
    // B371 CMP #$74
    let t = 0x74;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B373 BEQ $B379
    if n & 0xFF == 0 { return ub379(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // B375 CMP #$75
    let t = 0x75;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B377 BNE $B387
    if n & 0xFF != 0 { return ub387(m, left - 23, a, x, y, n | c << 16 | f & V); }
    return ub379(m, left - 22, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub379(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xB379); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B379 LDA #$30
    let t = 0x30;
    a = t; n = t;
    // B37B STA $00
    m.set_w(0x00, a);
    // B37D CMP $03BC
    let t = m.w(0x3BC);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B380 BEQ $B387
    if n & 0xFF == 0 { return ub387(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // B382 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // B384 STA $03A8
    m.set_w(0x3A8, a);
    return ub387(m, left - 17, a, x, y, n | c << 16 | f & V);
}

/// Link_InitSpeed@SetSpeed
pub(super) fn ub387(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xB387); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B387 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // B389 STA $03BC
    m.set_w(0x3BC, a);
    return ub38c(m, left - 7, a, x, y, n | f & !NZ);
}

pub(super) fn ub38c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB38C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B38C RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB38C) }; return to(m, left - 6, a, x, y, f, t);
}

/// Link_ModifyDirOnGridLine
pub(super) fn ub38d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xB38D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B38D LDA $03F8
    let t = m.w(0x3F8);
    a = t; n = t;
    // B390 BEQ $B38C
    if n & 0xFF == 0 { return ub38c(m, left - 7, a, x, y, n | f & !NZ); }
    // B392 JSR $7013
    m.push(0xB3); m.push(0x94);
    return to(m, left - 12, a, x, y, n | f & !NZ, 0x7013);
}

pub(super) fn ub395(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xB395); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B395 LDA $6DC3,Y
    let t = m.s(y + 0x0DC3); left -= (y + 0xC3 >> 8) as i32;
    a = t; n = t;
    // B398 CMP $98
    let t = m.w(0x98);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B39A BEQ $B366
    if n & 0xFF == 0 { return ub366(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // B39C ORA $98
    let t = m.w(0x98);
    a |= t; n = a;
    // B39E CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B3A0 BEQ $B3A6
    if n & 0xFF == 0 { return ub3a6(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // B3A2 CMP #$0C
    let t = 0x0C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B3A4 BNE $B3AF
    if n & 0xFF != 0 { return ub3af(m, left - 21, a, x, y, n | c << 16 | f & V); }
    return ub3a6(m, left - 20, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub3a6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xB3A6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B3A6 LDA $6DC3,Y
    let t = m.s(y + 0x0DC3); left -= (y + 0xC3 >> 8) as i32;
    a = t; n = t;
    return ub3a9(m, left - 4, a, x, y, n | f & !NZ);
}

/// Link_SetDirAndInputDir
pub(super) fn ub3a9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xB3A9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B3A9 STA $98
    m.set_w(0x98, a);
    return ub3ab(m, left - 3, a, x, y, f);
}

/// Link_SetInputDir
pub(super) fn ub3ab(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xB3AB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B3AB STA $03F8
    m.set_w(0x3F8, a);
    // B3AE RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, f, 0xB3AE) }; return to(m, left - 10, a, x, y, f, t);
}

pub(super) fn ub3af(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xB3AF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B3AF LDA $57
    let t = m.w(0x57);
    a = t; n = t;
    // B3B1 BNE $B366
    if n & 0xFF != 0 { return ub366(m, left - 6, a, x, y, n | f & !NZ); }
    // B3B3 LDA $0394
    let t = m.w(0x394);
    a = t; n = t;
    // B3B6 JSR $701F
    m.push(0xB3); m.push(0xB8);
    return to(m, left - 15, a, x, y, n | f & !NZ, 0x701F);
}

pub(super) fn ub3b9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xB3B9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B3B9 PHA
    m.push(a);
    // B3BA LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // B3BC JSR $7013
    m.push(0xB3); m.push(0xBE);
    return to(m, left - 12, a, x, y, n | f & !NZ, 0x7013);
}

pub(super) fn ub3bf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0xB3BF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B3BF STA $01
    m.set_w(0x01, a);
    // B3C1 PLA
    a = m.pull(); n = a;
    // B3C2 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B3C4 BCS $B3F3
    if c != 0 { return ub3f3(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // B3C6 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // B3C8 AND #$0A
    let t = 0x0A;
    a &= t; n = a;
    // B3CA BEQ $B3D3
    if n & 0xFF == 0 { return ub3d3(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // B3CC LDA $0394
    let t = m.w(0x394);
    a = t; n = t;
    // B3CF BPL $B3F3
    if n & N == 0 { return ub3f3(m, left - 25, a, x, y, n | c << 16 | f & V); }
    // B3D1 BMI $B3D8
    if n & N != 0 { return ub3d8(m, left - 27, a, x, y, n | c << 16 | f & V); }
    return ub3d3(m, left - 26, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub3d3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xB3D3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B3D3 LDA $0394
    let t = m.w(0x394);
    a = t; n = t;
    // B3D6 BMI $B3F3
    if n & N != 0 { return ub3f3(m, left - 7, a, x, y, n | f & !NZ); }
    return ub3d8(m, left - 6, a, x, y, n | f & !NZ);
}

/// Link_SetInputDir@ReverseDir
pub(super) fn ub3d8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xB3D8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B3D8 LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // B3DA STA $98
    m.set_w(0x98, a);
    // B3DC LDA #$08
    let t = 0x08;
    a = t; n = t;
    // B3DE LDY $0394
    let t = m.w(0x394);
    y = t; n = t;
    // B3E1 BMI $B3E5
    if n & N != 0 { return ub3e5(m, left - 15, a, x, y, n | f & !NZ); }
    // B3E3 LDA #$F8
    let t = 0xF8;
    a = t; n = t;
    return ub3e5(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn ub3e5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB3E5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B3E5 PHA
    m.push(a);
    // B3E6 TYA
    a = y; n = a;
    // B3E7 JSR $7021
    m.push(0xB3); m.push(0xE9);
    return to(m, left - 11, a, x, y, n | f & !NZ, 0x7021);
}

pub(super) fn ub3ea(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xB3EA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B3EA STA $01
    m.set_w(0x01, a);
    // B3EC PLA
    a = m.pull(); n = a;
    // B3ED SEC
    c = 1;
    // B3EE SBC $01
    let t = m.w(0x01);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B3F0 STA $0394
    m.set_w(0x394, a);
    return ub3f3(m, left - 16, a, x, y, n | c << 16 | v);
}

/// Link_SetInputDir@Exit
pub(super) fn ub3f3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB3F3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B3F3 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB3F3) }; return to(m, left - 6, a, x, y, f, t);
}

/// Warp_CheckUnderLink
pub(super) fn ub3f4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0xB3F4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B3F4 LDA $5A
    let t = m.w(0x5A);
    a = t; n = t;
    // B3F6 ORA $0394
    let t = m.w(0x394);
    a |= t; n = a;
    // B3F9 BNE $B46E
    if n & 0xFF != 0 { return ub46e(m, left - 11, a, x, y, n | f & !NZ); }
    // B3FB LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // B3FD BNE $B40D
    if n & 0xFF != 0 { return ub40d(m, left - 16, a, x, y, n | f & !NZ); }
    // B3FF LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    // B401 CMP #$22
    let t = 0x22;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B403 BNE $B40D
    if n & 0xFF != 0 { return ub40d(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // B405 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // B407 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // B409 BNE $B46E
    if n & 0xFF != 0 { return ub46e(m, left - 29, a, x, y, n | c << 16 | f & V); }
    // B40B BEQ $B413
    if n & 0xFF == 0 { return ub413(m, left - 31, a, x, y, n | c << 16 | f & V); }
    return ub40d(m, left - 30, a, x, y, n | c << 16 | f & V);
}

/// Warp_CheckUnderLink@EnsureSquareX
pub(super) fn ub40d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xB40D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B40D LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // B40F AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // B411 BNE $B46E
    if n & 0xFF != 0 { return ub46e(m, left - 8, a, x, y, n | f & !NZ); }
    return ub413(m, left - 7, a, x, y, n | f & !NZ);
}

/// Warp_CheckUnderLink@EnsureSquareY
pub(super) fn ub413(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xB413); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B413 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // B415 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // B417 CMP #$0D
    let t = 0x0D;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B419 BNE $B46E
    if n & 0xFF != 0 { return ub46e(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // B41B JSR $EDF4
    m.push(0xB4); m.push(0x1D);
    return bank7::uedf4(m, left - 15, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub41e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xB41E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B41E LDA $049E
    let t = m.w(0x49E);
    a = t; n = t;
    // B421 LDY $10
    let t = m.w(0x10);
    y = t; n = t;
    // B423 BEQ $B46F
    if n & 0xFF == 0 { return ub46f(m, left - 10, a, x, y, n | f & !NZ); }
    // B425 CMP #$70
    let t = 0x70;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B427 BCC $B46E
    if c == 0 { return ub46e(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // B429 CMP #$74
    let t = 0x74;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B42B BCS $B46E
    if c != 0 { return ub46e(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // B42D JSR $B464
    m.push(0xB4); m.push(0x2F);
    return ub464(m, left - 23, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub430(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xB430); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B430 LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    // B432 STA $0527
    m.set_w(0x527, a);
    // B435 LDX #$FF
    let t = 0xFF;
    x = t; n = t;
    return ub437(m, left - 9, a, x, y, n | f & !NZ);
}

pub(super) fn ub437(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0xB437); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B437 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // B438 LDA $6BB2,X
    let t = m.s(x + 0x0BB2); left -= (x + 0xB2 >> 8) as i32;
    a = t; n = t;
    // B43B TAY
    y = a; n = y;
    // B43C LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    // B43E CMP $687E,Y
    let t = m.s(y + 0x087E); left -= (y + 0x7E >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B441 BEQ $B448
    if n & 0xFF == 0 { return ub448(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // B443 CMP $68FE,Y
    let t = m.s(y + 0x08FE); left -= (y + 0xFE >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B446 BNE $B437
    if n & 0xFF != 0 { return ub437(m, left - 24, a, x, y, n | c << 16 | f & V); }
    return ub448(m, left - 23, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub448(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xB448); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B448 STY $EB
    m.set_w(0xEB, y);
    // B44A LDA #$09
    let t = 0x09;
    a = t; n = t;
    return ub44c(m, left - 5, a, x, y, n | f & !NZ);
}

/// Warp_StartStairsMode
pub(super) fn ub44c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xB44C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B44C STA $5B
    m.set_w(0x5B, a);
    // B44E CMP #$09
    let t = 0x09;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B450 BEQ $B45A
    if n & 0xFF == 0 { return ub45a(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // B452 JSR $6EE9
    m.push(0xB4); m.push(0x54);
    return to(m, left - 13, a, x, y, n | c << 16 | f & V, 0x6EE9);
}

pub(super) fn ub455(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xB455); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B455 STA $0602
    m.set_w(0x602, a);
    // B458 STA $3C
    m.set_w(0x3C, a);
    return ub45a(m, left - 7, a, x, y, f);
}

pub(super) fn ub45a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB45A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B45A LDA #$10
    let t = 0x10;
    a = t; n = t;
    // B45C STA $12
    m.set_w(0x12, a);
    // B45E JSR $B559
    m.push(0xB4); m.push(0x60);
    return ub559(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ub461(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xB461); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B461 JMP $8F61
    return u8f61(m, left - 3, a, x, y, f);
}

/// RoomHistory_SaveKillCount
pub(super) fn ub464(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xB464); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B464 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // B466 BNE $B46B
    if n & 0xFF != 0 { return ub46b(m, left - 6, a, x, y, n | f & !NZ); }
    // B468 JMP $90E5
    return u90e5(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ub46b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB46B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B46B JSR $92D7
    m.push(0xB4); m.push(0x6D);
    return u92d7(m, left - 6, a, x, y, f);
}

/// Warp_CheckUnderLink_Return
pub(super) fn ub46e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB46E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B46E RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB46E) }; return to(m, left - 6, a, x, y, f, t);
}

/// Warp_HandleOW
pub(super) fn ub46f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0xB46F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B46F STA $65
    m.set_w(0x65, a);
    // B471 CMP #$24
    let t = 0x24;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B473 BEQ $B486
    if n & 0xFF == 0 { return ub486(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // B475 CMP #$88
    let t = 0x88;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B477 BEQ $B486
    if n & 0xFF == 0 { return ub486(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // B479 CMP #$70
    let t = 0x70;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B47B BCC $B46E
    if c == 0 { return ub46e(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // B47D CMP #$74
    let t = 0x74;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B47F BCS $B46E
    if c != 0 { return ub46e(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // B481 LDA #$70
    let t = 0x70;
    a = t; n = t;
    // B483 STA $049E
    m.set_w(0x49E, a);
    return ub486(m, left - 25, a, x, y, n | c << 16 | f & V);
}

/// Warp_HandleOW@GoUnderground
pub(super) fn ub486(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB486); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B486 JSR $B464
    m.push(0xB4); m.push(0x88);
    return ub464(m, left - 6, a, x, y, f);
}

pub(super) fn ub489(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xB489); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B489 LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // B48B LDA $68FE,Y
    let t = m.s(y + 0x08FE); left -= (y + 0xFE >> 8) as i32;
    a = t; n = t;
    // B48E AND #$FC
    let t = 0xFC;
    a &= t; n = a;
    // B490 CMP #$40
    let t = 0x40;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B492 BCC $B49F
    if c == 0 { return ub49f(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // B494 LDY #$0B
    let t = 0x0B;
    y = t; n = t;
    // B496 CMP #$50
    let t = 0x50;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B498 BNE $B49B
    if n & 0xFF != 0 { return ub49b(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // B49A INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return ub49b(m, left - 21, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub49b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xB49B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B49B TYA
    a = y; n = a;
    // B49C JMP $B44C
    return ub44c(m, left - 5, a, x, y, n | f & !NZ);
}

/// Warp_HandleOW@LoadLevel
pub(super) fn ub49f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xB49F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B49F LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // B4A0 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // B4A1 STA $10
    m.set_w(0x10, a);
    // B4A3 LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    // B4A5 STA $0526
    m.set_w(0x526, a);
    // B4A8 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // B4AA BNE $B44C
    if n & 0xFF != 0 { return ub44c(m, left - 19, a, x, y, n | c << 16 | f & V); }
    return ub4ac(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Save_InitSaveRam
pub(super) fn ub4ac(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xB4AC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B4AC LDA $6001
    let t = m.s(0x0001);
    a = t; n = t;
    // B4AF CMP #$5A
    let t = 0x5A;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B4B1 BNE $B4BA
    if n & 0xFF != 0 { return ub4ba(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // B4B3 LDA $7FFF
    let t = m.s(0x1FFF);
    a = t; n = t;
    // B4B6 CMP #$A5
    let t = 0xA5;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B4B8 BEQ $B4E6
    if n & 0xFF == 0 { return ub4e6(m, left - 17, a, x, y, n | c << 16 | f & V); }
    return ub4ba(m, left - 16, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub4ba(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0xB4BA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B4BA LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // B4BC STA $652A
    m.set_s(0x052A, a);
    // B4BF STA $652B
    m.set_s(0x052B, a);
    // B4C2 STA $652C
    m.set_s(0x052C, a);
    // B4C5 LDA #$65
    let t = 0x65;
    a = t; n = t;
    // B4C7 STA $01
    m.set_w(0x01, a);
    // B4C9 LDA #$30
    let t = 0x30;
    a = t; n = t;
    // B4CB STA $00
    m.set_w(0x00, a);
    // B4CD LDY #$00
    let t = 0x00;
    y = t; n = t;
    return ub4cf(m, left - 26, a, x, y, n | f & !NZ);
}

/// Save_InitSaveRam@ClearByte
pub(super) fn ub4cf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0xB4CF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B4CF LDA #$00
    let t = 0x00;
    a = t; n = t;
    // B4D1 STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 2, a, x, y, n | f & !NZ, 0xB4D1) }
    // B4D3 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // B4D5 CLC
    c = 0;
    // B4D6 ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B4D8 STA $00
    m.set_w(0x00, a);
    // B4DA LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // B4DC ADC #$00
    let t = 0x00;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B4DE STA $01
    m.set_w(0x01, a);
    // B4E0 CMP #$80
    let t = 0x80;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B4E2 BNE $B4CF
    if n & 0xFF != 0 { return ub4cf(m, left - 31, a, x, y, n | c << 16 | v); }
    // B4E4 SEC
    c = 1;
    // B4E5 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 32, a, x, y, n | c << 16 | v, 0xB4E5) }; return to(m, left - 38, a, x, y, n | c << 16 | v, t);
}

/// Save_InitSaveRam@ReturnFalse
pub(super) fn ub4e6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xB4E6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B4E6 CLC
    c = 0;
    // B4E7 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 2, a, x, y, f & !C | c << 16, 0xB4E7) }; return to(m, left - 8, a, x, y, f & !C | c << 16, t);
}

/// Reset_ClearRam
pub(super) fn ub4e8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xB4E8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B4E8 LDA #$07
    let t = 0x07;
    a = t; n = t;
    // B4EA LDY #$FE
    let t = 0xFE;
    y = t; n = t;
    // B4EC JSR $E608
    m.push(0xB4); m.push(0xEE);
    return bank7::ue608(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn ub4ef(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xB4EF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B4EF LDA #$00
    let t = 0x00;
    a = t; n = t;
    // B4F1 STA $F7
    m.set_w(0xF7, a);
    // B4F3 STA $F5
    m.set_w(0xF5, a);
    // B4F5 STA $F6
    m.set_w(0xF6, a);
    // B4F7 STA $F3
    m.set_w(0xF3, a);
    // B4F9 LDY #$EF
    let t = 0xEF;
    y = t; n = t;
    return ub4fb(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn ub4fb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 36 { return out(m, left, a, x, y, f, 0xB4FB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B4FB STA $0000,Y
    m.set_w(y + 0x0000, a);
    // B4FE DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // B4FF CPY #$FF
    let t = 0xFF;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // B501 BNE $B4FB
    if n & 0xFF != 0 { return ub4fb(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // B503 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // B505 STA $0525
    m.set_w(0x525, a);
    // B508 STA $18
    m.set_w(0x18, a);
    // B50A LDA #$01
    let t = 0x01;
    a = t; n = t;
    // B50C STA $0636
    m.set_w(0x636, a);
    // B50F STA $0637
    m.set_w(0x637, a);
    // B512 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 30, a, x, y, n | c << 16 | f & V, 0xB512) }; return to(m, left - 36, a, x, y, n | c << 16 | f & V, t);
}

/// Room_CalcNoNextRoom
pub(super) fn ub517(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB517); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B517 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // B519 STA $E7
    m.set_w(0xE7, a);
    // B51B RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0xB51B) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

pub(super) fn ub51c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xB51C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B51C ASL $00
    let i = 0x00; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    // B51E DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // B51F JMP $B528
    return ub528(m, left - 10, a, x, y, n | c << 16 | f & V);
}

/// Room_CalcNextRoomForDoor
pub(super) fn ub522(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xB522); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B522 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // B524 STA $00
    m.set_w(0x00, a);
    // B526 LDX #$03
    let t = 0x03;
    x = t; n = t;
    return ub528(m, left - 7, a, x, y, n | f & !NZ);
}

pub(super) fn ub528(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xB528); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B528 LDA $E7
    let t = m.w(0xE7);
    a = t; n = t;
    // B52A BIT $00
    let t = m.w(0x00);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // B52C BEQ $B51C
    if n & 0xFF == 0 { return ub51c(m, left - 9, a, x, y, n | c << 16 | v); }
    // B52E JSR $E85A
    m.push(0xB5); m.push(0x30);
    return bank7::ue85a(m, left - 14, a, x, y, n | c << 16 | v);
}

pub(super) fn ub531(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0xB531); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B531 STA $04E4
    m.set_w(0x4E4, a);
    // B534 LDA $B513,X
    let t = m.p(x + 0x17513); left -= (x + 0x13 >> 8) as i32;
    a = t; n = t;
    // B537 CLC
    c = 0;
    // B538 ADC $EB
    let t = m.w(0xEB);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B53A STA $EC
    m.set_w(0xEC, a);
    // B53C LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // B53E BNE $B543
    if n & 0xFF != 0 { return ub543(m, left - 22, a, x, y, n | c << 16 | v); }
    // B540 JSR $752F
    m.push(0xB5); m.push(0x42);
    return to(m, left - 27, a, x, y, n | c << 16 | v, 0x752F);
}

pub(super) fn ub543(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB543); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B543 LDA $EC
    let t = m.w(0xEC);
    a = t; n = t;
    // B545 BPL $B559
    if n & N == 0 { return ub559(m, left - 6, a, x, y, n | f & !NZ); }
    return ub547(m, left - 5, a, x, y, n | f & !NZ);
}

/// Mode_LeaveLevelToOW
pub(super) fn ub547(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB547); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B547 JSR $EBA3
    m.push(0xB5); m.push(0x49);
    return bank7::ueba3(m, left - 6, a, x, y, f);
}

pub(super) fn ub54a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xB54A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B54A STA $E7
    m.set_w(0xE7, a);
    // B54C STA $10
    m.set_w(0x10, a);
    // B54E LDA #$02
    let t = 0x02;
    a = t; n = t;
    // B550 STA $12
    m.set_w(0x12, a);
    // B552 STA $5A
    m.set_w(0x5A, a);
    // B554 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // B556 STA $0604
    m.set_w(0x604, a);
    return ub559(m, left - 20, a, x, y, n | f & !NZ);
}

/// Ppu_ClearGrayscaleInMask
pub(super) fn ub559(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xB559); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B559 LDA $FE
    let t = m.w(0xFE);
    a = t; n = t;
    // B55B AND #$FE
    let t = 0xFE;
    a &= t; n = a;
    // B55D STA $FE
    m.set_w(0xFE, a);
    // B55F RTS
    let Some(t) = m.pull_return() else { return out(m, left - 8, a, x, y, n | f & !NZ, 0xB55F) }; return to(m, left - 14, a, x, y, n | f & !NZ, t);
}

/// Room_CalcNextRoomByDir
pub(super) fn ub560(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xB560); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B560 LDX #$01
    let t = 0x01;
    x = t; n = t;
    // B562 STX $00
    m.set_w(0x00, x);
    // B564 LDX #$03
    let t = 0x03;
    x = t; n = t;
    return ub566(m, left - 7, a, x, y, n | f & !NZ);
}

pub(super) fn ub566(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xB566); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B566 BIT $00
    let t = m.w(0x00);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // B568 BNE $B570
    if n & 0xFF != 0 { return ub570(m, left - 6, a, x, y, n | c << 16 | v); }
    // B56A ASL $00
    let i = 0x00; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    // B56C DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // B56D JMP $B566
    return ub566(m, left - 15, a, x, y, n | c << 16 | v);
}

pub(super) fn ub570(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xB570); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B570 LDA $B513,X
    let t = m.p(x + 0x17513); left -= (x + 0x13 >> 8) as i32;
    a = t; n = t;
    // B573 CLC
    c = 0;
    // B574 ADC $EB
    let t = m.w(0xEB);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B576 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 9, a, x, y, n | c << 16 | v, 0xB576) }; return to(m, left - 15, a, x, y, n | c << 16 | v, t);
}

/// Submenu_WriteSheetMapRowTransferRecord
pub(super) fn ub57f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xB57F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B57F LDY #$10
    let t = 0x10;
    y = t; n = t;
    // B581 LDA $5E
    let t = m.w(0x5E);
    a = t; n = t;
    // B583 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // B584 TAX
    x = a; n = x;
    // B585 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // B587 STA $0305,Y
    m.set_w(y + 0x0305, a);
    // B58A LDA #$10
    let t = 0x10;
    a = t; n = t;
    // B58C STA $0304
    m.set_w(0x304, a);
    // B58F LDA #$28
    let t = 0x28;
    a = t; n = t;
    // B591 STA $0302
    m.set_w(0x302, a);
    // B594 LDA #$EC
    let t = 0xEC;
    a = t; n = t;
    return ub596(m, left - 30, a, x, y, n | c << 16 | f & V);
}

/// Submenu_WriteSheetMapRowTransferRecord@Add20H
pub(super) fn ub596(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xB596); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B596 CLC
    c = 0;
    // B597 ADC #$20
    let t = 0x20;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B599 BCC $B59E
    if c == 0 { return ub59e(m, left - 7, a, x, y, n | c << 16 | v); }
    // B59B INC $0302
    let i = 0x302; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ub59e(m, left - 12, a, x, y, n | c << 16 | v);
}

pub(super) fn ub59e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xB59E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B59E DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // B59F BPL $B596
    if n & N == 0 { return ub596(m, left - 5, a, x, y, n | f & !NZ); }
    // B5A1 STA $0303
    m.set_w(0x303, a);
    // B5A4 LDA $5D
    let t = m.w(0x5D);
    a = t; n = t;
    // B5A6 PHA
    m.push(a);
    return ub5a7(m, left - 14, a, x, y, n | f & !NZ);
}

pub(super) fn ub5a7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB5A7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B5A7 JSR $B608
    m.push(0xB5); m.push(0xA9);
    return ub608(m, left - 6, a, x, y, f);
}

pub(super) fn ub5aa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xB5AA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B5AA DEC $5D
    let i = 0x5D; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // B5AC DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // B5AD BNE $B5A7
    if n & 0xFF != 0 { return ub5a7(m, left - 10, a, x, y, n | f & !NZ); }
    // B5AF PLA
    a = m.pull(); n = a;
    // B5B0 SEC
    c = 1;
    // B5B1 SBC #$10
    let t = 0x10;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B5B3 STA $5D
    m.set_w(0x5D, a);
    // B5B5 LDX $6BAB
    let t = m.s(0x0BAB);
    x = t; n = t;
    return ub5b8(m, left - 24, a, x, y, n | c << 16 | v);
}

/// Submenu_WriteSheetMapRowTransferRecord@Rotate
pub(super) fn ub5b8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB5B8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B5B8 BEQ $B5D1
    if n & 0xFF == 0 { return ub5d1(m, left - 3, a, x, y, f); }
    // B5BA LDA $0314
    let t = m.w(0x314);
    a = t; n = t;
    // B5BD PHA
    m.push(a);
    // B5BE LDY #$0E
    let t = 0x0E;
    y = t; n = t;
    return ub5c0(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ub5c0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0xB5C0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B5C0 LDA $0305,Y
    let t = m.w(y + 0x0305); left -= (y + 0x05 >> 8) as i32;
    a = t; n = t;
    // B5C3 STA $0306,Y
    m.set_w(y + 0x0306, a);
    // B5C6 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // B5C7 BPL $B5C0
    if n & N == 0 { return ub5c0(m, left - 14, a, x, y, n | f & !NZ); }
    // B5C9 PLA
    a = m.pull(); n = a;
    // B5CA STA $0305
    m.set_w(0x305, a);
    // B5CD DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // B5CE JMP $B5B8
    return ub5b8(m, left - 26, a, x, y, n | f & !NZ);
}

/// Submenu_WriteSheetMapRowTransferRecord@DoneRotate
pub(super) fn ub5d1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xB5D1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B5D1 LDA $5E
    let t = m.w(0x5E);
    a = t; n = t;
    // B5D3 SEC
    c = 1;
    // B5D4 SBC #$1A
    let t = 0x1A;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B5D6 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // B5D7 TAX
    x = a; n = x;
    // B5D8 LDY #$0F
    let t = 0x0F;
    y = t; n = t;
    return ub5da(m, left - 13, a, x, y, n | c << 16 | v);
}

/// Submenu_WriteSheetMapRowTransferRecord@MaskRooms
pub(super) fn ub5da(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xB5DA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B5DA LDA $6BBD,Y
    let t = m.s(y + 0x0BBD); left -= (y + 0xBD >> 8) as i32;
    a = t; n = t;
    // B5DD AND $B577,X
    let t = m.p(x + 0x17577); left -= (x + 0x77 >> 8) as i32;
    a &= t; n = a;
    // B5E0 BNE $B5E7
    if n & 0xFF != 0 { return ub5e7(m, left - 11, a, x, y, n | f & !NZ); }
    // B5E2 LDA #$F5
    let t = 0xF5;
    a = t; n = t;
    // B5E4 STA $0305,Y
    m.set_w(y + 0x0305, a);
    return ub5e7(m, left - 17, a, x, y, n | f & !NZ);
}

pub(super) fn ub5e7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xB5E7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B5E7 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // B5E8 BPL $B5DA
    if n & N == 0 { return ub5da(m, left - 5, a, x, y, n | f & !NZ); }
    // B5EA RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, n | f & !NZ, 0xB5EA) }; return to(m, left - 10, a, x, y, n | f & !NZ, t);
}

/// Inv_HasCompass
pub(super) fn ub5eb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xB5EB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B5EB LDX #$10
    let t = 0x10;
    x = t; n = t;
    // B5ED BNE $B5F1
    if n & 0xFF != 0 { return ub5f1(m, left - 5, a, x, y, n | f & !NZ); }
    return ub5ef(m, left - 4, a, x, y, n | f & !NZ);
}

/// Inv_HasMap
pub(super) fn ub5ef(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xB5EF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B5EF LDX #$11
    let t = 0x11;
    x = t; n = t;
    return ub5f1(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn ub5f1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xB5F1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B5F1 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // B5F3 BEQ $B607
    if n & 0xFF == 0 { return ub607(m, left - 7, a, x, y, n | f & !NZ); }
    // B5F5 SEC
    c = 1;
    // B5F6 SBC #$01
    let t = 0x01;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B5F8 CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B5FA BCC $B5FE
    if c == 0 { return ub5fe(m, left - 14, a, x, y, n | c << 16 | v); }
    // B5FC INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // B5FD INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    return ub5fe(m, left - 17, a, x, y, n | c << 16 | v);
}

pub(super) fn ub5fe(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xB5FE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B5FE AND #$07
    let t = 0x07;
    a &= t; n = a;
    // B600 TAY
    y = a; n = y;
    // B601 LDA $0657,X
    let t = m.w(x + 0x0657); left -= (x + 0x57 >> 8) as i32;
    a = t; n = t;
    // B604 AND $E6BE,Y
    let t = m.p(y + 0x1E6BE); left -= (y + 0xBE >> 8) as i32;
    a &= t; n = a;
    return ub607(m, left - 12, a, x, y, n | f & !NZ);
}

/// Inv_HasMap@Exit
pub(super) fn ub607(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB607); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B607 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB607) }; return to(m, left - 6, a, x, y, f, t);
}

/// Submenu_WriteScanningMapRoomMark
pub(super) fn ub608(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB608); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B608 TYA
    a = y; n = a;
    // B609 PHA
    m.push(a);
    // B60A JSR $E6CE
    m.push(0xB6); m.push(0x0C);
    return bank7::ue6ce(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ub60d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0xB60D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B60D LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    // B60F PHA
    m.push(a);
    // B610 LDA $5D
    let t = m.w(0x5D);
    a = t; n = t;
    // B612 STA $EB
    m.set_w(0xEB, a);
    // B614 LDA #$13
    let t = 0x13;
    a = t; n = t;
    // B616 STA $033F
    m.set_w(0x33F, a);
    // B619 LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // B61B LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 21, a, x, y, n | f & !NZ, 0xB61B) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // B61D AND #$20
    let t = 0x20;
    a &= t; n = a;
    // B61F BEQ $B632
    if n & 0xFF == 0 { return ub632(m, left - 31, a, x, y, n | f & !NZ); }
    // B621 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // B623 STA $02
    m.set_w(0x02, a);
    // B625 LDX #$03
    let t = 0x03;
    x = t; n = t;
    return ub627(m, left - 37, a, x, y, n | f & !NZ);
}

pub(super) fn ub627(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB627); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B627 JSR $A3F6
    m.push(0xB6); m.push(0x29);
    return ua3f6(m, left - 6, a, x, y, f);
}

pub(super) fn ub62a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB62A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B62A JSR $B641
    m.push(0xB6); m.push(0x2C);
    return ub641(m, left - 6, a, x, y, f);
}

pub(super) fn ub62d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xB62D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B62D DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // B62E LSR $02
    let i = 0x02; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    // B630 BNE $B627
    if n & 0xFF != 0 { return ub627(m, left - 10, a, x, y, n | c << 16 | f & V); }
    return ub632(m, left - 9, a, x, y, n | c << 16 | f & V);
}

/// Submenu_WriteScanningMapRoomMark@WriteMapTile
pub(super) fn ub632(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 32 { return out(m, left, a, x, y, f, 0xB632); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B632 PLA
    a = m.pull(); n = a;
    // B633 STA $EB
    m.set_w(0xEB, a);
    // B635 PLA
    a = m.pull(); n = a;
    // B636 TAY
    y = a; n = y;
    // B637 LDA $033F
    let t = m.w(0x33F);
    a = t; n = t;
    // B63A CLC
    c = 0;
    // B63B ADC #$E2
    let t = 0xE2;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B63D STA $0304,Y
    m.set_w(y + 0x0304, a);
    // B640 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 26, a, x, y, n | c << 16 | v, 0xB640) }; return to(m, left - 32, a, x, y, n | c << 16 | v, t);
}

/// Door_ShiftOpenDoorwayMask
pub(super) fn ub641(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0xB641); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B641 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // B643 PHA
    m.push(a);
    // B644 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B646 BCC $B665
    if c == 0 { return ub665(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // B648 TXA
    a = x; n = a;
    // B649 PHA
    m.push(a);
    // B64A TYA
    a = y; n = a;
    // B64B PHA
    m.push(a);
    // B64C JSR $E6CE
    m.push(0xB6); m.push(0x4E);
    return bank7::ue6ce(m, left - 25, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub64f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB64F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B64F CLC
    c = 0;
    // B650 AND $E6BE,X
    let t = m.p(x + 0x1E6BE); left -= (x + 0xBE >> 8) as i32;
    a &= t; n = a;
    // B653 BEQ $B656
    if n & 0xFF == 0 { return ub656(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // B655 SEC
    c = 1;
    return ub656(m, left - 10, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub656(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xB656); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B656 PLA
    a = m.pull(); n = a;
    // B657 TAY
    y = a; n = y;
    // B658 PLA
    a = m.pull(); n = a;
    // B659 TAX
    x = a; n = x;
    return ub65a(m, left - 12, a, x, y, n | f & !NZ);
}

/// Door_ShiftOpenDoorwayMask@ShiftIntoMask
pub(super) fn ub65a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xB65A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B65A LDA $033F,Y
    let t = m.w(y + 0x033F); left -= (y + 0x3F >> 8) as i32;
    a = t; n = t;
    // B65D ROL A
    let t = a; let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; a = t; n = t;
    // B65E AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // B660 STA $033F,Y
    m.set_w(y + 0x033F, a);
    // B663 PLA
    a = m.pull(); n = a;
    // B664 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 17, a, x, y, n | c << 16 | f & V, 0xB664) }; return to(m, left - 23, a, x, y, n | c << 16 | f & V, t);
}

/// Door_ShiftOpenDoorwayMask@ByDoorType
pub(super) fn ub665(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xB665); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B665 CMP #$00
    let t = 0x00;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B667 BEQ $B65A
    if n & 0xFF == 0 { return ub65a(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // B669 CLC
    c = 0;
    // B66A BCC $B65A
    if c == 0 { return ub65a(m, left - 9, a, x, y, n | c << 16 | f & V); }
    return ub66c(m, left - 8, a, x, y, n | c << 16 | f & V);
}

/// Door_AddRoomFlagsToOpenedDoors
pub(super) fn ub66c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB66C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B66C JSR $E6CE
    m.push(0xB6); m.push(0x6E);
    return bank7::ue6ce(m, left - 6, a, x, y, f);
}

pub(super) fn ub66f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xB66F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B66F LDX #$03
    let t = 0x03;
    x = t; n = t;
    return ub671(m, left - 2, a, x, y, n | f & !NZ);
}

/// Door_AddRoomFlagsToOpenedDoors@LoopDoorBit
pub(super) fn ub671(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xB671); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B671 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xB671) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // B673 AND $E6BE,X
    let t = m.p(x + 0x1E6BE); left -= (x + 0xBE >> 8) as i32;
    a &= t; n = a;
    // B676 BEQ $B67C
    if n & 0xFF == 0 { return ub67c(m, left - 12, a, x, y, n | f & !NZ); }
    // B678 ORA $EE
    let t = m.w(0xEE);
    a |= t; n = a;
    // B67A STA $EE
    m.set_w(0xEE, a);
    return ub67c(m, left - 17, a, x, y, n | f & !NZ);
}

pub(super) fn ub67c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xB67C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B67C DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // B67D BPL $B671
    if n & N == 0 { return ub671(m, left - 5, a, x, y, n | f & !NZ); }
    // B67F RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, n | f & !NZ, 0xB67F) }; return to(m, left - 10, a, x, y, n | f & !NZ, t);
}

/// Unused_SplitRoomId
pub(super) fn ub680(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xB680); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B680 LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    // B682 PHA
    m.push(a);
    // B683 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // B685 TAY
    y = a; n = y;
    // B686 PLA
    a = m.pull(); n = a;
    // B687 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // B688 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // B689 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // B68A LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // B68B TAX
    x = a; n = x;
    // B68C RTS
    let Some(t) = m.pull_return() else { return out(m, left - 24, a, x, y, n | c << 16 | f & V, 0xB68C) }; return to(m, left - 30, a, x, y, n | c << 16 | f & V, t);
}

/// Room_IsDark_Bank5
pub(super) fn ub68d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xB68D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B68D LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // B68F BEQ $B696
    if n & 0xFF == 0 { return ub696(m, left - 6, a, x, y, n | f & !NZ); }
    // B691 LDA $6A7E,Y
    let t = m.s(y + 0x0A7E); left -= (y + 0x7E >> 8) as i32;
    a = t; n = t;
    // B694 AND #$80
    let t = 0x80;
    a &= t; n = a;
    return ub696(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ub696(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB696); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B696 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB696) }; return to(m, left - 6, a, x, y, f, t);
}

/// Submenu_DrawItems
pub(super) fn ub6a7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xB6A7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B6A7 LDX #$1E
    let t = 0x1E;
    x = t; n = t;
    return ub6a9(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn ub6a9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xB6A9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B6A9 LDA $0657,X
    let t = m.w(x + 0x0657); left -= (x + 0x57 >> 8) as i32;
    a = t; n = t;
    // B6AC BNE $B6B5
    if n & 0xFF != 0 { return ub6b5(m, left - 7, a, x, y, n | f & !NZ); }
    // B6AE DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // B6AF CPX #$1C
    let t = 0x1C;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // B6B1 BNE $B6A9
    if n & 0xFF != 0 { return ub6a9(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // B6B3 BEQ $B6C2
    if n & 0xFF == 0 { return ub6c2(m, left - 15, a, x, y, n | c << 16 | f & V); }
    return ub6b5(m, left - 14, a, x, y, n | c << 16 | f & V);
}

/// Submenu_DrawItems@FoundBoomerang
pub(super) fn ub6b5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xB6B5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B6B5 LDA #$36
    let t = 0x36;
    a = t; n = t;
    // B6B7 STA $01
    m.set_w(0x01, a);
    // B6B9 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // B6BB STA $00
    m.set_w(0x00, a);
    // B6BD TXA
    a = x; n = a;
    // B6BE TAY
    y = a; n = y;
    // B6BF JSR $E735
    m.push(0xB6); m.push(0xC1);
    return bank7::ue735(m, left - 20, a, x, y, n | f & !NZ);
}

/// Submenu_DrawItems@DrawOtherItems
pub(super) fn ub6c2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xB6C2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B6C2 LDX #$01
    let t = 0x01;
    x = t; n = t;
    return ub6c4(m, left - 2, a, x, y, n | f & !NZ);
}

/// Submenu_DrawItems@LoopDrawItem
pub(super) fn ub6c4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xB6C4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B6C4 LDA $0657,X
    let t = m.w(x + 0x0657); left -= (x + 0x57 >> 8) as i32;
    a = t; n = t;
    // B6C7 CPX #$10
    let t = 0x10;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // B6C9 BNE $B6D0
    if n & 0xFF != 0 { return ub6d0(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // B6CB JSR $B5EB
    m.push(0xB6); m.push(0xCD);
    return ub5eb(m, left - 14, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub6ce(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xB6CE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B6CE LDX #$10
    let t = 0x10;
    x = t; n = t;
    return ub6d0(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn ub6d0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xB6D0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B6D0 CPX #$11
    let t = 0x11;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // B6D2 BNE $B6D9
    if n & 0xFF != 0 { return ub6d9(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // B6D4 JSR $B5EF
    m.push(0xB6); m.push(0xD6);
    return ub5ef(m, left - 10, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub6d7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xB6D7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B6D7 LDX #$11
    let t = 0x11;
    x = t; n = t;
    return ub6d9(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn ub6d9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xB6D9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B6D9 CMP #$00
    let t = 0x00;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B6DB BEQ $B717
    if n & 0xFF == 0 { return ub717(m, left - 6, a, x, y, n | c << 16 | f & V); }
    // B6DD CPX #$0F
    let t = 0x0F;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // B6DF BNE $B6E6
    if n & 0xFF != 0 { return ub6e6(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // B6E1 LDA $065E
    let t = m.w(0x65E);
    a = t; n = t;
    // B6E4 BNE $B717
    if n & 0xFF != 0 { return ub717(m, left - 16, a, x, y, n | c << 16 | f & V); }
    return ub6e6(m, left - 14, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub6e6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 50 { return out(m, left, a, x, y, f, 0xB6E6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B6E6 TXA
    a = x; n = a;
    // B6E7 PHA
    m.push(a);
    // B6E8 TAY
    y = a; n = y;
    // B6E9 LDA $B697,X
    let t = m.p(x + 0x17697); left -= (x + 0x97 >> 8) as i32;
    a = t; n = t;
    // B6EC STA $00
    m.set_w(0x00, a);
    // B6EE LDA #$36
    let t = 0x36;
    a = t; n = t;
    // B6F0 CPX #$05
    let t = 0x05;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // B6F2 BCC $B710
    if c == 0 { return ub710(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // B6F4 LDA #$46
    let t = 0x46;
    a = t; n = t;
    // B6F6 CPX #$0F
    let t = 0x0F;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // B6F8 BEQ $B710
    if n & 0xFF == 0 { return ub710(m, left - 28, a, x, y, n | c << 16 | f & V); }
    // B6FA CPX #$09
    let t = 0x09;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // B6FC BCC $B710
    if c == 0 { return ub710(m, left - 32, a, x, y, n | c << 16 | f & V); }
    // B6FE LDA #$1E
    let t = 0x1E;
    a = t; n = t;
    // B700 CPX #$10
    let t = 0x10;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // B702 BCC $B710
    if c == 0 { return ub710(m, left - 37, a, x, y, n | c << 16 | f & V); }
    // B704 LDA #$2C
    let t = 0x2C;
    a = t; n = t;
    // B706 STA $00
    m.set_w(0x00, a);
    // B708 LDA #$9E
    let t = 0x9E;
    a = t; n = t;
    // B70A CPX #$11
    let t = 0x11;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // B70C BCC $B710
    if c == 0 { return ub710(m, left - 48, a, x, y, n | c << 16 | f & V); }
    // B70E LDA #$76
    let t = 0x76;
    a = t; n = t;
    return ub710(m, left - 49, a, x, y, n | c << 16 | f & V);
}

/// Submenu_DrawItems@Draw
pub(super) fn ub710(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xB710); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B710 STA $01
    m.set_w(0x01, a);
    // B712 JSR $B81C
    m.push(0xB7); m.push(0x14);
    return ub81c(m, left - 9, a, x, y, f);
}

pub(super) fn ub715(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB715); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B715 PLA
    a = m.pull(); n = a;
    // B716 TAX
    x = a; n = x;
    return ub717(m, left - 6, a, x, y, n | f & !NZ);
}

/// Submenu_DrawItems@NextLoopDrawItem
pub(super) fn ub717(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xB717); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B717 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // B718 CPX #$12
    let t = 0x12;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // B71A BCC $B6C4
    if c == 0 { return ub6c4(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // B71C RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | c << 16 | f & V, 0xB71C) }; return to(m, left - 12, a, x, y, n | c << 16 | f & V, t);
}

/// Submenu_UpdateSelection
pub(super) fn ub726(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xB726); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B726 LDX $0656
    let t = m.w(0x656);
    x = t; n = t;
    // B729 BNE $B739
    if n & 0xFF != 0 { return ub739(m, left - 7, a, x, y, n | f & !NZ); }
    // B72B LDX #$1E
    let t = 0x1E;
    x = t; n = t;
    return ub72d(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ub72d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xB72D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B72D LDA $0657,X
    let t = m.w(x + 0x0657); left -= (x + 0x57 >> 8) as i32;
    a = t; n = t;
    // B730 BNE $B739
    if n & 0xFF != 0 { return ub739(m, left - 7, a, x, y, n | f & !NZ); }
    // B732 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // B733 CPX #$1C
    let t = 0x1C;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // B735 BNE $B72D
    if n & 0xFF != 0 { return ub72d(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // B737 BEQ $B756
    if n & 0xFF == 0 { return ub756(m, left - 15, a, x, y, n | c << 16 | f & V); }
    return ub739(m, left - 14, a, x, y, n | c << 16 | f & V);
}

/// Submenu_UpdateSelection@DrawSelectedItem
pub(super) fn ub739(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xB739); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B739 LDA $0657,X
    let t = m.w(x + 0x0657); left -= (x + 0x57 >> 8) as i32;
    a = t; n = t;
    // B73C BEQ $B756
    if n & 0xFF == 0 { return ub756(m, left - 7, a, x, y, n | f & !NZ); }
    // B73E CPX #$0F
    let t = 0x0F;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // B740 BNE $B749
    if n & 0xFF != 0 { return ub749(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // B742 LDA $065E
    let t = m.w(0x65E);
    a = t; n = t;
    // B745 BNE $B756
    if n & 0xFF != 0 { return ub756(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // B747 LDA #$01
    let t = 0x01;
    a = t; n = t;
    return ub749(m, left - 18, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub749(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xB749); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B749 STA $04
    m.set_w(0x04, a);
    // B74B LDA #$36
    let t = 0x36;
    a = t; n = t;
    // B74D STA $01
    m.set_w(0x01, a);
    // B74F LDA #$40
    let t = 0x40;
    a = t; n = t;
    // B751 STA $00
    m.set_w(0x00, a);
    // B753 JSR $B81C
    m.push(0xB7); m.push(0x55);
    return ub81c(m, left - 19, a, x, y, n | f & !NZ);
}

/// Submenu_UpdateSelection@AfterSelectedItem
pub(super) fn ub756(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xB756); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B756 LDY $0656
    let t = m.w(0x656);
    y = t; n = t;
    // B759 CPY #$0F
    let t = 0x0F;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // B75B BNE $B767
    if n & 0xFF != 0 { return ub767(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // B75D LDY #$07
    let t = 0x07;
    y = t; n = t;
    // B75F LDA $0657,Y
    let t = m.w(y + 0x0657); left -= (y + 0x57 >> 8) as i32;
    a = t; n = t;
    // B762 BEQ $B767
    if n & 0xFF == 0 { return ub767(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // B764 STY $0656
    m.set_w(0x656, y);
    return ub767(m, left - 20, a, x, y, n | c << 16 | f & V);
}

/// Submenu_UpdateSelection@DrawCursor
pub(super) fn ub767(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0xB767); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B767 LDA $B71D,Y
    let t = m.p(y + 0x1771D); left -= (y + 0x1D >> 8) as i32;
    a = t; n = t;
    // B76A STA $021F
    m.set_w(0x21F, a);
    // B76D CLC
    c = 0;
    // B76E ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B770 STA $0223
    m.set_w(0x223, a);
    // B773 LDA #$36
    let t = 0x36;
    a = t; n = t;
    // B775 CPY #$05
    let t = 0x05;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // B777 BCC $B77B
    if c == 0 { return ub77b(m, left - 23, a, x, y, n | c << 16 | v); }
    // B779 LDA #$46
    let t = 0x46;
    a = t; n = t;
    return ub77b(m, left - 24, a, x, y, n | c << 16 | v);
}

pub(super) fn ub77b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 81 { return out(m, left, a, x, y, f, 0xB77B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B77B STA $021C
    m.set_w(0x21C, a);
    // B77E STA $0220
    m.set_w(0x220, a);
    // B781 LDA #$1E
    let t = 0x1E;
    a = t; n = t;
    // B783 STA $021D
    m.set_w(0x21D, a);
    // B786 STA $0221
    m.set_w(0x221, a);
    // B789 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // B78B AND #$08
    let t = 0x08;
    a &= t; n = a;
    // B78D LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // B78E LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // B78F LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // B790 ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B792 STA $021E
    m.set_w(0x21E, a);
    // B795 ORA #$40
    let t = 0x40;
    a |= t; n = a;
    // B797 STA $0222
    m.set_w(0x222, a);
    // B79A LDA $03F8
    let t = m.w(0x3F8);
    a = t; n = t;
    // B79D CMP $EF
    let t = m.w(0xEF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B79F BEQ $B7F1
    if n & 0xFF == 0 { return ub7f1(m, left - 51, a, x, y, n | c << 16 | v); }
    // B7A1 TAX
    x = a; n = x;
    // B7A2 BEQ $B7C8
    if n & 0xFF == 0 { return ub7c8(m, left - 55, a, x, y, n | c << 16 | v); }
    // B7A4 CPX #$04
    let t = 0x04;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // B7A6 BCS $B7C8
    if c != 0 { return ub7c8(m, left - 59, a, x, y, n | c << 16 | v); }
    // B7A8 LDX #$01
    let t = 0x01;
    x = t; n = t;
    // B7AA STX $0602
    m.set_w(0x602, x);
    // B7AD TAX
    x = a; n = x;
    // B7AE LDA $0656
    let t = m.w(0x656);
    a = t; n = t;
    // B7B1 PHA
    m.push(a);
    // B7B2 TXA
    a = x; n = a;
    // B7B3 JSR $B7C8
    m.push(0xB7); m.push(0xB5);
    return ub7c8(m, left - 81, a, x, y, n | c << 16 | v);
}

pub(super) fn ub7b6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xB7B6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B7B6 PLA
    a = m.pull(); n = a;
    // B7B7 CMP $0656
    let t = m.w(0x656);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B7BA BEQ $B7C4
    if n & 0xFF == 0 { return ub7c4(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // B7BC LDY $0656
    let t = m.w(0x656);
    y = t; n = t;
    // B7BF LDA $0657,Y
    let t = m.w(y + 0x0657); left -= (y + 0x57 >> 8) as i32;
    a = t; n = t;
    // B7C2 BNE $B7C7
    if n & 0xFF != 0 { return ub7c7(m, left - 21, a, x, y, n | c << 16 | f & V); }
    return ub7c4(m, left - 20, a, x, y, n | c << 16 | f & V);
}

/// Submenu_UpdateSelection@CancelTune
pub(super) fn ub7c4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB7C4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B7C4 LSR $0602
    let i = 0x602; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    return ub7c7(m, left - 6, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub7c7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB7C7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B7C7 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB7C7) }; return to(m, left - 6, a, x, y, f, t);
}

/// Inv_FindAndSelectOccupiedSlot
pub(super) fn ub7c8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xB7C8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B7C8 STA $EF
    m.set_w(0xEF, a);
    // B7CA LDX #$09
    let t = 0x09;
    x = t; n = t;
    return ub7cc(m, left - 5, a, x, y, n | f & !NZ);
}

/// Inv_FindAndSelectOccupiedSlot_Loop
pub(super) fn ub7cc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB7CC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B7CC JSR $B821
    m.push(0xB7); m.push(0xCE);
    return ub821(m, left - 6, a, x, y, f);
}

pub(super) fn ub7cf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xB7CF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B7CF CPY #$00
    let t = 0x00;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // B7D1 BEQ $B7F2
    if n & 0xFF == 0 { return ub7f2(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // B7D3 CPY #$03
    let t = 0x03;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // B7D5 BEQ $B7E0
    if n & 0xFF == 0 { return ub7e0(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // B7D7 LDA $0657,Y
    let t = m.w(y + 0x0657); left -= (y + 0x57 >> 8) as i32;
    a = t; n = t;
    // B7DA BNE $B7E5
    if n & 0xFF != 0 { return ub7e5(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // B7DC CPY #$07
    let t = 0x07;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // B7DE BEQ $B808
    if n & 0xFF == 0 { return ub808(m, left - 20, a, x, y, n | c << 16 | f & V); }
    return ub7e0(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Inv_FindAndSelectOccupiedSlot_Next
pub(super) fn ub7e0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB7E0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B7E0 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // B7E1 BPL $B7CC
    if n & N == 0 { return ub7cc(m, left - 5, a, x, y, n | f & !NZ); }
    // B7E3 LDY #$00
    let t = 0x00;
    y = t; n = t;
    return ub7e5(m, left - 6, a, x, y, n | f & !NZ);
}

/// Inv_FindAndSelectOccupiedSlot_CheckArrowNeedsBow
pub(super) fn ub7e5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB7E5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B7E5 CPY #$02
    let t = 0x02;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // B7E7 BNE $B7EE
    if n & 0xFF != 0 { return ub7ee(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // B7E9 LDA $065A
    let t = m.w(0x65A);
    a = t; n = t;
    // B7EC BEQ $B7CC
    if n & 0xFF == 0 { return ub7cc(m, left - 11, a, x, y, n | c << 16 | f & V); }
    return ub7ee(m, left - 10, a, x, y, n | c << 16 | f & V);
}

/// Inv_FindAndSelectOccupiedSlot_Store
pub(super) fn ub7ee(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xB7EE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B7EE STY $0656
    m.set_w(0x656, y);
    return ub7f1(m, left - 4, a, x, y, f);
}

/// Inv_FindAndSelectOccupiedSlot_Return
pub(super) fn ub7f1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB7F1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B7F1 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB7F1) }; return to(m, left - 6, a, x, y, f, t);
}

/// Inv_FindAndSelectOccupiedSlot_CheckBoomerangs
pub(super) fn ub7f2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xB7F2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B7F2 LDY #$1E
    let t = 0x1E;
    y = t; n = t;
    return ub7f4(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn ub7f4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xB7F4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B7F4 LDA $0657,Y
    let t = m.w(y + 0x0657); left -= (y + 0x57 >> 8) as i32;
    a = t; n = t;
    // B7F7 BNE $B803
    if n & 0xFF != 0 { return ub803(m, left - 8, a, x, y, n | f & !NZ); }
    // B7F9 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // B7FA CPY #$1C
    let t = 0x1C;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // B7FC BNE $B7F4
    if n & 0xFF != 0 { return ub7f4(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // B7FE LDY #$00
    let t = 0x00;
    y = t; n = t;
    // B800 JMP $B7E0
    return ub7e0(m, left - 17, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub803(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xB803); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B803 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // B805 JMP $B7E5
    return ub7e5(m, left - 5, a, x, y, n | f & !NZ);
}

/// Inv_FindAndSelectOccupiedSlot_CheckLetter
pub(super) fn ub808(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xB808); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B808 LDY #$0F
    let t = 0x0F;
    y = t; n = t;
    // B80A LDA $0657,Y
    let t = m.w(y + 0x0657); left -= (y + 0x57 >> 8) as i32;
    a = t; n = t;
    // B80D BNE $B813
    if n & 0xFF != 0 { return ub813(m, left - 9, a, x, y, n | f & !NZ); }
    // B80F LDY #$07
    let t = 0x07;
    y = t; n = t;
    // B811 BNE $B7E0
    if n & 0xFF != 0 { return ub7e0(m, left - 14, a, x, y, n | f & !NZ); }
    return ub813(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn ub813(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xB813); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B813 LDA $065E
    let t = m.w(0x65E);
    a = t; n = t;
    // B816 BEQ $B7EE
    if n & 0xFF == 0 { return ub7ee(m, left - 8, a, x, y, n | f & !NZ); }
    // B818 LDY #$07
    let t = 0x07;
    y = t; n = t;
    // B81A BNE $B7EE
    if n & 0xFF != 0 { return ub7ee(m, left - 12, a, x, y, n | f & !NZ); }
    return ub81c(m, left - 10, a, x, y, n | f & !NZ);
}

/// Item_DrawInInventoryWithX
pub(super) fn ub81c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xB81C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B81C TXA
    a = x; n = a;
    // B81D TAY
    y = a; n = y;
    // B81E JMP $E735
    return bank7::ue735(m, left - 7, a, x, y, n | f & !NZ);
}

/// Inv_StepItemSlotInSearchDir
pub(super) fn ub821(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xB821); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B821 LDA $EF
    let t = m.w(0xEF);
    a = t; n = t;
    // B823 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // B825 BEQ $B839
    if n & 0xFF == 0 { return ub839(m, left - 8, a, x, y, n | f & !NZ); }
    // B827 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // B828 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // B829 BCS $B82D
    if c != 0 { return ub82d(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // B82B DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // B82C DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    return ub82d(m, left - 17, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub82d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB82D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B82D CPY #$FF
    let t = 0xFF;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // B82F BNE $B833
    if n & 0xFF != 0 { return ub833(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // B831 LDY #$08
    let t = 0x08;
    y = t; n = t;
    return ub833(m, left - 6, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub833(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB833); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B833 CPY #$09
    let t = 0x09;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // B835 BNE $B839
    if n & 0xFF != 0 { return ub839(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // B837 LDY #$00
    let t = 0x00;
    y = t; n = t;
    return ub839(m, left - 6, a, x, y, n | c << 16 | f & V);
}

/// Inv_StepItemSlotInSearchDir@Exit
pub(super) fn ub839(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB839); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B839 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB839) }; return to(m, left - 6, a, x, y, f, t);
}

/// Room_SetUpItemAndPushBlock
pub(super) fn ub83a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xB83A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B83A LDA #$00
    let t = 0x00;
    a = t; n = t;
    // B83C STA $BF
    m.set_w(0xBF, a);
    // B83E LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // B840 BEQ $B889
    if n & 0xFF == 0 { return ub889(m, left - 11, a, x, y, n | f & !NZ); }
    // B842 JSR $7314
    m.push(0xB8); m.push(0x44);
    return to(m, left - 16, a, x, y, n | f & !NZ, 0x7314);
}

pub(super) fn ub845(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xB845); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B845 BNE $B863
    if n & 0xFF != 0 { return ub863(m, left - 3, a, x, y, f); }
    // B847 LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // B849 LDA $6A7E,Y
    let t = m.s(y + 0x0A7E); left -= (y + 0x7E >> 8) as i32;
    a = t; n = t;
    // B84C AND #$1F
    let t = 0x1F;
    a &= t; n = a;
    // B84E CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B850 BNE $B854
    if n & 0xFF != 0 { return ub854(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // B852 DEC $BF
    let i = 0xBF; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return ub854(m, left - 20, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub854(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xB854); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B854 STA $AB
    m.set_w(0xAB, a);
    // B856 LDA $6AFE,Y
    let t = m.s(y + 0x0AFE); left -= (y + 0xFE >> 8) as i32;
    a = t; n = t;
    // B859 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // B85B CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B85D BEQ $B863
    if n & 0xFF == 0 { return ub863(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // B85F CMP #$07
    let t = 0x07;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B861 BNE $B865
    if n & 0xFF != 0 { return ub865(m, left - 18, a, x, y, n | c << 16 | f & V); }
    return ub863(m, left - 17, a, x, y, n | c << 16 | f & V);
}

/// Room_SetUpItemAndPushBlock@Deactivate
pub(super) fn ub863(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xB863); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B863 DEC $BF
    let i = 0xBF; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return ub865(m, left - 5, a, x, y, n | f & !NZ);
}

pub(super) fn ub865(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xB865); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B865 LDA $69FE,Y
    let t = m.s(y + 0x09FE); left -= (y + 0xFE >> 8) as i32;
    a = t; n = t;
    // B868 AND #$40
    let t = 0x40;
    a &= t; n = a;
    // B86A BEQ $B86F
    if n & 0xFF == 0 { return ub86f(m, left - 9, a, x, y, n | f & !NZ); }
    // B86C JSR $A7F1
    m.push(0xB8); m.push(0x6E);
    return ua7f1(m, left - 14, a, x, y, n | f & !NZ);
}

pub(super) fn ub86f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB86F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B86F JSR $718A
    m.push(0xB8); m.push(0x71);
    return to(m, left - 6, a, x, y, f, 0x718A);
}

/// Room_SetUpItemAndPushBlock@StoreLocation
pub(super) fn ub872(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xB872); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B872 STA $83
    m.set_w(0x83, a);
    // B874 STY $97
    m.set_w(0x97, y);
    // B876 LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // B878 LDA $6A7E,Y
    let t = m.s(y + 0x0A7E); left -= (y + 0x7E >> 8) as i32;
    a = t; n = t;
    // B87B AND #$1F
    let t = 0x1F;
    a &= t; n = a;
    // B87D CMP #$1B
    let t = 0x1B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B87F BNE $B888
    if n & 0xFF != 0 { return ub888(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // B881 LDA $83
    let t = m.w(0x83);
    a = t; n = t;
    // B883 SEC
    c = 1;
    // B884 SBC #$08
    let t = 0x08;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B886 STA $83
    m.set_w(0x83, a);
    return ub888(m, left - 29, a, x, y, n | c << 16 | v);
}

pub(super) fn ub888(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB888); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B888 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB888) }; return to(m, left - 6, a, x, y, f, t);
}

/// Room_SetUpItemAndPushBlock@MakeHeartContainerOW
pub(super) fn ub889(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xB889); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B889 LDA #$1A
    let t = 0x1A;
    a = t; n = t;
    // B88B STA $AB
    m.set_w(0xAB, a);
    // B88D LDA #$C0
    let t = 0xC0;
    a = t; n = t;
    // B88F LDY #$90
    let t = 0x90;
    y = t; n = t;
    // B891 LDX $12
    let t = m.w(0x12);
    x = t; n = t;
    // B893 CPX #$05
    let t = 0x05;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // B895 BNE $B89D
    if n & 0xFF != 0 { return ub89d(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // B897 LDX $EB
    let t = m.w(0xEB);
    x = t; n = t;
    // B899 CPX #$5F
    let t = 0x5F;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // B89B BEQ $B872
    if n & 0xFF == 0 { return ub872(m, left - 24, a, x, y, n | c << 16 | f & V); }
    return ub89d(m, left - 23, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub89d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB89D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B89D DEC $BF
    let i = 0xBF; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // B89F RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0xB89F) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

pub(super) fn ubf9b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xBF9B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // BF9B LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    return out(m, left - 2, a, x, y, n | c << 16 | f & V, 0xBF9C);
}

pub(super) fn ubf9f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xBF9F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // BF9F LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    return out(m, left - 2, a, x, y, n | c << 16 | f & V, 0xBFA0);
}

pub(super) fn ubfa3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xBFA3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // BFA3 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    return out(m, left - 2, a, x, y, n | c << 16 | f & V, 0xBFA4);
}

pub(super) fn ubfa7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xBFA7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // BFA7 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    return out(m, left - 2, a, x, y, n | c << 16 | f & V, 0xBFA8);
}

pub(super) fn ubfab(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xBFAB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // BFAB RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xBFAB) }; return to(m, left - 6, a, x, y, f, t);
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
