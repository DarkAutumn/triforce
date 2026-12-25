// Written by `cargo run -p units -- write` from the ROM and zelda-asm's labels; never edited. See `zcore::units`.
use super::*;

/// Cave_Init
pub(super) fn u85d0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x85D0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 85D0 LDA #$78
    let t = 0x78;
    a = t; n = t;
    // 85D2 LDY #$80
    let t = 0x80;
    y = t; n = t;
    // 85D4 JSR $86A3
    m.push(0x85); m.push(0xD6);
    return u86a3(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn u85d7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x85D7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 85D7 LDA $0350
    let t = m.w(0x350);
    a = t; n = t;
    // 85DA CMP #$72
    let t = 0x72;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 85DC BEQ $85EA
    if n & 0xFF == 0 { return u85ea(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 85DE CMP #$71
    let t = 0x71;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 85E0 BEQ $85EA
    if n & 0xFF == 0 { return u85ea(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 85E2 CMP #$7B
    let t = 0x7B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 85E4 BCS $85EA
    if c != 0 { return u85ea(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // 85E6 CMP #$6E
    let t = 0x6E;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 85E8 BCS $85F9
    if c != 0 { return u85f9(m, left - 21, a, x, y, n | c << 16 | f & V); }
    return u85ea(m, left - 20, a, x, y, n | c << 16 | f & V);
}

/// Cave_Init@CheckTaken
pub(super) fn u85ea(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x85EA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 85EA JSR $7314
    m.push(0x85); m.push(0xEC);
    return to(m, left - 6, a, x, y, f, 0x7314);
}

pub(super) fn u85ed(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x85ED); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 85ED BEQ $85F9
    if n & 0xFF == 0 { return u85f9(m, left - 3, a, x, y, f); }
    // 85EF LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 85F1 STA $0350
    m.set_w(0x350, a);
    return u85f4(m, left - 8, a, x, y, n | f & !NZ);
}

/// Link_Unhalt
pub(super) fn u85f4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x85F4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 85F4 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 85F6 STA $AC
    m.set_w(0xAC, a);
    // 85F8 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0x85F8) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// Cave_Init_SetUpTextAndWares
pub(super) fn u85f9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0x85F9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 85F9 LDA $0350
    let t = m.w(0x350);
    a = t; n = t;
    // 85FC SEC
    c = 1;
    // 85FD SBC #$6A
    let t = 0x6A;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 85FF TAY
    y = a; n = y;
    // 8600 LDA $85A2,Y
    let t = m.p(y + 0x045A2); left -= (y + 0xA2 >> 8) as i32;
    a = t; n = t;
    // 8603 PHA
    m.push(a);
    // 8604 AND #$3F
    let t = 0x3F;
    a &= t; n = a;
    // 8606 STA $0415
    m.set_w(0x415, a);
    // 8609 PLA
    a = m.pull(); n = a;
    // 860A AND #$C0
    let t = 0xC0;
    a &= t; n = a;
    // 860C STA $03
    m.set_w(0x03, a);
    // 860E LDA #$FD
    let t = 0xFD;
    a = t; n = t;
    return u8610(m, left - 34, a, x, y, n | c << 16 | v);
}

pub(super) fn u8610(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8610); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8610 CLC
    c = 0;
    // 8611 ADC #$03
    let t = 0x03;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8613 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 8614 BPL $8610
    if n & N == 0 { return u8610(m, left - 9, a, x, y, n | c << 16 | v); }
    // 8616 TAY
    y = a; n = y;
    // 8617 LDX #$00
    let t = 0x00;
    x = t; n = t;
    return u8619(m, left - 12, a, x, y, n | c << 16 | v);
}

/// Cave_Init_SetUpTextAndWares@CopyCaveBytes
pub(super) fn u8619(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 88 { return out(m, left, a, x, y, f, 0x8619); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8619 LDA $6A7E,Y
    let t = m.s(y + 0x0A7E); left -= (y + 0x7E >> 8) as i32;
    a = t; n = t;
    // 861C STA $0422,X
    m.set_w(x + 0x0422, a);
    // 861F AND #$C0
    let t = 0xC0;
    a &= t; n = a;
    // 8621 STA $00,X
    m.set_w(x + 0x00 & 0xFF, a);
    // 8623 LDA $6ABA,Y
    let t = m.s(y + 0x0ABA); left -= (y + 0xBA >> 8) as i32;
    a = t; n = t;
    // 8626 STA $0430,X
    m.set_w(x + 0x0430, a);
    // 8629 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 862A INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 862B CPX #$03
    let t = 0x03;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 862D BNE $8619
    if n & 0xFF != 0 { return u8619(m, left - 33, a, x, y, n | c << 16 | f & V); }
    // 862F LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // 8631 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 8632 ROL A
    let t = a; let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; a = t; n = t;
    // 8633 ROL A
    let t = a; let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; a = t; n = t;
    // 8634 ORA $00
    let t = m.w(0x00);
    a |= t; n = a;
    // 8636 STA $00
    m.set_w(0x00, a);
    // 8638 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 863A LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 863B LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 863C LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 863D LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 863E ORA $00
    let t = m.w(0x00);
    a |= t; n = a;
    // 8640 STA $00
    m.set_w(0x00, a);
    // 8642 LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // 8644 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 8645 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 8646 ORA $00
    let t = m.w(0x00);
    a |= t; n = a;
    // 8648 STA $0413
    m.set_w(0x413, a);
    // 864B AND #$20
    let t = 0x20;
    a &= t; n = a;
    // 864D BEQ $8697
    if n & 0xFF == 0 { return u8697(m, left - 83, a, x, y, n | c << 16 | f & V); }
    // 864F LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 8651 LDY #$06
    let t = 0x06;
    y = t; n = t;
    return u8653(m, left - 86, a, x, y, n | c << 16 | f & V);
}

/// Cave_Init_SetUpTextAndWares@ChoosePermutation
pub(super) fn u8653(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x8653); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8653 CMP $19
    let t = m.w(0x19);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8655 BCC $865D
    if c == 0 { return u865d(m, left - 6, a, x, y, n | c << 16 | f & V); }
    // 8657 SEC
    c = 1;
    // 8658 SBC #$2B
    let t = 0x2B;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 865A DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 865B BNE $8653
    if n & 0xFF != 0 { return u8653(m, left - 14, a, x, y, n | c << 16 | v); }
    return u865d(m, left - 13, a, x, y, n | c << 16 | v);
}

/// Cave_Init_SetUpTextAndWares@FoundPermutation
pub(super) fn u865d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x865D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 865D LDX $85CA,Y
    let t = m.p(y + 0x045CA); left -= (y + 0xCA >> 8) as i32;
    x = t; n = t;
    // 8660 LDY #$02
    let t = 0x02;
    y = t; n = t;
    return u8662(m, left - 6, a, x, y, n | f & !NZ);
}

/// Cave_Init_SetUpTextAndWares@CopyPermutation
pub(super) fn u8662(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 49 { return out(m, left, a, x, y, f, 0x8662); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8662 LDA $85B8,X
    let t = m.p(x + 0x045B8); left -= (x + 0xB8 >> 8) as i32;
    a = t; n = t;
    // 8665 STA $046C,Y
    m.set_w(y + 0x046C, a);
    // 8668 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 8669 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 866A BPL $8662
    if n & N == 0 { return u8662(m, left - 16, a, x, y, n | f & !NZ); }
    // 866C LDA $1A
    let t = m.w(0x1A);
    a = t; n = t;
    // 866E AND #$01
    let t = 0x01;
    a &= t; n = a;
    // 8670 TAY
    y = a; n = y;
    // 8671 LDA $85B6,Y
    let t = m.p(y + 0x045B6); left -= (y + 0xB6 >> 8) as i32;
    a = t; n = t;
    // 8674 STA $046F
    m.set_w(0x46F, a);
    // 8677 LDA #$0A
    let t = 0x0A;
    a = t; n = t;
    // 8679 STA $0470
    m.set_w(0x470, a);
    // 867C LDY #$14
    let t = 0x14;
    y = t; n = t;
    // 867E LDA $1A
    let t = m.w(0x1A);
    a = t; n = t;
    // 8680 AND #$02
    let t = 0x02;
    a &= t; n = a;
    // 8682 BEQ $8686
    if n & 0xFF == 0 { return u8686(m, left - 46, a, x, y, n | f & !NZ); }
    // 8684 LDY #$32
    let t = 0x32;
    y = t; n = t;
    return u8686(m, left - 47, a, x, y, n | f & !NZ);
}

pub(super) fn u8686(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8686); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8686 STY $0471
    m.set_w(0x471, y);
    // 8689 LDX #$02
    let t = 0x02;
    x = t; n = t;
    return u868b(m, left - 6, a, x, y, n | f & !NZ);
}

/// Cave_Init_SetUpTextAndWares@ArrangeAmounts
pub(super) fn u868b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x868B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 868B LDY $046C,X
    let t = m.w(x + 0x046C); left -= (x + 0x6C >> 8) as i32;
    y = t; n = t;
    // 868E LDA $046F,Y
    let t = m.w(y + 0x046F); left -= (y + 0x6F >> 8) as i32;
    a = t; n = t;
    // 8691 STA $0448,X
    m.set_w(x + 0x0448, a);
    // 8694 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 8695 BPL $868B
    if n & N == 0 { return u868b(m, left - 18, a, x, y, n | f & !NZ); }
    return u8697(m, left - 17, a, x, y, n | f & !NZ);
}

/// Cave_Init_SetUpTextAndWares@ResetTextbox
pub(super) fn u8697(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x8697); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8697 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8699 STA $0416
    m.set_w(0x416, a);
    // 869C LDA $8814
    let t = m.p(0x04814);
    a = t; n = t;
    // 869F STA $045F
    m.set_w(0x45F, a);
    // 86A2 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 14, a, x, y, n | f & !NZ, 0x86A2) }; return to(m, left - 20, a, x, y, n | f & !NZ, t);
}

/// Person_SetUpWithFires
pub(super) fn u86a3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 63 { return out(m, left, a, x, y, f, 0x86A3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 86A3 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 86A5 STY $84,X
    m.set_w(x + 0x84 & 0xFF, y);
    // 86A7 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 86A9 STA $0485,X
    m.set_w(x + 0x0485, a);
    // 86AC LDA #$81
    let t = 0x81;
    a = t; n = t;
    // 86AE STA $04BF,X
    m.set_w(x + 0x04BF, a);
    // 86B1 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // 86B3 STA $AC
    m.set_w(0xAC, a);
    // 86B5 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // 86B7 STA $0351
    m.set_w(0x351, a);
    // 86BA STA $0352
    m.set_w(0x352, a);
    // 86BD LDA #$48
    let t = 0x48;
    a = t; n = t;
    // 86BF STA $71,X
    m.set_w(x + 0x71 & 0xFF, a);
    // 86C1 LDA #$A8
    let t = 0xA8;
    a = t; n = t;
    // 86C3 STA $72,X
    m.set_w(x + 0x72 & 0xFF, a);
    // 86C5 STY $85,X
    m.set_w(x + 0x85 & 0xFF, y);
    // 86C7 STY $86,X
    m.set_w(x + 0x86 & 0xFF, y);
    // 86C9 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 57, a, x, y, n | f & !NZ, 0x86C9) }; return to(m, left - 63, a, x, y, n | f & !NZ, t);
}

/// Cave_UpdatePerson
pub(super) fn u86db(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x86DB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 86DB LDA $AD
    let t = m.w(0xAD);
    a = t; n = t;
    // 86DD CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 86DF BNE $86E7
    if n & 0xFF != 0 { return u86e7(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 86E1 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 86E3 AND #$01
    let t = 0x01;
    a &= t; n = a;
    // 86E5 BNE $871F
    if n & 0xFF != 0 { return u871f(m, left - 16, a, x, y, n | c << 16 | f & V); }
    return u86e7(m, left - 14, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u86e7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x86E7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 86E7 JSR $8736
    m.push(0x86); m.push(0xE9);
    return u8736(m, left - 6, a, x, y, f);
}

pub(super) fn u86ea(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 32 { return out(m, left, a, x, y, f, 0x86EA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 86EA LDA $0350
    let t = m.w(0x350);
    a = t; n = t;
    // 86ED CMP #$74
    let t = 0x74;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 86EF BNE $871C
    if n & 0xFF != 0 { return u871c(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 86F1 LDA $0666
    let t = m.w(0x666);
    a = t; n = t;
    // 86F4 CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 86F6 BEQ $871C
    if n & 0xFF == 0 { return u871c(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // 86F8 LDY $0656
    let t = m.w(0x656);
    y = t; n = t;
    // 86FB CPY #$0F
    let t = 0x0F;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 86FD BNE $8705
    if n & 0xFF != 0 { return u8705(m, left - 26, a, x, y, n | c << 16 | f & V); }
    // 86FF LDA $F8
    let t = m.w(0xF8);
    a = t; n = t;
    // 8701 AND #$40
    let t = 0x40;
    a &= t; n = a;
    // 8703 BNE $870F
    if n & 0xFF != 0 { return u870f(m, left - 32, a, x, y, n | c << 16 | f & V); }
    return u8705(m, left - 31, a, x, y, n | c << 16 | f & V);
}

/// Cave_UpdatePerson@Unhalt
pub(super) fn u8705(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8705); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8705 LDA $AC
    let t = m.w(0xAC);
    a = t; n = t;
    // 8707 CMP #$40
    let t = 0x40;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8709 BNE $870E
    if n & 0xFF != 0 { return u870e(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 870B JSR $85F4
    m.push(0x87); m.push(0x0D);
    return u85f4(m, left - 13, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u870e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x870E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 870E RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x870E) }; return to(m, left - 6, a, x, y, f, t);
}

/// Cave_UpdatePerson@UseLetter
pub(super) fn u870f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x870F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 870F LDA #$04
    let t = 0x04;
    a = t; n = t;
    // 8711 STA $0602
    m.set_w(0x602, a);
    // 8714 INC $0666
    let i = 0x666; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8717 LDA #$07
    let t = 0x07;
    a = t; n = t;
    // 8719 STA $0656
    m.set_w(0x656, a);
    return u871c(m, left - 18, a, x, y, n | f & !NZ);
}

/// Cave_UpdatePerson@DrawItems
pub(super) fn u871c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x871C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 871C JSR $8749
    m.push(0x87); m.push(0x1E);
    return u8749(m, left - 6, a, x, y, f);
}

/// Cave_UpdatePerson@RunState
pub(super) fn u871f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x871F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 871F LDA $AD
    let t = m.w(0xAD);
    a = t; n = t;
    // 8721 JSR $E5E2
    m.push(0x87); m.push(0x23);
    return bank7::ue5e2(m, left - 9, a, x, y, n | f & !NZ);
}

/// Cave_DrawPerson
pub(super) fn u8736(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8736); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8736 JSR $FA93
    m.push(0x87); m.push(0x38);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn u8739(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8739); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8739 LDY $0350
    let t = m.w(0x350);
    y = t; n = t;
    // 873C CPY #$7B
    let t = 0x7B;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 873E BCS $8743
    if c != 0 { return u8743(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8740 JMP $77DB
    return to(m, left - 11, a, x, y, n | c << 16 | f & V, 0x77DB);
}

pub(super) fn u8743(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8743); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8743 JMP $77DF
    return to(m, left - 3, a, x, y, f, 0x77DF);
}

/// Cave_DrawWares
pub(super) fn u8749(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x8749); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8749 LDA $0413
    let t = m.w(0x413);
    a = t; n = t;
    // 874C AND #$04
    let t = 0x04;
    a &= t; n = a;
    // 874E BEQ $8774
    if n & 0xFF == 0 { return u8774(m, left - 9, a, x, y, n | f & !NZ); }
    // 8750 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 8752 STA $0421
    m.set_w(0x421, a);
    return u8755(m, left - 14, a, x, y, n | f & !NZ);
}

/// Cave_DrawWares@LoopWare
pub(super) fn u8755(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 36 { return out(m, left, a, x, y, f, 0x8755); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8755 LDX $0421
    let t = m.w(0x421);
    x = t; n = t;
    // 8758 LDA $8746,X
    let t = m.p(x + 0x04746); left -= (x + 0x46 >> 8) as i32;
    a = t; n = t;
    // 875B STA $83
    m.set_w(0x83, a);
    // 875D LDA #$98
    let t = 0x98;
    a = t; n = t;
    // 875F STA $97
    m.set_w(0x97, a);
    // 8761 LDA $0422,X
    let t = m.w(x + 0x0422); left -= (x + 0x22 >> 8) as i32;
    a = t; n = t;
    // 8764 AND #$3F
    let t = 0x3F;
    a &= t; n = a;
    // 8766 CMP #$3F
    let t = 0x3F;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8768 BEQ $876F
    if n & 0xFF == 0 { return u876f(m, left - 27, a, x, y, n | c << 16 | f & V); }
    // 876A LDX #$13
    let t = 0x13;
    x = t; n = t;
    // 876C JSR $E70E
    m.push(0x87); m.push(0x6E);
    return bank7::ue70e(m, left - 34, a, x, y, n | c << 16 | f & V);
}

/// Cave_DrawWares@NextWare
pub(super) fn u876f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x876F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 876F DEC $0421
    let i = 0x421; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 8772 BPL $8755
    if n & N == 0 { return u8755(m, left - 9, a, x, y, n | f & !NZ); }
    return u8774(m, left - 8, a, x, y, n | f & !NZ);
}

/// Cave_DrawWares@ShowPriceRupee
pub(super) fn u8774(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x8774); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8774 LDA $0413
    let t = m.w(0x413);
    a = t; n = t;
    // 8777 AND #$08
    let t = 0x08;
    a &= t; n = a;
    // 8779 BEQ $878A
    if n & 0xFF == 0 { return u878a(m, left - 9, a, x, y, n | f & !NZ); }
    // 877B LDA #$30
    let t = 0x30;
    a = t; n = t;
    // 877D STA $83
    m.set_w(0x83, a);
    // 877F LDA #$AB
    let t = 0xAB;
    a = t; n = t;
    // 8781 STA $97
    m.set_w(0x97, a);
    // 8783 LDA #$18
    let t = 0x18;
    a = t; n = t;
    // 8785 LDX #$13
    let t = 0x13;
    x = t; n = t;
    // 8787 JSR $E70E
    m.push(0x87); m.push(0x89);
    return bank7::ue70e(m, left - 28, a, x, y, n | f & !NZ);
}

/// Cave_DrawWares@Exit
pub(super) fn u878a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x878A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 878A RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x878A) }; return to(m, left - 6, a, x, y, f, t);
}

/// Cave_State0TransferPrices
pub(super) fn u878b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x878B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 878B LDA $0413
    let t = m.w(0x413);
    a = t; n = t;
    // 878E AND #$08
    let t = 0x08;
    a &= t; n = a;
    // 8790 BEQ $87F4
    if n & 0xFF == 0 { return u87f4(m, left - 9, a, x, y, n | f & !NZ); }
    return u8792(m, left - 8, a, x, y, n | f & !NZ);
}

/// Cave_WritePriceList
pub(super) fn u8792(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8792); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8792 JSR $8801
    m.push(0x87); m.push(0x94);
    return u8801(m, left - 6, a, x, y, f);
}

pub(super) fn u8795(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x8795); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8795 LDA #$21
    let t = 0x21;
    a = t; n = t;
    return u8797(m, left - 2, a, x, y, n | f & !NZ);
}

/// Cave_WritePriceListWithChar
pub(super) fn u8797(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x8797); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8797 STA $0305
    m.set_w(0x305, a);
    // 879A LDX #$00
    let t = 0x00;
    x = t; n = t;
    // 879C STX $042E
    m.set_w(0x42E, x);
    // 879F STX $042F
    m.set_w(0x42F, x);
    return u87a2(m, left - 14, a, x, y, n | f & !NZ);
}

/// Cave_WritePriceListWithChar@LoopPrice
pub(super) fn u87a2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x87A2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87A2 LDA $0430,X
    let t = m.w(x + 0x0430); left -= (x + 0x30 >> 8) as i32;
    a = t; n = t;
    // 87A5 BNE $87B2
    if n & 0xFF != 0 { return u87b2(m, left - 7, a, x, y, n | f & !NZ); }
    // 87A7 LDX #$24
    let t = 0x24;
    x = t; n = t;
    // 87A9 STX $01
    m.set_w(0x01, x);
    // 87AB STX $02
    m.set_w(0x02, x);
    // 87AD STX $03
    m.set_w(0x03, x);
    // 87AF JMP $87BF
    return u87bf(m, left - 20, a, x, y, n | f & !NZ);
}

/// Cave_WritePriceListWithChar@Format
pub(super) fn u87b2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x87B2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87B2 JSR $6E55
    m.push(0x87); m.push(0xB4);
    return to(m, left - 6, a, x, y, f, 0x6E55);
}

pub(super) fn u87b5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x87B5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87B5 LDX #$24
    let t = 0x24;
    x = t; n = t;
    // 87B7 LDA $0413
    let t = m.w(0x413);
    a = t; n = t;
    // 87BA ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 87BB BCC $87BF
    if c == 0 { return u87bf(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 87BD LDX #$62
    let t = 0x62;
    x = t; n = t;
    return u87bf(m, left - 12, a, x, y, n | c << 16 | f & V);
}

/// Cave_WritePriceListWithChar@Align
pub(super) fn u87bf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x87BF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87BF STX $04
    m.set_w(0x04, x);
    // 87C1 LDY $042F
    let t = m.w(0x42F);
    y = t; n = t;
    // 87C4 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 87C6 JSR $87F7
    m.push(0x87); m.push(0xC8);
    return u87f7(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn u87c9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x87C9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87C9 STA $0308,Y
    m.set_w(y + 0x0308, a);
    // 87CC LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // 87CE JSR $87F7
    m.push(0x87); m.push(0xD0);
    return u87f7(m, left - 14, a, x, y, n | f & !NZ);
}

pub(super) fn u87d1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 47 { return out(m, left, a, x, y, f, 0x87D1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87D1 STA $0307,Y
    m.set_w(y + 0x0307, a);
    // 87D4 LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // 87D6 STA $0309,Y
    m.set_w(y + 0x0309, a);
    // 87D9 LDA $042F
    let t = m.w(0x42F);
    a = t; n = t;
    // 87DC CLC
    c = 0;
    // 87DD ADC #$04
    let t = 0x04;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 87DF STA $042F
    m.set_w(0x42F, a);
    // 87E2 INC $042E
    let i = 0x42E; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 87E5 LDX $042E
    let t = m.w(0x42E);
    x = t; n = t;
    // 87E8 CPX #$03
    let t = 0x03;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 87EA BNE $87A2
    if n & 0xFF != 0 { return u87a2(m, left - 40, a, x, y, n | c << 16 | v); }
    // 87EC LDA #$0A
    let t = 0x0A;
    a = t; n = t;
    // 87EE STA $29
    m.set_w(0x29, a);
    // 87F0 BNE $87F4
    if n & 0xFF != 0 { return u87f4(m, left - 47, a, x, y, n | c << 16 | v); }
    return u87f2(m, left - 46, a, x, y, n | c << 16 | v);
}

/// Person_CueTransferBufAndAdvanceState
pub(super) fn u87f2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x87F2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87F2 STA $14
    m.set_w(0x14, a);
    return u87f4(m, left - 3, a, x, y, f);
}

/// Person_AdvanceState
pub(super) fn u87f4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x87F4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87F4 INC $AD
    let i = 0xAD; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 87F6 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0x87F6) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// Cave_SwapSpaceAndSign
pub(super) fn u87f7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x87F7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87F7 CMP #$24
    let t = 0x24;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 87F9 BNE $8800
    if n & 0xFF != 0 { return u8800(m, left - 6, a, x, y, n | c << 16 | f & V); }
    // 87FB TAX
    x = a; n = x;
    // 87FC LDA $04
    let t = m.w(0x04);
    a = t; n = t;
    // 87FE STX $04
    m.set_w(0x04, x);
    return u8800(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8800(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8800); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8800 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8800) }; return to(m, left - 6, a, x, y, f, t);
}

/// Cave_CopyPriceListTemplate
pub(super) fn u8801(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x8801); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8801 LDY #$10
    let t = 0x10;
    y = t; n = t;
    return u8803(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn u8803(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x8803); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8803 LDA $86CA,Y
    let t = m.p(y + 0x046CA); left -= (y + 0xCA >> 8) as i32;
    a = t; n = t;
    // 8806 STA $0302,Y
    m.set_w(y + 0x0302, a);
    // 8809 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 880A BPL $8803
    if n & N == 0 { return u8803(m, left - 14, a, x, y, n | f & !NZ); }
    // 880C RTS
    let Some(t) = m.pull_return() else { return out(m, left - 13, a, x, y, n | f & !NZ, 0x880C) }; return to(m, left - 19, a, x, y, n | f & !NZ, t);
}

/// Person_UpdateState_Textbox
pub(super) fn u8815(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8815); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8815 JSR $F21B
    m.push(0x88); m.push(0x17);
    return bank7::uf21b(m, left - 6, a, x, y, f);
}

pub(super) fn u8818(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8818); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8818 LDA $29
    let t = m.w(0x29);
    a = t; n = t;
    // 881A BNE $8879
    if n & 0xFF != 0 { return u8879(m, left - 6, a, x, y, n | f & !NZ); }
    // 881C LDA #$06
    let t = 0x06;
    a = t; n = t;
    // 881E STA $29
    m.set_w(0x29, a);
    // 8820 LDY #$04
    let t = 0x04;
    y = t; n = t;
    return u8822(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u8822(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x8822); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8822 LDA $880D,Y
    let t = m.p(y + 0x0480D); left -= (y + 0x0D >> 8) as i32;
    a = t; n = t;
    // 8825 STA $0302,Y
    m.set_w(y + 0x0302, a);
    // 8828 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 8829 BPL $8822
    if n & N == 0 { return u8822(m, left - 14, a, x, y, n | f & !NZ); }
    return u882b(m, left - 13, a, x, y, n | f & !NZ);
}

/// Person_UpdateState_Textbox@WriteChar
pub(super) fn u882b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 90 { return out(m, left, a, x, y, f, 0x882B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 882B LDA $045F
    let t = m.w(0x45F);
    a = t; n = t;
    // 882E STA $0303
    m.set_w(0x303, a);
    // 8831 INC $045F
    let i = 0x45F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8834 LDY $0415
    let t = m.w(0x415);
    y = t; n = t;
    // 8837 LDA $8000,Y
    let t = m.p(y + 0x04000);
    a = t; n = t;
    // 883A STA $00
    m.set_w(0x00, a);
    // 883C INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 883D LDA $8000,Y
    let t = m.p(y + 0x04000);
    a = t; n = t;
    // 8840 STA $01
    m.set_w(0x01, a);
    // 8842 LDY $0416
    let t = m.w(0x416);
    y = t; n = t;
    // 8845 INC $0416
    let i = 0x416; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8848 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 44, a, x, y, n | f & !NZ, 0x8848) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 884A AND #$3F
    let t = 0x3F;
    a &= t; n = a;
    // 884C CMP #$25
    let t = 0x25;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 884E BEQ $882B
    if n & 0xFF == 0 { return u882b(m, left - 56, a, x, y, n | c << 16 | f & V); }
    // 8850 STA $0305
    m.set_w(0x305, a);
    // 8853 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 8855 STA $0604
    m.set_w(0x604, a);
    // 8858 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 65, a, x, y, n | c << 16 | f & V, 0x8858) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 885A AND #$C0
    let t = 0xC0;
    a &= t; n = a;
    // 885C BEQ $8879
    if n & 0xFF == 0 { return u8879(m, left - 75, a, x, y, n | c << 16 | f & V); }
    // 885E LDY #$02
    let t = 0x02;
    y = t; n = t;
    // 8860 CMP #$C0
    let t = 0xC0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8862 BEQ $886A
    if n & 0xFF == 0 { return u886a(m, left - 81, a, x, y, n | c << 16 | f & V); }
    // 8864 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 8865 CMP #$40
    let t = 0x40;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8867 BEQ $886A
    if n & 0xFF == 0 { return u886a(m, left - 87, a, x, y, n | c << 16 | f & V); }
    // 8869 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    return u886a(m, left - 88, a, x, y, n | c << 16 | f & V);
}

/// Person_UpdateState_Textbox@ChangeLine
pub(super) fn u886a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x886A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 886A LDA $8812,Y
    let t = m.p(y + 0x04812); left -= (y + 0x12 >> 8) as i32;
    a = t; n = t;
    // 886D STA $045F
    m.set_w(0x45F, a);
    // 8870 CPY #$02
    let t = 0x02;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8872 BNE $8879
    if n & 0xFF != 0 { return u8879(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 8874 INC $AD
    let i = 0xAD; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8876 JSR $85F4
    m.push(0x88); m.push(0x78);
    return u85f4(m, left - 23, a, x, y, n | c << 16 | f & V);
}

/// Person_UpdateState_Textbox@Exit
pub(super) fn u8879(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8879); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8879 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8879) }; return to(m, left - 6, a, x, y, f, t);
}

/// Cave_State2TalkOrShopOrDoorCharge
pub(super) fn u887a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 39 { return out(m, left, a, x, y, f, 0x887A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 887A LDA $0413
    let t = m.w(0x413);
    a = t; n = t;
    // 887D LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 887E BCS $8898
    if c != 0 { return u8898(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8880 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 8882 STA $AD
    m.set_w(0xAD, a);
    // 8884 LDA $0350
    let t = m.w(0x350);
    a = t; n = t;
    // 8887 CMP #$71
    let t = 0x71;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8889 BNE $8897
    if n & 0xFF != 0 { return u8897(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // 888B LDA $067E
    let t = m.w(0x67E);
    a = t; n = t;
    // 888E CLC
    c = 0;
    // 888F ADC #$14
    let t = 0x14;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8891 STA $067E
    m.set_w(0x67E, a);
    // 8894 JSR $730C
    m.push(0x88); m.push(0x96);
    return to(m, left - 39, a, x, y, n | c << 16 | v, 0x730C);
}

/// Cave_State2TalkOrShopOrDoorCharge@Exit
pub(super) fn u8897(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8897); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8897 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8897) }; return to(m, left - 6, a, x, y, f, t);
}

/// Cave_State2TalkOrShopOrDoorCharge@CheckPickUp
pub(super) fn u8898(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8898); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8898 LDA $067E
    let t = m.w(0x67E);
    a = t; n = t;
    // 889B BNE $8897
    if n & 0xFF != 0 { return u8897(m, left - 7, a, x, y, n | f & !NZ); }
    // 889D LDX #$02
    let t = 0x02;
    x = t; n = t;
    return u889f(m, left - 8, a, x, y, n | f & !NZ);
}

/// Cave_State2TalkOrShopOrDoorCharge@LoopWare
pub(super) fn u889f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0x889F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 889F LDA $0422,X
    let t = m.w(x + 0x0422); left -= (x + 0x22 >> 8) as i32;
    a = t; n = t;
    // 88A2 AND #$3F
    let t = 0x3F;
    a &= t; n = a;
    // 88A4 CMP #$3F
    let t = 0x3F;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 88A6 BEQ $88BB
    if n & 0xFF == 0 { return u88bb(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 88A8 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 88AA CMP $8746,X
    let t = m.p(x + 0x04746); left -= (x + 0x46 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 88AD BNE $88BB
    if n & 0xFF != 0 { return u88bb(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // 88AF LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 88B1 SEC
    c = 1;
    // 88B2 SBC #$98
    let t = 0x98;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 88B4 JSR $701F
    m.push(0x88); m.push(0xB6);
    return to(m, left - 32, a, x, y, n | c << 16 | v, 0x701F);
}

pub(super) fn u88b7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x88B7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 88B7 CMP #$06
    let t = 0x06;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 88B9 BCC $88BF
    if c == 0 { return u88bf(m, left - 5, a, x, y, n | c << 16 | f & V); }
    return u88bb(m, left - 4, a, x, y, n | c << 16 | f & V);
}

/// Cave_State2TalkOrShopOrDoorCharge@NextWare
pub(super) fn u88bb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x88BB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 88BB DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 88BC BPL $889F
    if n & N == 0 { return u889f(m, left - 5, a, x, y, n | f & !NZ); }
    // 88BE RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, n | f & !NZ, 0x88BE) }; return to(m, left - 10, a, x, y, n | f & !NZ, t);
}

/// Cave_State2TalkOrShopOrDoorCharge@PickedUp
pub(super) fn u88bf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0x88BF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 88BF STX $0438
    m.set_w(0x438, x);
    // 88C2 LDA $0413
    let t = m.w(0x413);
    a = t; n = t;
    // 88C5 AND #$30
    let t = 0x30;
    a &= t; n = a;
    // 88C7 BEQ $88E0
    if n & 0xFF == 0 { return u88e0(m, left - 13, a, x, y, n | f & !NZ); }
    // 88C9 AND #$10
    let t = 0x10;
    a &= t; n = a;
    // 88CB BEQ $88DB
    if n & 0xFF == 0 { return u88db(m, left - 17, a, x, y, n | f & !NZ); }
    // 88CD LDA $066D
    let t = m.w(0x66D);
    a = t; n = t;
    // 88D0 CMP $0430,X
    let t = m.w(x + 0x0430); left -= (x + 0x30 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 88D3 BCC $8932
    if c == 0 { return u8932(m, left - 28, a, x, y, n | c << 16 | f & V); }
    // 88D5 LDA $0430,X
    let t = m.w(x + 0x0430); left -= (x + 0x30 >> 8) as i32;
    a = t; n = t;
    // 88D8 JSR $89DE
    m.push(0x88); m.push(0xDA);
    return u89de(m, left - 36, a, x, y, n | c << 16 | f & V);
}

/// Cave_State2TalkOrShopOrDoorCharge@GoToState5
pub(super) fn u88db(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x88DB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 88DB LDA #$05
    let t = 0x05;
    a = t; n = t;
    // 88DD STA $AD
    m.set_w(0xAD, a);
    // 88DF RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, n | f & !NZ, 0x88DF) }; return to(m, left - 11, a, x, y, n | f & !NZ, t);
}

/// Cave_State2TalkOrShopOrDoorCharge@PickedUpWare
pub(super) fn u88e0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0x88E0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 88E0 LDA $0413
    let t = m.w(0x413);
    a = t; n = t;
    // 88E3 AND #$02
    let t = 0x02;
    a &= t; n = a;
    // 88E5 BEQ $88F5
    if n & 0xFF == 0 { return u88f5(m, left - 9, a, x, y, n | f & !NZ); }
    // 88E7 LDA $066D
    let t = m.w(0x66D);
    a = t; n = t;
    // 88EA CMP $0430,X
    let t = m.w(x + 0x0430); left -= (x + 0x30 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 88ED BCC $8932
    if c == 0 { return u8932(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // 88EF LDA $0430,X
    let t = m.w(x + 0x0430); left -= (x + 0x30 >> 8) as i32;
    a = t; n = t;
    // 88F2 JSR $89DE
    m.push(0x88); m.push(0xF4);
    return u89de(m, left - 28, a, x, y, n | c << 16 | f & V);
}

/// Cave_State2TalkOrShopOrDoorCharge@TryToTake
pub(super) fn u88f5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x88F5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 88F5 LDA $0413
    let t = m.w(0x413);
    a = t; n = t;
    // 88F8 AND #$40
    let t = 0x40;
    a &= t; n = a;
    // 88FA BEQ $890F
    if n & 0xFF == 0 { return u890f(m, left - 10, a, x, y, n | f & !NZ); }
    // 88FC LDY #$40
    let t = 0x40;
    y = t; n = t;
    // 88FE LDA $0350
    let t = m.w(0x350);
    a = t; n = t;
    // 8901 CMP #$6C
    let t = 0x6C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8903 BEQ $8907
    if n & 0xFF == 0 { return u8907(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // 8905 LDY #$B0
    let t = 0xB0;
    y = t; n = t;
    return u8907(m, left - 20, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8907(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x8907); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8907 CPY $066F
    let t = m.w(0x66F);
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 890A BEQ $890F
    if n & 0xFF == 0 { return u890f(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // 890C BCC $890F
    if c == 0 { return u890f(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 890E RTS
    let Some(t) = m.pull_return() else { return out(m, left - 8, a, x, y, n | c << 16 | f & V, 0x890E) }; return to(m, left - 14, a, x, y, n | c << 16 | f & V, t);
}

/// Cave_State2TalkOrShopOrDoorCharge@Take
pub(super) fn u890f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x890F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 890F JSR $730C
    m.push(0x89); m.push(0x11);
    return to(m, left - 6, a, x, y, f, 0x730C);
}

pub(super) fn u8912(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x8912); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8912 LDA $0422,X
    let t = m.w(x + 0x0422); left -= (x + 0x22 >> 8) as i32;
    a = t; n = t;
    // 8915 AND #$3F
    let t = 0x3F;
    a &= t; n = a;
    // 8917 PHA
    m.push(a);
    // 8918 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 891A STA $0422,X
    m.set_w(x + 0x0422, a);
    // 891D PLA
    a = m.pull(); n = a;
    // 891E JSR $7370
    m.push(0x89); m.push(0x20);
    return to(m, left - 26, a, x, y, n | f & !NZ, 0x7370);
}

pub(super) fn u8921(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8921); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8921 LDA #$1E
    let t = 0x1E;
    a = t; n = t;
    // 8923 JSR $87F2
    m.push(0x89); m.push(0x25);
    return u87f2(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u8926(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8926); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8926 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // 8928 STA $29
    m.set_w(0x29, a);
    return u892a(m, left - 5, a, x, y, n | f & !NZ);
}

/// Cave_ClearShowPricesFlag
pub(super) fn u892a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x892A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 892A LDA $0413
    let t = m.w(0x413);
    a = t; n = t;
    // 892D AND #$F7
    let t = 0xF7;
    a &= t; n = a;
    // 892F STA $0413
    m.set_w(0x413, a);
    return u8932(m, left - 10, a, x, y, n | f & !NZ);
}

/// Cave_State2TalkOrShopOrDoorCharge_Return
pub(super) fn u8932(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8932); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8932 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8932) }; return to(m, left - 6, a, x, y, f, t);
}

/// Cave_State4DelayThenHide
pub(super) fn u8933(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8933); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8933 LDA $29
    let t = m.w(0x29);
    a = t; n = t;
    // 8935 BNE $893A
    if n & 0xFF != 0 { return u893a(m, left - 6, a, x, y, n | f & !NZ); }
    // 8937 STA $0350
    m.set_w(0x350, a);
    return u893a(m, left - 9, a, x, y, n | f & !NZ);
}

/// Cave_State4DelayThenHide_Return
pub(super) fn u893a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x893A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 893A RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x893A) }; return to(m, left - 6, a, x, y, f, t);
}

/// Cave_State5HintOrMoneyGame
pub(super) fn u8941(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x8941); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8941 LDA $0413
    let t = m.w(0x413);
    a = t; n = t;
    // 8944 AND #$10
    let t = 0x10;
    a &= t; n = a;
    // 8946 BEQ $8971
    if n & 0xFF == 0 { return u8971(m, left - 9, a, x, y, n | f & !NZ); }
    // 8948 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 894A LDY $0350
    let t = m.w(0x350);
    y = t; n = t;
    // 894D CPY #$75
    let t = 0x75;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 894F BEQ $8953
    if n & 0xFF == 0 { return u8953(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // 8951 LDA #$03
    let t = 0x03;
    a = t; n = t;
    return u8953(m, left - 20, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8953(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 37 { return out(m, left, a, x, y, f, 0x8953); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8953 CLC
    c = 0;
    // 8954 ADC $0438
    let t = m.w(0x438);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8957 TAY
    y = a; n = y;
    // 8958 LDA $893B,Y
    let t = m.p(y + 0x0493B); left -= (y + 0x3B >> 8) as i32;
    a = t; n = t;
    // 895B STA $0415
    m.set_w(0x415, a);
    // 895E LDA $8814
    let t = m.p(0x04814);
    a = t; n = t;
    // 8961 STA $045F
    m.set_w(0x45F, a);
    // 8964 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8966 STA $0416
    m.set_w(0x416, a);
    // 8969 JSR $892A
    m.push(0x89); m.push(0x6B);
    return u892a(m, left - 36, a, x, y, n | c << 16 | v);
}

pub(super) fn u896c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x896C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 896C LDA #$1E
    let t = 0x1E;
    a = t; n = t;
    // 896E JMP $87F2
    return u87f2(m, left - 5, a, x, y, n | f & !NZ);
}

/// Cave_State5HintOrMoneyGame@CheckGiftOrMoneyGame
pub(super) fn u8971(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x8971); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8971 LDA $0350
    let t = m.w(0x350);
    a = t; n = t;
    // 8974 CMP #$7B
    let t = 0x7B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8976 BCC $8992
    if c == 0 { return u8992(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8978 JSR $8801
    m.push(0x89); m.push(0x7A);
    return u8801(m, left - 14, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u897b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x897B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 897B LDA #$24
    let t = 0x24;
    a = t; n = t;
    // 897D JSR $8797
    m.push(0x89); m.push(0x7F);
    return u8797(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u8980(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8980); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8980 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 8982 STA $0604
    m.set_w(0x604, a);
    // 8985 JSR $730C
    m.push(0x89); m.push(0x87);
    return to(m, left - 12, a, x, y, n | f & !NZ, 0x730C);
}

pub(super) fn u8988(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8988); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8988 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 898A STA $AD
    m.set_w(0xAD, a);
    // 898C LDA $0431
    let t = m.w(0x431);
    a = t; n = t;
    // 898F JMP $89D6
    return u89d6(m, left - 12, a, x, y, n | f & !NZ);
}

/// Cave_State5HintOrMoneyGame@HandleMoneyGame
pub(super) fn u8992(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x8992); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8992 LDA $066D
    let t = m.w(0x66D);
    a = t; n = t;
    // 8995 CMP #$0A
    let t = 0x0A;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8997 BCC $893A
    if c == 0 { return u893a(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8999 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 899B STA $0604
    m.set_w(0x604, a);
    // 899E LDY #$02
    let t = 0x02;
    y = t; n = t;
    return u89a0(m, left - 16, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u89a0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x89A0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89A0 LDA $0448,Y
    let t = m.w(y + 0x0448); left -= (y + 0x48 >> 8) as i32;
    a = t; n = t;
    // 89A3 STA $0430,Y
    m.set_w(y + 0x0430, a);
    // 89A6 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 89A7 BPL $89A0
    if n & N == 0 { return u89a0(m, left - 14, a, x, y, n | f & !NZ); }
    // 89A9 JSR $8792
    m.push(0x89); m.push(0xAB);
    return u8792(m, left - 19, a, x, y, n | f & !NZ);
}

pub(super) fn u89ac(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x89AC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89AC LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 89AE STA $AD
    m.set_w(0xAD, a);
    // 89B0 LDY #$01
    let t = 0x01;
    y = t; n = t;
    // 89B2 LDA $0448
    let t = m.w(0x448);
    a = t; n = t;
    // 89B5 JSR $89E6
    m.push(0x89); m.push(0xB7);
    return u89e6(m, left - 17, a, x, y, n | f & !NZ);
}

pub(super) fn u89b8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x89B8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89B8 LDY #$05
    let t = 0x05;
    y = t; n = t;
    // 89BA LDA $0449
    let t = m.w(0x449);
    a = t; n = t;
    // 89BD JSR $89E6
    m.push(0x89); m.push(0xBF);
    return u89e6(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u89c0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x89C0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89C0 LDY #$09
    let t = 0x09;
    y = t; n = t;
    // 89C2 LDA $044A
    let t = m.w(0x44A);
    a = t; n = t;
    // 89C5 JSR $89E6
    m.push(0x89); m.push(0xC7);
    return u89e6(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u89c8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x89C8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89C8 LDX $0438
    let t = m.w(0x438);
    x = t; n = t;
    // 89CB LDA $0448,X
    let t = m.w(x + 0x0448); left -= (x + 0x48 >> 8) as i32;
    a = t; n = t;
    // 89CE CMP #$14
    let t = 0x14;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 89D0 BEQ $89D6
    if n & 0xFF == 0 { return u89d6(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 89D2 CMP #$32
    let t = 0x32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 89D4 BNE $89DE
    if n & 0xFF != 0 { return u89de(m, left - 17, a, x, y, n | c << 16 | f & V); }
    return u89d6(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Inv_PostRupeeCredit
pub(super) fn u89d6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x89D6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89D6 CLC
    c = 0;
    // 89D7 ADC $067D
    let t = m.w(0x67D);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 89DA STA $067D
    m.set_w(0x67D, a);
    // 89DD RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | c << 16 | v, 0x89DD) }; return to(m, left - 16, a, x, y, n | c << 16 | v, t);
}

/// Inv_PostRupeeDebit
pub(super) fn u89de(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x89DE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89DE CLC
    c = 0;
    // 89DF ADC $067E
    let t = m.w(0x67E);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 89E2 STA $067E
    m.set_w(0x67E, a);
    // 89E5 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | c << 16 | v, 0x89E5) }; return to(m, left - 16, a, x, y, n | c << 16 | v, t);
}

/// Cave_PrependSignToPrice
pub(super) fn u89e6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x89E6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89E6 LDX #$64
    let t = 0x64;
    x = t; n = t;
    // 89E8 CMP #$14
    let t = 0x14;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 89EA BEQ $89F2
    if n & 0xFF == 0 { return u89f2(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // 89EC CMP #$32
    let t = 0x32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 89EE BEQ $89F2
    if n & 0xFF == 0 { return u89f2(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 89F0 LDX #$62
    let t = 0x62;
    x = t; n = t;
    return u89f2(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u89f2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x89F2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89F2 TXA
    a = x; n = a;
    // 89F3 STA $0306,Y
    m.set_w(y + 0x0306, a);
    return u89f6(m, left - 7, a, x, y, n | f & !NZ);
}

/// Cave_State8DoNothing
pub(super) fn u89f6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x89F6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89F6 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x89F6) }; return to(m, left - 6, a, x, y, f, t);
}

/// Person_UpdateState_BlankPriceRow
pub(super) fn u89f7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x89F7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89F7 LDA #$2A
    let t = 0x2A;
    a = t; n = t;
    // 89F9 JMP $87F2
    return u87f2(m, left - 5, a, x, y, n | f & !NZ);
}

/// Person_InitUnderworld_Full
pub(super) fn u89fc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x89FC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89FC LDA $8814
    let t = m.p(0x04814);
    a = t; n = t;
    // 89FF STA $045F
    m.set_w(0x45F, a);
    // 8A02 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // 8A04 JSR $E5E2
    m.push(0x8A); m.push(0x06);
    return bank7::ue5e2(m, left - 17, a, x, y, n | f & !NZ);
}

/// Person_InitUnderworldLevels1257
pub(super) fn u8a23(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8A23); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A23 LDA #$78
    let t = 0x78;
    a = t; n = t;
    // 8A25 LDY #$80
    let t = 0x80;
    y = t; n = t;
    // 8A27 JSR $86A3
    m.push(0x8A); m.push(0x29);
    return u86a3(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn u8a2a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0x8A2A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A2A LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 8A2D SEC
    c = 1;
    // 8A2E SBC #$4B
    let t = 0x4B;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8A30 TAY
    y = a; n = y;
    // 8A31 LDA $8A1B,Y
    let t = m.p(y + 0x04A1B); left -= (y + 0x1B >> 8) as i32;
    a = t; n = t;
    // 8A34 STA $0415
    m.set_w(0x415, a);
    // 8A37 LDA $0350
    let t = m.w(0x350);
    a = t; n = t;
    // 8A3A CMP #$4F
    let t = 0x4F;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8A3C BNE $8A5E
    if n & 0xFF != 0 { return u8a5e(m, left - 27, a, x, y, n | c << 16 | v); }
    // 8A3E BEQ $8A52
    if n & 0xFF == 0 { return u8a52(m, left - 29, a, x, y, n | c << 16 | v); }
    return u8a40(m, left - 28, a, x, y, n | c << 16 | v);
}

/// Person_InitLifeOrMoney_Full
pub(super) fn u8a40(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8A40); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A40 LDA #$78
    let t = 0x78;
    a = t; n = t;
    // 8A42 LDY #$80
    let t = 0x80;
    y = t; n = t;
    // 8A44 JSR $86A3
    m.push(0x8A); m.push(0x46);
    return u86a3(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn u8a47(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x8A47); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A47 LDA #$36
    let t = 0x36;
    a = t; n = t;
    // 8A49 STA $0415
    m.set_w(0x415, a);
    // 8A4C LDA $8814
    let t = m.p(0x04814);
    a = t; n = t;
    // 8A4F STA $045F
    m.set_w(0x45F, a);
    return u8a52(m, left - 14, a, x, y, n | f & !NZ);
}

/// Person_DestroyIfTaken
pub(super) fn u8a52(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8A52); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A52 JSR $7314
    m.push(0x8A); m.push(0x54);
    return to(m, left - 6, a, x, y, f, 0x7314);
}

pub(super) fn u8a55(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8A55); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A55 BEQ $8A5E
    if n & 0xFF == 0 { return u8a5e(m, left - 3, a, x, y, f); }
    // 8A57 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8A59 STA $AC
    m.set_w(0xAC, a);
    // 8A5B JMP $FEB1
    return bank7::ufeb1(m, left - 10, a, x, y, n | f & !NZ);
}

/// Person_GoPlayCharacterSfx
pub(super) fn u8a5e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8A5E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A5E JMP $8AD3
    return u8ad3(m, left - 3, a, x, y, f);
}

/// Person_InitUnderworldLevels3468
pub(super) fn u8a69(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8A69); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A69 LDA #$78
    let t = 0x78;
    a = t; n = t;
    // 8A6B LDY #$80
    let t = 0x80;
    y = t; n = t;
    // 8A6D JSR $86A3
    m.push(0x8A); m.push(0x6F);
    return u86a3(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn u8a70(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x8A70); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A70 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 8A73 SEC
    c = 1;
    // 8A74 SBC #$4B
    let t = 0x4B;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8A76 TAY
    y = a; n = y;
    // 8A77 LDA $8A61,Y
    let t = m.p(y + 0x04A61); left -= (y + 0x61 >> 8) as i32;
    a = t; n = t;
    // 8A7A STA $0415
    m.set_w(0x415, a);
    // 8A7D JMP $8AD3
    return u8ad3(m, left - 21, a, x, y, n | c << 16 | v);
}

/// Person_InitUnderworldLevel9
pub(super) fn u8a84(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8A84); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A84 LDA #$78
    let t = 0x78;
    a = t; n = t;
    // 8A86 LDY #$80
    let t = 0x80;
    y = t; n = t;
    // 8A88 JSR $86A3
    m.push(0x8A); m.push(0x8A);
    return u86a3(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn u8a8b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8A8B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A8B JSR $8AD3
    m.push(0x8A); m.push(0x8D);
    return u8ad3(m, left - 6, a, x, y, f);
}

pub(super) fn u8a8e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 56 { return out(m, left, a, x, y, f, 0x8A8E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A8E LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 8A91 PHA
    m.push(a);
    // 8A92 SEC
    c = 1;
    // 8A93 SBC #$4B
    let t = 0x4B;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8A95 TAY
    y = a; n = y;
    // 8A96 LDA $8A80,Y
    let t = m.p(y + 0x04A80); left -= (y + 0x80 >> 8) as i32;
    a = t; n = t;
    // 8A99 STA $0415
    m.set_w(0x415, a);
    // 8A9C PLA
    a = m.pull(); n = a;
    // 8A9D CMP #$4B
    let t = 0x4B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8A9F BNE $8AB3
    if n & 0xFF != 0 { return u8ab3(m, left - 30, a, x, y, n | c << 16 | v); }
    // 8AA1 LDA $0671
    let t = m.w(0x671);
    a = t; n = t;
    // 8AA4 CMP #$FF
    let t = 0xFF;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8AA6 BNE $8AB3
    if n & 0xFF != 0 { return u8ab3(m, left - 38, a, x, y, n | c << 16 | v); }
    // 8AA8 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 8AAA STA $04CE
    m.set_w(0x4CE, a);
    // 8AAD LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 8AAE STA $AC
    m.set_w(0xAC, a);
    // 8AB0 JSR $FEB1
    m.push(0x8A); m.push(0xB2);
    return bank7::ufeb1(m, left - 54, a, x, y, n | c << 16 | v);
}

/// Person_InitUnderworldLevel9@Exit
pub(super) fn u8ab3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8AB3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AB3 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8AB3) }; return to(m, left - 6, a, x, y, f, t);
}

/// Grumble_Init_Full
pub(super) fn u8ab4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8AB4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AB4 LDA #$78
    let t = 0x78;
    a = t; n = t;
    // 8AB6 LDY #$80
    let t = 0x80;
    y = t; n = t;
    // 8AB8 JSR $86A3
    m.push(0x8A); m.push(0xBA);
    return u86a3(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn u8abb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x8ABB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8ABB LDA #$24
    let t = 0x24;
    a = t; n = t;
    // 8ABD STA $0415
    m.set_w(0x415, a);
    // 8AC0 LDA $8814
    let t = m.p(0x04814);
    a = t; n = t;
    // 8AC3 STA $045F
    m.set_w(0x45F, a);
    // 8AC6 JSR $7314
    m.push(0x8A); m.push(0xC8);
    return to(m, left - 20, a, x, y, n | f & !NZ, 0x7314);
}

pub(super) fn u8ac9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x8AC9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AC9 BEQ $8AD3
    if n & 0xFF == 0 { return u8ad3(m, left - 3, a, x, y, f); }
    // 8ACB LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8ACD STA $AC
    m.set_w(0xAC, a);
    // 8ACF STA $0350
    m.set_w(0x350, a);
    // 8AD2 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 11, a, x, y, n | f & !NZ, 0x8AD2) }; return to(m, left - 17, a, x, y, n | f & !NZ, t);
}

/// Person_PlayCharacterSfx
pub(super) fn u8ad3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8AD3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AD3 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 8AD5 STA $0602
    m.set_w(0x602, a);
    // 8AD8 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | f & !NZ, 0x8AD8) }; return to(m, left - 12, a, x, y, n | f & !NZ, t);
}

/// Person_UpdateUnderworld_Full
pub(super) fn u8ad9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x8AD9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AD9 LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // 8ADB CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8ADD BCC $8AE7
    if c == 0 { return u8ae7(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 8ADF CMP #$05
    let t = 0x05;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8AE1 BEQ $8AE7
    if n & 0xFF == 0 { return u8ae7(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 8AE3 CMP #$07
    let t = 0x07;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8AE5 BNE $8AEA
    if n & 0xFF != 0 { return u8aea(m, left - 16, a, x, y, n | c << 16 | f & V); }
    return u8ae7(m, left - 15, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8ae7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8AE7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AE7 JMP $8B11
    return u8b11(m, left - 3, a, x, y, f);
}

/// Person_UpdateUnderworld_Full@TalkOnly
pub(super) fn u8aea(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8AEA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AEA JSR $8B9D
    m.push(0x8A); m.push(0xEC);
    return u8b9d(m, left - 6, a, x, y, f);
}

pub(super) fn u8aed(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8AED); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AED LDA $AD
    let t = m.w(0xAD);
    a = t; n = t;
    // 8AEF JSR $E5E2
    m.push(0x8A); m.push(0xF1);
    return bank7::ue5e2(m, left - 9, a, x, y, n | f & !NZ);
}

/// Person_TalkerState0ResetText
pub(super) fn u8af8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8AF8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AF8 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8AFA STA $0416
    m.set_w(0x416, a);
    // 8AFD INC $AD
    let i = 0xAD; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u8aff(m, left - 11, a, x, y, n | f & !NZ);
}

/// Person_TalkerState2DoNothing
pub(super) fn u8aff(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8AFF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AFF RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8AFF) }; return to(m, left - 6, a, x, y, f, t);
}

/// Person_CheckCollisions
pub(super) fn u8b00(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8B00); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B00 JSR $79D0
    m.push(0x8B); m.push(0x02);
    return to(m, left - 6, a, x, y, f, 0x79D0);
}

pub(super) fn u8b03(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x8B03); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B03 LDA $0406
    let t = m.w(0x406);
    a = t; n = t;
    // 8B06 BEQ $8B10
    if n & 0xFF == 0 { return u8b10(m, left - 7, a, x, y, n | f & !NZ); }
    // 8B08 STA $04CC
    m.set_w(0x4CC, a);
    // 8B0B LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8B0D STA $0406
    m.set_w(0x406, a);
    return u8b10(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn u8b10(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8B10); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B10 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8B10) }; return to(m, left - 6, a, x, y, f, t);
}

/// Person_UpdateUnderworldComplex
pub(super) fn u8b11(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x8B11); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B11 LDA $AD
    let t = m.w(0xAD);
    a = t; n = t;
    // 8B13 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8B15 BNE $8B1D
    if n & 0xFF != 0 { return u8b1d(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 8B17 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 8B19 AND #$01
    let t = 0x01;
    a &= t; n = a;
    // 8B1B BNE $8B36
    if n & 0xFF != 0 { return u8b36(m, left - 15, a, x, y, n | c << 16 | f & V); }
    return u8b1d(m, left - 14, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8b1d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8B1D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B1D JSR $8B9D
    m.push(0x8B); m.push(0x1F);
    return u8b9d(m, left - 6, a, x, y, f);
}

pub(super) fn u8b20(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x8B20); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B20 LDA $0350
    let t = m.w(0x350);
    a = t; n = t;
    // 8B23 CMP #$4F
    let t = 0x4F;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8B25 BNE $8B36
    if n & 0xFF != 0 { return u8b36(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8B27 LDA #$78
    let t = 0x78;
    a = t; n = t;
    // 8B29 STA $83
    m.set_w(0x83, a);
    // 8B2B LDA #$98
    let t = 0x98;
    a = t; n = t;
    // 8B2D STA $97
    m.set_w(0x97, a);
    // 8B2F LDA #$18
    let t = 0x18;
    a = t; n = t;
    // 8B31 LDX #$13
    let t = 0x13;
    x = t; n = t;
    // 8B33 JSR $E70E
    m.push(0x8B); m.push(0x35);
    return bank7::ue70e(m, left - 28, a, x, y, n | c << 16 | f & V);
}

/// Person_UpdateUnderworldComplex@HandleState
pub(super) fn u8b36(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8B36); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B36 LDA $AD
    let t = m.w(0xAD);
    a = t; n = t;
    // 8B38 JSR $E5E2
    m.push(0x8B); m.push(0x3A);
    return bank7::ue5e2(m, left - 9, a, x, y, n | f & !NZ);
}

/// Person_ComplexState0Begin
pub(super) fn u8b45(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8B45); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B45 LDA $0350
    let t = m.w(0x350);
    a = t; n = t;
    // 8B48 CMP #$4F
    let t = 0x4F;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8B4A BNE $8B50
    if n & 0xFF != 0 { return u8b50(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8B4C LDA #$6C
    let t = 0x6C;
    a = t; n = t;
    // 8B4E STA $14
    m.set_w(0x14, a);
    return u8b50(m, left - 13, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8b50(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x8B50); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B50 LDA #$0A
    let t = 0x0A;
    a = t; n = t;
    // 8B52 STA $29
    m.set_w(0x29, a);
    // 8B54 INC $AD
    let i = 0xAD; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8B56 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | f & !NZ, 0x8B56) }; return to(m, left - 16, a, x, y, n | f & !NZ, t);
}

/// Person_ComplexState2SellBombCapacity
pub(super) fn u8b57(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x8B57); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B57 LDA $0350
    let t = m.w(0x350);
    a = t; n = t;
    // 8B5A CMP #$4F
    let t = 0x4F;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8B5C BNE $8B70
    if n & 0xFF != 0 { return u8b70(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8B5E LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 8B60 CMP #$78
    let t = 0x78;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8B62 BNE $8B70
    if n & 0xFF != 0 { return u8b70(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // 8B64 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 8B66 SEC
    c = 1;
    // 8B67 SBC #$98
    let t = 0x98;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8B69 JSR $701F
    m.push(0x8B); m.push(0x6B);
    return to(m, left - 28, a, x, y, n | c << 16 | v, 0x701F);
}

pub(super) fn u8b6c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8B6C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B6C CMP #$06
    let t = 0x06;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8B6E BCC $8B71
    if c == 0 { return u8b71(m, left - 5, a, x, y, n | c << 16 | f & V); }
    return u8b70(m, left - 4, a, x, y, n | c << 16 | f & V);
}

/// Person_ComplexState2SellBombCapacity@Exit
pub(super) fn u8b70(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8B70); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B70 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8B70) }; return to(m, left - 6, a, x, y, f, t);
}

/// Person_ComplexState2SellBombCapacity@CheckCanPay
pub(super) fn u8b71(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8B71); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B71 LDA #$64
    let t = 0x64;
    a = t; n = t;
    // 8B73 CMP $066D
    let t = m.w(0x66D);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8B76 BEQ $8B7A
    if n & 0xFF == 0 { return u8b7a(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8B78 BCS $8B70
    if c != 0 { return u8b70(m, left - 11, a, x, y, n | c << 16 | f & V); }
    return u8b7a(m, left - 10, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8b7a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0x8B7A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B7A CLC
    c = 0;
    // 8B7B ADC $067E
    let t = m.w(0x67E);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8B7E STA $067E
    m.set_w(0x67E, a);
    // 8B81 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 8B83 STA $0604
    m.set_w(0x604, a);
    // 8B86 LDA $067C
    let t = m.w(0x67C);
    a = t; n = t;
    // 8B89 CLC
    c = 0;
    // 8B8A ADC #$04
    let t = 0x04;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8B8C STA $067C
    m.set_w(0x67C, a);
    // 8B8F STA $0658
    m.set_w(0x658, a);
    // 8B92 JMP $8C8D
    return u8c8d(m, left - 35, a, x, y, n | c << 16 | v);
}

/// Person_State4DelayAndQuit
pub(super) fn u8b95(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8B95); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B95 LDA $29
    let t = m.w(0x29);
    a = t; n = t;
    // 8B97 BNE $8B9C
    if n & 0xFF != 0 { return u8b9c(m, left - 6, a, x, y, n | f & !NZ); }
    // 8B99 STA $0350
    m.set_w(0x350, a);
    return u8b9c(m, left - 9, a, x, y, n | f & !NZ);
}

pub(super) fn u8b9c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8B9C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B9C RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8B9C) }; return to(m, left - 6, a, x, y, f, t);
}

/// Person_DrawAndCheckCollisions
pub(super) fn u8b9d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8B9D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B9D JSR $8B00
    m.push(0x8B); m.push(0x9F);
    return u8b00(m, left - 6, a, x, y, f);
}

pub(super) fn u8ba0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8BA0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BA0 JSR $FA93
    m.push(0x8B); m.push(0xA2);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn u8ba3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8BA3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BA3 JMP $77DB
    return to(m, left - 3, a, x, y, f, 0x77DB);
}

/// Person_UpdateLifeOrMoney_Full
pub(super) fn u8ba6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x8BA6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BA6 LDA $AD
    let t = m.w(0xAD);
    a = t; n = t;
    // 8BA8 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8BAA BNE $8BB2
    if n & 0xFF != 0 { return u8bb2(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 8BAC LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 8BAE AND #$01
    let t = 0x01;
    a &= t; n = a;
    // 8BB0 BNE $8BB8
    if n & 0xFF != 0 { return u8bb8(m, left - 15, a, x, y, n | c << 16 | f & V); }
    return u8bb2(m, left - 14, a, x, y, n | c << 16 | f & V);
}

/// Person_UpdateLifeOrMoney_Full@Draw
pub(super) fn u8bb2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8BB2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BB2 JSR $8B9D
    m.push(0x8B); m.push(0xB4);
    return u8b9d(m, left - 6, a, x, y, f);
}

pub(super) fn u8bb5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8BB5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BB5 JSR $8BCB
    m.push(0x8B); m.push(0xB7);
    return u8bcb(m, left - 6, a, x, y, f);
}

pub(super) fn u8bb8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8BB8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BB8 LDA $AD
    let t = m.w(0xAD);
    a = t; n = t;
    // 8BBA JSR $E5E2
    m.push(0x8B); m.push(0xBC);
    return bank7::ue5e2(m, left - 9, a, x, y, n | f & !NZ);
}

/// Person_DrawLifeOrMoneyItems
pub(super) fn u8bcb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x8BCB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BCB LDX #$01
    let t = 0x01;
    x = t; n = t;
    return u8bcd(m, left - 2, a, x, y, n | f & !NZ);
}

/// Person_DrawLifeOrMoneyItems@LoopItem
pub(super) fn u8bcd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0x8BCD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BCD TXA
    a = x; n = a;
    // 8BCE PHA
    m.push(a);
    // 8BCF LDA $8BC7,X
    let t = m.p(x + 0x04BC7); left -= (x + 0xC7 >> 8) as i32;
    a = t; n = t;
    // 8BD2 STA $83
    m.set_w(0x83, a);
    // 8BD4 LDA #$98
    let t = 0x98;
    a = t; n = t;
    // 8BD6 STA $97
    m.set_w(0x97, a);
    // 8BD8 LDA $8BC9,X
    let t = m.p(x + 0x04BC9); left -= (x + 0xC9 >> 8) as i32;
    a = t; n = t;
    // 8BDB LDX #$13
    let t = 0x13;
    x = t; n = t;
    // 8BDD JSR $E70E
    m.push(0x8B); m.push(0xDF);
    return bank7::ue70e(m, left - 29, a, x, y, n | f & !NZ);
}

pub(super) fn u8be0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x8BE0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BE0 PLA
    a = m.pull(); n = a;
    // 8BE1 TAX
    x = a; n = x;
    // 8BE2 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 8BE3 BPL $8BCD
    if n & N == 0 { return u8bcd(m, left - 11, a, x, y, n | f & !NZ); }
    // 8BE5 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | f & !NZ, 0x8BE5) }; return to(m, left - 16, a, x, y, n | f & !NZ, t);
}

/// Person_LifeOrMoneyState0ShowCosts
pub(super) fn u8be6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8BE6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BE6 LDA #$0A
    let t = 0x0A;
    a = t; n = t;
    // 8BE8 STA $29
    m.set_w(0x29, a);
    // 8BEA LDA #$76
    let t = 0x76;
    a = t; n = t;
    // 8BEC JMP $87F2
    return u87f2(m, left - 10, a, x, y, n | f & !NZ);
}

/// Person_LifeOrMoneyState2Choose
pub(super) fn u8bef(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x8BEF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BEF LDX #$01
    let t = 0x01;
    x = t; n = t;
    return u8bf1(m, left - 2, a, x, y, n | f & !NZ);
}

/// Person_LifeOrMoneyState2Choose@LoopItem
pub(super) fn u8bf1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x8BF1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BF1 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 8BF3 CMP $8BC7,X
    let t = m.p(x + 0x04BC7); left -= (x + 0xC7 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8BF6 BNE $8C04
    if n & 0xFF != 0 { return u8c04(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 8BF8 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 8BFA SEC
    c = 1;
    // 8BFB SBC #$98
    let t = 0x98;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8BFD JSR $701F
    m.push(0x8B); m.push(0xFF);
    return to(m, left - 22, a, x, y, n | c << 16 | v, 0x701F);
}

pub(super) fn u8c00(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8C00); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C00 CMP #$06
    let t = 0x06;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8C02 BCC $8C08
    if c == 0 { return u8c08(m, left - 5, a, x, y, n | c << 16 | f & V); }
    return u8c04(m, left - 4, a, x, y, n | c << 16 | f & V);
}

/// Person_LifeOrMoneyState2Choose@NextItem
pub(super) fn u8c04(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8C04); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C04 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 8C05 BPL $8BF1
    if n & N == 0 { return u8bf1(m, left - 6, a, x, y, n | f & !NZ); }
    return u8c07(m, left - 4, a, x, y, n | f & !NZ);
}

/// Person_LifeOrMoneyState2Choose@Exit
pub(super) fn u8c07(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8C07); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C07 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8C07) }; return to(m, left - 6, a, x, y, f, t);
}

/// Person_LifeOrMoneyState2Choose@Pay
pub(super) fn u8c08(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x8C08); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C08 CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 8C0A BEQ $8C1F
    if n & 0xFF == 0 { return u8c1f(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 8C0C LDA #$32
    let t = 0x32;
    a = t; n = t;
    // 8C0E CMP $066D
    let t = m.w(0x66D);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8C11 BEQ $8C15
    if n & 0xFF == 0 { return u8c15(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 8C13 BCS $8C07
    if c != 0 { return u8c07(m, left - 15, a, x, y, n | c << 16 | f & V); }
    return u8c15(m, left - 14, a, x, y, n | c << 16 | f & V);
}

/// Person_LifeOrMoneyState2Choose@PayWithMoney
pub(super) fn u8c15(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8C15); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C15 CLC
    c = 0;
    // 8C16 ADC $067E
    let t = m.w(0x67E);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8C19 STA $067E
    m.set_w(0x67E, a);
    // 8C1C JMP $8C4D
    return u8c4d(m, left - 13, a, x, y, n | c << 16 | v);
}

/// Person_LifeOrMoneyState2Choose@PayWithHeartContainer
pub(super) fn u8c1f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x8C1F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C1F LDA $066F
    let t = m.w(0x66F);
    a = t; n = t;
    // 8C22 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 8C24 CMP #$30
    let t = 0x30;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8C26 BCS $8C33
    if c != 0 { return u8c33(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 8C28 STA $066F
    m.set_w(0x66F, a);
    // 8C2B LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8C2D STA $0670
    m.set_w(0x670, a);
    // 8C30 JMP $8C4D
    return u8c4d(m, left - 23, a, x, y, n | c << 16 | f & V);
}

/// Person_LifeOrMoneyState2Choose@Reduce
pub(super) fn u8c33(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0x8C33); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C33 LDA $066F
    let t = m.w(0x66F);
    a = t; n = t;
    // 8C36 PHA
    m.push(a);
    // 8C37 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 8C39 SEC
    c = 1;
    // 8C3A SBC #$10
    let t = 0x10;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8C3C STA $00
    m.set_w(0x00, a);
    // 8C3E PLA
    a = m.pull(); n = a;
    // 8C3F AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 8C41 SEC
    c = 1;
    // 8C42 SBC #$01
    let t = 0x01;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8C44 BPL $8C48
    if n & N == 0 { return u8c48(m, left - 29, a, x, y, n | c << 16 | v); }
    // 8C46 LDA #$00
    let t = 0x00;
    a = t; n = t;
    return u8c48(m, left - 30, a, x, y, n | c << 16 | v);
}

pub(super) fn u8c48(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x8C48); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C48 ORA $00
    let t = m.w(0x00);
    a |= t; n = a;
    // 8C4A STA $066F
    m.set_w(0x66F, a);
    return u8c4d(m, left - 7, a, x, y, n | f & !NZ);
}

/// Person_LifeOrMoneyState2Choose@Paid
pub(super) fn u8c4d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x8C4D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C4D LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 8C4F STA $0604
    m.set_w(0x604, a);
    // 8C52 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 8C54 STA $04CE
    m.set_w(0x4CE, a);
    // 8C57 JMP $8C8D
    return u8c8d(m, left - 15, a, x, y, n | f & !NZ);
}

/// Grumble_Update_Full
pub(super) fn u8c5a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x8C5A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C5A LDA $AD
    let t = m.w(0xAD);
    a = t; n = t;
    // 8C5C CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8C5E BNE $8C66
    if n & 0xFF != 0 { return u8c66(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 8C60 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 8C62 AND #$01
    let t = 0x01;
    a &= t; n = a;
    // 8C64 BNE $8C6F
    if n & 0xFF != 0 { return u8c6f(m, left - 15, a, x, y, n | c << 16 | f & V); }
    return u8c66(m, left - 14, a, x, y, n | c << 16 | f & V);
}

/// Grumble_Update_Full@DrawAndCheckCollisions
pub(super) fn u8c66(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8C66); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C66 JSR $8B00
    m.push(0x8C); m.push(0x68);
    return u8b00(m, left - 6, a, x, y, f);
}

pub(super) fn u8c69(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8C69); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C69 JSR $FA93
    m.push(0x8C); m.push(0x6B);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn u8c6c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8C6C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C6C JSR $77DF
    m.push(0x8C); m.push(0x6E);
    return to(m, left - 6, a, x, y, f, 0x77DF);
}

pub(super) fn u8c6f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8C6F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C6F LDA $AD
    let t = m.w(0xAD);
    a = t; n = t;
    // 8C71 JSR $E5E2
    m.push(0x8C); m.push(0x73);
    return bank7::ue5e2(m, left - 9, a, x, y, n | f & !NZ);
}

/// Grumble_State1WaitForFood
pub(super) fn u8c7c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x8C7C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C7C LDY #$0F
    let t = 0x0F;
    y = t; n = t;
    // 8C7E LDA $00AC,Y
    let t = m.w(y + 0x00AC); left -= (y + 0xAC >> 8) as i32;
    a = t; n = t;
    // 8C81 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 8C82 BCC $8CAD
    if c == 0 { return u8cad(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 8C84 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // 8C86 STA $AC
    m.set_w(0xAC, a);
    // 8C88 LDA #$04
    let t = 0x04;
    a = t; n = t;
    // 8C8A STA $0602
    m.set_w(0x602, a);
    return u8c8d(m, left - 21, a, x, y, n | c << 16 | f & V);
}

/// Person_FlagTakenAndBlankText
pub(super) fn u8c8d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8C8D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C8D JSR $730C
    m.push(0x8C); m.push(0x8F);
    return to(m, left - 6, a, x, y, f, 0x730C);
}

pub(super) fn u8c90(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8C90); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C90 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // 8C92 STA $29
    m.set_w(0x29, a);
    // 8C94 LDA #$1E
    let t = 0x1E;
    a = t; n = t;
    // 8C96 JMP $87F2
    return u87f2(m, left - 10, a, x, y, n | f & !NZ);
}

/// Grumble_State3TakeFood
pub(super) fn u8c99(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8C99); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C99 JSR $F223
    m.push(0x8C); m.push(0x9B);
    return bank7::uf223(m, left - 6, a, x, y, f);
}

pub(super) fn u8c9c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x8C9C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C9C LDA $29
    let t = m.w(0x29);
    a = t; n = t;
    // 8C9E BNE $8CAD
    if n & 0xFF != 0 { return u8cad(m, left - 6, a, x, y, n | f & !NZ); }
    // 8CA0 LDY #$0F
    let t = 0x0F;
    y = t; n = t;
    // 8CA2 STA $00AC,Y
    m.set_w(y + 0x00AC, a);
    // 8CA5 STA $065D
    m.set_w(0x65D, a);
    // 8CA8 STA $AC
    m.set_w(0xAC, a);
    // 8CAA STA $0350
    m.set_w(0x350, a);
    return u8cad(m, left - 23, a, x, y, n | f & !NZ);
}

/// Person_InitUnderworld_Return
pub(super) fn u8cad(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8CAD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CAD RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8CAD) }; return to(m, left - 6, a, x, y, f, t);
}

/// Bank_CopyCommonCodeToRam
pub(super) fn u8d00(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x8D00); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D00 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8D02 STA $00
    m.set_w(0x00, a);
    // 8D04 LDA #$A5
    let t = 0xA5;
    a = t; n = t;
    // 8D06 STA $01
    m.set_w(0x01, a);
    // 8D08 LDA #$90
    let t = 0x90;
    a = t; n = t;
    // 8D0A STA $02
    m.set_w(0x02, a);
    // 8D0C LDA #$6C
    let t = 0x6C;
    a = t; n = t;
    // 8D0E STA $03
    m.set_w(0x03, a);
    // 8D10 LDY #$00
    let t = 0x00;
    y = t; n = t;
    return u8d12(m, left - 22, a, x, y, n | f & !NZ);
}

/// Bank_CopyCommonCodeToRam@Loop
pub(super) fn u8d12(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 65 { return out(m, left, a, x, y, f, 0x8D12); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D12 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0x8D12) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 8D14 STA ($02),Y
    if !m.write_at(m.pointer(0x02) + y & 0xFFFF, a) { return out(m, left - 5, a, x, y, n | f & !NZ, 0x8D14) }
    // 8D16 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 8D18 CLC
    c = 0;
    // 8D19 ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8D1B STA $00
    m.set_w(0x00, a);
    // 8D1D LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // 8D1F ADC #$00
    let t = 0x00;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8D21 STA $01
    m.set_w(0x01, a);
    // 8D23 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 8D25 CLC
    c = 0;
    // 8D26 ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8D28 STA $02
    m.set_w(0x02, a);
    // 8D2A LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // 8D2C ADC #$00
    let t = 0x00;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8D2E STA $03
    m.set_w(0x03, a);
    // 8D30 CMP #$7F
    let t = 0x7F;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8D32 BNE $8D12
    if n & 0xFF != 0 { return u8d12(m, left - 52, a, x, y, n | c << 16 | v); }
    // 8D34 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 8D36 CMP #$00
    let t = 0x00;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8D38 BNE $8D12
    if n & 0xFF != 0 { return u8d12(m, left - 59, a, x, y, n | c << 16 | v); }
    // 8D3A RTS
    let Some(t) = m.pull_return() else { return out(m, left - 58, a, x, y, n | c << 16 | v, 0x8D3A) }; return to(m, left - 64, a, x, y, n | c << 16 | v, t);
}

/// Chr_TransferDemoPatterns
pub(super) fn u8d47(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8D47); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D47 JSR $E625
    m.push(0x8D); m.push(0x49);
    return bank7::ue625(m, left - 6, a, x, y, f);
}

pub(super) fn u8d4a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x8D4A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D4A LDA $2002
    let t; (left, t) = m.chip_read(left - 3, 0x2002);
    a = t; n = t;
    return u8d4d(m, left, a, x, y, n | f & !NZ);
}

/// Chr_TransferDemoPatterns@LoopBlock
pub(super) fn u8d4d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0x8D4D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D4D LDA $051D
    let t = m.w(0x51D);
    a = t; n = t;
    // 8D50 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 8D51 TAX
    x = a; n = x;
    // 8D52 LDA $8D3B,X
    let t = m.p(x + 0x04D3B); left -= (x + 0x3B >> 8) as i32;
    a = t; n = t;
    // 8D55 STA $00
    m.set_w(0x00, a);
    // 8D57 LDA $8D3F,X
    let t = m.p(x + 0x04D3F); left -= (x + 0x3F >> 8) as i32;
    a = t; n = t;
    // 8D5A STA $02
    m.set_w(0x02, a);
    // 8D5C LDA $8D43,X
    let t = m.p(x + 0x04D43); left -= (x + 0x43 >> 8) as i32;
    a = t; n = t;
    // 8D5F STA $2006
    left = m.chip_write(left - 29, 0x2006, a);
    return u8d62(m, left, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8d62(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0x8D62); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D62 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 8D63 LDA $8D3B,X
    let t = m.p(x + 0x04D3B); left -= (x + 0x3B >> 8) as i32;
    a = t; n = t;
    // 8D66 STA $01
    m.set_w(0x01, a);
    // 8D68 LDA $8D3F,X
    let t = m.p(x + 0x04D3F); left -= (x + 0x3F >> 8) as i32;
    a = t; n = t;
    // 8D6B STA $03
    m.set_w(0x03, a);
    // 8D6D LDA $8D43,X
    let t = m.p(x + 0x04D43); left -= (x + 0x43 >> 8) as i32;
    a = t; n = t;
    // 8D70 JSR $8D84
    m.push(0x8D); m.push(0x72);
    return u8d84(m, left - 26, a, x, y, n | f & !NZ);
}

pub(super) fn u8d73(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x8D73); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D73 LDA $051D
    let t = m.w(0x51D);
    a = t; n = t;
    // 8D76 CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8D78 BNE $8D4D
    if n & 0xFF != 0 { return u8d4d(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8D7A LDA #$A5
    let t = 0xA5;
    a = t; n = t;
    // 8D7C STA $F6
    m.set_w(0xF6, a);
    // 8D7E LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8D80 STA $051D
    m.set_w(0x51D, a);
    // 8D83 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 19, a, x, y, n | c << 16 | f & V, 0x8D83) }; return to(m, left - 25, a, x, y, n | c << 16 | f & V, t);
}

/// Chr_TransferPatternBlock_Bank1
pub(super) fn u8d84(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x8D84); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D84 STA $2006
    left = m.chip_write(left - 3, 0x2006, a);
    return u8d87(m, left, a, x, y, f);
}

pub(super) fn u8d87(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x8D87); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D87 LDY #$00
    let t = 0x00;
    y = t; n = t;
    return u8d89(m, left - 2, a, x, y, n | f & !NZ);
}

/// Chr_TransferPatternBlock_Bank1@Loop
pub(super) fn u8d89(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8D89); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D89 LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0x8D89) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 8D8B STA $2007
    left = m.chip_write(left - 8, 0x2007, a);
    return u8d8e(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u8d8e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 58 { return out(m, left, a, x, y, f, 0x8D8E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D8E LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 8D90 CLC
    c = 0;
    // 8D91 ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8D93 STA $00
    m.set_w(0x00, a);
    // 8D95 LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // 8D97 ADC #$00
    let t = 0x00;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8D99 STA $01
    m.set_w(0x01, a);
    // 8D9B LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // 8D9D SEC
    c = 1;
    // 8D9E SBC #$01
    let t = 0x01;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8DA0 STA $03
    m.set_w(0x03, a);
    // 8DA2 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 8DA4 SBC #$00
    let t = 0x00;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8DA6 STA $02
    m.set_w(0x02, a);
    // 8DA8 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 8DAA BNE $8D89
    if n & 0xFF != 0 { return u8d89(m, left - 42, a, x, y, n | c << 16 | v); }
    // 8DAC LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    // 8DAE BNE $8D89
    if n & 0xFF != 0 { return u8d89(m, left - 47, a, x, y, n | c << 16 | v); }
    // 8DB0 INC $051D
    let i = 0x51D; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8DB3 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 52, a, x, y, n | c << 16 | v, 0x8DB3) }; return to(m, left - 58, a, x, y, n | c << 16 | v, t);
}

/// Whirlwind_SetLinkYAndSetUp
pub(super) fn ua000(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA000); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A000 STA $84
    m.set_w(0x84, a);
    return ua002(m, left - 3, a, x, y, f);
}

/// Whirlwind_SetUp
pub(super) fn ua002(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0xA002); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A002 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // A004 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // A006 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A008 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // A00A LDA #$2E
    let t = 0x2E;
    a = t; n = t;
    // A00C STA $034F,X
    m.set_w(x + 0x034F, a);
    // A00F RTS
    let Some(t) = m.pull_return() else { return out(m, left - 20, a, x, y, n | f & !NZ, 0xA00F) }; return to(m, left - 26, a, x, y, n | f & !NZ, t);
}

/// Whirlwind_Update_Full
pub(super) fn ua018(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 65 { return out(m, left, a, x, y, f, 0xA018); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A018 LDA $AC
    let t = m.w(0xAC);
    a = t; n = t;
    // A01A AND #$40
    let t = 0x40;
    a &= t; n = a;
    // A01C TAY
    y = a; n = y;
    // A01D LDA #$02
    let t = 0x02;
    a = t; n = t;
    // A01F CLC
    c = 0;
    // A020 ADC $70,X
    let t = m.w(x + 0x70 & 0xFF);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A022 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // A024 CPY #$40
    let t = 0x40;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // A026 BNE $A049
    if n & 0xFF != 0 { return ua049(m, left - 24, a, x, y, n | c << 16 | v); }
    // A028 LDY $0522
    let t = m.w(0x522);
    y = t; n = t;
    // A02B BEQ $A049
    if n & 0xFF == 0 { return ua049(m, left - 30, a, x, y, n | c << 16 | v); }
    // A02D STA $70
    m.set_w(0x70, a);
    // A02F DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A030 BEQ $A075
    if n & 0xFF == 0 { return ua075(m, left - 37, a, x, y, n | c << 16 | v); }
    // A032 CMP #$80
    let t = 0x80;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A034 BNE $A075
    if n & 0xFF != 0 { return ua075(m, left - 41, a, x, y, n | c << 16 | v); }
    // A036 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A037 STA $AC
    m.set_w(0xAC, a);
    // A039 STA $0522
    m.set_w(0x522, a);
    // A03C STA $034F,X
    m.set_w(x + 0x034F, a);
    // A03F TXA
    a = x; n = a;
    // A040 PHA
    m.push(a);
    // A041 JSR $71DE
    m.push(0xA0); m.push(0x43);
    return to(m, left - 65, a, x, y, n | c << 16 | v, 0x71DE);
}

pub(super) fn ua044(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xA044); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A044 PLA
    a = m.pull(); n = a;
    // A045 TAX
    x = a; n = x;
    // A046 JMP $A08A
    return ua08a(m, left - 9, a, x, y, n | f & !NZ);
}

/// Whirlwind_Update_Full@CheckCollision
pub(super) fn ua049(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA049); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A049 JSR $7AA7
    m.push(0xA0); m.push(0x4B);
    return to(m, left - 6, a, x, y, f, 0x7AA7);
}

pub(super) fn ua04c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 58 { return out(m, left, a, x, y, f, 0xA04C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A04C LDA $06
    let t = m.w(0x06);
    a = t; n = t;
    // A04E BEQ $A075
    if n & 0xFF == 0 { return ua075(m, left - 6, a, x, y, n | f & !NZ); }
    // A050 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // A052 STA $98
    m.set_w(0x98, a);
    // A054 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A055 STA $C0
    m.set_w(0xC0, a);
    // A057 STA $D3
    m.set_w(0xD3, a);
    // A059 STA $5A
    m.set_w(0x5A, a);
    // A05B LDA #$40
    let t = 0x40;
    a = t; n = t;
    // A05D STA $AC
    m.set_w(0xAC, a);
    // A05F LDA #$F8
    let t = 0xF8;
    a = t; n = t;
    // A061 STA $0248
    m.set_w(0x248, a);
    // A064 STA $024C
    m.set_w(0x24C, a);
    // A067 LDA $0523
    let t = m.w(0x523);
    a = t; n = t;
    // A06A AND #$07
    let t = 0x07;
    a &= t; n = a;
    // A06C TAY
    y = a; n = y;
    // A06D LDA $A010,Y
    let t = m.p(y + 0x06010); left -= (y + 0x10 >> 8) as i32;
    a = t; n = t;
    // A070 STA $EA
    m.set_w(0xEA, a);
    // A072 INC $0522
    let i = 0x522; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua075(m, left - 57, a, x, y, n | c << 16 | f & V);
}

/// Whirlwind_Update_Full@CheckRightEdge
pub(super) fn ua075(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xA075); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A075 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // A077 CMP #$F0
    let t = 0xF0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A079 BCC $A08A
    if c == 0 { return ua08a(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // A07B JSR $A08D
    m.push(0xA0); m.push(0x7D);
    return ua08d(m, left - 14, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua07e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xA07E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A07E LDA $0522
    let t = m.w(0x522);
    a = t; n = t;
    // A081 BEQ $A08A
    if n & 0xFF == 0 { return ua08a(m, left - 7, a, x, y, n | f & !NZ); }
    // A083 TXA
    a = x; n = a;
    // A084 PHA
    m.push(a);
    // A085 JSR $F182
    m.push(0xA0); m.push(0x87);
    return bank7::uf182(m, left - 17, a, x, y, n | f & !NZ);
}

pub(super) fn ua088(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA088); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A088 PLA
    a = m.pull(); n = a;
    // A089 TAX
    x = a; n = x;
    return ua08a(m, left - 6, a, x, y, n | f & !NZ);
}

/// Whirlwind_Update_Full@Draw
pub(super) fn ua08a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA08A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A08A JMP $A105
    return ua105(m, left - 3, a, x, y, f);
}

/// Whirlwind_Destroy
pub(super) fn ua08d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 48 { return out(m, left, a, x, y, f, 0xA08D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A08D LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A08F STA $034F,X
    m.set_w(x + 0x034F, a);
    // A092 STA $C0,X
    m.set_w(x + 0xC0 & 0xFF, a);
    // A094 STA $D3,X
    m.set_w(x + 0xD3 & 0xFF, a);
    // A096 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // A098 STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // A09A STA $04F0,X
    m.set_w(x + 0x04F0, a);
    // A09D LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // A09F STA $0492,X
    m.set_w(x + 0x0492, a);
    // A0A2 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // A0A4 STA $0405,X
    m.set_w(x + 0x0405, a);
    // A0A7 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 42, a, x, y, n | f & !NZ, 0xA0A7) }; return to(m, left - 48, a, x, y, n | f & !NZ, t);
}

/// Whirlwind_Summon
pub(super) fn ua0a8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xA0A8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0A8 LDA $12
    let t = m.w(0x12);
    a = t; n = t;
    // A0AA CMP #$05
    let t = 0x05;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A0AC BNE $A104
    if n & 0xFF != 0 { return ua104(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // A0AE JSR $A0F5
    m.push(0xA0); m.push(0xB0);
    return ua0f5(m, left - 13, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua0b1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA0B1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0B1 LDA $0523
    let t = m.w(0x523);
    a = t; n = t;
    // A0B4 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // A0B6 TAY
    y = a; n = y;
    // A0B7 LDA $E6BE,Y
    let t = m.p(y + 0x1E6BE); left -= (y + 0xBE >> 8) as i32;
    a = t; n = t;
    // A0BA STA $00
    m.set_w(0x00, a);
    return ua0bc(m, left - 15, a, x, y, n | f & !NZ);
}

/// Whirlwind_Summon@TestLevelPiece
pub(super) fn ua0bc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xA0BC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0BC LDA $0671
    let t = m.w(0x671);
    a = t; n = t;
    // A0BF BEQ $A104
    if n & 0xFF == 0 { return ua104(m, left - 8, a, x, y, n | f & !NZ); }
    // A0C1 BIT $00
    let t = m.w(0x00);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // A0C3 BNE $A0E0
    if n & 0xFF != 0 { return ua0e0(m, left - 12, a, x, y, n | c << 16 | v); }
    // A0C5 JSR $A0F5
    m.push(0xA0); m.push(0xC7);
    return ua0f5(m, left - 17, a, x, y, n | c << 16 | v);
}

pub(super) fn ua0c8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xA0C8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0C8 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // A0CA AND #$09
    let t = 0x09;
    a &= t; n = a;
    // A0CC BEQ $A0D7
    if n & 0xFF == 0 { return ua0d7(m, left - 8, a, x, y, n | f & !NZ); }
    // A0CE ASL $00
    let i = 0x00; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    // A0D0 BCC $A0BC
    if c == 0 { return ua0bc(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // A0D2 ROL $00
    let i = 0x00; let t = m.w(i); let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; m.set_w(i, t); n = t;
    // A0D4 JMP $A0BC
    return ua0bc(m, left - 22, a, x, y, n | c << 16 | f & V);
}

/// Whirlwind_Summon@DecreasingDir
pub(super) fn ua0d7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xA0D7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0D7 LSR $00
    let i = 0x00; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    // A0D9 BCC $A0BC
    if c == 0 { return ua0bc(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // A0DB ROR $00
    let i = 0x00; let t = m.w(i); let k = c; c = t & 1; let t = t >> 1 | k << 7; m.set_w(i, t); n = t;
    // A0DD JMP $A0BC
    return ua0bc(m, left - 15, a, x, y, n | c << 16 | f & V);
}

/// Whirlwind_Summon@MakeWhirlwind
pub(super) fn ua0e0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA0E0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0E0 LDA $0508
    let t = m.w(0x508);
    a = t; n = t;
    // A0E3 ORA $0522
    let t = m.w(0x522);
    a |= t; n = a;
    // A0E6 BNE $A104
    if n & 0xFF != 0 { return ua104(m, left - 12, a, x, y, n | f & !NZ); }
    // A0E8 JSR $FEBB
    m.push(0xA0); m.push(0xEA);
    return bank7::ufebb(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn ua0eb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xA0EB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0EB BEQ $A104
    if n & 0xFF == 0 { return ua104(m, left - 4, a, x, y, f); }
    // A0ED INC $0508
    let i = 0x508; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A0F0 TYA
    a = y; n = a;
    // A0F1 TAX
    x = a; n = x;
    // A0F2 JMP $A002
    return ua002(m, left - 15, a, x, y, n | f & !NZ);
}

/// Whirlwind_StepLevelIndex
pub(super) fn ua0f5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0xA0F5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A0F5 INC $0523
    let i = 0x523; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A0F8 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // A0FA AND #$09
    let t = 0x09;
    a &= t; n = a;
    // A0FC BNE $A104
    if n & 0xFF != 0 { return ua104(m, left - 15, a, x, y, n | f & !NZ); }
    // A0FE DEC $0523
    let i = 0x523; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A101 DEC $0523
    let i = 0x523; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return ua104(m, left - 25, a, x, y, n | f & !NZ);
}

/// Whirlwind_StepLevelIndex_Return
pub(super) fn ua104(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA104); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A104 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xA104) }; return to(m, left - 6, a, x, y, f, t);
}

/// Whirlwind_Draw
pub(super) fn ua105(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA105); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A105 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // A107 JSR $FA89
    m.push(0xA1); m.push(0x09);
    return bank7::ufa89(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ua10a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA10A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A10A LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // A10C AND #$03
    let t = 0x03;
    a &= t; n = a;
    // A10E JSR $7988
    m.push(0xA1); m.push(0x10);
    return to(m, left - 11, a, x, y, n | f & !NZ, 0x7988);
}

pub(super) fn ua111(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA111); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A111 JSR $FA72
    m.push(0xA1); m.push(0x13);
    return bank7::ufa72(m, left - 6, a, x, y, f);
}

pub(super) fn ua114(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xA114); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A114 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A116 JMP $77DF
    return to(m, left - 5, a, x, y, n | f & !NZ, 0x77DF);
}

/// Whirlwind_InitDropOffAndBeginUpdate
pub(super) fn ua121(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0xA121); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A121 LDA $0522
    let t = m.w(0x522);
    a = t; n = t;
    // A124 BEQ $A13B
    if n & 0xFF == 0 { return ua13b(m, left - 7, a, x, y, n | f & !NZ); }
    // A126 INC $0522
    let i = 0x522; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A129 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // A12B STA $AC
    m.set_w(0xAC, a);
    // A12D LDX #$09
    let t = 0x09;
    x = t; n = t;
    // A12F LDA $0523
    let t = m.w(0x523);
    a = t; n = t;
    // A132 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // A134 TAY
    y = a; n = y;
    // A135 LDA $A119,Y
    let t = m.p(y + 0x06119); left -= (y + 0x19 >> 8) as i32;
    a = t; n = t;
    // A138 JSR $A000
    m.push(0xA1); m.push(0x3A);
    return ua000(m, left - 37, a, x, y, n | f & !NZ);
}

/// Whirlwind_InitDropOffAndBeginUpdate@BeginUpdate
pub(super) fn ua13b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA13B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A13B JMP $6C90
    return to(m, left - 3, a, x, y, f, 0x6C90);
}

/// Link_CheckSlidingTileObjBlocking
pub(super) fn ua13e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xA13E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A13E LDX #$0C
    let t = 0x0C;
    x = t; n = t;
    return ua140(m, left - 2, a, x, y, n | f & !NZ);
}

/// Link_CheckSlidingTileObjBlocking@LoopTileObj
pub(super) fn ua140(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xA140); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A140 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // A143 CMP #$68
    let t = 0x68;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A145 BEQ $A153
    if n & 0xFF == 0 { return ua153(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // A147 CMP #$62
    let t = 0x62;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A149 BEQ $A153
    if n & 0xFF == 0 { return ua153(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // A14B CMP #$65
    let t = 0x65;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A14D BEQ $A153
    if n & 0xFF == 0 { return ua153(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // A14F CMP #$66
    let t = 0x66;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A151 BNE $A178
    if n & 0xFF != 0 { return ua178(m, left - 21, a, x, y, n | c << 16 | f & V); }
    return ua153(m, left - 20, a, x, y, n | c << 16 | f & V);
}

/// Link_CheckSlidingTileObjBlocking@Found
pub(super) fn ua153(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xA153); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A153 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // A155 CMP #$01
    let t = 0x01;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A157 BNE $A178
    if n & 0xFF != 0 { return ua178(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // A159 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // A15B SEC
    c = 1;
    // A15C SBC $70,X
    let t = m.w(x + 0x70 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A15E JSR $701F
    m.push(0xA1); m.push(0x60);
    return to(m, left - 23, a, x, y, n | c << 16 | v, 0x701F);
}

pub(super) fn ua161(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xA161); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A161 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A163 BCS $A178
    if c != 0 { return ua178(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A165 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // A167 CLC
    c = 0;
    // A168 ADC #$03
    let t = 0x03;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A16A SEC
    c = 1;
    // A16B SBC $84,X
    let t = m.w(x + 0x84 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A16D JSR $701F
    m.push(0xA1); m.push(0x6F);
    return to(m, left - 23, a, x, y, n | c << 16 | v, 0x701F);
}

pub(super) fn ua170(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xA170); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A170 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A172 BCS $A178
    if c != 0 { return ua178(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A174 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A176 STA $0F
    m.set_w(0x0F, a);
    return ua178(m, left - 9, a, x, y, n | c << 16 | f & V);
}

/// Link_CheckSlidingTileObjBlocking@NextTileObj
pub(super) fn ua178(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA178); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A178 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // A179 BNE $A140
    if n & 0xFF != 0 { return ua140(m, left - 5, a, x, y, n | f & !NZ); }
    // A17B RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, n | f & !NZ, 0xA17B) }; return to(m, left - 10, a, x, y, n | f & !NZ, t);
}

/// Item_UpdatePowerTriforceFanfare
pub(super) fn ua17c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0xA17C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A17C LDA $0509
    let t = m.w(0x509);
    a = t; n = t;
    // A17F BEQ $A1B0
    if n & 0xFF == 0 { return ua1b0(m, left - 7, a, x, y, n | f & !NZ); }
    // A181 LDA $28
    let t = m.w(0x28);
    a = t; n = t;
    // A183 BEQ $A19D
    if n & 0xFF == 0 { return ua19d(m, left - 12, a, x, y, n | f & !NZ); }
    // A185 LDY #$18
    let t = 0x18;
    y = t; n = t;
    // A187 LDA $28
    let t = m.w(0x28);
    a = t; n = t;
    // A189 BEQ $A196
    if n & 0xFF == 0 { return ua196(m, left - 19, a, x, y, n | f & !NZ); }
    // A18B AND #$07
    let t = 0x07;
    a &= t; n = a;
    // A18D CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A18F BCC $A193
    if c == 0 { return ua193(m, left - 25, a, x, y, n | c << 16 | f & V); }
    // A191 LDY #$78
    let t = 0x78;
    y = t; n = t;
    return ua193(m, left - 26, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua193(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xA193); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A193 STY $14
    m.set_w(0x14, y);
    // A195 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 3, a, x, y, f, 0xA195) }; return to(m, left - 9, a, x, y, f, t);
}

/// Item_UpdatePowerTriforceFanfare@FillHearts
pub(super) fn ua196(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA196); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A196 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // A198 STA $63
    m.set_w(0x63, a);
    // A19A INC $13
    let i = 0x13; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A19C RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | f & !NZ, 0xA19C) }; return to(m, left - 16, a, x, y, n | f & !NZ, t);
}

/// Item_UpdatePowerTriforceFanfare@EndFanfare
pub(super) fn ua19d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA19D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A19D JSR $A1D6
    m.push(0xA1); m.push(0x9F);
    return ua1d6(m, left - 6, a, x, y, f);
}

pub(super) fn ua1a0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xA1A0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1A0 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // A1A2 STA $0600
    m.set_w(0x600, a);
    // A1A5 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // A1A7 STA $0672
    m.set_w(0x672, a);
    // A1AA LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A1AB STA $AC
    m.set_w(0xAC, a);
    // A1AD STA $0509
    m.set_w(0x509, a);
    return ua1b0(m, left - 21, a, x, y, n | c << 16 | f & V);
}

/// Item_UpdatePowerTriforceFanfare@Exit
pub(super) fn ua1b0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA1B0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1B0 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xA1B0) }; return to(m, left - 6, a, x, y, f, t);
}

/// Item_BeginPowerTriforceFanfare
pub(super) fn ua1b1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xA1B1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1B1 INC $0509
    let i = 0x509; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A1B4 LDA #$C0
    let t = 0xC0;
    a = t; n = t;
    // A1B6 STA $28
    m.set_w(0x28, a);
    // A1B8 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // A1BA STA $AC
    m.set_w(0xAC, a);
    // A1BC RTS
    let Some(t) = m.pull_return() else { return out(m, left - 16, a, x, y, n | f & !NZ, 0xA1BC) }; return to(m, left - 22, a, x, y, n | f & !NZ, t);
}

/// Unused_ReplaceGanonBrownPaletteRow_Bank1
pub(super) fn ua1ce(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xA1CE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1CE LDY #$02
    let t = 0x02;
    y = t; n = t;
    // A1D0 BNE $A1D8
    if n & 0xFF != 0 { return ua1d8(m, left - 5, a, x, y, n | f & !NZ); }
    return ua1d2(m, left - 4, a, x, y, n | f & !NZ);
}

/// Unused_ReplaceGanonBluePaletteRow_Bank1
pub(super) fn ua1d2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xA1D2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1D2 LDY #$05
    let t = 0x05;
    y = t; n = t;
    // A1D4 BNE $A1D8
    if n & 0xFF != 0 { return ua1d8(m, left - 5, a, x, y, n | f & !NZ); }
    return ua1d6(m, left - 4, a, x, y, n | f & !NZ);
}

/// Ganon_AppendAshesPaletteRow_Bank1
pub(super) fn ua1d6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xA1D6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1D6 LDY #$08
    let t = 0x08;
    y = t; n = t;
    return ua1d8(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn ua1d8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA1D8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1D8 TYA
    a = y; n = a;
    // A1D9 PHA
    m.push(a);
    // A1DA LDX $0301
    let t = m.w(0x301);
    x = t; n = t;
    // A1DD LDY #$00
    let t = 0x00;
    y = t; n = t;
    return ua1df(m, left - 11, a, x, y, n | f & !NZ);
}

/// Ganon_AppendAshesPaletteRow_Bank1@CopyPaletteRecord
pub(super) fn ua1df(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xA1DF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1DF LDA $A1BD,Y
    let t = m.p(y + 0x061BD); left -= (y + 0xBD >> 8) as i32;
    a = t; n = t;
    // A1E2 STA $0302,X
    m.set_w(x + 0x0302, a);
    // A1E5 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // A1E6 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A1E7 CPY #$08
    let t = 0x08;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // A1E9 BNE $A1DF
    if n & 0xFF != 0 { return ua1df(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // A1EB STX $0301
    m.set_w(0x301, x);
    // A1EE PLA
    a = m.pull(); n = a;
    // A1EF TAY
    y = a; n = y;
    // A1F0 LDX #$02
    let t = 0x02;
    x = t; n = t;
    return ua1f2(m, left - 29, a, x, y, n | c << 16 | f & V);
}

/// Ganon_AppendAshesPaletteRow_Bank1@ReplaceColors
pub(super) fn ua1f2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0xA1F2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1F2 LDA $A1C5,Y
    let t = m.p(y + 0x061C5); left -= (y + 0xC5 >> 8) as i32;
    a = t; n = t;
    // A1F5 STA $0306,X
    m.set_w(x + 0x0306, a);
    // A1F8 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A1F9 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // A1FA BPL $A1F2
    if n & N == 0 { return ua1f2(m, left - 16, a, x, y, n | f & !NZ); }
    // A1FC LDX $0340
    let t = m.w(0x340);
    x = t; n = t;
    // A1FF RTS
    let Some(t) = m.pull_return() else { return out(m, left - 19, a, x, y, n | f & !NZ, 0xA1FF) }; return to(m, left - 25, a, x, y, n | f & !NZ, t);
}

/// Unused_DrawAshes_Bank1
pub(super) fn ua200(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA200); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A200 JSR $FA93
    m.push(0xA2); m.push(0x02);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn ua203(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xA203); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A203 LDA #$0B
    let t = 0x0B;
    a = t; n = t;
    // A205 JMP $77DF
    return to(m, left - 5, a, x, y, n | f & !NZ, 0x77DF);
}

/// Unused_ActivateRoomItem_Bank1
pub(super) fn ua208(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA208); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A208 LDA $BF
    let t = m.w(0xBF);
    a = t; n = t;
    // A20A BEQ $A21A
    if n & 0xFF == 0 { return ua21a(m, left - 6, a, x, y, n | f & !NZ); }
    // A20C JSR $7314
    m.push(0xA2); m.push(0x0E);
    return to(m, left - 11, a, x, y, n | f & !NZ, 0x7314);
}

pub(super) fn ua20f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xA20F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A20F BNE $A21A
    if n & 0xFF != 0 { return ua21a(m, left - 3, a, x, y, f); }
    // A211 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A213 STA $BF
    m.set_w(0xBF, a);
    // A215 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // A217 STA $0602
    m.set_w(0x602, a);
    return ua21a(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn ua21a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA21A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A21A RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xA21A) }; return to(m, left - 6, a, x, y, f, t);
}

/// Spawn_CheckTouchedArmosOrGravestone
pub(super) fn ua223(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xA223); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A223 LDA $0394
    let t = m.w(0x394);
    a = t; n = t;
    // A226 BNE $A23B
    if n & 0xFF != 0 { return ua23b(m, left - 7, a, x, y, n | f & !NZ); }
    // A228 LDA $03F8
    let t = m.w(0x3F8);
    a = t; n = t;
    // A22B BEQ $A23B
    if n & 0xFF == 0 { return ua23b(m, left - 13, a, x, y, n | f & !NZ); }
    // A22D LDA #$BB
    let t = 0xBB;
    a = t; n = t;
    // A22F STA $02
    m.set_w(0x02, a);
    // A231 LDX #$08
    let t = 0x08;
    x = t; n = t;
    // A233 LDA $049E
    let t = m.w(0x49E);
    a = t; n = t;
    return ua236(m, left - 23, a, x, y, n | f & !NZ);
}

/// Spawn_CheckTouchedArmosOrGravestone@NextTile
pub(super) fn ua236(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA236); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A236 INC $02
    let i = 0x02; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A238 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // A239 BPL $A23E
    if n & N == 0 { return ua23e(m, left - 10, a, x, y, n | f & !NZ); }
    return ua23b(m, left - 9, a, x, y, n | f & !NZ);
}

/// Spawn_CheckTouchedArmosOrGravestone@ReturnNoMatch
pub(super) fn ua23b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA23B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A23B LDX #$00
    let t = 0x00;
    x = t; n = t;
    // A23D RTS
    let Some(t) = m.pull_return() else { return out(m, left - 2, a, x, y, n | f & !NZ, 0xA23D) }; return to(m, left - 8, a, x, y, n | f & !NZ, t);
}

/// Spawn_CheckTouchedArmosOrGravestone@TestTile
pub(super) fn ua23e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 42 { return out(m, left, a, x, y, f, 0xA23E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A23E CMP $02
    let t = m.w(0x02);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A240 BNE $A236
    if n & 0xFF != 0 { return ua236(m, left - 6, a, x, y, n | c << 16 | f & V); }
    // A242 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // A244 STA $00
    m.set_w(0x00, a);
    // A246 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // A248 STA $01
    m.set_w(0x01, a);
    // A24A LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // A24C AND #$0C
    let t = 0x0C;
    a &= t; n = a;
    // A24E BEQ $A265
    if n & 0xFF == 0 { return ua265(m, left - 25, a, x, y, n | c << 16 | f & V); }
    // A250 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // A252 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // A254 TAY
    y = a; n = y;
    // A255 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // A257 CPY #$02
    let t = 0x02;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // A259 BCS $A25E
    if c != 0 { return ua25e(m, left - 39, a, x, y, n | c << 16 | f & V); }
    // A25B CLC
    c = 0;
    // A25C ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return ua25e(m, left - 42, a, x, y, n | c << 16 | v);
}

pub(super) fn ua25e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA25E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A25E AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // A260 STA $00
    m.set_w(0x00, a);
    // A262 JMP $A271
    return ua271(m, left - 8, a, x, y, n | f & !NZ);
}

/// Spawn_CheckTouchedArmosOrGravestone@CheckHorizontal
pub(super) fn ua265(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xA265); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A265 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // A267 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A268 BCS $A271
    if c != 0 { return ua271(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // A26A LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // A26C CLC
    c = 0;
    // A26D ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A26F STA $01
    m.set_w(0x01, a);
    return ua271(m, left - 17, a, x, y, n | c << 16 | v);
}

/// Spawn_CheckTouchedArmosOrGravestone@FindSlot
pub(super) fn ua271(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA271); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A271 JSR $FEBB
    m.push(0xA2); m.push(0x73);
    return bank7::ufebb(m, left - 6, a, x, y, f);
}

pub(super) fn ua274(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xA274); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A274 BEQ $A2CB
    if n & 0xFF == 0 { return ua2cb(m, left - 3, a, x, y, f); }
    // A276 LDX $59
    let t = m.w(0x59);
    x = t; n = t;
    // A278 LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // A27A JSR $7013
    m.push(0xA2); m.push(0x7C);
    return to(m, left - 14, a, x, y, n | f & !NZ, 0x7013);
}

pub(super) fn ua27d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 40 { return out(m, left, a, x, y, f, 0xA27D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A27D LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // A27F CLC
    c = 0;
    // A280 ADC $A21B,Y
    let t = m.p(y + 0x0621B); left -= (y + 0x1B >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A283 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // A285 LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // A287 CLC
    c = 0;
    // A288 ADC $A21F,Y
    let t = m.p(y + 0x0621F); left -= (y + 0x1F >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A28B STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // A28D LDA $0492,X
    let t = m.w(x + 0x0492); left -= (x + 0x92 >> 8) as i32;
    a = t; n = t;
    // A290 BEQ $A2CB
    if n & 0xFF == 0 { return ua2cb(m, left - 33, a, x, y, n | c << 16 | v); }
    // A292 LDY #$0B
    let t = 0x0B;
    y = t; n = t;
    // A294 STX $03
    m.set_w(0x03, x);
    return ua296(m, left - 37, a, x, y, n | c << 16 | v);
}

/// Spawn_CheckTouchedArmosOrGravestone@FindObjAtLocation
pub(super) fn ua296(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 44 { return out(m, left, a, x, y, f, 0xA296); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A296 CPY $03
    let t = m.w(0x03);
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // A298 BEQ $A2B4
    if n & 0xFF == 0 { return ua2b4(m, left - 6, a, x, y, n | c << 16 | f & V); }
    // A29A LDA $0070,Y
    let t = m.w(y + 0x0070); left -= (y + 0x70 >> 8) as i32;
    a = t; n = t;
    // A29D CMP $70,X
    let t = m.w(x + 0x70 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A29F BNE $A2B4
    if n & 0xFF != 0 { return ua2b4(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // A2A1 LDA $0084,Y
    let t = m.w(y + 0x0084); left -= (y + 0x84 >> 8) as i32;
    a = t; n = t;
    // A2A4 CMP $84,X
    let t = m.w(x + 0x84 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A2A6 BNE $A2B4
    if n & 0xFF != 0 { return ua2b4(m, left - 26, a, x, y, n | c << 16 | f & V); }
    // A2A8 LDA $034F,Y
    let t = m.w(y + 0x034F); left -= (y + 0x4F >> 8) as i32;
    a = t; n = t;
    // A2AB BNE $A2CB
    if n & 0xFF != 0 { return ua2cb(m, left - 32, a, x, y, n | c << 16 | f & V); }
    // A2AD LDA $0492,Y
    let t = m.w(y + 0x0492); left -= (y + 0x92 >> 8) as i32;
    a = t; n = t;
    // A2B0 BEQ $A2CB
    if n & 0xFF == 0 { return ua2cb(m, left - 38, a, x, y, n | c << 16 | f & V); }
    // A2B2 BNE $A2B7
    if n & 0xFF != 0 { return ua2b7(m, left - 40, a, x, y, n | c << 16 | f & V); }
    return ua2b4(m, left - 39, a, x, y, n | c << 16 | f & V);
}

/// Spawn_CheckTouchedArmosOrGravestone@NextObjAtLocation
pub(super) fn ua2b4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xA2B4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2B4 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A2B5 BNE $A296
    if n & 0xFF != 0 { return ua296(m, left - 5, a, x, y, n | f & !NZ); }
    return ua2b7(m, left - 4, a, x, y, n | f & !NZ);
}

/// Spawn_CheckTouchedArmosOrGravestone@ChooseObjType
pub(super) fn ua2b7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA2B7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2B7 LDA #$1E
    let t = 0x1E;
    a = t; n = t;
    // A2B9 LDY $02
    let t = m.w(0x02);
    y = t; n = t;
    // A2BB CPY #$C0
    let t = 0xC0;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // A2BD BCS $A2C1
    if c != 0 { return ua2c1(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // A2BF LDA #$22
    let t = 0x22;
    a = t; n = t;
    return ua2c1(m, left - 11, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua2c1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA2C1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2C1 STA $034F,X
    m.set_w(x + 0x034F, a);
    // A2C4 JSR $FEDA
    m.push(0xA2); m.push(0xC6);
    return bank7::ufeda(m, left - 11, a, x, y, f);
}

pub(super) fn ua2c7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA2C7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2C7 LDA #$3F
    let t = 0x3F;
    a = t; n = t;
    // A2C9 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    return ua2cb(m, left - 6, a, x, y, n | f & !NZ);
}

/// Spawn_CheckTouchedArmosOrGravestone@ReturnLinkSlot
pub(super) fn ua2cb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA2CB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2CB LDX #$00
    let t = 0x00;
    x = t; n = t;
    // A2CD RTS
    let Some(t) = m.pull_return() else { return out(m, left - 2, a, x, y, n | f & !NZ, 0xA2CD) }; return to(m, left - 8, a, x, y, n | f & !NZ, t);
}

/// RupeeStash_Init_Full
pub(super) fn ua2e2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xA2E2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2E2 LDA $04BF,X
    let t = m.w(x + 0x04BF); left -= (x + 0xBF >> 8) as i32;
    a = t; n = t;
    // A2E5 STA $01
    m.set_w(0x01, a);
    // A2E7 LDA #$35
    let t = 0x35;
    a = t; n = t;
    // A2E9 STA $00
    m.set_w(0x00, a);
    // A2EB LDX #$0A
    let t = 0x0A;
    x = t; n = t;
    return ua2ed(m, left - 14, a, x, y, n | f & !NZ);
}

/// RupeeStash_Init_Full@LoopRupee
pub(super) fn ua2ed(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA2ED); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2ED JSR $A2FE
    m.push(0xA2); m.push(0xEF);
    return ua2fe(m, left - 6, a, x, y, f);
}

pub(super) fn ua2f0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0xA2F0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2F0 LDA $A2CD,X
    let t = m.p(x + 0x062CD); left -= (x + 0xCD >> 8) as i32;
    a = t; n = t;
    // A2F3 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // A2F5 LDA $A2D7,X
    let t = m.p(x + 0x062D7); left -= (x + 0xD7 >> 8) as i32;
    a = t; n = t;
    // A2F8 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // A2FA DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // A2FB BNE $A2ED
    if n & 0xFF != 0 { return ua2ed(m, left - 21, a, x, y, n | f & !NZ); }
    // A2FD RTS
    let Some(t) = m.pull_return() else { return out(m, left - 20, a, x, y, n | f & !NZ, 0xA2FD) }; return to(m, left - 26, a, x, y, n | f & !NZ, t);
}

/// Obj_InitSimpleObject
pub(super) fn ua2fe(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0xA2FE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2FE LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // A300 STA $034F,X
    m.set_w(x + 0x034F, a);
    // A303 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A305 STA $0492,X
    m.set_w(x + 0x0492, a);
    // A308 LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // A30A STA $04BF,X
    m.set_w(x + 0x04BF, a);
    // A30D RTS
    let Some(t) = m.pull_return() else { return out(m, left - 23, a, x, y, n | f & !NZ, 0xA30D) }; return to(m, left - 29, a, x, y, n | f & !NZ, t);
}

/// Trap_Init_Full
pub(super) fn ua31a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xA31A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A31A LDA $04BF,X
    let t = m.w(x + 0x04BF); left -= (x + 0xBF >> 8) as i32;
    a = t; n = t;
    // A31D STA $01
    m.set_w(0x01, a);
    // A31F LDY #$05
    let t = 0x05;
    y = t; n = t;
    // A321 LDA #$49
    let t = 0x49;
    a = t; n = t;
    // A323 STA $00
    m.set_w(0x00, a);
    // A325 CMP $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A328 BEQ $A32C
    if n & 0xFF == 0 { return ua32c(m, left - 21, a, x, y, n | c << 16 | f & V); }
    // A32A LDY #$03
    let t = 0x03;
    y = t; n = t;
    return ua32c(m, left - 22, a, x, y, n | c << 16 | f & V);
}

/// Trap_Init_Full@LoopTrap
pub(super) fn ua32c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0xA32C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A32C TYA
    a = y; n = a;
    // A32D CLC
    c = 0;
    // A32E ADC $0340
    let t = m.w(0x340);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A331 TAX
    x = a; n = x;
    // A332 LDA $A30E,Y
    let t = m.p(y + 0x0630E); left -= (y + 0x0E >> 8) as i32;
    a = t; n = t;
    // A335 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // A337 LDA $A314,Y
    let t = m.p(y + 0x06314); left -= (y + 0x14 >> 8) as i32;
    a = t; n = t;
    // A33A STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // A33C JSR $A2FE
    m.push(0xA3); m.push(0x3E);
    return ua2fe(m, left - 32, a, x, y, n | c << 16 | v);
}

pub(super) fn ua33f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA33F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A33F DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // A340 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A341 BPL $A32C
    if n & N == 0 { return ua32c(m, left - 7, a, x, y, n | f & !NZ); }
    // A343 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | f & !NZ, 0xA343) }; return to(m, left - 12, a, x, y, n | f & !NZ, t);
}

/// Trap_Update_Full
pub(super) fn ua34a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xA34A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A34A LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // A34C BNE $A399
    if n & 0xFF != 0 { return ua399(m, left - 7, a, x, y, n | f & !NZ); }
    // A34E LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // A350 SEC
    c = 1;
    // A351 SBC $84,X
    let t = m.w(x + 0x84 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A353 JSR $701F
    m.push(0xA3); m.push(0x55);
    return to(m, left - 21, a, x, y, n | c << 16 | v, 0x701F);
}

pub(super) fn ua356(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xA356); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A356 CMP #$0E
    let t = 0x0E;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A358 BCS $A37D
    if c != 0 { return ua37d(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A35A LDY #$01
    let t = 0x01;
    y = t; n = t;
    // A35C LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // A35E CMP $70,X
    let t = m.w(x + 0x70 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A360 BEQ $A37D
    if n & 0xFF == 0 { return ua37d(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // A362 BCS $A366
    if c != 0 { return ua366(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // A364 LDY #$02
    let t = 0x02;
    y = t; n = t;
    return ua366(m, left - 19, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua366(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xA366); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A366 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    return ua368(m, left - 4, a, x, y, n | f & !NZ);
}

/// Trap_Update_Full@TryCharge
pub(super) fn ua368(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0xA368); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A368 STA $0380,X
    m.set_w(x + 0x0380, a);
    // A36B TYA
    a = y; n = a;
    // A36C STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // A36E AND $A343,X
    let t = m.p(x + 0x06343); left -= (x + 0x43 >> 8) as i32;
    a &= t; n = a;
    // A371 BEQ $A37A
    if n & 0xFF == 0 { return ua37a(m, left - 18, a, x, y, n | f & !NZ); }
    // A373 INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A375 LDA #$70
    let t = 0x70;
    a = t; n = t;
    // A377 STA $03BC,X
    m.set_w(x + 0x03BC, a);
    return ua37a(m, left - 30, a, x, y, n | f & !NZ);
}

/// Trap_Update_Full@DrawAndCheckCollisions
pub(super) fn ua37a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA37A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A37A JMP $A3EB
    return ua3eb(m, left - 3, a, x, y, f);
}

/// Trap_Update_Full@CheckColumn
pub(super) fn ua37d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xA37D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A37D LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // A37F SEC
    c = 1;
    // A380 SBC $70,X
    let t = m.w(x + 0x70 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A382 JSR $701F
    m.push(0xA3); m.push(0x84);
    return to(m, left - 15, a, x, y, n | c << 16 | v, 0x701F);
}

pub(super) fn ua385(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xA385); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A385 CMP #$0E
    let t = 0x0E;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A387 BCS $A37A
    if c != 0 { return ua37a(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A389 LDY #$04
    let t = 0x04;
    y = t; n = t;
    // A38B LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // A38D CMP $84,X
    let t = m.w(x + 0x84 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A38F BEQ $A37A
    if n & 0xFF == 0 { return ua37a(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // A391 BCS $A395
    if c != 0 { return ua395(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // A393 LDY #$08
    let t = 0x08;
    y = t; n = t;
    return ua395(m, left - 19, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua395(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xA395); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A395 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // A397 BNE $A368
    if n & 0xFF != 0 { return ua368(m, left - 7, a, x, y, n | f & !NZ); }
    return ua399(m, left - 6, a, x, y, n | f & !NZ);
}

/// Trap_Update_Full@UpdateMovingStates
pub(super) fn ua399(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xA399); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A399 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // A39B STA $0F
    m.set_w(0x0F, a);
    // A39D JSR $F08D
    m.push(0xA3); m.push(0x9F);
    return bank7::uf08d(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn ua3a0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xA3A0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3A0 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // A3A3 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // A3A5 BNE $A3AA
    if n & 0xFF != 0 { return ua3aa(m, left - 9, a, x, y, n | f & !NZ); }
    // A3A7 STA $0394,X
    m.set_w(x + 0x0394, a);
    return ua3aa(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn ua3aa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA3AA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3AA JSR $7AA7
    m.push(0xA3); m.push(0xAC);
    return to(m, left - 6, a, x, y, f, 0x7AA7);
}

pub(super) fn ua3ad(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0xA3AD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3AD LDY $70,X
    let t = m.w(x + 0x70 & 0xFF);
    y = t; n = t;
    // A3AF LDA #$78
    let t = 0x78;
    a = t; n = t;
    // A3B1 STA $00
    m.set_w(0x00, a);
    // A3B3 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // A3B5 AND #$0C
    let t = 0x0C;
    a &= t; n = a;
    // A3B7 BEQ $A3BF
    if n & 0xFF == 0 { return ua3bf(m, left - 18, a, x, y, n | f & !NZ); }
    // A3B9 LDY $84,X
    let t = m.w(x + 0x84 & 0xFF);
    y = t; n = t;
    // A3BB LDA #$90
    let t = 0x90;
    a = t; n = t;
    // A3BD STA $00
    m.set_w(0x00, a);
    return ua3bf(m, left - 26, a, x, y, n | f & !NZ);
}

/// Trap_Update_Full@CheckState
pub(super) fn ua3bf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xA3BF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3BF LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // A3C1 AND #$01
    let t = 0x01;
    a &= t; n = a;
    // A3C3 BEQ $A3E1
    if n & 0xFF == 0 { return ua3e1(m, left - 9, a, x, y, n | f & !NZ); }
    // A3C5 TYA
    a = y; n = a;
    // A3C6 SEC
    c = 1;
    // A3C7 SBC $00
    let t = m.w(0x00);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A3C9 JSR $701F
    m.push(0xA3); m.push(0xCB);
    return to(m, left - 21, a, x, y, n | c << 16 | v, 0x701F);
}

pub(super) fn ua3cc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xA3CC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3CC CMP #$05
    let t = 0x05;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A3CE BCS $A3DE
    if c != 0 { return ua3de(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A3D0 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // A3D2 JSR $7013
    m.push(0xA3); m.push(0xD4);
    return to(m, left - 14, a, x, y, n | c << 16 | f & V, 0x7013);
}

pub(super) fn ua3d5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xA3D5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3D5 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // A3D7 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // A3D9 STA $03BC,X
    m.set_w(x + 0x03BC, a);
    // A3DC INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua3de(m, left - 17, a, x, y, n | f & !NZ);
}

/// Trap_Update_Full@Draw
pub(super) fn ua3de(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA3DE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3DE JMP $A3EB
    return ua3eb(m, left - 3, a, x, y, f);
}

/// Trap_Update_Full@FinishState2
pub(super) fn ua3e1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xA3E1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3E1 TYA
    a = y; n = a;
    // A3E2 CMP $0380,X
    let t = m.w(x + 0x0380); left -= (x + 0x80 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A3E5 BNE $A3EB
    if n & 0xFF != 0 { return ua3eb(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // A3E7 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A3E9 STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    return ua3eb(m, left - 14, a, x, y, n | c << 16 | f & V);
}

/// Trap_DrawAndCheckCollisions
pub(super) fn ua3eb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA3EB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3EB JMP $79BA
    return to(m, left - 3, a, x, y, f, 0x79BA);
}

/// RupeeStash_Update_Full
pub(super) fn ua3ee(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xA3EE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3EE TXA
    a = x; n = a;
    // A3EF PHA
    m.push(a);
    // A3F0 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // A3F2 SEC
    c = 1;
    // A3F3 SBC $84,X
    let t = m.w(x + 0x84 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A3F5 JSR $701F
    m.push(0xA3); m.push(0xF7);
    return to(m, left - 20, a, x, y, n | c << 16 | v, 0x701F);
}

pub(super) fn ua3f8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xA3F8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3F8 CMP #$09
    let t = 0x09;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A3FA BCS $A416
    if c != 0 { return ua416(m, left - 6, a, x, y, n | c << 16 | f & V); }
    // A3FC LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // A3FE SEC
    c = 1;
    // A3FF SBC $70,X
    let t = m.w(x + 0x70 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A401 JSR $701F
    m.push(0xA4); m.push(0x03);
    return to(m, left - 19, a, x, y, n | c << 16 | v, 0x701F);
}

pub(super) fn ua404(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA404); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A404 CMP #$09
    let t = 0x09;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A406 BCS $A416
    if c != 0 { return ua416(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A408 JSR $74A3
    m.push(0xA4); m.push(0x0A);
    return to(m, left - 10, a, x, y, n | c << 16 | f & V, 0x74A3);
}

pub(super) fn ua40b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA40B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A40B JSR $FEB1
    m.push(0xA4); m.push(0x0D);
    return bank7::ufeb1(m, left - 6, a, x, y, f);
}

pub(super) fn ua40e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xA40E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A40E LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A410 STA $034E
    m.set_w(0x34E, a);
    // A413 JMP $A420
    return ua420(m, left - 9, a, x, y, n | f & !NZ);
}

/// RupeeStash_Update_Full@DrawRupee
pub(super) fn ua416(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA416); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A416 JSR $FA93
    m.push(0xA4); m.push(0x18);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn ua419(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA419); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A419 LDX #$16
    let t = 0x16;
    x = t; n = t;
    // A41B LDY #$16
    let t = 0x16;
    y = t; n = t;
    // A41D JSR $E735
    m.push(0xA4); m.push(0x1F);
    return bank7::ue735(m, left - 10, a, x, y, n | f & !NZ);
}

/// RupeeStash_Update_Full@ExitRestoreX
pub(super) fn ua420(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA420); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A420 PLA
    a = m.pull(); n = a;
    // A421 TAX
    x = a; n = x;
    // A422 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | f & !NZ, 0xA422) }; return to(m, left - 12, a, x, y, n | f & !NZ, t);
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
