// Written by `cargo run -p units -- write` from the ROM and zelda-asm's labels; never edited. See `zcore::units`.
use super::*;

/// Sample_PlayBossHitCryIfHit
pub(super) fn u8000(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x8000); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8000 LDA $04F0,X
    let t = m.w(x + 0x04F0); left -= (x + 0xF0 >> 8) as i32;
    a = t; n = t;
    // 8003 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8005 BNE $800C
    if n & 0xFF != 0 { return u800c(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8007 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 8009 STA $0601
    m.set_w(0x601, a);
    return u800c(m, left - 14, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u800c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x800C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 800C RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x800C) }; return to(m, left - 6, a, x, y, f, t);
}

/// Sample_PlayBossDeathCryIfDying
pub(super) fn u800d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x800D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 800D LDA $0405,X
    let t = m.w(x + 0x0405); left -= (x + 0x05 >> 8) as i32;
    a = t; n = t;
    // 8010 BEQ $800C
    if n & 0xFF == 0 { return u800c(m, left - 7, a, x, y, n | f & !NZ); }
    // 8012 JMP $B010
    return ub010(m, left - 9, a, x, y, n | f & !NZ);
}

/// MonsterShot_Init
pub(super) fn u8015(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8015); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8015 LDA #$C0
    let t = 0xC0;
    a = t; n = t;
    // 8017 BNE $801B
    if n & 0xFF != 0 { return u801b(m, left - 5, a, x, y, n | f & !NZ); }
    return u8019(m, left - 4, a, x, y, n | f & !NZ);
}

/// MonsterShot_InitType54
pub(super) fn u8019(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x8019); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8019 LDA #$E0
    let t = 0xE0;
    a = t; n = t;
    return u801b(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn u801b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x801B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 801B STA $03BC,X
    m.set_w(x + 0x03BC, a);
    // 801E JMP $FEDA
    return bank7::ufeda(m, left - 8, a, x, y, f);
}

/// Unused_Walker_InitWithTimer80
pub(super) fn u8021(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8021); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8021 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 8023 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    return u8025(m, left - 6, a, x, y, n | f & !NZ);
}

/// Walker_Init
pub(super) fn u8025(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x8025); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8025 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8027 BNE $804E
    if n & 0xFF != 0 { return u804e(m, left - 7, a, x, y, n | f & !NZ); }
    // 8029 LDY #$02
    let t = 0x02;
    y = t; n = t;
    // 802B LDA $61
    let t = m.w(0x61);
    a = t; n = t;
    // 802D SEC
    c = 1;
    // 802E SBC $70,X
    let t = m.w(x + 0x70 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8030 BCS $8033
    if c != 0 { return u8033(m, left - 20, a, x, y, n | c << 16 | v); }
    // 8032 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    return u8033(m, left - 21, a, x, y, n | c << 16 | v);
}

pub(super) fn u8033(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x8033); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8033 STA $00
    m.set_w(0x00, a);
    // 8035 STY $01
    m.set_w(0x01, y);
    // 8037 STY $98,X
    m.set_w(x + 0x98 & 0xFF, y);
    // 8039 LDY #$04
    let t = 0x04;
    y = t; n = t;
    // 803B LDA $62
    let t = m.w(0x62);
    a = t; n = t;
    // 803D SEC
    c = 1;
    // 803E SBC $84,X
    let t = m.w(x + 0x84 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8040 BCS $8044
    if c != 0 { return u8044(m, left - 24, a, x, y, n | c << 16 | v); }
    // 8042 LDY #$08
    let t = 0x08;
    y = t; n = t;
    return u8044(m, left - 25, a, x, y, n | c << 16 | v);
}

pub(super) fn u8044(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x8044); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8044 STY $98,X
    m.set_w(x + 0x98 & 0xFF, y);
    // 8046 CMP $00
    let t = m.w(0x00);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8048 BCC $804E
    if c == 0 { return u804e(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 804A LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // 804C STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    return u804e(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Walker_Init@Exit
pub(super) fn u804e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x804E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 804E RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x804E) }; return to(m, left - 6, a, x, y, f, t);
}

/// StandingFire_Update
pub(super) fn u804f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x804F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 804F JSR $7AA7
    m.push(0x80); m.push(0x51);
    return to(m, left - 6, a, x, y, f, 0x7AA7);
}

pub(super) fn u8052(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8052); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8052 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 8054 JSR $7988
    m.push(0x80); m.push(0x56);
    return to(m, left - 8, a, x, y, n | f & !NZ, 0x7988);
}

pub(super) fn u8057(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8057); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8057 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 8059 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 805B JSR $FA4F
    m.push(0x80); m.push(0x5D);
    return bank7::ufa4f(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u805e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x805E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 805E LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 8061 CMP #$40
    let t = 0x40;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8063 BEQ $8069
    if n & 0xFF == 0 { return u8069(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8065 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8067 STA $0F
    m.set_w(0x0F, a);
    return u8069(m, left - 13, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8069(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8069); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8069 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 806B JMP $77DF
    return to(m, left - 5, a, x, y, n | f & !NZ, 0x77DF);
}

/// Wanderer_Update
pub(super) fn u806e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x806E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 806E STA $041F,X
    m.set_w(x + 0x041F, a);
    // 8071 LDA $C0,X
    let t = m.w(x + 0xC0 & 0xFF);
    a = t; n = t;
    // 8073 BEQ $8078
    if n & 0xFF == 0 { return u8078(m, left - 12, a, x, y, n | f & !NZ); }
    // 8075 JMP $EEB8
    return bank7::ueeb8(m, left - 14, a, x, y, n | f & !NZ);
}

pub(super) fn u8078(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8078); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8078 LDA $066C
    let t = m.w(0x66C);
    a = t; n = t;
    // 807B ORA $3D,X
    let t = m.w(x + 0x3D & 0xFF);
    a |= t; n = a;
    // 807D BNE $80A3
    if n & 0xFF != 0 { return u80a3(m, left - 11, a, x, y, n | f & !NZ); }
    // 807F JMP $8094
    return u8094(m, left - 13, a, x, y, n | f & !NZ);
}

/// Unused_Wanderer_SetTurnRateByType
pub(super) fn u8082(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8082); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8082 LDA #$70
    let t = 0x70;
    a = t; n = t;
    // 8084 LDY $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    y = t; n = t;
    // 8087 CPY #$05
    let t = 0x05;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8089 BEQ $808D
    if n & 0xFF == 0 { return u808d(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 808B LDA #$A0
    let t = 0xA0;
    a = t; n = t;
    return u808d(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u808d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x808D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 808D STA $041F,X
    m.set_w(x + 0x041F, a);
    // 8090 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 8092 BMI $80A3
    if n & N != 0 { return u80a3(m, left - 12, a, x, y, n | f & !NZ); }
    return u8094(m, left - 11, a, x, y, n | f & !NZ);
}

/// Wanderer_MoveAndTurn
pub(super) fn u8094(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x8094); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8094 LDA $0478,X
    let t = m.w(x + 0x0478); left -= (x + 0x78 >> 8) as i32;
    a = t; n = t;
    // 8097 BEQ $809C
    if n & 0xFF == 0 { return u809c(m, left - 7, a, x, y, n | f & !NZ); }
    // 8099 DEC $0478,X
    let i = x + 0x0478; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return u809c(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn u809c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x809C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 809C JSR $EFD0
    m.push(0x80); m.push(0x9E);
    return bank7::uefd0(m, left - 6, a, x, y, f);
}

pub(super) fn u809f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x809F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 809F LDA $C0,X
    let t = m.w(x + 0xC0 & 0xFF);
    a = t; n = t;
    // 80A1 BEQ $80A4
    if n & 0xFF == 0 { return u80a4(m, left - 7, a, x, y, n | f & !NZ); }
    return u80a3(m, left - 6, a, x, y, n | f & !NZ);
}

/// Wanderer_Return
pub(super) fn u80a3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x80A3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80A3 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x80A3) }; return to(m, left - 6, a, x, y, f, t);
}

pub(super) fn u80a4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 56 { return out(m, left, a, x, y, f, 0x80A4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80A4 LDA $03BC,X
    let t = m.w(x + 0x03BC); left -= (x + 0xBC >> 8) as i32;
    a = t; n = t;
    // 80A7 BEQ $8116
    if n & 0xFF == 0 { return u8116(m, left - 8, a, x, y, n | f & !NZ); }
    // 80A9 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 80AC AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 80AE BNE $8116
    if n & 0xFF != 0 { return u8116(m, left - 16, a, x, y, n | f & !NZ); }
    // 80B0 STA $0394,X
    m.set_w(x + 0x0394, a);
    // 80B3 LDA $041F,X
    let t = m.w(x + 0x041F); left -= (x + 0x1F >> 8) as i32;
    a = t; n = t;
    // 80B6 CMP $19,X
    let t = m.w(x + 0x19 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 80B8 BCC $8104
    if c == 0 { return u8104(m, left - 31, a, x, y, n | c << 16 | f & V); }
    // 80BA LDA $AC
    let t = m.w(0xAC);
    a = t; n = t;
    // 80BC CMP #$FF
    let t = 0xFF;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 80BE BEQ $8104
    if n & 0xFF == 0 { return u8104(m, left - 38, a, x, y, n | c << 16 | f & V); }
    // 80C0 LDA $61
    let t = m.w(0x61);
    a = t; n = t;
    // 80C2 SEC
    c = 1;
    // 80C3 SBC $70,X
    let t = m.w(x + 0x70 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 80C5 BPL $80CC
    if n & N == 0 { return u80cc(m, left - 48, a, x, y, n | c << 16 | v); }
    // 80C7 EOR #$FF
    let t = 0xFF;
    a ^= t; n = a;
    // 80C9 CLC
    c = 0;
    // 80CA ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return u80cc(m, left - 53, a, x, y, n | c << 16 | v);
}

pub(super) fn u80cc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x80CC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80CC CMP #$09
    let t = 0x09;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 80CE BCS $80DC
    if c != 0 { return u80dc(m, left - 5, a, x, y, n | c << 16 | f & V); }
    return u80d0(m, left - 4, a, x, y, n | c << 16 | f & V);
}

/// Wanderer_Return@TurnVertically
pub(super) fn u80d0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x80D0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80D0 LDY #$08
    let t = 0x08;
    y = t; n = t;
    // 80D2 LDA $62
    let t = m.w(0x62);
    a = t; n = t;
    // 80D4 CMP $84,X
    let t = m.w(x + 0x84 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 80D6 BCC $80F5
    if c == 0 { return u80f5(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 80D8 LDY #$04
    let t = 0x04;
    y = t; n = t;
    // 80DA BNE $80F5
    if n & 0xFF != 0 { return u80f5(m, left - 16, a, x, y, n | c << 16 | f & V); }
    return u80dc(m, left - 15, a, x, y, n | c << 16 | f & V);
}

/// Wanderer_Return@CheckVerticalDistance
pub(super) fn u80dc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x80DC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80DC LDA $62
    let t = m.w(0x62);
    a = t; n = t;
    // 80DE SEC
    c = 1;
    // 80DF SBC $84,X
    let t = m.w(x + 0x84 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 80E1 BPL $80E8
    if n & N == 0 { return u80e8(m, left - 12, a, x, y, n | c << 16 | v); }
    // 80E3 EOR #$FF
    let t = 0xFF;
    a ^= t; n = a;
    // 80E5 CLC
    c = 0;
    // 80E6 ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return u80e8(m, left - 17, a, x, y, n | c << 16 | v);
}

pub(super) fn u80e8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x80E8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80E8 CMP #$09
    let t = 0x09;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 80EA BCS $8104
    if c != 0 { return u8104(m, left - 6, a, x, y, n | c << 16 | f & V); }
    return u80ec(m, left - 4, a, x, y, n | c << 16 | f & V);
}

/// Wanderer_Return@TurnHorizontally
pub(super) fn u80ec(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x80EC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80EC LDY #$01
    let t = 0x01;
    y = t; n = t;
    // 80EE LDA $61
    let t = m.w(0x61);
    a = t; n = t;
    // 80F0 CMP $70,X
    let t = m.w(x + 0x70 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 80F2 BCS $80F5
    if c != 0 { return u80f5(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 80F4 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return u80f5(m, left - 13, a, x, y, n | c << 16 | f & V);
}

/// Wanderer_Return@SetDirTowardTarget
pub(super) fn u80f5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x80F5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 80F5 STY $98,X
    m.set_w(x + 0x98 & 0xFF, y);
    // 80F7 LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // 80F9 STA $0478,X
    m.set_w(x + 0x0478, a);
    // 80FC LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 80FE STA $0412,X
    m.set_w(x + 0x0412, a);
    // 8101 JMP $8190
    return u8190(m, left - 23, a, x, y, n | f & !NZ);
}

/// Wanderer_Return@TurnIfTime
pub(super) fn u8104(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x8104); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8104 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8106 STA $0412,X
    m.set_w(x + 0x0412, a);
    // 8109 LDA $0478,X
    let t = m.w(x + 0x0478); left -= (x + 0x78 >> 8) as i32;
    a = t; n = t;
    // 810C BNE $8116
    if n & 0xFF != 0 { return u8116(m, left - 14, a, x, y, n | f & !NZ); }
    // 810E LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8110 AND #$0C
    let t = 0x0C;
    a &= t; n = a;
    // 8112 BNE $80EC
    if n & 0xFF != 0 { return u80ec(m, left - 23, a, x, y, n | f & !NZ); }
    // 8114 BEQ $80D0
    if n & 0xFF == 0 { return u80d0(m, left - 25, a, x, y, n | f & !NZ); }
    return u8116(m, left - 23, a, x, y, n | f & !NZ);
}

/// Wanderer_Return@SetInputDir
pub(super) fn u8116(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8116); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8116 JMP $8190
    return u8190(m, left - 3, a, x, y, f);
}

/// Goriya_Update
pub(super) fn u8119(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x8119); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8119 LDA $0350,X
    let t = m.w(x + 0x0350); left -= (x + 0x50 >> 8) as i32;
    a = t; n = t;
    // 811C CMP #$1E
    let t = 0x1E;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 811E BEQ $8124
    if n & 0xFF == 0 { return u8124(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8120 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 8122 BMI $812B
    if n & N != 0 { return u812b(m, left - 15, a, x, y, n | c << 16 | f & V); }
    return u8124(m, left - 14, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8124(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8124); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8124 JSR $EFD0
    m.push(0x81); m.push(0x26);
    return bank7::uefd0(m, left - 6, a, x, y, f);
}

pub(super) fn u8127(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x8127); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8127 LDA $C0,X
    let t = m.w(x + 0xC0 & 0xFF);
    a = t; n = t;
    // 8129 BEQ $812C
    if n & 0xFF == 0 { return u812c(m, left - 7, a, x, y, n | f & !NZ); }
    return u812b(m, left - 6, a, x, y, n | f & !NZ);
}

/// Goriya_Update@Exit
pub(super) fn u812b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x812B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 812B RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x812B) }; return to(m, left - 6, a, x, y, f, t);
}

/// Goriya_Update@AfterMove
pub(super) fn u812c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 58 { return out(m, left, a, x, y, f, 0x812C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 812C LDA $03BC,X
    let t = m.w(x + 0x03BC); left -= (x + 0xBC >> 8) as i32;
    a = t; n = t;
    // 812F BEQ $8190
    if n & 0xFF == 0 { return u8190(m, left - 7, a, x, y, n | f & !NZ); }
    // 8131 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 8134 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 8136 BNE $8190
    if n & 0xFF != 0 { return u8190(m, left - 15, a, x, y, n | f & !NZ); }
    // 8138 STA $0394,X
    m.set_w(x + 0x0394, a);
    // 813B LDA $AC
    let t = m.w(0xAC);
    a = t; n = t;
    // 813D CMP #$FF
    let t = 0xFF;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 813F BEQ $8190
    if n & 0xFF == 0 { return u8190(m, left - 27, a, x, y, n | c << 16 | f & V); }
    // 8141 LDA #$04
    let t = 0x04;
    a = t; n = t;
    // 8143 STA $02
    m.set_w(0x02, a);
    // 8145 LDA $62
    let t = m.w(0x62);
    a = t; n = t;
    // 8147 LDY $84,X
    let t = m.w(x + 0x84 & 0xFF);
    y = t; n = t;
    // 8149 CMP $84,X
    let t = m.w(x + 0x84 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 814B BCS $8153
    if c != 0 { return u8153(m, left - 45, a, x, y, n | c << 16 | f & V); }
    // 814D LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 814F LDY $62
    let t = m.w(0x62);
    y = t; n = t;
    // 8151 ASL $02
    let i = 0x02; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    return u8153(m, left - 56, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8153(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 41 { return out(m, left, a, x, y, f, 0x8153); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8153 STY $0E
    m.set_w(0x0E, y);
    // 8155 SEC
    c = 1;
    // 8156 SBC $0E
    let t = m.w(0x0E);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8158 STA $00
    m.set_w(0x00, a);
    // 815A LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 815C STA $03
    m.set_w(0x03, a);
    // 815E LDA $61
    let t = m.w(0x61);
    a = t; n = t;
    // 8160 LDY $70,X
    let t = m.w(x + 0x70 & 0xFF);
    y = t; n = t;
    // 8162 CMP $70,X
    let t = m.w(x + 0x70 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8164 BCS $816C
    if c != 0 { return u816c(m, left - 30, a, x, y, n | c << 16 | v); }
    // 8166 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 8168 LDY $61
    let t = m.w(0x61);
    y = t; n = t;
    // 816A ASL $03
    let i = 0x03; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    return u816c(m, left - 41, a, x, y, n | c << 16 | v);
}

pub(super) fn u816c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x816C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 816C STY $0E
    m.set_w(0x0E, y);
    // 816E SEC
    c = 1;
    // 816F SBC $0E
    let t = m.w(0x0E);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8171 STA $01
    m.set_w(0x01, a);
    // 8173 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 8175 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 8177 CMP $01
    let t = m.w(0x01);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8179 BCS $817C
    if c != 0 { return u817c(m, left - 22, a, x, y, n | c << 16 | v); }
    // 817B INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return u817c(m, left - 23, a, x, y, n | c << 16 | v);
}

pub(super) fn u817c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0x817C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 817C LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 817E STA $0412,X
    m.set_w(x + 0x0412, a);
    // 8181 LDA $0000,Y
    let t = m.w(y + 0x0000);
    a = t; n = t;
    // 8184 CMP #$51
    let t = 0x51;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8186 BCS $8190
    if c != 0 { return u8190(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // 8188 INC $0412,X
    let i = x + 0x0412; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 818B LDA $0002,Y
    let t = m.w(y + 0x0002); left -= (y + 0x02 >> 8) as i32;
    a = t; n = t;
    // 818E STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    return u8190(m, left - 30, a, x, y, n | c << 16 | f & V);
}

/// Walker_SetInputDirAndTryThrowBoomerang
pub(super) fn u8190(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 37 { return out(m, left, a, x, y, f, 0x8190); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8190 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8192 STA $03F8,X
    m.set_w(x + 0x03F8, a);
    // 8195 LDA #$5C
    let t = 0x5C;
    a = t; n = t;
    // 8197 LDY $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    y = t; n = t;
    // 819A CPY #$05
    let t = 0x05;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 819C BEQ $81AE
    if n & 0xFF == 0 { return u81ae(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // 819E CPY #$06
    let t = 0x06;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 81A0 BNE $81F2
    if n & 0xFF != 0 { return u81f2(m, left - 24, a, x, y, n | c << 16 | f & V); }
    // 81A2 LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // 81A4 CMP #$23
    let t = 0x23;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 81A6 BEQ $81AC
    if n & 0xFF == 0 { return u81ac(m, left - 32, a, x, y, n | c << 16 | f & V); }
    // 81A8 CMP #$77
    let t = 0x77;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 81AA BNE $81F2
    if n & 0xFF != 0 { return u81f2(m, left - 36, a, x, y, n | c << 16 | f & V); }
    return u81ac(m, left - 35, a, x, y, n | c << 16 | f & V);
}

/// Walker_SetInputDirAndTryThrowBoomerang@LoadBoomerangType
pub(super) fn u81ac(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x81AC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 81AC LDA #$5C
    let t = 0x5C;
    a = t; n = t;
    return u81ae(m, left - 2, a, x, y, n | f & !NZ);
}

/// Walker_SetInputDirAndTryThrowBoomerang@CheckTimerToShoot
pub(super) fn u81ae(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x81AE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 81AE LDY $28,X
    let t = m.w(x + 0x28 & 0xFF);
    y = t; n = t;
    // 81B0 BNE $81F2
    if n & 0xFF != 0 { return u81f2(m, left - 7, a, x, y, n | f & !NZ); }
    // 81B2 STA $00
    m.set_w(0x00, a);
    // 81B4 LDA $066C
    let t = m.w(0x66C);
    a = t; n = t;
    // 81B7 ORA $3D,X
    let t = m.w(x + 0x3D & 0xFF);
    a |= t; n = a;
    // 81B9 BNE $81F2
    if n & 0xFF != 0 { return u81f2(m, left - 20, a, x, y, n | f & !NZ); }
    // 81BB LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 81BD JSR $B179
    m.push(0x81); m.push(0xBF);
    return ub179(m, left - 28, a, x, y, n | f & !NZ);
}

pub(super) fn u81c0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 74 { return out(m, left, a, x, y, f, 0x81C0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 81C0 BCC $81F2
    if c == 0 { return u81f2(m, left - 3, a, x, y, f); }
    // 81C2 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 81C4 STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // 81C6 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 81C8 STA $0412,X
    m.set_w(x + 0x0412, a);
    // 81CB TXA
    a = x; n = a;
    // 81CC STA $042C,Y
    m.set_w(y + 0x042C, a);
    // 81CF TYA
    a = y; n = a;
    // 81D0 STA $042C,X
    m.set_w(x + 0x042C, a);
    // 81D3 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 81D5 STA $00AC,Y
    m.set_w(y + 0x00AC, a);
    // 81D8 LDA #$A0
    let t = 0xA0;
    a = t; n = t;
    // 81DA STA $03BC,Y
    m.set_w(y + 0x03BC, a);
    // 81DD LDA #$51
    let t = 0x51;
    a = t; n = t;
    // 81DF STA $0380,Y
    m.set_w(y + 0x0380, a);
    // 81E2 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 81E4 STA $0405,Y
    m.set_w(y + 0x0405, a);
    // 81E7 LDA #$03
    let t = 0x03;
    a = t; n = t;
    // 81E9 STA $03D0,Y
    m.set_w(y + 0x03D0, a);
    // 81EC LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // 81EE AND #$3F
    let t = 0x3F;
    a &= t; n = a;
    // 81F0 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    return u81f2(m, left - 74, a, x, y, n | f & !NZ);
}

/// Walker_SetInputDirAndTryThrowBoomerang@Exit
pub(super) fn u81f2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x81F2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 81F2 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x81F2) }; return to(m, left - 6, a, x, y, f, t);
}

/// PushBlock_Update
pub(super) fn u81f7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x81F7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 81F7 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 81F9 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 81FB JSR $E5E2
    m.push(0x81); m.push(0xFD);
    return bank7::ue5e2(m, left - 12, a, x, y, n | f & !NZ);
}

/// PushBlock_State0Idle
pub(super) fn u8204(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0x8204); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8204 LDA $034D
    let t = m.w(0x34D);
    a = t; n = t;
    // 8207 BEQ $825D
    if n & 0xFF == 0 { return u825d(m, left - 7, a, x, y, n | f & !NZ); }
    // 8209 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 820B CMP $70,X
    let t = m.w(x + 0x70 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 820D BNE $821C
    if n & 0xFF != 0 { return u821c(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // 820F LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 8211 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 8213 CLC
    c = 0;
    // 8214 ADC #$03
    let t = 0x03;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8216 SEC
    c = 1;
    // 8217 SBC $84,X
    let t = m.w(x + 0x84 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8219 JMP $822C
    return u822c(m, left - 33, a, x, y, n | c << 16 | v);
}

/// PushBlock_State0Idle@CheckAlignedY
pub(super) fn u821c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x821C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 821C LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 821E CLC
    c = 0;
    // 821F ADC #$03
    let t = 0x03;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8221 CMP $84,X
    let t = m.w(x + 0x84 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8223 BNE $825D
    if n & 0xFF != 0 { return u825d(m, left - 14, a, x, y, n | c << 16 | v); }
    // 8225 LDY #$02
    let t = 0x02;
    y = t; n = t;
    // 8227 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 8229 SEC
    c = 1;
    // 822A SBC $70,X
    let t = m.w(x + 0x70 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return u822c(m, left - 24, a, x, y, n | c << 16 | v);
}

/// PushBlock_State0Idle@TestDifference
pub(super) fn u822c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x822C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 822C BPL $8232
    if n & N == 0 { return u8232(m, left - 3, a, x, y, f); }
    // 822E INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 822F JSR $7021
    m.push(0x82); m.push(0x31);
    return to(m, left - 10, a, x, y, n | f & !NZ, 0x7021);
}

pub(super) fn u8232(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 54 { return out(m, left, a, x, y, f, 0x8232); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8232 CMP #$11
    let t = 0x11;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8234 BCS $825D
    if c != 0 { return u825d(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 8236 LDA $03F8
    let t = m.w(0x3F8);
    a = t; n = t;
    // 8239 CMP $81F3,Y
    let t = m.p(y + 0x101F3); left -= (y + 0xF3 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 823C BNE $825D
    if n & 0xFF != 0 { return u825d(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 823E INC $0412,X
    let i = x + 0x0412; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8241 LDY $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    y = t; n = t;
    // 8244 CPY #$10
    let t = 0x10;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8246 BCC $8262
    if c == 0 { return u8262(m, left - 30, a, x, y, n | c << 16 | f & V); }
    // 8248 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 824A INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 824C INC $F7
    let i = 0xF7; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 824E LDA #$74
    let t = 0x74;
    a = t; n = t;
    // 8250 JSR $E862
    m.push(0x82); m.push(0x52);
    return bank7::ue862(m, left - 52, a, x, y, n | c << 16 | f & V);
}

/// PushBlock_Draw
pub(super) fn u8253(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8253); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8253 JSR $FA93
    m.push(0x82); m.push(0x55);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn u8256(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8256); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8256 DEC $01
    let i = 0x01; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 8258 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 825A JMP $77DF
    return to(m, left - 10, a, x, y, n | f & !NZ, 0x77DF);
}

/// PushBlock_ResetPushTimer
pub(super) fn u825d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x825D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 825D LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 825F STA $0412,X
    m.set_w(x + 0x0412, a);
    return u8262(m, left - 7, a, x, y, n | f & !NZ);
}

/// PushBlock_State0Idle_Return
pub(super) fn u8262(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8262); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8262 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8262) }; return to(m, left - 6, a, x, y, f, t);
}

/// PushBlock_State1Moving
pub(super) fn u8263(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8263); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8263 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8265 STA $0F
    m.set_w(0x0F, a);
    // 8267 JSR $F08D
    m.push(0x82); m.push(0x69);
    return bank7::uf08d(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn u826a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x826A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 826A JSR $8253
    m.push(0x82); m.push(0x6C);
    return u8253(m, left - 6, a, x, y, f);
}

pub(super) fn u826d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x826D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 826D LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 8270 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8272 BEQ $8278
    if n & 0xFF == 0 { return u8278(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8274 CMP #$F0
    let t = 0xF0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8276 BNE $8289
    if n & 0xFF != 0 { return u8289(m, left - 13, a, x, y, n | c << 16 | f & V); }
    return u8278(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8278(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x8278); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8278 LDA #$04
    let t = 0x04;
    a = t; n = t;
    // 827A STA $0602
    m.set_w(0x602, a);
    // 827D INC $F7
    let i = 0xF7; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 827F LDA #$B0
    let t = 0xB0;
    a = t; n = t;
    // 8281 JSR $E862
    m.push(0x82); m.push(0x83);
    return bank7::ue862(m, left - 19, a, x, y, n | f & !NZ);
}

pub(super) fn u8284(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8284); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8284 INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8286 INC $04CF
    let i = 0x4CF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u8289(m, left - 12, a, x, y, n | f & !NZ);
}

/// PushBlock_State2Done
pub(super) fn u8289(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8289); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8289 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8289) }; return to(m, left - 6, a, x, y, f, t);
}

/// Sprite_HideOverLink
pub(super) fn u828a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x828A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 828A LDA #$F8
    let t = 0xF8;
    a = t; n = t;
    // 828C STA $0240
    m.set_w(0x240, a);
    // 828F STA $0244
    m.set_w(0x244, a);
    // 8292 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | f & !NZ, 0x8292) }; return to(m, left - 16, a, x, y, n | f & !NZ, t);
}

/// Sprite_DrawObjNotMirroredOverLink
pub(super) fn u8293(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8293); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8293 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 8295 BEQ $8299
    if n & 0xFF == 0 { return u8299(m, left - 5, a, x, y, n | f & !NZ); }
    return u8297(m, left - 4, a, x, y, n | f & !NZ);
}

/// Sprite_DrawObjMirroredOverLink
pub(super) fn u8297(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x8297); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8297 LDY #$01
    let t = 0x01;
    y = t; n = t;
    return u8299(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn u8299(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0x8299); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8299 STY $0C
    m.set_w(0x0C, y);
    // 829B LDY $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    y = t; n = t;
    // 829E INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 829F STA $0D
    m.set_w(0x0D, a);
    // 82A1 STY $0E
    m.set_w(0x0E, y);
    // 82A3 STX $08
    m.set_w(0x08, x);
    // 82A5 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // 82A7 STA $0343
    m.set_w(0x343, a);
    // 82AA LDA #$44
    let t = 0x44;
    a = t; n = t;
    // 82AC JMP $7804
    return to(m, left - 29, a, x, y, n | f & !NZ, 0x7804);
}

/// Fireball_Shoot
pub(super) fn u82af(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x82AF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 82AF STA $00
    m.set_w(0x00, a);
    // 82B1 JSR $FEBB
    m.push(0x82); m.push(0xB3);
    return bank7::ufebb(m, left - 9, a, x, y, f);
}

pub(super) fn u82b4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x82B4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 82B4 BEQ $82D0
    if n & 0xFF == 0 { return u82d0(m, left - 3, a, x, y, f); }
    // 82B6 TXA
    a = x; n = a;
    // 82B7 PHA
    m.push(a);
    // 82B8 TYA
    a = y; n = a;
    // 82B9 TAX
    x = a; n = x;
    // 82BA LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 82BC JSR $FEB3
    m.push(0x82); m.push(0xBE);
    return bank7::ufeb3(m, left - 20, a, x, y, n | f & !NZ);
}

pub(super) fn u82bf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 32 { return out(m, left, a, x, y, f, 0x82BF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 82BF TXA
    a = x; n = a;
    // 82C0 TAY
    y = a; n = y;
    // 82C1 PLA
    a = m.pull(); n = a;
    // 82C2 TAX
    x = a; n = x;
    // 82C3 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 82C5 CLC
    c = 0;
    // 82C6 ADC #$04
    let t = 0x04;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 82C8 STA $0070,Y
    m.set_w(y + 0x0070, a);
    // 82CB LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 82CD STA $0084,Y
    m.set_w(y + 0x0084, a);
    return u82d0(m, left - 32, a, x, y, n | c << 16 | v);
}

/// Fireball_Shoot@Exit
pub(super) fn u82d0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x82D0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 82D0 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x82D0) }; return to(m, left - 6, a, x, y, f, t);
}

/// MonsterShot_Update
pub(super) fn u82d7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0x82D7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 82D7 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 82D9 STA $0F
    m.set_w(0x0F, a);
    // 82DB LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 82DD AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 82DF CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 82E1 BNE $834C
    if n & 0xFF != 0 { return u834c(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // 82E3 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 82E6 CMP #$55
    let t = 0x55;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 82E8 BCS $82F6
    if c != 0 { return u82f6(m, left - 26, a, x, y, n | c << 16 | f & V); }
    // 82EA LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // 82EC BNE $82FE
    if n & 0xFF != 0 { return u82fe(m, left - 32, a, x, y, n | c << 16 | f & V); }
    // 82EE JSR $EDFA
    m.push(0x82); m.push(0xF0);
    return bank7::uedfa(m, left - 37, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u82f1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x82F1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 82F1 CMP $034A
    let t = m.w(0x34A);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 82F4 BCS $833B
    if c != 0 { return u833b(m, left - 8, a, x, y, n | c << 16 | f & V); }
    return u82f6(m, left - 6, a, x, y, n | c << 16 | f & V);
}

/// MonsterShot_Update@CheckBoundary
pub(super) fn u82f6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x82F6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 82F6 JSR $6FB8
    m.push(0x82); m.push(0xF8);
    return to(m, left - 6, a, x, y, f, 0x6FB8);
}

pub(super) fn u82f9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x82F9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 82F9 BEQ $833B
    if n & 0xFF == 0 { return u833b(m, left - 4, a, x, y, f); }
    // 82FB JSR $F08D
    m.push(0x82); m.push(0xFD);
    return bank7::uf08d(m, left - 8, a, x, y, f);
}

/// MonsterShot_Update@CheckLinkCollision
pub(super) fn u82fe(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x82FE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 82FE JSR $8371
    m.push(0x83); m.push(0x00);
    return u8371(m, left - 6, a, x, y, f);
}

pub(super) fn u8301(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8301); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8301 LDA $06
    let t = m.w(0x06);
    a = t; n = t;
    // 8303 BNE $833B
    if n & 0xFF != 0 { return u833b(m, left - 6, a, x, y, n | f & !NZ); }
    return u8305(m, left - 5, a, x, y, n | f & !NZ);
}

/// MonsterShot_Draw
pub(super) fn u8305(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8305); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8305 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 8308 CMP #$5B
    let t = 0x5B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 830A BNE $830F
    if n & 0xFF != 0 { return u830f(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 830C JMP $F57B
    return bank7::uf57b(m, left - 11, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u830f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x830F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 830F CMP #$57
    let t = 0x57;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8311 BCC $831A
    if c == 0 { return u831a(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 8313 CMP #$5A
    let t = 0x5A;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8315 BCS $831A
    if c != 0 { return u831a(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8317 JMP $F391
    return bank7::uf391(m, left - 11, a, x, y, n | c << 16 | f & V);
}

/// MonsterShot_Draw@DrawOthers
pub(super) fn u831a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x831A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 831A JSR $FA93
    m.push(0x83); m.push(0x1C);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn u831d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x831D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 831D STA $0D
    m.set_w(0x0D, a);
    // 831F LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 8321 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 8323 LDY $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    y = t; n = t;
    // 8326 CPY #$55
    let t = 0x55;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8328 BCS $8333
    if c != 0 { return u8333(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // 832A LDY #$03
    let t = 0x03;
    y = t; n = t;
    return u832c(m, left - 18, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u832c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x832C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 832C INC $00
    let i = 0x00; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 832E DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 832F BPL $832C
    if n & N == 0 { return u832c(m, left - 10, a, x, y, n | f & !NZ); }
    // 8331 LDA #$00
    let t = 0x00;
    a = t; n = t;
    return u8333(m, left - 11, a, x, y, n | f & !NZ);
}

/// MonsterShot_Draw@Draw
pub(super) fn u8333(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8333); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8333 JSR $7988
    m.push(0x83); m.push(0x35);
    return to(m, left - 6, a, x, y, f, 0x7988);
}

pub(super) fn u8336(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8336); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8336 LDA $0D
    let t = m.w(0x0D);
    a = t; n = t;
    // 8338 JMP $77DF
    return to(m, left - 6, a, x, y, n | f & !NZ, 0x77DF);
}

/// MonsterShot_Destroy
pub(super) fn u833b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x833B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 833B LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 833E CMP #$55
    let t = 0x55;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8340 BEQ $8349
    if n & 0xFF == 0 { return u8349(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8342 CMP #$56
    let t = 0x56;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8344 BEQ $8349
    if n & 0xFF == 0 { return u8349(m, left - 13, a, x, y, n | c << 16 | f & V); }
    return u8346(m, left - 12, a, x, y, n | c << 16 | f & V);
}

/// MonsterShot_DestroyCounted
pub(super) fn u8346(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8346); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8346 DEC $034C
    let i = 0x34C; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return u8349(m, left - 6, a, x, y, n | f & !NZ);
}

pub(super) fn u8349(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8349); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8349 JMP $FEB1
    return bank7::ufeb1(m, left - 3, a, x, y, f);
}

/// MonsterShot_Bounce
pub(super) fn u834c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x834C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 834C LDA $0380,X
    let t = m.w(x + 0x0380); left -= (x + 0x80 >> 8) as i32;
    a = t; n = t;
    // 834F JSR $7013
    m.push(0x83); m.push(0x51);
    return to(m, left - 10, a, x, y, n | f & !NZ, 0x7013);
}

pub(super) fn u8352(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 51 { return out(m, left, a, x, y, f, 0x8352); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8352 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 8354 CLC
    c = 0;
    // 8355 ADC $82D3,Y
    let t = m.p(y + 0x102D3); left -= (y + 0xD3 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8358 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 835A LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 835C CLC
    c = 0;
    // 835D ADC $82D1,Y
    let t = m.p(y + 0x102D1); left -= (y + 0xD1 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8360 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 8362 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 8365 CLC
    c = 0;
    // 8366 ADC #$02
    let t = 0x02;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8368 STA $0394,X
    m.set_w(x + 0x0394, a);
    // 836B CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 836D BCS $833B
    if c != 0 { return u833b(m, left - 46, a, x, y, n | c << 16 | v); }
    // 836F BCC $8305
    if c == 0 { return u8305(m, left - 48, a, x, y, n | c << 16 | v); }
    return u8371(m, left - 47, a, x, y, n | c << 16 | v);
}

/// MonsterShot_CheckLinkCollision
pub(super) fn u8371(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8371); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8371 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8373 STA $0394,X
    m.set_w(x + 0x0394, a);
    // 8376 JSR $7AA7
    m.push(0x83); m.push(0x78);
    return to(m, left - 13, a, x, y, n | f & !NZ, 0x7AA7);
}

pub(super) fn u8379(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x8379); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8379 LDA $034B
    let t = m.w(0x34B);
    a = t; n = t;
    // 837C BEQ $8387
    if n & 0xFF == 0 { return u8387(m, left - 7, a, x, y, n | f & !NZ); }
    // 837E LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 8380 STA $0380,X
    m.set_w(x + 0x0380, a);
    // 8383 LDA #$30
    let t = 0x30;
    a = t; n = t;
    // 8385 STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    return u8387(m, left - 20, a, x, y, n | f & !NZ);
}

/// MonsterShot_CheckLinkCollision@Exit
pub(super) fn u8387(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8387); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8387 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8387) }; return to(m, left - 6, a, x, y, f, t);
}

/// Fireball_Update
pub(super) fn u8399(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x8399); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8399 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 839B BNE $83CC
    if n & 0xFF != 0 { return u83cc(m, left - 7, a, x, y, n | f & !NZ); }
    // 839D STA $0451,X
    m.set_w(x + 0x0451, a);
    // 83A0 STA $045E,X
    m.set_w(x + 0x045E, a);
    // 83A3 JSR $704A
    m.push(0x83); m.push(0xA5);
    return to(m, left - 22, a, x, y, n | f & !NZ, 0x704A);
}

pub(super) fn u83a6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0x83A6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 83A6 LDA $0B
    let t = m.w(0x0B);
    a = t; n = t;
    // 83A8 STA $0412,X
    m.set_w(x + 0x0412, a);
    // 83AB LDA $0A
    let t = m.w(0x0A);
    a = t; n = t;
    // 83AD STA $0437,X
    m.set_w(x + 0x0437, a);
    // 83B0 ORA $0B
    let t = m.w(0x0B);
    a |= t; n = a;
    // 83B2 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 83B4 LDY #$04
    let t = 0x04;
    y = t; n = t;
    // 83B6 JSR $706F
    m.push(0x83); m.push(0xB8);
    return to(m, left - 31, a, x, y, n | f & !NZ, 0x706F);
}

pub(super) fn u83b9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 36 { return out(m, left, a, x, y, f, 0x83B9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 83B9 LDA $8388,Y
    let t = m.p(y + 0x10388); left -= (y + 0x88 >> 8) as i32;
    a = t; n = t;
    // 83BC STA $041F,X
    m.set_w(x + 0x041F, a);
    // 83BF LDA $8390,Y
    let t = m.p(y + 0x10390); left -= (y + 0x90 >> 8) as i32;
    a = t; n = t;
    // 83C2 STA $0444,X
    m.set_w(x + 0x0444, a);
    // 83C5 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 83C7 STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // 83C9 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // 83CB RTS
    let Some(t) = m.pull_return() else { return out(m, left - 28, a, x, y, n | f & !NZ, 0x83CB) }; return to(m, left - 34, a, x, y, n | f & !NZ, t);
}

/// Fireball_Update@Flying
pub(super) fn u83cc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x83CC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 83CC LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // 83CE BNE $83FC
    if n & 0xFF != 0 { return u83fc(m, left - 7, a, x, y, n | f & !NZ); }
    // 83D0 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 83D2 JSR $6FB6
    m.push(0x83); m.push(0xD4);
    return to(m, left - 16, a, x, y, n | f & !NZ, 0x6FB6);
}

pub(super) fn u83d5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x83D5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 83D5 BNE $83DA
    if n & 0xFF != 0 { return u83da(m, left - 3, a, x, y, f); }
    return u83d7(m, left - 2, a, x, y, f);
}

/// Fireball_Update@Destroy
pub(super) fn u83d7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x83D7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 83D7 JMP $FEB1
    return bank7::ufeb1(m, left - 3, a, x, y, f);
}

/// Fireball_Update@Move
pub(super) fn u83da(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x83DA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 83DA LDA $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    a = t; n = t;
    // 83DD STA $0F
    m.set_w(0x0F, a);
    // 83DF LDA $041F,X
    let t = m.w(x + 0x041F); left -= (x + 0x1F >> 8) as i32;
    a = t; n = t;
    // 83E2 LDY $0451,X
    let t = m.w(x + 0x0451); left -= (x + 0x51 >> 8) as i32;
    y = t; n = t;
    // 83E5 JSR $8407
    m.push(0x83); m.push(0xE7);
    return u8407(m, left - 21, a, x, y, n | f & !NZ);
}

pub(super) fn u83e8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0x83E8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 83E8 STA $0451,X
    m.set_w(x + 0x0451, a);
    // 83EB LDA $0437,X
    let t = m.w(x + 0x0437); left -= (x + 0x37 >> 8) as i32;
    a = t; n = t;
    // 83EE STA $0F
    m.set_w(0x0F, a);
    // 83F0 LDA $0444,X
    let t = m.w(x + 0x0444); left -= (x + 0x44 >> 8) as i32;
    a = t; n = t;
    // 83F3 LDY $045E,X
    let t = m.w(x + 0x045E); left -= (x + 0x5E >> 8) as i32;
    y = t; n = t;
    // 83F6 JSR $8407
    m.push(0x83); m.push(0xF8);
    return u8407(m, left - 26, a, x, y, n | f & !NZ);
}

pub(super) fn u83f9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x83F9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 83F9 STA $045E,X
    m.set_w(x + 0x045E, a);
    return u83fc(m, left - 5, a, x, y, f);
}

/// Fireball_Update@CheckCollisionAndDraw
pub(super) fn u83fc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x83FC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 83FC JSR $8371
    m.push(0x83); m.push(0xFE);
    return u8371(m, left - 6, a, x, y, f);
}

pub(super) fn u83ff(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x83FF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 83FF LDA $034B
    let t = m.w(0x34B);
    a = t; n = t;
    // 8402 BNE $83D7
    if n & 0xFF != 0 { return u83d7(m, left - 8, a, x, y, n | f & !NZ); }
    // 8404 JMP $8305
    return u8305(m, left - 9, a, x, y, n | f & !NZ);
}

/// Fireball_MoveOneAxis
pub(super) fn u8407(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x8407); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8407 STA $03BC,X
    m.set_w(x + 0x03BC, a);
    // 840A TYA
    a = y; n = a;
    // 840B STA $03A8,X
    m.set_w(x + 0x03A8, a);
    // 840E JSR $F08D
    m.push(0x84); m.push(0x10);
    return bank7::uf08d(m, left - 18, a, x, y, n | f & !NZ);
}

pub(super) fn u8411(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8411); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8411 LDA $03A8,X
    let t = m.w(x + 0x03A8); left -= (x + 0xA8 >> 8) as i32;
    a = t; n = t;
    // 8414 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, n | f & !NZ, 0x8414) }; return to(m, left - 10, a, x, y, n | f & !NZ, t);
}

/// Bubble_Init
pub(super) fn u8415(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8415); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8415 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // 8417 STA $03BC,X
    m.set_w(x + 0x03BC, a);
    // 841A JMP $8025
    return u8025(m, left - 10, a, x, y, n | f & !NZ);
}

/// Keese_InitBlue
pub(super) fn u841d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x841D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 841D LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // 841F AND #$07
    let t = 0x07;
    a &= t; n = a;
    // 8421 TAY
    y = a; n = y;
    // 8422 LDA $B24E,Y
    let t = m.p(y + 0x1324E); left -= (y + 0x4E >> 8) as i32;
    a = t; n = t;
    // 8425 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 8427 JSR $B20B
    m.push(0x84); m.push(0x29);
    return ub20b(m, left - 22, a, x, y, n | f & !NZ);
}

pub(super) fn u842a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x842A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 842A LDA #$C0
    let t = 0xC0;
    a = t; n = t;
    // 842C STA $04D1
    m.set_w(0x4D1, a);
    // 842F LDA #$1F
    let t = 0x1F;
    a = t; n = t;
    // 8431 STA $041F,X
    m.set_w(x + 0x041F, a);
    // 8434 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 13, a, x, y, n | f & !NZ, 0x8434) }; return to(m, left - 19, a, x, y, n | f & !NZ, t);
}

/// Keese_InitRedOrBlack
pub(super) fn u8435(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8435); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8435 JSR $841D
    m.push(0x84); m.push(0x37);
    return u841d(m, left - 6, a, x, y, f);
}

pub(super) fn u8438(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8438); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8438 LDA #$7F
    let t = 0x7F;
    a = t; n = t;
    // 843A STA $041F,X
    m.set_w(x + 0x041F, a);
    // 843D RTS
    let Some(t) = m.pull_return() else { return out(m, left - 7, a, x, y, n | f & !NZ, 0x843D) }; return to(m, left - 13, a, x, y, n | f & !NZ, t);
}

/// Bubble_Update
pub(super) fn u843e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x843E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 843E LDA #$40
    let t = 0x40;
    a = t; n = t;
    // 8440 JSR $806E
    m.push(0x84); m.push(0x42);
    return u806e(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u8443(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x8443); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8443 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 8446 CMP #$2B
    let t = 0x2B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8448 BEQ $8450
    if n & 0xFF == 0 { return u8450(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 844A SEC
    c = 1;
    // 844B SBC #$2B
    let t = 0x2B;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 844D JMP $8454
    return u8454(m, left - 15, a, x, y, n | c << 16 | v);
}

/// Bubble_Update@Flash
pub(super) fn u8450(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8450); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8450 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 8452 AND #$03
    let t = 0x03;
    a &= t; n = a;
    return u8454(m, left - 5, a, x, y, n | f & !NZ);
}

/// Bubble_Update@Animate
pub(super) fn u8454(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8454); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8454 JSR $7988
    m.push(0x84); m.push(0x56);
    return to(m, left - 6, a, x, y, f, 0x7988);
}

pub(super) fn u8457(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8457); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8457 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 8459 JSR $8476
    m.push(0x84); m.push(0x5B);
    return u8476(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u845c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x845C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 845C JSR $7AA7
    m.push(0x84); m.push(0x5E);
    return to(m, left - 6, a, x, y, f, 0x7AA7);
}

pub(super) fn u845f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x845F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 845F LDA $06
    let t = m.w(0x06);
    a = t; n = t;
    // 8461 BEQ $846E
    if n & 0xFF == 0 { return u846e(m, left - 6, a, x, y, n | f & !NZ); }
    // 8463 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 8466 CMP #$2B
    let t = 0x2B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8468 BNE $846F
    if n & 0xFF != 0 { return u846f(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // 846A LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 846C STA $4C
    m.set_w(0x4C, a);
    return u846e(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Bubble_Update@Exit
pub(super) fn u846e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x846E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 846E RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x846E) }; return to(m, left - 6, a, x, y, f, t);
}

/// Bubble_Update@BlockOrUnblock
pub(super) fn u846f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x846F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 846F SEC
    c = 1;
    // 8470 SBC #$2C
    let t = 0x2C;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8472 STA $052E
    m.set_w(0x52E, a);
    // 8475 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 8, a, x, y, n | c << 16 | v, 0x8475) }; return to(m, left - 14, a, x, y, n | c << 16 | v, t);
}

/// Obj_AnimateAndDrawCommon
pub(super) fn u8476(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8476); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8476 JSR $FA89
    m.push(0x84); m.push(0x78);
    return bank7::ufa89(m, left - 6, a, x, y, f);
}

pub(super) fn u8479(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8479); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8479 JSR $FA72
    m.push(0x84); m.push(0x7B);
    return bank7::ufa72(m, left - 6, a, x, y, f);
}

pub(super) fn u847c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x847C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 847C LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 847E JMP $77DF
    return to(m, left - 5, a, x, y, n | f & !NZ, 0x77DF);
}

/// Keese_Update
pub(super) fn u8481(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x8481); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8481 LDA $066C
    let t = m.w(0x66C);
    a = t; n = t;
    // 8484 ORA $0506
    let t = m.w(0x506);
    a |= t; n = a;
    // 8487 BNE $848F
    if n & 0xFF != 0 { return u848f(m, left - 11, a, x, y, n | f & !NZ); }
    // 8489 JSR $84A1
    m.push(0x84); m.push(0x8B);
    return u84a1(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn u848c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x848C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 848C JSR $B288
    m.push(0x84); m.push(0x8E);
    return ub288(m, left - 6, a, x, y, f);
}

pub(super) fn u848f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x848F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 848F JSR $FA93
    m.push(0x84); m.push(0x91);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn u8492(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x8492); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8492 LDA $0437,X
    let t = m.w(x + 0x0437); left -= (x + 0x37 >> 8) as i32;
    a = t; n = t;
    // 8495 AND #$02
    let t = 0x02;
    a &= t; n = a;
    // 8497 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 8498 JSR $77DB
    m.push(0x84); m.push(0x9A);
    return to(m, left - 14, a, x, y, n | c << 16 | f & V, 0x77DB);
}

pub(super) fn u849b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x849B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 849B JSR $79D0
    m.push(0x84); m.push(0x9D);
    return to(m, left - 6, a, x, y, f, 0x79D0);
}

pub(super) fn u849e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x849E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 849E JMP $EEE4
    return bank7::ueee4(m, left - 3, a, x, y, f);
}

/// Keese_ControlFlight
pub(super) fn u84a1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x84A1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84A1 LDA $0444,X
    let t = m.w(x + 0x0444); left -= (x + 0x44 >> 8) as i32;
    a = t; n = t;
    // 84A4 JSR $E5E2
    m.push(0x84); m.push(0xA6);
    return bank7::ue5e2(m, left - 10, a, x, y, n | f & !NZ);
}

/// Flyer_KeeseDecideState
pub(super) fn u84b3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x84B3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84B3 LDY #$02
    let t = 0x02;
    y = t; n = t;
    // 84B5 LDA $19,X
    let t = m.w(x + 0x19 & 0xFF);
    a = t; n = t;
    // 84B7 CMP #$A0
    let t = 0xA0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 84B9 BCS $84C1
    if c != 0 { return u84c1(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 84BB INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 84BC CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 84BE BCS $84C1
    if c != 0 { return u84c1(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // 84C0 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return u84c1(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Flyer_SetStateAndTurns
pub(super) fn u84c1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x84C1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84C1 TYA
    a = y; n = a;
    // 84C2 STA $0444,X
    m.set_w(x + 0x0444, a);
    // 84C5 LDA #$06
    let t = 0x06;
    a = t; n = t;
    // 84C7 STA $042C,X
    m.set_w(x + 0x042C, a);
    // 84CA RTS
    let Some(t) = m.pull_return() else { return out(m, left - 14, a, x, y, n | f & !NZ, 0x84CA) }; return to(m, left - 20, a, x, y, n | f & !NZ, t);
}

/// Zol_Update
pub(super) fn u84cb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x84CB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84CB JSR $84E1
    m.push(0x84); m.push(0xCD);
    return u84e1(m, left - 6, a, x, y, f);
}

pub(super) fn u84ce(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x84CE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84CE JSR $852C
    m.push(0x84); m.push(0xD0);
    return u852c(m, left - 6, a, x, y, f);
}

pub(super) fn u84d1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x84D1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84D1 JSR $FA93
    m.push(0x84); m.push(0xD3);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn u84d4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x84D4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84D4 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 84D6 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 84D8 AND #$08
    let t = 0x08;
    a &= t; n = a;
    // 84DA BNE $84DD
    if n & 0xFF != 0 { return u84dd(m, left - 10, a, x, y, n | f & !NZ); }
    // 84DC INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return u84dd(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn u84dd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x84DD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84DD TYA
    a = y; n = a;
    // 84DE JMP $77DB
    return to(m, left - 5, a, x, y, n | f & !NZ, 0x77DB);
}

/// Zol_UpdateState
pub(super) fn u84e1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x84E1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84E1 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 84E3 JSR $E5E2
    m.push(0x84); m.push(0xE5);
    return bank7::ue5e2(m, left - 10, a, x, y, n | f & !NZ);
}

/// Zol_State0Wander
pub(super) fn u84ec(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x84EC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84EC LDA #$18
    let t = 0x18;
    a = t; n = t;
    // 84EE JMP $85C8
    return u85c8(m, left - 5, a, x, y, n | f & !NZ);
}

/// Zol_State1Slide
pub(super) fn u84f1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x84F1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84F1 JSR $85FE
    m.push(0x84); m.push(0xF3);
    return u85fe(m, left - 6, a, x, y, f);
}

pub(super) fn u84f4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x84F4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84F4 BCC $84F8
    if c == 0 { return u84f8(m, left - 3, a, x, y, f); }
    // 84F6 INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u84f8(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u84f8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x84F8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84F8 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x84F8) }; return to(m, left - 6, a, x, y, f, t);
}

/// Zol_State2Split
pub(super) fn u84f9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x84F9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84F9 INC $034E
    let i = 0x34E; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 84FC JSR $FEB1
    m.push(0x84); m.push(0xFE);
    return bank7::ufeb1(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u84ff(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x84FF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 84FF JSR $8519
    m.push(0x85); m.push(0x01);
    return u8519(m, left - 6, a, x, y, f);
}

pub(super) fn u8502(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8502); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8502 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8504 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8506 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 8508 BCS $850C
    if c != 0 { return u850c(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 850A LDA #$08
    let t = 0x08;
    a = t; n = t;
    return u850c(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u850c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x850C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 850C STA $0098,Y
    m.set_w(y + 0x0098, a);
    // 850F PHA
    m.push(a);
    // 8510 JSR $8519
    m.push(0x85); m.push(0x12);
    return u8519(m, left - 14, a, x, y, f);
}

pub(super) fn u8513(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x8513); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8513 PLA
    a = m.pull(); n = a;
    // 8514 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 8515 STA $0098,Y
    m.set_w(y + 0x0098, a);
    // 8518 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 11, a, x, y, n | c << 16 | f & V, 0x8518) }; return to(m, left - 17, a, x, y, n | c << 16 | f & V, t);
}

/// Zol_CreateChildGel
pub(super) fn u8519(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8519); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8519 LDA #$14
    let t = 0x14;
    a = t; n = t;
    // 851B STA $00
    m.set_w(0x00, a);
    // 851D JSR $B180
    m.push(0x85); m.push(0x1F);
    return ub180(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn u8520(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x8520); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8520 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8522 STA $00AC,Y
    m.set_w(y + 0x00AC, a);
    // 8525 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 8528 STA $0394,Y
    m.set_w(y + 0x0394, a);
    // 852B RTS
    let Some(t) = m.pull_return() else { return out(m, left - 16, a, x, y, n | f & !NZ, 0x852B) }; return to(m, left - 22, a, x, y, n | f & !NZ, t);
}

/// Zol_CheckCollisions
pub(super) fn u852c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x852C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 852C LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 852E BNE $8560
    if n & 0xFF != 0 { return u8560(m, left - 7, a, x, y, n | f & !NZ); }
    // 8530 JSR $8629
    m.push(0x85); m.push(0x32);
    return u8629(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u8533(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x8533); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8533 LDA $0405,X
    let t = m.w(x + 0x0405); left -= (x + 0x05 >> 8) as i32;
    a = t; n = t;
    // 8536 BNE $8560
    if n & 0xFF != 0 { return u8560(m, left - 7, a, x, y, n | f & !NZ); }
    // 8538 LDA $04F0,X
    let t = m.w(x + 0x04F0); left -= (x + 0xF0 >> 8) as i32;
    a = t; n = t;
    // 853B BEQ $8560
    if n & 0xFF == 0 { return u8560(m, left - 13, a, x, y, n | f & !NZ); }
    // 853D LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 853F LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 8541 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 8543 CMP #$0D
    let t = 0x0D;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8545 BNE $8549
    if n & 0xFF != 0 { return u8549(m, left - 25, a, x, y, n | c << 16 | f & V); }
    // 8547 LDY #$03
    let t = 0x03;
    y = t; n = t;
    return u8549(m, left - 26, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8549(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x8549); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8549 STY $00
    m.set_w(0x00, y);
    // 854B LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 854D LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 854F AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 8551 BNE $8555
    if n & 0xFF != 0 { return u8555(m, left - 14, a, x, y, n | f & !NZ); }
    // 8553 LDY #$0C
    let t = 0x0C;
    y = t; n = t;
    return u8555(m, left - 15, a, x, y, n | f & !NZ);
}

pub(super) fn u8555(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x8555); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8555 TYA
    a = y; n = a;
    // 8556 ORA $00
    let t = m.w(0x00);
    a |= t; n = a;
    // 8558 AND $98
    let t = m.w(0x98);
    a &= t; n = a;
    // 855A BNE $855E
    if n & 0xFF != 0 { return u855e(m, left - 11, a, x, y, n | f & !NZ); }
    // 855C INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u855e(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn u855e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x855E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 855E INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u8560(m, left - 6, a, x, y, n | f & !NZ);
}

/// Zol_CheckCollisions@Exit
pub(super) fn u8560(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8560); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8560 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8560) }; return to(m, left - 6, a, x, y, f, t);
}

/// Gel_Init
pub(super) fn u8561(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8561); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8561 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 8563 STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // 8565 JMP $8025
    return u8025(m, left - 9, a, x, y, n | f & !NZ);
}

/// Gel_Update
pub(super) fn u8568(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8568); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8568 JSR $858F
    m.push(0x85); m.push(0x6A);
    return u858f(m, left - 6, a, x, y, f);
}

pub(super) fn u856b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x856B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 856B JSR $8629
    m.push(0x85); m.push(0x6D);
    return u8629(m, left - 6, a, x, y, f);
}

pub(super) fn u856e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x856E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 856E LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 8570 PHA
    m.push(a);
    // 8571 CLC
    c = 0;
    // 8572 ADC #$04
    let t = 0x04;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8574 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 8576 JSR $FA93
    m.push(0x85); m.push(0x78);
    return bank7::ufa93(m, left - 21, a, x, y, n | c << 16 | v);
}

pub(super) fn u8579(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8579); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8579 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 857B LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 857D AND #$02
    let t = 0x02;
    a &= t; n = a;
    // 857F BNE $8582
    if n & 0xFF != 0 { return u8582(m, left - 10, a, x, y, n | f & !NZ); }
    // 8581 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return u8582(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn u8582(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8582); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8582 LDA #$03
    let t = 0x03;
    a = t; n = t;
    // 8584 JSR $7988
    m.push(0x85); m.push(0x86);
    return to(m, left - 8, a, x, y, n | f & !NZ, 0x7988);
}

pub(super) fn u8587(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8587); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8587 TYA
    a = y; n = a;
    // 8588 JSR $77DF
    m.push(0x85); m.push(0x8A);
    return to(m, left - 8, a, x, y, n | f & !NZ, 0x77DF);
}

pub(super) fn u858b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x858B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 858B PLA
    a = m.pull(); n = a;
    // 858C STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 858E RTS
    let Some(t) = m.pull_return() else { return out(m, left - 8, a, x, y, n | f & !NZ, 0x858E) }; return to(m, left - 14, a, x, y, n | f & !NZ, t);
}

/// Gel_Move
pub(super) fn u858f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x858F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 858F LDY $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    y = t; n = t;
    // 8591 BEQ $85BA
    if n & 0xFF == 0 { return u85ba(m, left - 7, a, x, y, n | f & !NZ); }
    // 8593 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 8594 BNE $85C6
    if n & 0xFF != 0 { return u85c6(m, left - 11, a, x, y, n | f & !NZ); }
    // 8596 LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // 8598 BEQ $859F
    if n & 0xFF == 0 { return u859f(m, left - 17, a, x, y, n | f & !NZ); }
    // 859A JSR $85FE
    m.push(0x85); m.push(0x9C);
    return u85fe(m, left - 22, a, x, y, n | f & !NZ);
}

pub(super) fn u859d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x859D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 859D BCC $85B9
    if c == 0 { return u85b9(m, left - 3, a, x, y, f); }
    return u859f(m, left - 2, a, x, y, f);
}

/// Gel_Move@SnapToGrid
pub(super) fn u859f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 41 { return out(m, left, a, x, y, f, 0x859F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 859F LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 85A1 CLC
    c = 0;
    // 85A2 ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 85A4 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 85A6 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 85A8 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 85AA ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 85AC AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 85AE ORA #$0D
    let t = 0x0D;
    a |= t; n = a;
    // 85B0 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 85B2 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 85B4 STA $0394,X
    m.set_w(x + 0x0394, a);
    // 85B7 INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u85b9(m, left - 41, a, x, y, n | c << 16 | v);
}

/// Gel_Move@Exit
pub(super) fn u85b9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x85B9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 85B9 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x85B9) }; return to(m, left - 6, a, x, y, f, t);
}

/// Gel_Move@State0
pub(super) fn u85ba(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x85BA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 85BA LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 85BC STA $03BC,X
    m.set_w(x + 0x03BC, a);
    // 85BF LDA #$05
    let t = 0x05;
    a = t; n = t;
    // 85C1 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // 85C3 INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 85C5 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 19, a, x, y, n | f & !NZ, 0x85C5) }; return to(m, left - 25, a, x, y, n | f & !NZ, t);
}

/// Gel_Move@State2
pub(super) fn u85c6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x85C6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 85C6 LDA #$40
    let t = 0x40;
    a = t; n = t;
    return u85c8(m, left - 2, a, x, y, n | f & !NZ);
}

/// Zol_WalkAndPause
pub(super) fn u85c8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x85C8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 85C8 STA $03BC,X
    m.set_w(x + 0x03BC, a);
    // 85CB LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // 85CD CMP #$05
    let t = 0x05;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 85CF BCS $85F5
    if c != 0 { return u85f5(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // 85D1 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 85D3 STA $041F,X
    m.set_w(x + 0x041F, a);
    // 85D6 JSR $8094
    m.push(0x85); m.push(0xD8);
    return u8094(m, left - 26, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u85d9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 36 { return out(m, left, a, x, y, f, 0x85D9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 85D9 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 85DC ORA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a |= t; n = a;
    // 85DE BNE $85F5
    if n & 0xFF != 0 { return u85f5(m, left - 11, a, x, y, n | f & !NZ); }
    // 85E0 LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // 85E2 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 85E4 TAY
    y = a; n = y;
    // 85E5 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 85E8 CMP #$13
    let t = 0x13;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 85EA BEQ $85F0
    if n & 0xFF == 0 { return u85f0(m, left - 27, a, x, y, n | c << 16 | f & V); }
    // 85EC INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 85ED INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 85EE INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 85EF INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return u85f0(m, left - 34, a, x, y, n | c << 16 | f & V);
}

/// Zol_WalkAndPause@SetDelay
pub(super) fn u85f0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x85F0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 85F0 LDA $85F6,Y
    let t = m.p(y + 0x105F6); left -= (y + 0xF6 >> 8) as i32;
    a = t; n = t;
    // 85F3 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    return u85f5(m, left - 8, a, x, y, n | f & !NZ);
}

/// Zol_WalkAndPause@Exit
pub(super) fn u85f5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x85F5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 85F5 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x85F5) }; return to(m, left - 6, a, x, y, f, t);
}

/// Gel_MoveSplitting
pub(super) fn u85fe(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x85FE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 85FE LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 8600 STA $03BC,X
    m.set_w(x + 0x03BC, a);
    // 8603 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8605 STA $0F
    m.set_w(0x0F, a);
    // 8607 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 860A BNE $8614
    if n & 0xFF != 0 { return u8614(m, left - 21, a, x, y, n | f & !NZ); }
    // 860C JSR $EDFA
    m.push(0x86); m.push(0x0E);
    return bank7::uedfa(m, left - 26, a, x, y, n | f & !NZ);
}

pub(super) fn u860f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x860F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 860F CMP $034A
    let t = m.w(0x34A);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8612 BCS $8628
    if c != 0 { return u8628(m, left - 7, a, x, y, n | c << 16 | f & V); }
    return u8614(m, left - 6, a, x, y, n | c << 16 | f & V);
}

/// Gel_MoveSplitting@CheckRoomBoundary
pub(super) fn u8614(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8614); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8614 JSR $6FB8
    m.push(0x86); m.push(0x16);
    return to(m, left - 6, a, x, y, f, 0x6FB8);
}

pub(super) fn u8617(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8617); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8617 SEC
    c = 1;
    // 8618 BEQ $8628
    if n & 0xFF == 0 { return u8628(m, left - 5, a, x, y, f & !C | c << 16); }
    // 861A JSR $F08D
    m.push(0x86); m.push(0x1C);
    return bank7::uf08d(m, left - 10, a, x, y, f & !C | c << 16);
}

pub(super) fn u861d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x861D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 861D LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 8620 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 8622 CLC
    c = 0;
    // 8623 BNE $8628
    if n & 0xFF != 0 { return u8628(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 8625 STA $0394,X
    m.set_w(x + 0x0394, a);
    return u8628(m, left - 15, a, x, y, n | c << 16 | f & V);
}

/// Gel_MoveSplitting@Exit
pub(super) fn u8628(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8628); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8628 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8628) }; return to(m, left - 6, a, x, y, f, t);
}

/// Gel_CheckCollisions
pub(super) fn u8629(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x8629); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8629 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 862B STA $02
    m.set_w(0x02, a);
    // 862D LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 862F STA $03
    m.set_w(0x03, a);
    // 8631 JMP $79D0
    return to(m, left - 17, a, x, y, n | f & !NZ, 0x79D0);
}

/// Statue_Update
pub(super) fn u8650(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x8650); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8650 LDY #$02
    let t = 0x02;
    y = t; n = t;
    // 8652 LDA $04CC
    let t = m.w(0x4CC);
    a = t; n = t;
    // 8655 BNE $8665
    if n & 0xFF != 0 { return u8665(m, left - 9, a, x, y, n | f & !NZ); }
    // 8657 JSR $E85A
    m.push(0x86); m.push(0x59);
    return bank7::ue85a(m, left - 14, a, x, y, n | f & !NZ);
}

pub(super) fn u865a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x865A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 865A LDY #$01
    let t = 0x01;
    y = t; n = t;
    return u865c(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn u865c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x865C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 865C CMP $8634,Y
    let t = m.p(y + 0x10634); left -= (y + 0x34 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 865F BEQ $8665
    if n & 0xFF == 0 { return u8665(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // 8661 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 8662 BPL $865C
    if n & N == 0 { return u865c(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 8664 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | c << 16 | f & V, 0x8664) }; return to(m, left - 16, a, x, y, n | c << 16 | f & V, t);
}

/// Statue_Update@Shoot
pub(super) fn u8665(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8665); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8665 TYA
    a = y; n = a;
    // 8666 PHA
    m.push(a);
    // 8667 JSR $FEBB
    m.push(0x86); m.push(0x69);
    return bank7::ufebb(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn u866a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x866A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 866A CMP #$01
    let t = 0x01;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 866C PLA
    a = m.pull(); n = a;
    // 866D BCS $86DC
    if c != 0 { return u86dc(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 866F CPY #$06
    let t = 0x06;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8671 BCC $86DC
    if c == 0 { return u86dc(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 8673 STY $0A
    m.set_w(0x0A, y);
    // 8675 STA $0B
    m.set_w(0x0B, a);
    // 8677 TAY
    y = a; n = y;
    // 8678 LDX $8636,Y
    let t = m.p(y + 0x10636); left -= (y + 0x36 >> 8) as i32;
    x = t; n = t;
    return u867b(m, left - 24, a, x, y, n | c << 16 | f & V);
}

/// Statue_Update@NextStatue
pub(super) fn u867b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 67 { return out(m, left, a, x, y, f, 0x867B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 867B LDY $04E8,X
    let t = m.w(x + 0x04E8); left -= (x + 0xE8 >> 8) as i32;
    y = t; n = t;
    // 867E DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 867F TYA
    a = y; n = a;
    // 8680 STA $04E8,X
    m.set_w(x + 0x04E8, a);
    // 8683 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 8684 BNE $86D9
    if n & 0xFF != 0 { return u86d9(m, left - 18, a, x, y, n | f & !NZ); }
    // 8686 LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // 8688 CMP #$F0
    let t = 0xF0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 868A BCS $86D9
    if c != 0 { return u86d9(m, left - 26, a, x, y, n | c << 16 | f & V); }
    // 868C AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 868E TAY
    y = a; n = y;
    // 868F LDA $8639,Y
    let t = m.p(y + 0x10639); left -= (y + 0x39 >> 8) as i32;
    a = t; n = t;
    // 8692 STA $04E8,X
    m.set_w(x + 0x04E8, a);
    // 8695 LDY $0B
    let t = m.w(0x0B);
    y = t; n = t;
    // 8697 TXA
    a = x; n = a;
    // 8698 CLC
    c = 0;
    // 8699 ADC $863D,Y
    let t = m.p(y + 0x1063D); left -= (y + 0x3D >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 869C TAY
    y = a; n = y;
    // 869D TXA
    a = x; n = a;
    // 869E PHA
    m.push(a);
    // 869F LDX #$00
    let t = 0x00;
    x = t; n = t;
    // 86A1 JSR $FA93
    m.push(0x86); m.push(0xA3);
    return bank7::ufa93(m, left - 64, a, x, y, n | c << 16 | v);
}

pub(super) fn u86a4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0x86A4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 86A4 LDX $0A
    let t = m.w(0x0A);
    x = t; n = t;
    // 86A6 LDA $8640,Y
    let t = m.p(y + 0x10640); left -= (y + 0x40 >> 8) as i32;
    a = t; n = t;
    // 86A9 STA $02
    m.set_w(0x02, a);
    // 86AB STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 86AD LDA $8648,Y
    let t = m.p(y + 0x10648); left -= (y + 0x48 >> 8) as i32;
    a = t; n = t;
    // 86B0 STA $03
    m.set_w(0x03, a);
    // 86B2 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 86B4 LDA #$03
    let t = 0x03;
    a = t; n = t;
    // 86B6 STA $04
    m.set_w(0x04, a);
    // 86B8 LDY #$01
    let t = 0x01;
    y = t; n = t;
    return u86ba(m, left - 32, a, x, y, n | f & !NZ);
}

/// Statue_Update@LoopAxis
pub(super) fn u86ba(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x86BA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 86BA LDA $0000,Y
    let t = m.w(y + 0x0000);
    a = t; n = t;
    // 86BD SEC
    c = 1;
    // 86BE SBC $0002,Y
    let t = m.w(y + 0x0002); left -= (y + 0x02 >> 8) as i32;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 86C1 CMP #$18
    let t = 0x18;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 86C3 BPL $86CB
    if n & N == 0 { return u86cb(m, left - 15, a, x, y, n | c << 16 | v); }
    // 86C5 CMP #$E8
    let t = 0xE8;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 86C7 BMI $86CB
    if n & N != 0 { return u86cb(m, left - 19, a, x, y, n | c << 16 | v); }
    // 86C9 LSR $04
    let i = 0x04; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    return u86cb(m, left - 23, a, x, y, n | c << 16 | v);
}

pub(super) fn u86cb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x86CB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 86CB DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 86CC BPL $86BA
    if n & N == 0 { return u86ba(m, left - 5, a, x, y, n | f & !NZ); }
    // 86CE LDA $04
    let t = m.w(0x04);
    a = t; n = t;
    // 86D0 BEQ $86D7
    if n & 0xFF == 0 { return u86d7(m, left - 10, a, x, y, n | f & !NZ); }
    // 86D2 LDA #$55
    let t = 0x55;
    a = t; n = t;
    // 86D4 JSR $82AF
    m.push(0x86); m.push(0xD6);
    return u82af(m, left - 17, a, x, y, n | f & !NZ);
}

pub(super) fn u86d7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x86D7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 86D7 PLA
    a = m.pull(); n = a;
    // 86D8 TAX
    x = a; n = x;
    return u86d9(m, left - 6, a, x, y, n | f & !NZ);
}

/// Statue_Update@SkipStatue
pub(super) fn u86d9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x86D9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 86D9 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 86DA BPL $867B
    if n & N == 0 { return u867b(m, left - 5, a, x, y, n | f & !NZ); }
    return u86dc(m, left - 4, a, x, y, n | f & !NZ);
}

/// Statue_Update@Exit
pub(super) fn u86dc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x86DC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 86DC RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x86DC) }; return to(m, left - 6, a, x, y, f, t);
}

/// Zora_TrySpawn
pub(super) fn u86e0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x86E0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 86E0 LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // 86E2 LDA $687E,Y
    let t = m.s(y + 0x087E); left -= (y + 0x7E >> 8) as i32;
    a = t; n = t;
    // 86E5 AND #$08
    let t = 0x08;
    a &= t; n = a;
    // 86E7 BEQ $8732
    if n & 0xFF == 0 { return u8732(m, left - 13, a, x, y, n | f & !NZ); }
    // 86E9 LDA $0514
    let t = m.w(0x514);
    a = t; n = t;
    // 86EC BNE $8732
    if n & 0xFF != 0 { return u8732(m, left - 19, a, x, y, n | f & !NZ); }
    // 86EE JSR $FEBB
    m.push(0x86); m.push(0xF0);
    return bank7::ufebb(m, left - 23, a, x, y, n | f & !NZ);
}

pub(super) fn u86f1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x86F1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 86F1 BEQ $8732
    if n & 0xFF == 0 { return u8732(m, left - 4, a, x, y, f); }
    // 86F3 LDA #$0D
    let t = 0x0D;
    a = t; n = t;
    // 86F5 STA $0D
    m.set_w(0x0D, a);
    // 86F7 LDX $59
    let t = m.w(0x59);
    x = t; n = t;
    return u86f9(m, left - 10, a, x, y, n | f & !NZ);
}

/// Zora_TrySpawn@TryCandidate
pub(super) fn u86f9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 53 { return out(m, left, a, x, y, f, 0x86F9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 86F9 LDY $0D
    let t = m.w(0x0D);
    y = t; n = t;
    // 86FB LDA $0018,Y
    let t = m.w(y + 0x0018); left -= (y + 0x18 >> 8) as i32;
    a = t; n = t;
    // 86FE AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 8700 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 8702 BEQ $872E
    if n & 0xFF == 0 { return u872e(m, left - 16, a, x, y, n | f & !NZ); }
    // 8704 CMP #$F0
    let t = 0xF0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8706 BEQ $872E
    if n & 0xFF == 0 { return u872e(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // 8708 LDA $0018,Y
    let t = m.w(y + 0x0018); left -= (y + 0x18 >> 8) as i32;
    a = t; n = t;
    // 870B ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 870C ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 870D ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 870E ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 870F CMP #$50
    let t = 0x50;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8711 BCC $872E
    if c == 0 { return u872e(m, left - 36, a, x, y, n | c << 16 | f & V); }
    // 8713 CMP #$E0
    let t = 0xE0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8715 BCS $872E
    if c != 0 { return u872e(m, left - 40, a, x, y, n | c << 16 | f & V); }
    // 8717 ORA #$0D
    let t = 0x0D;
    a |= t; n = a;
    // 8719 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 871B JSR $EDF4
    m.push(0x87); m.push(0x1D);
    return bank7::uedf4(m, left - 51, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u871e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x871E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 871E CMP #$8D
    let t = 0x8D;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8720 BCC $872E
    if c == 0 { return u872e(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 8722 CMP #$99
    let t = 0x99;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8724 BCS $872E
    if c != 0 { return u872e(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8726 INC $0514
    let i = 0x514; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8729 LDA #$11
    let t = 0x11;
    a = t; n = t;
    // 872B JMP $FEB3
    return bank7::ufeb3(m, left - 19, a, x, y, n | c << 16 | f & V);
}

/// Zora_TrySpawn@NextCandidate
pub(super) fn u872e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x872E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 872E DEC $0D
    let i = 0x0D; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 8730 BNE $86F9
    if n & 0xFF != 0 { return u86f9(m, left - 9, a, x, y, n | f & !NZ); }
    return u8732(m, left - 7, a, x, y, n | f & !NZ);
}

/// Zora_TrySpawn@Exit
pub(super) fn u8732(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8732); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8732 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8732) }; return to(m, left - 6, a, x, y, f, t);
}

/// Boulder_InitSpawner
pub(super) fn u8737(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8737); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8737 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8739 STA $0515
    m.set_w(0x515, a);
    return u873c(m, left - 6, a, x, y, n | f & !NZ);
}

/// Boulder_Init
pub(super) fn u873c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x873C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 873C JSR $FED6
    m.push(0x87); m.push(0x3E);
    return bank7::ufed6(m, left - 6, a, x, y, f);
}

/// Tektite_Init
pub(super) fn u873f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0x873F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 873F LDA $19,X
    let t = m.w(x + 0x19 & 0xFF);
    a = t; n = t;
    // 8741 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 8743 TAY
    y = a; n = y;
    // 8744 LDA $8733,Y
    let t = m.p(y + 0x10733); left -= (y + 0x33 >> 8) as i32;
    a = t; n = t;
    // 8747 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 8749 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 874A ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 874B STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // 874D RTS
    let Some(t) = m.pull_return() else { return out(m, left - 24, a, x, y, n | c << 16 | f & V, 0x874D) }; return to(m, left - 30, a, x, y, n | c << 16 | f & V, t);
}

/// Leever_Init
pub(super) fn u874e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x874E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 874E LDA #$05
    let t = 0x05;
    a = t; n = t;
    // 8750 STA $4D
    m.set_w(0x4D, a);
    // 8752 JSR $FED6
    m.push(0x87); m.push(0x54);
    return bank7::ufed6(m, left - 11, a, x, y, n | f & !NZ);
}

/// Octorok_InitSlowOrGhini
pub(super) fn u8755(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8755); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8755 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 8757 BNE $875B
    if n & 0xFF != 0 { return u875b(m, left - 5, a, x, y, n | f & !NZ); }
    return u8759(m, left - 4, a, x, y, n | f & !NZ);
}

/// Octorok_InitFast
pub(super) fn u8759(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x8759); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8759 LDA #$30
    let t = 0x30;
    a = t; n = t;
    return u875b(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn u875b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0x875B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 875B STA $03BC,X
    m.set_w(x + 0x03BC, a);
    // 875E INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 875F TXA
    a = x; n = a;
    // 8760 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 8761 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 8762 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 8763 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 8764 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 8765 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // 8767 JSR $F855
    m.push(0x87); m.push(0x69);
    return bank7::uf855(m, left - 29, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u876a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x876A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 876A STA $03E4,X
    m.set_w(x + 0x03E4, a);
    // 876D LDA #$06
    let t = 0x06;
    a = t; n = t;
    // 876F STA $03D0,X
    m.set_w(x + 0x03D0, a);
    // 8772 JMP $8025
    return u8025(m, left - 15, a, x, y, n | f & !NZ);
}

/// Peahat_Init
pub(super) fn u8775(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8775); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8775 JSR $FED6
    m.push(0x87); m.push(0x77);
    return bank7::ufed6(m, left - 6, a, x, y, f);
}

pub(super) fn u8778(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8778); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8778 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 877A STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    return u877c(m, left - 6, a, x, y, n | f & !NZ);
}

/// Flyer_FinishInit
pub(super) fn u877c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x877C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 877C JSR $B20B
    m.push(0x87); m.push(0x7E);
    return ub20b(m, left - 6, a, x, y, f);
}

pub(super) fn u877f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x877F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 877F LDA #$A0
    let t = 0xA0;
    a = t; n = t;
    // 8781 STA $04D1
    m.set_w(0x4D1, a);
    // 8784 LDA #$1F
    let t = 0x1F;
    a = t; n = t;
    // 8786 STA $041F,X
    m.set_w(x + 0x041F, a);
    // 8789 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 13, a, x, y, n | f & !NZ, 0x8789) }; return to(m, left - 19, a, x, y, n | f & !NZ, t);
}

/// PondFairy_Init
pub(super) fn u878a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x878A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 878A LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 878C STA $0602
    m.set_w(0x602, a);
    // 878F LDA #$78
    let t = 0x78;
    a = t; n = t;
    // 8791 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 8793 LDA #$7D
    let t = 0x7D;
    a = t; n = t;
    // 8795 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    return u8797(m, left - 18, a, x, y, n | f & !NZ);
}

/// PondFairy_Init_Return
pub(super) fn u8797(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8797); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8797 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8797) }; return to(m, left - 6, a, x, y, f, t);
}

/// Zora_Update
pub(super) fn u8798(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8798); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8798 LDA $066C
    let t = m.w(0x66C);
    a = t; n = t;
    // 879B BNE $8797
    if n & 0xFF != 0 { return u8797(m, left - 7, a, x, y, n | f & !NZ); }
    // 879D JSR $8A6D
    m.push(0x87); m.push(0x9F);
    return u8a6d(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u87a0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x87A0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87A0 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 87A2 CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 87A4 BNE $87B5
    if n & 0xFF != 0 { return u87b5(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 87A6 LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // 87A8 CMP #$FD
    let t = 0xFD;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 87AA BNE $87B5
    if n & 0xFF != 0 { return u87b5(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // 87AC LDA #$55
    let t = 0x55;
    a = t; n = t;
    // 87AE JSR $82AF
    m.push(0x87); m.push(0xB0);
    return u82af(m, left - 24, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u87b1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x87B1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87B1 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 87B3 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    return u87b5(m, left - 6, a, x, y, n | f & !NZ);
}

/// Zora_Update@DestroyIfDived
pub(super) fn u87b5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x87B5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87B5 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 87B7 BNE $8797
    if n & 0xFF != 0 { return u8797(m, left - 7, a, x, y, n | f & !NZ); }
    // 87B9 DEC $0514
    let i = 0x514; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 87BC JMP $FEB1
    return bank7::ufeb1(m, left - 15, a, x, y, n | f & !NZ);
}

/// Moblin_Update
pub(super) fn u87bf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x87BF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87BF LDA #$A0
    let t = 0xA0;
    a = t; n = t;
    // 87C1 STA $041F,X
    m.set_w(x + 0x041F, a);
    // 87C4 JSR $8094
    m.push(0x87); m.push(0xC6);
    return u8094(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn u87c7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x87C7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87C7 LDY #$5B
    let t = 0x5B;
    y = t; n = t;
    // 87C9 JMP $87D1
    return u87d1(m, left - 5, a, x, y, n | f & !NZ);
}

/// Lynel_Update
pub(super) fn u87cc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x87CC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87CC JSR $8119
    m.push(0x87); m.push(0xCE);
    return u8119(m, left - 6, a, x, y, f);
}

pub(super) fn u87cf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x87CF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87CF LDY #$57
    let t = 0x57;
    y = t; n = t;
    return u87d1(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn u87d1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x87D1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87D1 LDA #$20
    let t = 0x20;
    a = t; n = t;
    return u87d3(m, left - 2, a, x, y, n | f & !NZ);
}

/// Shooter_RunShootTimer
pub(super) fn u87d3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 41 { return out(m, left, a, x, y, f, 0x87D3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87D3 STA $01
    m.set_w(0x01, a);
    // 87D5 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 87D8 CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 87DA BEQ $87F3
    if n & 0xFF == 0 { return u87f3(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 87DC CMP #$01
    let t = 0x01;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 87DE BEQ $87F3
    if n & 0xFF == 0 { return u87f3(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // 87E0 CMP #$09
    let t = 0x09;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 87E2 BEQ $87F3
    if n & 0xFF == 0 { return u87f3(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // 87E4 CMP #$0A
    let t = 0x0A;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 87E6 BEQ $87F3
    if n & 0xFF == 0 { return u87f3(m, left - 24, a, x, y, n | c << 16 | f & V); }
    // 87E8 LDA $0451,X
    let t = m.w(x + 0x0451); left -= (x + 0x51 >> 8) as i32;
    a = t; n = t;
    // 87EB BNE $87F3
    if n & 0xFF != 0 { return u87f3(m, left - 30, a, x, y, n | c << 16 | f & V); }
    // 87ED LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // 87EF CMP #$F8
    let t = 0xF8;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 87F1 BCC $8831
    if c == 0 { return u8831(m, left - 39, a, x, y, n | c << 16 | f & V); }
    return u87f3(m, left - 37, a, x, y, n | c << 16 | f & V);
}

/// Shooter_RunShootTimer@TryShootingNow
pub(super) fn u87f3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 36 { return out(m, left, a, x, y, f, 0x87F3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 87F3 LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // 87F5 STY $00
    m.set_w(0x00, y);
    // 87F7 PHA
    m.push(a);
    // 87F8 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 87FA LDA $04F0,X
    let t = m.w(x + 0x04F0); left -= (x + 0xF0 >> 8) as i32;
    a = t; n = t;
    // 87FD BNE $880C
    if n & 0xFF != 0 { return u880c(m, left - 19, a, x, y, n | f & !NZ); }
    // 87FF LDY $0451,X
    let t = m.w(x + 0x0451); left -= (x + 0x51 >> 8) as i32;
    y = t; n = t;
    // 8802 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 8803 BPL $880C
    if n & N == 0 { return u880c(m, left - 26, a, x, y, n | f & !NZ); }
    // 8805 LDA $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    a = t; n = t;
    // 8808 BEQ $882D
    if n & 0xFF == 0 { return u882d(m, left - 32, a, x, y, n | f & !NZ); }
    // 880A LDY #$30
    let t = 0x30;
    y = t; n = t;
    return u880c(m, left - 33, a, x, y, n | f & !NZ);
}

/// Shooter_RunShootTimer@SetShootTimer
pub(super) fn u880c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 32 { return out(m, left, a, x, y, f, 0x880C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 880C TYA
    a = y; n = a;
    // 880D STA $0451,X
    m.set_w(x + 0x0451, a);
    // 8810 BEQ $882D
    if n & 0xFF == 0 { return u882d(m, left - 10, a, x, y, n | f & !NZ); }
    // 8812 CPY #$10
    let t = 0x10;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8814 BNE $8829
    if n & 0xFF != 0 { return u8829(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // 8816 LDA $066C
    let t = m.w(0x66C);
    a = t; n = t;
    // 8819 ORA $3D,X
    let t = m.w(x + 0x3D & 0xFF);
    a |= t; n = a;
    // 881B BNE $8829
    if n & 0xFF != 0 { return u8829(m, left - 24, a, x, y, n | c << 16 | f & V); }
    // 881D LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 881F JSR $8832
    m.push(0x88); m.push(0x21);
    return u8832(m, left - 32, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8822(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8822); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8822 BCC $882D
    if c == 0 { return u882d(m, left - 3, a, x, y, f); }
    // 8824 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8826 STA $0412,X
    m.set_w(x + 0x0412, a);
    return u8829(m, left - 9, a, x, y, n | f & !NZ);
}

/// Shooter_RunShootTimer@ZeroSpeed
pub(super) fn u8829(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8829); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8829 PLA
    a = m.pull(); n = a;
    // 882A LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 882C PHA
    m.push(a);
    return u882d(m, left - 9, a, x, y, n | f & !NZ);
}

/// Shooter_RunShootTimer@SetSpeed
pub(super) fn u882d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x882D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 882D PLA
    a = m.pull(); n = a;
    // 882E STA $03BC,X
    m.set_w(x + 0x03BC, a);
    return u8831(m, left - 9, a, x, y, n | f & !NZ);
}

/// Shooter_RunShootTimer@Exit
pub(super) fn u8831(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8831); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8831 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8831) }; return to(m, left - 6, a, x, y, f, t);
}

/// Shooter_ShootAndSetTimer
pub(super) fn u8832(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8832); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8832 JSR $B179
    m.push(0x88); m.push(0x34);
    return ub179(m, left - 6, a, x, y, f);
}

pub(super) fn u8835(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x8835); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8835 BCC $883E
    if c == 0 { return u883e(m, left - 3, a, x, y, f); }
    // 8837 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 8839 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // 883B DEC $0437,X
    let i = x + 0x0437; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return u883e(m, left - 15, a, x, y, n | f & !NZ);
}

/// Shooter_ShootAndSetTimer_Return
pub(super) fn u883e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x883E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 883E RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x883E) }; return to(m, left - 6, a, x, y, f, t);
}

/// MonsterArrow_Update
pub(super) fn u883f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0x883F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 883F LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 8841 STA $03BC,X
    m.set_w(x + 0x03BC, a);
    // 8844 LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // 8846 BNE $885C
    if n & 0xFF != 0 { return u885c(m, left - 14, a, x, y, n | f & !NZ); }
    // 8848 LDA $00AC,X
    let t = m.w(x + 0x00AC); left -= (x + 0xAC >> 8) as i32;
    a = t; n = t;
    // 884B AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 884D CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 884F BEQ $8869
    if n & 0xFF == 0 { return u8869(m, left - 24, a, x, y, n | c << 16 | f & V); }
    // 8851 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8853 BNE $887F
    if n & 0xFF != 0 { return u887f(m, left - 28, a, x, y, n | c << 16 | f & V); }
    // 8855 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8857 STA $0F
    m.set_w(0x0F, a);
    // 8859 JMP $8869
    return u8869(m, left - 37, a, x, y, n | c << 16 | f & V);
}

/// MonsterArrow_Update@CheckShooter
pub(super) fn u885c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x885C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 885C LDY $042C,X
    let t = m.w(x + 0x042C); left -= (x + 0x2C >> 8) as i32;
    y = t; n = t;
    // 885F LDA $034F,Y
    let t = m.w(y + 0x034F); left -= (y + 0x4F >> 8) as i32;
    a = t; n = t;
    // 8862 BNE $8866
    if n & 0xFF != 0 { return u8866(m, left - 11, a, x, y, n | f & !NZ); }
    // 8864 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    return u8866(m, left - 14, a, x, y, n | f & !NZ);
}

pub(super) fn u8866(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8866); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8866 JMP $F57B
    return bank7::uf57b(m, left - 3, a, x, y, f);
}

/// MonsterArrow_Update@UpdateBase
pub(super) fn u8869(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8869); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8869 JSR $F519
    m.push(0x88); m.push(0x6B);
    return bank7::uf519(m, left - 6, a, x, y, f);
}

pub(super) fn u886c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x886C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 886C LDA $00AC,X
    let t = m.w(x + 0x00AC); left -= (x + 0xAC >> 8) as i32;
    a = t; n = t;
    // 886F AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 8871 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8873 BNE $887F
    if n & 0xFF != 0 { return u887f(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 8875 JSR $8371
    m.push(0x88); m.push(0x77);
    return u8371(m, left - 16, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8878(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8878); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8878 LDA $06
    let t = m.w(0x06);
    a = t; n = t;
    // 887A BEQ $883E
    if n & 0xFF == 0 { return u883e(m, left - 6, a, x, y, n | f & !NZ); }
    // 887C JMP $8346
    return u8346(m, left - 8, a, x, y, n | f & !NZ);
}

/// MonsterArrow_Update@CheckBounce
pub(super) fn u887f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x887F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 887F CMP #$30
    let t = 0x30;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8881 BNE $883E
    if n & 0xFF != 0 { return u883e(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 8883 JMP $834C
    return u834c(m, left - 7, a, x, y, n | c << 16 | f & V);
}

/// Boulder_UpdateSpawner
pub(super) fn u8886(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x8886); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8886 LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // 8888 BNE $88C9
    if n & 0xFF != 0 { return u88c9(m, left - 7, a, x, y, n | f & !NZ); }
    // 888A LDA $0515
    let t = m.w(0x515);
    a = t; n = t;
    // 888D CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 888F BEQ $88C2
    if n & 0xFF == 0 { return u88c2(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 8891 JSR $FEBB
    m.push(0x88); m.push(0x93);
    return bank7::ufebb(m, left - 20, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8894(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x8894); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8894 BEQ $88C9
    if n & 0xFF == 0 { return u88c9(m, left - 3, a, x, y, f); }
    // 8896 LDX $59
    let t = m.w(0x59);
    x = t; n = t;
    // 8898 INC $0515
    let i = 0x515; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 889B LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 889D JSR $FEB3
    m.push(0x88); m.push(0x9F);
    return bank7::ufeb3(m, left - 19, a, x, y, n | f & !NZ);
}

pub(super) fn u88a0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x88A0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 88A0 LDA $19,X
    let t = m.w(x + 0x19 & 0xFF);
    a = t; n = t;
    // 88A2 LDY $61
    let t = m.w(0x61);
    y = t; n = t;
    // 88A4 CPY #$80
    let t = 0x80;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 88A6 BCS $88AD
    if c != 0 { return u88ad(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 88A8 AND #$7F
    let t = 0x7F;
    a &= t; n = a;
    // 88AA JMP $88AF
    return u88af(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Boulder_UpdateSpawner@RightHalf
pub(super) fn u88ad(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x88AD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 88AD ORA #$80
    let t = 0x80;
    a |= t; n = a;
    return u88af(m, left - 2, a, x, y, n | f & !NZ);
}

/// Boulder_UpdateSpawner@SetX
pub(super) fn u88af(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0x88AF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 88AF STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 88B1 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // 88B3 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 88B5 LDX $0340
    let t = m.w(0x340);
    x = t; n = t;
    // 88B8 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 88BA CLC
    c = 0;
    // 88BB ADC $19,X
    let t = m.w(x + 0x19 & 0xFF);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 88BD AND #$1F
    let t = 0x1F;
    a &= t; n = a;
    // 88BF STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // 88C1 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 28, a, x, y, n | c << 16 | v, 0x88C1) }; return to(m, left - 34, a, x, y, n | c << 16 | v, t);
}

/// Boulder_UpdateSpawner@RandomizeTimer
pub(super) fn u88c2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x88C2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 88C2 LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // 88C4 CLC
    c = 0;
    // 88C5 ADC $19,X
    let t = m.w(x + 0x19 & 0xFF);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 88C7 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    return u88c9(m, left - 14, a, x, y, n | c << 16 | v);
}

/// Boulder_UpdateSpawner@Exit
pub(super) fn u88c9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x88C9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 88C9 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x88C9) }; return to(m, left - 6, a, x, y, f, t);
}

/// Jumper_Update
pub(super) fn u88f8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x88F8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 88F8 LDA $C0,X
    let t = m.w(x + 0xC0 & 0xFF);
    a = t; n = t;
    // 88FA BEQ $8902
    if n & 0xFF == 0 { return u8902(m, left - 8, a, x, y, n | f & !NZ); }
    // 88FC JMP $EEB8
    return bank7::ueeb8(m, left - 9, a, x, y, n | f & !NZ);
}

/// Jumper_Update@DrawAndCheckCollisions
pub(super) fn u88ff(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x88FF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 88FF JMP $89CB
    return u89cb(m, left - 3, a, x, y, f);
}

/// Jumper_Update@CheckStunned
pub(super) fn u8902(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x8902); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8902 LDA $066C
    let t = m.w(0x66C);
    a = t; n = t;
    // 8905 ORA $3D,X
    let t = m.w(x + 0x3D & 0xFF);
    a |= t; n = a;
    // 8907 BNE $88FF
    if n & 0xFF != 0 { return u88ff(m, left - 12, a, x, y, n | f & !NZ); }
    // 8909 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 890B BNE $8959
    if n & 0xFF != 0 { return u8959(m, left - 17, a, x, y, n | f & !NZ); }
    // 890D LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // 890F BNE $8956
    if n & 0xFF != 0 { return u8956(m, left - 23, a, x, y, n | f & !NZ); }
    // 8911 JSR $B31A
    m.push(0x89); m.push(0x13);
    return ub31a(m, left - 28, a, x, y, n | f & !NZ);
}

pub(super) fn u8914(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x8914); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8914 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8916 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 8918 BNE $8928
    if n & 0xFF != 0 { return u8928(m, left - 9, a, x, y, n | f & !NZ); }
    // 891A LDY #$02
    let t = 0x02;
    y = t; n = t;
    // 891C LDA $61
    let t = m.w(0x61);
    a = t; n = t;
    // 891E CMP $70,X
    let t = m.w(x + 0x70 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8920 BCC $8923
    if c == 0 { return u8923(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // 8922 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    return u8923(m, left - 21, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8923(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8923); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8923 TYA
    a = y; n = a;
    // 8924 ORA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a |= t; n = a;
    // 8926 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    return u8928(m, left - 10, a, x, y, n | f & !NZ);
}

/// Jumper_Update@SetStateJump
pub(super) fn u8928(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8928); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8928 INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u892a(m, left - 6, a, x, y, n | f & !NZ);
}

/// Jumper_Update@SetUpJump
pub(super) fn u892a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x892A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 892A LDA $0451,X
    let t = m.w(x + 0x0451); left -= (x + 0x51 >> 8) as i32;
    a = t; n = t;
    // 892D CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 892F BCC $893C
    if c == 0 { return u893c(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8931 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8933 EOR #$03
    let t = 0x03;
    a ^= t; n = a;
    // 8935 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 8937 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8939 STA $0451,X
    m.set_w(x + 0x0451, a);
    return u893c(m, left - 25, a, x, y, n | c << 16 | f & V);
}

/// Jumper_Update@FinishSetUpJump
pub(super) fn u893c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x893C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 893C JSR $8A11
    m.push(0x89); m.push(0x3E);
    return u8a11(m, left - 6, a, x, y, f);
}

pub(super) fn u893f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x893F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 893F LDY $98,X
    let t = m.w(x + 0x98 & 0xFF);
    y = t; n = t;
    // 8941 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 8943 CLC
    c = 0;
    // 8944 ADC $88CA,Y
    let t = m.p(y + 0x108CA); left -= (y + 0xCA >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8947 STA $0444,X
    m.set_w(x + 0x0444, a);
    // 894A JSR $8A03
    m.push(0x89); m.push(0x4C);
    return u8a03(m, left - 25, a, x, y, n | c << 16 | v);
}

pub(super) fn u894d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x894D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 894D LDA $88F2,Y
    let t = m.p(y + 0x108F2); left -= (y + 0xF2 >> 8) as i32;
    a = t; n = t;
    // 8950 STA $0412,X
    m.set_w(x + 0x0412, a);
    // 8953 JSR $8A4D
    m.push(0x89); m.push(0x55);
    return u8a4d(m, left - 15, a, x, y, n | f & !NZ);
}

/// Jumper_Update@Animate
pub(super) fn u8956(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8956); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8956 JMP $89CB
    return u89cb(m, left - 3, a, x, y, f);
}

/// Jumper_Update@State1
pub(super) fn u8959(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8959); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8959 JSR $B2CD
    m.push(0x89); m.push(0x5B);
    return ub2cd(m, left - 6, a, x, y, f);
}

pub(super) fn u895c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x895C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 895C LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // 895E BNE $8966
    if n & 0xFF != 0 { return u8966(m, left - 6, a, x, y, n | f & !NZ); }
    // 8960 INC $0451,X
    let i = x + 0x0451; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8963 JMP $892A
    return u892a(m, left - 15, a, x, y, n | f & !NZ);
}

pub(super) fn u8966(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8966); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8966 JSR $8A11
    m.push(0x89); m.push(0x68);
    return u8a11(m, left - 6, a, x, y, f);
}

pub(super) fn u8969(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8969); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8969 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 896B STA $0451,X
    m.set_w(x + 0x0451, a);
    // 896E JSR $8A03
    m.push(0x89); m.push(0x70);
    return u8a03(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn u8971(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x8971); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8971 LDA $88F5,Y
    let t = m.p(y + 0x108F5); left -= (y + 0xF5 >> 8) as i32;
    a = t; n = t;
    // 8974 CLC
    c = 0;
    // 8975 ADC $98,X
    let t = m.w(x + 0x98 & 0xFF);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8977 TAY
    y = a; n = y;
    // 8978 LDA $88D5,Y
    let t = m.p(y + 0x108D5); left -= (y + 0xD5 >> 8) as i32;
    a = t; n = t;
    // 897B LDY #$02
    let t = 0x02;
    y = t; n = t;
    // 897D JSR $8A21
    m.push(0x89); m.push(0x7F);
    return u8a21(m, left - 24, a, x, y, n | c << 16 | v);
}

/// Jumper_Update@MoveX
pub(super) fn u8980(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8980); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8980 LDY #$FF
    let t = 0xFF;
    y = t; n = t;
    // 8982 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8984 AND #$02
    let t = 0x02;
    a &= t; n = a;
    // 8986 BNE $898A
    if n & 0xFF != 0 { return u898a(m, left - 11, a, x, y, n | f & !NZ); }
    // 8988 LDY #$01
    let t = 0x01;
    y = t; n = t;
    return u898a(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u898a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 36 { return out(m, left, a, x, y, f, 0x898A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 898A TYA
    a = y; n = a;
    // 898B CLC
    c = 0;
    // 898C ADC $70,X
    let t = m.w(x + 0x70 & 0xFF);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 898E STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 8990 LDA $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    a = t; n = t;
    // 8993 BMI $89CB
    if n & N != 0 { return u89cb(m, left - 19, a, x, y, n | c << 16 | v); }
    // 8995 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 8997 SEC
    c = 1;
    // 8998 SBC $0444,X
    let t = m.w(x + 0x0444); left -= (x + 0x44 >> 8) as i32;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 899B JSR $701F
    m.push(0x89); m.push(0x9D);
    return to(m, left - 34, a, x, y, n | c << 16 | v, 0x701F);
}

pub(super) fn u899e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x899E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 899E CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 89A0 BCS $89CB
    if c != 0 { return u89cb(m, left - 5, a, x, y, n | c << 16 | f & V); }
    return u89a2(m, left - 4, a, x, y, n | c << 16 | f & V);
}

/// Jumper_Update@Landed
pub(super) fn u89a2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x89A2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89A2 JSR $F855
    m.push(0x89); m.push(0xA4);
    return bank7::uf855(m, left - 6, a, x, y, f);
}

pub(super) fn u89a5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x89A5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89A5 LDY $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    y = t; n = t;
    // 89A8 CPY #$20
    let t = 0x20;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 89AA BEQ $89C9
    if n & 0xFF == 0 { return u89c9(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 89AC LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 89AE CLC
    c = 0;
    // 89AF ADC $19,X
    let t = m.w(x + 0x19 & 0xFF);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 89B1 CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 89B3 BCS $89B8
    if c != 0 { return u89b8(m, left - 21, a, x, y, n | c << 16 | v); }
    // 89B5 SEC
    c = 1;
    // 89B6 SBC #$40
    let t = 0x40;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return u89b8(m, left - 24, a, x, y, n | c << 16 | v);
}

pub(super) fn u89b8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x89B8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89B8 LDY $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    y = t; n = t;
    // 89BB CPY #$0D
    let t = 0x0D;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 89BD BEQ $89C9
    if n & 0xFF == 0 { return u89c9(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 89BF AND #$7F
    let t = 0x7F;
    a &= t; n = a;
    // 89C1 LDY $19,X
    let t = m.w(x + 0x19 & 0xFF);
    y = t; n = t;
    // 89C3 CPY #$A0
    let t = 0xA0;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 89C5 BCC $89C9
    if c == 0 { return u89c9(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // 89C7 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    return u89c9(m, left - 20, a, x, y, n | c << 16 | f & V);
}

/// Jumper_Update@SetTimerAndAnimate
pub(super) fn u89c9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x89C9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89C9 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    return u89cb(m, left - 4, a, x, y, f);
}

/// Jumper_AnimateAndCheckCollisions
pub(super) fn u89cb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x89CB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89CB JSR $FA93
    m.push(0x89); m.push(0xCD);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn u89ce(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0x89CE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89CE STA $0D
    m.set_w(0x0D, a);
    // 89D0 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 89D3 CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 89D5 BEQ $89EC
    if n & 0xFF == 0 { return u89ec(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 89D7 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 89D9 BNE $89E9
    if n & 0xFF != 0 { return u89e9(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // 89DB LDY $28,X
    let t = m.w(x + 0x28 & 0xFF);
    y = t; n = t;
    // 89DD CPY #$21
    let t = 0x21;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 89DF BCC $89E9
    if c == 0 { return u89e9(m, left - 26, a, x, y, n | c << 16 | f & V); }
    // 89E1 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 89E3 JSR $FA89
    m.push(0x89); m.push(0xE5);
    return bank7::ufa89(m, left - 33, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u89e6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x89E6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89E6 LDA $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    a = t; n = t;
    return u89e9(m, left - 4, a, x, y, n | f & !NZ);
}

/// Jumper_AnimateAndCheckCollisions@DrawTektite
pub(super) fn u89e9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x89E9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89E9 JMP $8C65
    return u8c65(m, left - 3, a, x, y, f);
}

/// Jumper_AnimateAndCheckCollisions@DrawBoulder
pub(super) fn u89ec(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x89EC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89EC LDA #$06
    let t = 0x06;
    a = t; n = t;
    // 89EE JSR $FA89
    m.push(0x89); m.push(0xF0);
    return bank7::ufa89(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u89f1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x89F1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89F1 LDA $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    a = t; n = t;
    // 89F4 JSR $8CAC
    m.push(0x89); m.push(0xF6);
    return u8cac(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn u89f7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x89F7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 89F7 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 89F9 CMP #$F0
    let t = 0xF0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 89FB BCC $8A10
    if c == 0 { return u8a10(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 89FD DEC $0515
    let i = 0x515; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 8A00 JMP $FEB1
    return bank7::ufeb1(m, left - 17, a, x, y, n | c << 16 | f & V);
}

/// Jumper_GetKind
pub(super) fn u8a03(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x8A03); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A03 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 8A06 SEC
    c = 1;
    // 8A07 SBC #$0D
    let t = 0x0D;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8A09 TAY
    y = a; n = y;
    // 8A0A CPY #$02
    let t = 0x02;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8A0C BCC $8A10
    if c == 0 { return u8a10(m, left - 15, a, x, y, n | c << 16 | v); }
    // 8A0E LDY #$02
    let t = 0x02;
    y = t; n = t;
    return u8a10(m, left - 16, a, x, y, n | c << 16 | v);
}

/// Jumper_GetKind_Return
pub(super) fn u8a10(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8A10); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A10 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8A10) }; return to(m, left - 6, a, x, y, f, t);
}

/// Jumper_PointBoulderDownward
pub(super) fn u8a11(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x8A11); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A11 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 8A14 CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8A16 BNE $8A20
    if n & 0xFF != 0 { return u8a20(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8A18 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8A1A AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 8A1C ORA #$04
    let t = 0x04;
    a |= t; n = a;
    // 8A1E STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    return u8a20(m, left - 20, a, x, y, n | c << 16 | f & V);
}

/// Jumper_PointBoulderDownward@Exit
pub(super) fn u8a20(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8A20); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A20 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8A20) }; return to(m, left - 6, a, x, y, f, t);
}

/// Jumper_MoveY
pub(super) fn u8a21(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 68 { return out(m, left, a, x, y, f, 0x8A21); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A21 STA $00
    m.set_w(0x00, a);
    // 8A23 STY $02
    m.set_w(0x02, y);
    // 8A25 LDA $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    a = t; n = t;
    // 8A28 ADC $84,X
    let t = m.w(x + 0x84 & 0xFF);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8A2A STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 8A2C LDA $041F,X
    let t = m.w(x + 0x041F); left -= (x + 0x1F >> 8) as i32;
    a = t; n = t;
    // 8A2F CLC
    c = 0;
    // 8A30 ADC $00
    let t = m.w(0x00);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8A32 STA $041F,X
    m.set_w(x + 0x041F, a);
    // 8A35 LDA $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    a = t; n = t;
    // 8A38 ADC #$00
    let t = 0x00;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8A3A STA $0412,X
    m.set_w(x + 0x0412, a);
    // 8A3D CMP $02
    let t = m.w(0x02);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8A3F BMI $8A52
    if n & N != 0 { return u8a52(m, left - 49, a, x, y, n | c << 16 | v); }
    // 8A41 LDA $041F,X
    let t = m.w(x + 0x041F); left -= (x + 0x1F >> 8) as i32;
    a = t; n = t;
    // 8A44 CMP #$80
    let t = 0x80;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8A46 BCC $8A52
    if c == 0 { return u8a52(m, left - 57, a, x, y, n | c << 16 | v); }
    // 8A48 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // 8A4A STA $0412,X
    m.set_w(x + 0x0412, a);
    return u8a4d(m, left - 64, a, x, y, n | c << 16 | v);
}

/// Jumper_ResetSpeedFracY
pub(super) fn u8a4d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x8A4D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A4D LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8A4F STA $041F,X
    m.set_w(x + 0x041F, a);
    return u8a52(m, left - 7, a, x, y, n | f & !NZ);
}

/// Jumper_MoveY_Return
pub(super) fn u8a52(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8A52); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A52 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8A52) }; return to(m, left - 6, a, x, y, f, t);
}

/// Leever_UpdateBlue
pub(super) fn u8a65(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8A65); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A65 LDA #$A0
    let t = 0xA0;
    a = t; n = t;
    // 8A67 STA $041F,X
    m.set_w(x + 0x041F, a);
    // 8A6A JSR $8094
    m.push(0x8A); m.push(0x6C);
    return u8094(m, left - 13, a, x, y, n | f & !NZ);
}

/// Burrower_Update
pub(super) fn u8a6d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 36 { return out(m, left, a, x, y, f, 0x8A6D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A6D LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // 8A6F BNE $8AA1
    if n & 0xFF != 0 { return u8aa1(m, left - 7, a, x, y, n | f & !NZ); }
    // 8A71 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 8A74 CMP #$11
    let t = 0x11;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8A76 BNE $8A88
    if n & 0xFF != 0 { return u8a88(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 8A78 LDY $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    y = t; n = t;
    // 8A7A DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 8A7B BNE $8A88
    if n & 0xFF != 0 { return u8a88(m, left - 23, a, x, y, n | c << 16 | f & V); }
    // 8A7D LDY #$03
    let t = 0x03;
    y = t; n = t;
    // 8A7F LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 8A81 CMP $84
    let t = m.w(0x84);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8A83 BCS $8A86
    if c != 0 { return u8a86(m, left - 34, a, x, y, n | c << 16 | f & V); }
    // 8A85 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    return u8a86(m, left - 35, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8a86(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x8A86); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A86 STY $98,X
    m.set_w(x + 0x98 & 0xFF, y);
    return u8a88(m, left - 4, a, x, y, f);
}

/// Burrower_Update@CycleState
pub(super) fn u8a88(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x8A88); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A88 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 8A8A CLC
    c = 0;
    // 8A8B ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8A8D CMP #$06
    let t = 0x06;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8A8F BCC $8A93
    if c == 0 { return u8a93(m, left - 13, a, x, y, n | c << 16 | v); }
    // 8A91 LDA #$00
    let t = 0x00;
    a = t; n = t;
    return u8a93(m, left - 14, a, x, y, n | c << 16 | v);
}

pub(super) fn u8a93(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x8A93); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8A93 STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // 8A95 TAY
    y = a; n = y;
    // 8A96 LDA $8A53,Y
    let t = m.p(y + 0x10A53); left -= (y + 0x53 >> 8) as i32;
    a = t; n = t;
    // 8A99 STA $03BC,X
    m.set_w(x + 0x03BC, a);
    // 8A9C LDA $8A59,Y
    let t = m.p(y + 0x10A59); left -= (y + 0x59 >> 8) as i32;
    a = t; n = t;
    // 8A9F STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    return u8aa1(m, left - 23, a, x, y, n | f & !NZ);
}

/// Burrower_Update@Animate
pub(super) fn u8aa1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8AA1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AA1 LDY $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    y = t; n = t;
    // 8AA3 LDA $8A5F,Y
    let t = m.p(y + 0x10A5F); left -= (y + 0x5F >> 8) as i32;
    a = t; n = t;
    return u8aa6(m, left - 8, a, x, y, n | f & !NZ);
}

/// Burrower_AnimateDrawAndCheckCollisions
pub(super) fn u8aa6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8AA6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AA6 JSR $FA89
    m.push(0x8A); m.push(0xA8);
    return bank7::ufa89(m, left - 6, a, x, y, f);
}

pub(super) fn u8aa9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0x8AA9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AA9 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 8AAB BEQ $8AF6
    if n & 0xFF == 0 { return u8af6(m, left - 7, a, x, y, n | f & !NZ); }
    // 8AAD LDY $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    y = t; n = t;
    // 8AB0 CPY #$11
    let t = 0x11;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8AB2 BNE $8AC2
    if n & 0xFF != 0 { return u8ac2(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 8AB4 LDY $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    y = t; n = t;
    // 8AB6 CPY #$02
    let t = 0x02;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8AB8 BCC $8AC2
    if c == 0 { return u8ac2(m, left - 23, a, x, y, n | c << 16 | f & V); }
    // 8ABA CPY #$05
    let t = 0x05;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8ABC BCS $8AC2
    if c != 0 { return u8ac2(m, left - 27, a, x, y, n | c << 16 | f & V); }
    // 8ABE LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8AC0 BNE $8ACA
    if n & 0xFF != 0 { return u8aca(m, left - 33, a, x, y, n | c << 16 | f & V); }
    return u8ac2(m, left - 32, a, x, y, n | c << 16 | f & V);
}

/// Burrower_AnimateDrawAndCheckCollisions@CalcFrameImage
pub(super) fn u8ac2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8AC2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AC2 SEC
    c = 1;
    // 8AC3 SBC #$01
    let t = 0x01;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8AC5 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 8AC6 CLC
    c = 0;
    // 8AC7 ADC $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return u8aca(m, left - 12, a, x, y, n | c << 16 | v);
}

/// Burrower_AnimateDrawAndCheckCollisions@Draw
pub(super) fn u8aca(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8ACA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8ACA JSR $77DB
    m.push(0x8A); m.push(0xCC);
    return to(m, left - 6, a, x, y, f, 0x77DB);
}

pub(super) fn u8acd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x8ACD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8ACD LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 8AD0 CMP #$11
    let t = 0x11;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8AD2 BNE $8ADE
    if n & 0xFF != 0 { return u8ade(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8AD4 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 8AD6 CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8AD8 BEQ $8AE4
    if n & 0xFF == 0 { return u8ae4(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // 8ADA CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8ADC BEQ $8AE4
    if n & 0xFF == 0 { return u8ae4(m, left - 21, a, x, y, n | c << 16 | f & V); }
    return u8ade(m, left - 20, a, x, y, n | c << 16 | f & V);
}

/// Burrower_AnimateDrawAndCheckCollisions@CheckState3
pub(super) fn u8ade(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8ADE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8ADE LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 8AE0 CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8AE2 BNE $8AF6
    if n & 0xFF != 0 { return u8af6(m, left - 9, a, x, y, n | c << 16 | f & V); }
    return u8ae4(m, left - 8, a, x, y, n | c << 16 | f & V);
}

/// Burrower_AnimateDrawAndCheckCollisions@CheckCollisions
pub(super) fn u8ae4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8AE4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AE4 JSR $79D0
    m.push(0x8A); m.push(0xE6);
    return to(m, left - 6, a, x, y, f, 0x79D0);
}

pub(super) fn u8ae7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x8AE7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AE7 LDA $0405,X
    let t = m.w(x + 0x0405); left -= (x + 0x05 >> 8) as i32;
    a = t; n = t;
    // 8AEA BEQ $8AF6
    if n & 0xFF == 0 { return u8af6(m, left - 7, a, x, y, n | f & !NZ); }
    // 8AEC LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 8AEF CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8AF1 BNE $8AF6
    if n & 0xFF != 0 { return u8af6(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 8AF3 DEC $0510
    let i = 0x510; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return u8af6(m, left - 20, a, x, y, n | c << 16 | f & V);
}

/// Burrower_AnimateDrawAndCheckCollisions@Exit
pub(super) fn u8af6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8AF6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8AF6 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8AF6) }; return to(m, left - 6, a, x, y, f, t);
}

/// Leever_UpdateRed
pub(super) fn u8b09(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8B09); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B09 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 8B0B BEQ $8B10
    if n & 0xFF == 0 { return u8b10(m, left - 7, a, x, y, n | f & !NZ); }
    // 8B0D JMP $8B9D
    return u8b9d(m, left - 9, a, x, y, n | f & !NZ);
}

pub(super) fn u8b10(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0x8B10); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B10 LDA $4D
    let t = m.w(0x4D);
    a = t; n = t;
    // 8B12 BNE $8B4D
    if n & 0xFF != 0 { return u8b4d(m, left - 6, a, x, y, n | f & !NZ); }
    // 8B14 LDA $0510
    let t = m.w(0x510);
    a = t; n = t;
    // 8B17 CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8B19 BCS $8B4D
    if c != 0 { return u8b4d(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // 8B1B LDA $98
    let t = m.w(0x98);
    a = t; n = t;
    // 8B1D STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 8B1F LDA $19,X
    let t = m.w(x + 0x19 & 0xFF);
    a = t; n = t;
    // 8B21 CMP #$C0
    let t = 0xC0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8B23 BCC $8B28
    if c == 0 { return u8b28(m, left - 29, a, x, y, n | c << 16 | f & V); }
    // 8B25 JSR $F1D0
    m.push(0x8B); m.push(0x27);
    return bank7::uf1d0(m, left - 34, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8b28(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x8B28); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B28 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8B2A AND #$0C
    let t = 0x0C;
    a &= t; n = a;
    // 8B2C BEQ $8B4E
    if n & 0xFF == 0 { return u8b4e(m, left - 9, a, x, y, n | f & !NZ); }
    // 8B2E LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 8B30 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 8B32 LDY #$28
    let t = 0x28;
    y = t; n = t;
    // 8B34 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8B36 AND #$08
    let t = 0x08;
    a &= t; n = a;
    // 8B38 BEQ $8B3C
    if n & 0xFF == 0 { return u8b3c(m, left - 26, a, x, y, n | f & !NZ); }
    // 8B3A LDY #$D8
    let t = 0xD8;
    y = t; n = t;
    return u8b3c(m, left - 27, a, x, y, n | f & !NZ);
}

pub(super) fn u8b3c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x8B3C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B3C STY $00
    m.set_w(0x00, y);
    // 8B3E LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 8B40 CLC
    c = 0;
    // 8B41 ADC $00
    let t = m.w(0x00);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8B43 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 8B45 ORA #$0D
    let t = 0x0D;
    a |= t; n = a;
    // 8B47 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 8B49 CMP #$5D
    let t = 0x5D;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8B4B BCS $8B84
    if c != 0 { return u8b84(m, left - 24, a, x, y, n | c << 16 | v); }
    return u8b4d(m, left - 23, a, x, y, n | c << 16 | v);
}

/// Leever_UpdateRed@Exit
pub(super) fn u8b4d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8B4D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B4D RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8B4D) }; return to(m, left - 6, a, x, y, f, t);
}

/// Leever_UpdateRed@PlaceHorizontally
pub(super) fn u8b4e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x8B4E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B4E LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 8B50 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 8B52 CMP #$5D
    let t = 0x5D;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8B54 BCC $8B4D
    if c == 0 { return u8b4d(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 8B56 LDY #$28
    let t = 0x28;
    y = t; n = t;
    // 8B58 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8B5A AND #$02
    let t = 0x02;
    a &= t; n = a;
    // 8B5C BEQ $8B60
    if n & 0xFF == 0 { return u8b60(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // 8B5E LDY #$D8
    let t = 0xD8;
    y = t; n = t;
    return u8b60(m, left - 23, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8b60(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 44 { return out(m, left, a, x, y, f, 0x8B60); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B60 STY $00
    m.set_w(0x00, y);
    // 8B62 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 8B64 STA $01
    m.set_w(0x01, a);
    // 8B66 CLC
    c = 0;
    // 8B67 ADC $00
    let t = m.w(0x00);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8B69 AND #$F8
    let t = 0xF8;
    a &= t; n = a;
    // 8B6B STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 8B6D STA $02
    m.set_w(0x02, a);
    // 8B6F CMP $01
    let t = m.w(0x01);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8B71 BCC $8B7B
    if c == 0 { return u8b7b(m, left - 29, a, x, y, n | c << 16 | v); }
    // 8B73 PHA
    m.push(a);
    // 8B74 LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // 8B76 STA $02
    m.set_w(0x02, a);
    // 8B78 PLA
    a = m.pull(); n = a;
    // 8B79 STA $01
    m.set_w(0x01, a);
    return u8b7b(m, left - 44, a, x, y, n | c << 16 | v);
}

/// Leever_UpdateRed@Subtract
pub(super) fn u8b7b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8B7B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B7B LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // 8B7D SEC
    c = 1;
    // 8B7E SBC $02
    let t = m.w(0x02);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8B80 CMP #$30
    let t = 0x30;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8B82 BCS $8B4D
    if c != 0 { return u8b4d(m, left - 13, a, x, y, n | c << 16 | v); }
    return u8b84(m, left - 12, a, x, y, n | c << 16 | v);
}

/// Leever_UpdateRed@CheckSafeToSpawn
pub(super) fn u8b84(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8B84); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B84 JSR $EDF4
    m.push(0x8B); m.push(0x86);
    return bank7::uedf4(m, left - 6, a, x, y, f);
}

pub(super) fn u8b87(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0x8B87); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B87 CMP $034A
    let t = m.w(0x34A);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8B8A BCS $8B4D
    if c != 0 { return u8b4d(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // 8B8C INC $0510
    let i = 0x510; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8B8F LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 8B91 STA $03D0,X
    m.set_w(x + 0x03D0, a);
    // 8B94 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 8B95 STA $4D
    m.set_w(0x4D, a);
    // 8B97 JSR $8BDA
    m.push(0x8B); m.push(0x99);
    return u8bda(m, left - 30, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8b9a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8B9A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B9A JSR $F1D0
    m.push(0x8B); m.push(0x9C);
    return bank7::uf1d0(m, left - 6, a, x, y, f);
}

/// Leever_UpdateRed@CheckOtherStates
pub(super) fn u8b9d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x8B9D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8B9D LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 8B9F CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8BA1 BNE $8BD6
    if n & 0xFF != 0 { return u8bd6(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8BA3 LDA $C0,X
    let t = m.w(x + 0xC0 & 0xFF);
    a = t; n = t;
    // 8BA5 BEQ $8BAD
    if n & 0xFF == 0 { return u8bad(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 8BA7 JSR $EEB8
    m.push(0x8B); m.push(0xA9);
    return bank7::ueeb8(m, left - 20, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8baa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8BAA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BAA JMP $8BF6
    return u8bf6(m, left - 3, a, x, y, f);
}

/// Leever_UpdateRed@CheckStunned
pub(super) fn u8bad(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x8BAD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BAD LDA $066C
    let t = m.w(0x66C);
    a = t; n = t;
    // 8BB0 ORA $3D,X
    let t = m.w(x + 0x3D & 0xFF);
    a |= t; n = a;
    // 8BB2 BNE $8BF6
    if n & 0xFF != 0 { return u8bf6(m, left - 11, a, x, y, n | f & !NZ); }
    // 8BB4 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8BB6 STA $0F
    m.set_w(0x0F, a);
    // 8BB8 JSR $EDFA
    m.push(0x8B); m.push(0xBA);
    return bank7::uedfa(m, left - 23, a, x, y, n | f & !NZ);
}

pub(super) fn u8bbb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8BBB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BBB CMP $034A
    let t = m.w(0x34A);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8BBE BCS $8BDA
    if c != 0 { return u8bda(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // 8BC0 JSR $6FB8
    m.push(0x8B); m.push(0xC2);
    return to(m, left - 12, a, x, y, n | c << 16 | f & V, 0x6FB8);
}

pub(super) fn u8bc3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8BC3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BC3 BEQ $8BDA
    if n & 0xFF == 0 { return u8bda(m, left - 3, a, x, y, f); }
    // 8BC5 JSR $F08D
    m.push(0x8B); m.push(0xC7);
    return bank7::uf08d(m, left - 8, a, x, y, f);
}

pub(super) fn u8bc8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x8BC8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BC8 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 8BCB AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 8BCD BNE $8BD2
    if n & 0xFF != 0 { return u8bd2(m, left - 9, a, x, y, n | f & !NZ); }
    // 8BCF STA $0394,X
    m.set_w(x + 0x0394, a);
    return u8bd2(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn u8bd2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8BD2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BD2 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 8BD4 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    return u8bd6(m, left - 6, a, x, y, n | f & !NZ);
}

/// Leever_UpdateRed@AnimateIfTime
pub(super) fn u8bd6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x8BD6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BD6 LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // 8BD8 BNE $8BF6
    if n & 0xFF != 0 { return u8bf6(m, left - 7, a, x, y, n | f & !NZ); }
    return u8bda(m, left - 6, a, x, y, n | f & !NZ);
}

/// Leever_CycleRedStateAndDraw
pub(super) fn u8bda(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x8BDA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BDA LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 8BDC CLC
    c = 0;
    // 8BDD ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8BDF CMP #$06
    let t = 0x06;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8BE1 BCC $8BE8
    if c == 0 { return u8be8(m, left - 13, a, x, y, n | c << 16 | v); }
    // 8BE3 DEC $0510
    let i = 0x510; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 8BE6 LDA #$00
    let t = 0x00;
    a = t; n = t;
    return u8be8(m, left - 20, a, x, y, n | c << 16 | v);
}

pub(super) fn u8be8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x8BE8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BE8 STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // 8BEA TAY
    y = a; n = y;
    // 8BEB LDA $8AF7,Y
    let t = m.p(y + 0x10AF7); left -= (y + 0xF7 >> 8) as i32;
    a = t; n = t;
    // 8BEE STA $03BC,X
    m.set_w(x + 0x03BC, a);
    // 8BF1 LDA $8AFD,Y
    let t = m.p(y + 0x10AFD); left -= (y + 0xFD >> 8) as i32;
    a = t; n = t;
    // 8BF4 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    return u8bf6(m, left - 23, a, x, y, n | f & !NZ);
}

/// Leever_AnimateRedAndCheckCollisions
pub(super) fn u8bf6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8BF6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BF6 LDY $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    y = t; n = t;
    // 8BF8 LDA $8B03,Y
    let t = m.p(y + 0x10B03); left -= (y + 0x03 >> 8) as i32;
    a = t; n = t;
    // 8BFB JMP $8AA6
    return u8aa6(m, left - 11, a, x, y, n | f & !NZ);
}

/// Octorok_Update
pub(super) fn u8bff(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8BFF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8BFF LDA #$A0
    let t = 0xA0;
    a = t; n = t;
    // 8C01 LDY $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    y = t; n = t;
    // 8C04 CPY #$09
    let t = 0x09;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8C06 BCS $8C0A
    if c != 0 { return u8c0a(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 8C08 LDA #$70
    let t = 0x70;
    a = t; n = t;
    return u8c0a(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8c0a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8C0A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C0A STA $041F,X
    m.set_w(x + 0x041F, a);
    // 8C0D JSR $8094
    m.push(0x8C); m.push(0x0F);
    return u8094(m, left - 11, a, x, y, f);
}

pub(super) fn u8c10(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x8C10); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C10 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 8C12 LDY $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    y = t; n = t;
    // 8C15 CPY #$07
    let t = 0x07;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8C17 BEQ $8C1E
    if n & 0xFF == 0 { return u8c1e(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 8C19 CPY #$09
    let t = 0x09;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8C1B BEQ $8C1E
    if n & 0xFF == 0 { return u8c1e(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 8C1D ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    return u8c1e(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Octorok_Update@Shoot
pub(super) fn u8c1e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8C1E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C1E LDY #$53
    let t = 0x53;
    y = t; n = t;
    // 8C20 JSR $87D3
    m.push(0x8C); m.push(0x22);
    return u87d3(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u8c23(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8C23); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C23 JSR $FA93
    m.push(0x8C); m.push(0x25);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn u8c26(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x8C26); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C26 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8C28 TAY
    y = a; n = y;
    // 8C29 AND #$0C
    let t = 0x0C;
    a &= t; n = a;
    // 8C2B BEQ $8C37
    if n & 0xFF == 0 { return u8c37(m, left - 11, a, x, y, n | f & !NZ); }
    // 8C2D LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 8C2F CPY #$08
    let t = 0x08;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8C31 BNE $8C3F
    if n & 0xFF != 0 { return u8c3f(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // 8C33 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 8C35 BNE $8C3F
    if n & 0xFF != 0 { return u8c3f(m, left - 21, a, x, y, n | c << 16 | f & V); }
    return u8c37(m, left - 20, a, x, y, n | c << 16 | f & V);
}

/// Octorok_Update@CheckHorizontal
pub(super) fn u8c37(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8C37); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C37 CPY #$01
    let t = 0x01;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8C39 BNE $8C3D
    if n & 0xFF != 0 { return u8c3d(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 8C3B INC $0F
    let i = 0x0F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u8c3d(m, left - 9, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8c3d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x8C3D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C3D LDA #$00
    let t = 0x00;
    a = t; n = t;
    return u8c3f(m, left - 2, a, x, y, n | f & !NZ);
}

/// Octorok_Update@SaveOffset
pub(super) fn u8c3f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0x8C3F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C3F PHA
    m.push(a);
    // 8C40 DEC $03D0,X
    let i = x + 0x03D0; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 8C43 BNE $8C51
    if n & 0xFF != 0 { return u8c51(m, left - 13, a, x, y, n | f & !NZ); }
    // 8C45 LDA #$06
    let t = 0x06;
    a = t; n = t;
    // 8C47 STA $03D0,X
    m.set_w(x + 0x03D0, a);
    // 8C4A LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 8C4B EOR $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    a ^= t; n = a;
    // 8C4E STA $03E4,X
    m.set_w(x + 0x03E4, a);
    return u8c51(m, left - 30, a, x, y, n | c << 16 | f & V);
}

/// Octorok_Update@CalcFinalOffset
pub(super) fn u8c51(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 32 { return out(m, left, a, x, y, f, 0x8C51); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C51 PLA
    a = m.pull(); n = a;
    // 8C52 CLC
    c = 0;
    // 8C53 ADC $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8C56 PHA
    m.push(a);
    // 8C57 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8C59 AND #$0C
    let t = 0x0C;
    a &= t; n = a;
    // 8C5B BNE $8C64
    if n & 0xFF != 0 { return u8c64(m, left - 22, a, x, y, n | c << 16 | v); }
    // 8C5D PLA
    a = m.pull(); n = a;
    // 8C5E JSR $77DF
    m.push(0x8C); m.push(0x60);
    return to(m, left - 31, a, x, y, n | c << 16 | v, 0x77DF);
}

pub(super) fn u8c61(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8C61); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C61 JMP $79D0
    return to(m, left - 3, a, x, y, f, 0x79D0);
}

/// Octorok_Update@DrawMirrored
pub(super) fn u8c64(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x8C64); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C64 PLA
    a = m.pull(); n = a;
    return u8c65(m, left - 4, a, x, y, n | f & !NZ);
}

/// Obj_DrawMirroredAndCheckCollisions
pub(super) fn u8c65(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8C65); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C65 JSR $77DB
    m.push(0x8C); m.push(0x67);
    return to(m, left - 6, a, x, y, f, 0x77DB);
}

pub(super) fn u8c68(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8C68); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C68 JMP $79D0
    return to(m, left - 3, a, x, y, f, 0x79D0);
}

/// Ghini_Update
pub(super) fn u8c6b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8C6B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C6B LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 8C6D JSR $806E
    m.push(0x8C); m.push(0x6F);
    return u806e(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u8c70(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8C70); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C70 JSR $8C8D
    m.push(0x8C); m.push(0x72);
    return u8c8d(m, left - 6, a, x, y, f);
}

pub(super) fn u8c73(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8C73); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C73 JSR $79D0
    m.push(0x8C); m.push(0x75);
    return to(m, left - 6, a, x, y, f, 0x79D0);
}

pub(super) fn u8c76(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8C76); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C76 LDA $0405,X
    let t = m.w(x + 0x0405); left -= (x + 0x05 >> 8) as i32;
    a = t; n = t;
    // 8C79 BEQ $8C8C
    if n & 0xFF == 0 { return u8c8c(m, left - 7, a, x, y, n | f & !NZ); }
    // 8C7B LDY #$0B
    let t = 0x0B;
    y = t; n = t;
    return u8c7d(m, left - 8, a, x, y, n | f & !NZ);
}

/// Ghini_Update@LoopObject
pub(super) fn u8c7d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x8C7D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C7D LDA $034F,Y
    let t = m.w(y + 0x034F); left -= (y + 0x4F >> 8) as i32;
    a = t; n = t;
    // 8C80 CMP #$22
    let t = 0x22;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8C82 BNE $8C89
    if n & 0xFF != 0 { return u8c89(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8C84 LDA #$11
    let t = 0x11;
    a = t; n = t;
    // 8C86 STA $0405,Y
    m.set_w(y + 0x0405, a);
    return u8c89(m, left - 15, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8c89(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8C89); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C89 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 8C8A BNE $8C7D
    if n & 0xFF != 0 { return u8c7d(m, left - 5, a, x, y, n | f & !NZ); }
    return u8c8c(m, left - 4, a, x, y, n | f & !NZ);
}

/// Ghini_Update@Exit
pub(super) fn u8c8c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8C8C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C8C RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8C8C) }; return to(m, left - 6, a, x, y, f, t);
}

/// Ghini_DrawAndCheckLinkCollision
pub(super) fn u8c8d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8C8D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C8D JSR $FA93
    m.push(0x8C); m.push(0x8F);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn u8c90(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x8C90); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8C90 STA $0D
    m.set_w(0x0D, a);
    // 8C92 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8C94 AND #$08
    let t = 0x08;
    a &= t; n = a;
    // 8C96 BNE $8CA2
    if n & 0xFF != 0 { return u8ca2(m, left - 12, a, x, y, n | f & !NZ); }
    // 8C98 INC $0D
    let i = 0x0D; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8C9A LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8C9C AND #$01
    let t = 0x01;
    a &= t; n = a;
    // 8C9E BEQ $8CAA
    if n & 0xFF == 0 { return u8caa(m, left - 25, a, x, y, n | f & !NZ); }
    // 8CA0 BNE $8CA8
    if n & 0xFF != 0 { return u8ca8(m, left - 27, a, x, y, n | f & !NZ); }
    return u8ca2(m, left - 26, a, x, y, n | f & !NZ);
}

/// Ghini_DrawAndCheckLinkCollision@CheckHorizontalFlip
pub(super) fn u8ca2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8CA2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CA2 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8CA4 AND #$02
    let t = 0x02;
    a &= t; n = a;
    // 8CA6 BEQ $8CAA
    if n & 0xFF == 0 { return u8caa(m, left - 9, a, x, y, n | f & !NZ); }
    return u8ca8(m, left - 8, a, x, y, n | f & !NZ);
}

/// Ghini_DrawAndCheckLinkCollision@SetHorizontalFlip
pub(super) fn u8ca8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8CA8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CA8 INC $0F
    let i = 0x0F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u8caa(m, left - 5, a, x, y, n | f & !NZ);
}

/// Ghini_DrawAndCheckLinkCollision@DrawAndCheckCollisions
pub(super) fn u8caa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8CAA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CAA LDA $0D
    let t = m.w(0x0D);
    a = t; n = t;
    return u8cac(m, left - 3, a, x, y, n | f & !NZ);
}

/// Obj_DrawNotMirroredAndCheckLinkCollision
pub(super) fn u8cac(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8CAC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CAC JSR $77DF
    m.push(0x8C); m.push(0xAE);
    return to(m, left - 6, a, x, y, f, 0x77DF);
}

pub(super) fn u8caf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8CAF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CAF JMP $7AA7
    return to(m, left - 3, a, x, y, f, 0x7AA7);
}

/// Armos_InitOrFlyingGhiniFadeIn
pub(super) fn u8cc0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x8CC0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CC0 LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // 8CC2 STA $0492,X
    m.set_w(x + 0x0492, a);
    // 8CC5 BNE $8D2B
    if n & 0xFF != 0 { return u8d2b(m, left - 13, a, x, y, n | f & !NZ); }
    // 8CC7 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 8CCA CMP #$22
    let t = 0x22;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8CCC BEQ $8D2B
    if n & 0xFF == 0 { return u8d2b(m, left - 21, a, x, y, n | c << 16 | f & V); }
    // 8CCE LDA #$70
    let t = 0x70;
    a = t; n = t;
    // 8CD0 STA $00
    m.set_w(0x00, a);
    // 8CD2 LDY #$06
    let t = 0x06;
    y = t; n = t;
    return u8cd4(m, left - 26, a, x, y, n | c << 16 | f & V);
}

/// Armos_InitOrFlyingGhiniFadeIn@LoopArmosRoom
pub(super) fn u8cd4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 57 { return out(m, left, a, x, y, f, 0x8CD4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CD4 LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    // 8CD6 CMP $8CB2,Y
    let t = m.p(y + 0x10CB2); left -= (y + 0xB2 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8CD9 BNE $8D02
    if n & 0xFF != 0 { return u8d02(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 8CDB LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 8CDD CMP $8CB9,Y
    let t = m.p(y + 0x10CB9); left -= (y + 0xB9 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8CE0 BNE $8D02
    if n & 0xFF != 0 { return u8d02(m, left - 21, a, x, y, n | c << 16 | f & V); }
    // 8CE2 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 8CE4 CMP #$80
    let t = 0x80;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8CE6 BNE $8D02
    if n & 0xFF != 0 { return u8d02(m, left - 29, a, x, y, n | c << 16 | f & V); }
    // 8CE8 CPY #$00
    let t = 0x00;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8CEA BNE $8D09
    if n & 0xFF != 0 { return u8d09(m, left - 33, a, x, y, n | c << 16 | f & V); }
    // 8CEC STA $97
    m.set_w(0x97, a);
    // 8CEE LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 8CF0 STA $83
    m.set_w(0x83, a);
    // 8CF2 STY $BF
    m.set_w(0xBF, y);
    // 8CF4 LDA #$14
    let t = 0x14;
    a = t; n = t;
    // 8CF6 STA $AB
    m.set_w(0xAB, a);
    // 8CF8 JSR $7314
    m.push(0x8C); m.push(0xFA);
    return to(m, left - 55, a, x, y, n | c << 16 | f & V, 0x7314);
}

pub(super) fn u8cfb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8CFB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8CFB BNE $8D05
    if n & 0xFF != 0 { return u8d05(m, left - 4, a, x, y, f); }
    // 8CFD JSR $9081
    m.push(0x8C); m.push(0xFF);
    return u9081(m, left - 8, a, x, y, f);
}

pub(super) fn u8d00(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8D00); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D00 BNE $8D05
    if n & 0xFF != 0 { return u8d05(m, left - 3, a, x, y, f); }
    return u8d02(m, left - 2, a, x, y, f);
}

/// Armos_InitOrFlyingGhiniFadeIn@NextLoopArmosRoom
pub(super) fn u8d02(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8D02); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D02 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 8D03 BPL $8CD4
    if n & N == 0 { return u8cd4(m, left - 6, a, x, y, n | f & !NZ); }
    return u8d05(m, left - 4, a, x, y, n | f & !NZ);
}

/// Armos_InitOrFlyingGhiniFadeIn@UseFloorTile
pub(super) fn u8d05(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8D05); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D05 LDA #$26
    let t = 0x26;
    a = t; n = t;
    // 8D07 STA $00
    m.set_w(0x00, a);
    return u8d09(m, left - 5, a, x, y, n | f & !NZ);
}

/// Armos_InitOrFlyingGhiniFadeIn@UseChosenTile
pub(super) fn u8d09(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x8D09); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D09 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 8D0B PHA
    m.push(a);
    // 8D0C CMP #$70
    let t = 0x70;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8D0E BNE $8D13
    if n & 0xFF != 0 { return u8d13(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 8D10 JSR $9081
    m.push(0x8D); m.push(0x12);
    return u9081(m, left - 16, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8d13(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x8D13); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D13 INC $F7
    let i = 0xF7; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8D15 PLA
    a = m.pull(); n = a;
    // 8D16 JSR $E862
    m.push(0x8D); m.push(0x18);
    return bank7::ue862(m, left - 15, a, x, y, n | f & !NZ);
}

pub(super) fn u8d19(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x8D19); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D19 LDA #$03
    let t = 0x03;
    a = t; n = t;
    // 8D1B STA $0394,X
    m.set_w(x + 0x0394, a);
    // 8D1E LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 8D20 LDY $19,X
    let t = m.w(x + 0x19 & 0xFF);
    y = t; n = t;
    // 8D22 CPY #$80
    let t = 0x80;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8D24 BCC $8D28
    if c == 0 { return u8d28(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // 8D26 LDA #$60
    let t = 0x60;
    a = t; n = t;
    return u8d28(m, left - 19, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8d28(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8D28); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D28 STA $03BC,X
    m.set_w(x + 0x03BC, a);
    return u8d2b(m, left - 5, a, x, y, f);
}

/// Armos_InitOrFlyingGhiniFadeIn@FinishInit
pub(super) fn u8d2b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0x8D2B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D2B LDA #$04
    let t = 0x04;
    a = t; n = t;
    // 8D2D STA $03F8,X
    m.set_w(x + 0x03F8, a);
    // 8D30 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 8D32 LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // 8D34 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 8D35 BCS $8D41
    if c != 0 { return u8d41(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // 8D37 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 8D3A CMP #$22
    let t = 0x22;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8D3C BEQ $8D42
    if n & 0xFF == 0 { return u8d42(m, left - 28, a, x, y, n | c << 16 | f & V); }
    // 8D3E JSR $8D69
    m.push(0x8D); m.push(0x40);
    return u8d69(m, left - 33, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8d41(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8D41); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D41 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8D41) }; return to(m, left - 6, a, x, y, f, t);
}

/// Ghini_FinishFlyingFadeIn
pub(super) fn u8d42(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8D42); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D42 JSR $8C8D
    m.push(0x8D); m.push(0x44);
    return u8c8d(m, left - 6, a, x, y, f);
}

pub(super) fn u8d45(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8D45); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D45 LDA $0492,X
    let t = m.w(x + 0x0492); left -= (x + 0x92 >> 8) as i32;
    a = t; n = t;
    // 8D48 BNE $8D41
    if n & 0xFF != 0 { return u8d41(m, left - 7, a, x, y, n | f & !NZ); }
    // 8D4A JSR $FED6
    m.push(0x8D); m.push(0x4C);
    return bank7::ufed6(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u8d4d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8D4D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D4D JMP $877C
    return u877c(m, left - 3, a, x, y, f);
}

/// Armos_Update
pub(super) fn u8d50(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8D50); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D50 JSR $8119
    m.push(0x8D); m.push(0x52);
    return u8119(m, left - 6, a, x, y, f);
}

pub(super) fn u8d53(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0x8D53); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D53 LDA $C0,X
    let t = m.w(x + 0xC0 & 0xFF);
    a = t; n = t;
    // 8D55 BNE $8D69
    if n & 0xFF != 0 { return u8d69(m, left - 7, a, x, y, n | f & !NZ); }
    // 8D57 DEC $03D0,X
    let i = x + 0x03D0; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 8D5A BNE $8D69
    if n & 0xFF != 0 { return u8d69(m, left - 16, a, x, y, n | f & !NZ); }
    // 8D5C LDA #$06
    let t = 0x06;
    a = t; n = t;
    // 8D5E STA $03D0,X
    m.set_w(x + 0x03D0, a);
    // 8D61 LDA $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    a = t; n = t;
    // 8D64 EOR #$02
    let t = 0x02;
    a ^= t; n = a;
    // 8D66 STA $03E4,X
    m.set_w(x + 0x03E4, a);
    return u8d69(m, left - 33, a, x, y, n | f & !NZ);
}

/// Armos_DrawAndCheckCollisions
pub(super) fn u8d69(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8D69); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D69 JSR $FA93
    m.push(0x8D); m.push(0x6B);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn u8d6c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8D6C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D6C LDY $98,X
    let t = m.w(x + 0x98 & 0xFF);
    y = t; n = t;
    // 8D6E CPY #$08
    let t = 0x08;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8D70 BNE $8D74
    if n & 0xFF != 0 { return u8d74(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8D72 LDA #$01
    let t = 0x01;
    a = t; n = t;
    return u8d74(m, left - 10, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8d74(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8D74); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D74 CLC
    c = 0;
    // 8D75 ADC $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8D78 JSR $77DF
    m.push(0x8D); m.push(0x7A);
    return to(m, left - 12, a, x, y, n | c << 16 | v, 0x77DF);
}

pub(super) fn u8d7b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8D7B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D7B LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // 8D7D BNE $8D8D
    if n & 0xFF != 0 { return u8d8d(m, left - 7, a, x, y, n | f & !NZ); }
    // 8D7F JSR $79D0
    m.push(0x8D); m.push(0x81);
    return to(m, left - 12, a, x, y, n | f & !NZ, 0x79D0);
}

pub(super) fn u8d82(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x8D82); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D82 LDA $0405,X
    let t = m.w(x + 0x0405); left -= (x + 0x05 >> 8) as i32;
    a = t; n = t;
    // 8D85 BEQ $8D8C
    if n & 0xFF == 0 { return u8d8c(m, left - 7, a, x, y, n | f & !NZ); }
    // 8D87 LDA #$5D
    let t = 0x5D;
    a = t; n = t;
    // 8D89 STA $034F,X
    m.set_w(x + 0x034F, a);
    return u8d8c(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn u8d8c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8D8C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D8C RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8D8C) }; return to(m, left - 6, a, x, y, f, t);
}

/// Armos_DrawAndCheckCollisions@CheckLinkCollision
pub(super) fn u8d8d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8D8D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D8D JMP $7AA7
    return to(m, left - 3, a, x, y, f, 0x7AA7);
}

/// PondFairy_Update
pub(super) fn u8d90(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8D90); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D90 JSR $B223
    m.push(0x8D); m.push(0x92);
    return ub223(m, left - 6, a, x, y, f);
}

pub(super) fn u8d93(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 36 { return out(m, left, a, x, y, f, 0x8D93); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8D93 LDA $AD
    let t = m.w(0xAD);
    a = t; n = t;
    // 8D95 BNE $8DB0
    if n & 0xFF != 0 { return u8db0(m, left - 6, a, x, y, n | f & !NZ); }
    // 8D97 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 8D99 CMP #$AD
    let t = 0xAD;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8D9B BNE $8DAF
    if n & 0xFF != 0 { return u8daf(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 8D9D LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 8D9F CMP #$70
    let t = 0x70;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8DA1 BCC $8DAF
    if c == 0 { return u8daf(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // 8DA3 CMP #$81
    let t = 0x81;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8DA5 BCS $8DAF
    if c != 0 { return u8daf(m, left - 24, a, x, y, n | c << 16 | f & V); }
    // 8DA7 INC $AD
    let i = 0xAD; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8DA9 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // 8DAB STA $AC
    m.set_w(0xAC, a);
    // 8DAD STA $63
    m.set_w(0x63, a);
    return u8daf(m, left - 36, a, x, y, n | c << 16 | f & V);
}

/// PondFairy_Update@Exit
pub(super) fn u8daf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8DAF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8DAF RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8DAF) }; return to(m, left - 6, a, x, y, f, t);
}

/// PondFairy_UpdateStates1To3
pub(super) fn u8db0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x8DB0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8DB0 CMP #$01
    let t = 0x01;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8DB2 BNE $8DBE
    if n & 0xFF != 0 { return u8dbe(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 8DB4 LDA $63
    let t = m.w(0x63);
    a = t; n = t;
    // 8DB6 BNE $8DCC
    if n & 0xFF != 0 { return u8dcc(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 8DB8 INC $AD
    let i = 0xAD; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8DBA LDA #$50
    let t = 0x50;
    a = t; n = t;
    // 8DBC STA $29
    m.set_w(0x29, a);
    return u8dbe(m, left - 19, a, x, y, n | c << 16 | f & V);
}

/// PondFairy_UpdateStates1To3@CheckState2
pub(super) fn u8dbe(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x8DBE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8DBE CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8DC0 BNE $8DE2
    if n & 0xFF != 0 { return u8de2(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 8DC2 LDA $29
    let t = m.w(0x29);
    a = t; n = t;
    // 8DC4 BNE $8DCC
    if n & 0xFF != 0 { return u8dcc(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 8DC6 INC $AD
    let i = 0xAD; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8DC8 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8DCA STA $AC
    m.set_w(0xAC, a);
    return u8dcc(m, left - 19, a, x, y, n | c << 16 | f & V);
}

/// PondFairy_UpdateStates1To3@DrawLinkAndHearts
pub(super) fn u8dcc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x8DCC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8DCC LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 8DCE STY $03F8
    m.set_w(0x3F8, y);
    // 8DD1 LDA $AC
    let t = m.w(0xAC);
    a = t; n = t;
    // 8DD3 PHA
    m.push(a);
    // 8DD4 STY $AC
    m.set_w(0xAC, y);
    // 8DD6 JSR $F213
    m.push(0x8D); m.push(0xD8);
    return bank7::uf213(m, left - 21, a, x, y, n | f & !NZ);
}

pub(super) fn u8dd9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8DD9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8DD9 PLA
    a = m.pull(); n = a;
    // 8DDA STA $AC
    m.set_w(0xAC, a);
    // 8DDC JSR $8DEA
    m.push(0x8D); m.push(0xDE);
    return u8dea(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn u8ddf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x8DDF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8DDF LDX $0340
    let t = m.w(0x340);
    x = t; n = t;
    return u8de2(m, left - 4, a, x, y, n | f & !NZ);
}

/// PondFairy_UpdateStates1To3@Exit
pub(super) fn u8de2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8DE2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8DE2 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8DE2) }; return to(m, left - 6, a, x, y, f, t);
}

/// PondFairy_MoveHearts
pub(super) fn u8dea(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x8DEA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8DEA LDX #$02
    let t = 0x02;
    x = t; n = t;
    return u8dec(m, left - 2, a, x, y, n | f & !NZ);
}

/// PondFairy_MoveHearts@LoopHeart
pub(super) fn u8dec(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0x8DEC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8DEC LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 8DEE BNE $8E1B
    if n & 0xFF != 0 { return u8e1b(m, left - 8, a, x, y, n | f & !NZ); }
    // 8DF0 CPX #$02
    let t = 0x02;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 8DF2 BEQ $8E05
    if n & 0xFF == 0 { return u8e05(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 8DF4 LDA $AE
    let t = m.w(0xAE);
    a = t; n = t;
    // 8DF6 BEQ $8DEC
    if n & 0xFF == 0 { return u8dec(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // 8DF8 TXA
    a = x; n = a;
    // 8DF9 SEC
    c = 1;
    // 8DFA SBC #$03
    let t = 0x03;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8DFC TAY
    y = a; n = y;
    // 8DFD LDA $0396
    let t = m.w(0x396);
    a = t; n = t;
    // 8E00 CMP $8DE3,Y
    let t = m.p(y + 0x10DE3); left -= (y + 0xE3 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8E03 BNE $8E3C
    if n & 0xFF != 0 { return u8e3c(m, left - 34, a, x, y, n | c << 16 | v); }
    return u8e05(m, left - 33, a, x, y, n | c << 16 | v);
}

/// PondFairy_MoveHearts@SetUpHeart
pub(super) fn u8e05(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 37 { return out(m, left, a, x, y, f, 0x8E05); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E05 INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8E07 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 8E09 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 8E0B LDA #$18
    let t = 0x18;
    a = t; n = t;
    // 8E0D STA $0394,X
    m.set_w(x + 0x0394, a);
    // 8E10 LDA $71
    let t = m.w(0x71);
    a = t; n = t;
    // 8E12 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 8E14 LDA $85
    let t = m.w(0x85);
    a = t; n = t;
    // 8E16 SEC
    c = 1;
    // 8E17 SBC #$1C
    let t = 0x1C;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8E19 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    return u8e1b(m, left - 37, a, x, y, n | c << 16 | v);
}

/// PondFairy_MoveHearts@MoveHeart
pub(super) fn u8e1b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8E1B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E1B LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8E1D STA $0B
    m.set_w(0x0B, a);
    // 8E1F LDA #$60
    let t = 0x60;
    a = t; n = t;
    // 8E21 JSR $B459
    m.push(0x8E); m.push(0x23);
    return ub459(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn u8e24(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8E24); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E24 LDA #$06
    let t = 0x06;
    a = t; n = t;
    // 8E26 TAY
    y = a; n = y;
    // 8E27 JSR $B3BD
    m.push(0x8E); m.push(0x29);
    return ub3bd(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn u8e2a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x8E2A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E2A STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 8E2C TXA
    a = x; n = a;
    // 8E2D PHA
    m.push(a);
    // 8E2E JSR $7986
    m.push(0x8E); m.push(0x30);
    return to(m, left - 15, a, x, y, n | f & !NZ, 0x7986);
}

pub(super) fn u8e31(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8E31); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E31 JSR $FA93
    m.push(0x8E); m.push(0x33);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn u8e34(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8E34); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E34 LDX $0340
    let t = m.w(0x340);
    x = t; n = t;
    // 8E37 JSR $77DF
    m.push(0x8E); m.push(0x39);
    return to(m, left - 10, a, x, y, n | f & !NZ, 0x77DF);
}

pub(super) fn u8e3a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8E3A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E3A PLA
    a = m.pull(); n = a;
    // 8E3B TAX
    x = a; n = x;
    return u8e3c(m, left - 6, a, x, y, n | f & !NZ);
}

/// PondFairy_MoveHearts@NextLoopHeart
pub(super) fn u8e3c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8E3C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E3C INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 8E3D CPX #$0A
    let t = 0x0A;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 8E3F BNE $8DEC
    if n & 0xFF != 0 { return u8dec(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 8E41 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | c << 16 | f & V, 0x8E41) }; return to(m, left - 12, a, x, y, n | c << 16 | f & V, t);
}

/// Rock_Update
pub(super) fn u8e44(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x8E44); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E44 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 8E46 BNE $8E92
    if n & 0xFF != 0 { return u8e92(m, left - 7, a, x, y, n | f & !NZ); }
    // 8E48 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 8E4B CMP #$65
    let t = 0x65;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8E4D BEQ $8E54
    if n & 0xFF == 0 { return u8e54(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 8E4F LDA $0665
    let t = m.w(0x665);
    a = t; n = t;
    // 8E52 BEQ $8E91
    if n & 0xFF == 0 { return u8e91(m, left - 21, a, x, y, n | c << 16 | f & V); }
    return u8e54(m, left - 20, a, x, y, n | c << 16 | f & V);
}

/// Rock_Update@CheckQuest
pub(super) fn u8e54(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8E54); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E54 JSR $8F5A
    m.push(0x8E); m.push(0x56);
    return u8f5a(m, left - 6, a, x, y, f);
}

pub(super) fn u8e57(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 36 { return out(m, left, a, x, y, f, 0x8E57); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E57 BCS $8E91
    if c != 0 { return u8e91(m, left - 3, a, x, y, f); }
    // 8E59 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 8E5B CMP $70,X
    let t = m.w(x + 0x70 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8E5D BNE $8E91
    if n & 0xFF != 0 { return u8e91(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 8E5F LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 8E61 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 8E63 CLC
    c = 0;
    // 8E64 ADC #$03
    let t = 0x03;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8E66 SEC
    c = 1;
    // 8E67 SBC $84,X
    let t = m.w(x + 0x84 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8E69 BPL $8E71
    if n & N == 0 { return u8e71(m, left - 29, a, x, y, n | c << 16 | v); }
    // 8E6B INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 8E6C EOR #$FF
    let t = 0xFF;
    a ^= t; n = a;
    // 8E6E CLC
    c = 0;
    // 8E6F ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return u8e71(m, left - 36, a, x, y, n | c << 16 | v);
}

/// Rock_Update@CheckDistance
pub(super) fn u8e71(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 50 { return out(m, left, a, x, y, f, 0x8E71); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E71 CMP #$11
    let t = 0x11;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8E73 BCS $8E91
    if c != 0 { return u8e91(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 8E75 LDA $03F8
    let t = m.w(0x3F8);
    a = t; n = t;
    // 8E78 AND #$0C
    let t = 0x0C;
    a &= t; n = a;
    // 8E7A BEQ $8E91
    if n & 0xFF == 0 { return u8e91(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 8E7C CMP $8E42,Y
    let t = m.p(y + 0x10E42); left -= (y + 0x42 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8E7F BNE $8E91
    if n & 0xFF != 0 { return u8e91(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // 8E81 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 8E83 INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8E85 LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    // 8E87 STA $0412,X
    m.set_w(x + 0x0412, a);
    // 8E8A INC $F7
    let i = 0xF7; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8E8C LDA #$26
    let t = 0x26;
    a = t; n = t;
    // 8E8E JSR $E862
    m.push(0x8E); m.push(0x90);
    return bank7::ue862(m, left - 49, a, x, y, n | c << 16 | f & V);
}

/// Rock_Update@Exit
pub(super) fn u8e91(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8E91); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E91 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8E91) }; return to(m, left - 6, a, x, y, f, t);
}

/// Rock_Update@State1
pub(super) fn u8e92(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8E92); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E92 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 8E94 STA $0F
    m.set_w(0x0F, a);
    // 8E96 JSR $F08D
    m.push(0x8E); m.push(0x98);
    return bank7::uf08d(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn u8e99(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8E99); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E99 JSR $FA93
    m.push(0x8E); m.push(0x9B);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn u8e9c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8E9C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8E9C DEC $01
    let i = 0x01; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 8E9E JSR $77DF
    m.push(0x8E); m.push(0xA0);
    return to(m, left - 11, a, x, y, n | f & !NZ, 0x77DF);
}

pub(super) fn u8ea1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x8EA1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8EA1 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 8EA4 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8EA6 BEQ $8EAC
    if n & 0xFF == 0 { return u8eac(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 8EA8 CMP #$F0
    let t = 0xF0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8EAA BNE $8E91
    if n & 0xFF != 0 { return u8e91(m, left - 13, a, x, y, n | c << 16 | f & V); }
    return u8eac(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8eac(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x8EAC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8EAC LDA $EB
    let t = m.w(0xEB);
    a = t; n = t;
    // 8EAE PHA
    m.push(a);
    // 8EAF LDA $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    a = t; n = t;
    // 8EB2 STA $EB
    m.set_w(0xEB, a);
    // 8EB4 JSR $E6C6
    m.push(0x8E); m.push(0xB6);
    return bank7::ue6c6(m, left - 19, a, x, y, n | f & !NZ);
}

pub(super) fn u8eb7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x8EB7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8EB7 PLA
    a = m.pull(); n = a;
    // 8EB8 STA $EB
    m.set_w(0xEB, a);
    // 8EBA LDA #$C8
    let t = 0xC8;
    a = t; n = t;
    // 8EBC LDY $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    y = t; n = t;
    // 8EBF CPY #$62
    let t = 0x62;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8EC1 BEQ $8ECB
    if n & 0xFF == 0 { return u8ecb(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // 8EC3 LDA #$BC
    let t = 0xBC;
    a = t; n = t;
    // 8EC5 CPY #$65
    let t = 0x65;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8EC7 BEQ $8ECB
    if n & 0xFF == 0 { return u8ecb(m, left - 24, a, x, y, n | c << 16 | f & V); }
    // 8EC9 LDA #$C0
    let t = 0xC0;
    a = t; n = t;
    return u8ecb(m, left - 25, a, x, y, n | c << 16 | f & V);
}

/// Rock_Update@ReplaceTiles
pub(super) fn u8ecb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8ECB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8ECB INC $F7
    let i = 0xF7; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8ECD JSR $E862
    m.push(0x8E); m.push(0xCF);
    return bank7::ue862(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn u8ed0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x8ED0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8ED0 LDA #$70
    let t = 0x70;
    a = t; n = t;
    // 8ED2 STA $00
    m.set_w(0x00, a);
    // 8ED4 LDY $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    y = t; n = t;
    // 8ED7 JSR $718C
    m.push(0x8E); m.push(0xD9);
    return to(m, left - 15, a, x, y, n | f & !NZ, 0x718C);
}

pub(super) fn u8eda(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8EDA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8EDA STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 8EDC STY $84,X
    m.set_w(x + 0x84 & 0xFF, y);
    // 8EDE LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    return u8ee0(m, left - 11, a, x, y, n | f & !NZ);
}

/// Secret_RevealTileObj
pub(super) fn u8ee0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8EE0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8EE0 INC $F7
    let i = 0xF7; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8EE2 JSR $E862
    m.push(0x8E); m.push(0xE4);
    return bank7::ue862(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn u8ee5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8EE5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8EE5 JSR $B15F
    m.push(0x8E); m.push(0xE7);
    return ub15f(m, left - 6, a, x, y, f);
}

pub(super) fn u8ee8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8EE8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8EE8 JMP $9081
    return u9081(m, left - 3, a, x, y, f);
}

/// RockWall_Update
pub(super) fn u8eeb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8EEB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8EEB JSR $8F5A
    m.push(0x8E); m.push(0xED);
    return u8f5a(m, left - 6, a, x, y, f);
}

pub(super) fn u8eee(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x8EEE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8EEE BCS $8F0D
    if c != 0 { return u8f0d(m, left - 4, a, x, y, f); }
    // 8EF0 LDY #$10
    let t = 0x10;
    y = t; n = t;
    // 8EF2 LDA $00AC,Y
    let t = m.w(y + 0x00AC); left -= (y + 0xAC >> 8) as i32;
    a = t; n = t;
    // 8EF5 CMP #$13
    let t = 0x13;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8EF7 BEQ $8F01
    if n & 0xFF == 0 { return u8f01(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // 8EF9 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 8EFA LDA $00AC,Y
    let t = m.w(y + 0x00AC); left -= (y + 0xAC >> 8) as i32;
    a = t; n = t;
    // 8EFD CMP #$13
    let t = 0x13;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8EFF BNE $8F0D
    if n & 0xFF != 0 { return u8f0d(m, left - 23, a, x, y, n | c << 16 | f & V); }
    return u8f01(m, left - 22, a, x, y, n | c << 16 | f & V);
}

/// RockWall_Update@FoundBomb
pub(super) fn u8f01(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8F01); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F01 STY $00
    m.set_w(0x00, y);
    // 8F03 JSR $8F3F
    m.push(0x8F); m.push(0x05);
    return u8f3f(m, left - 9, a, x, y, f);
}

pub(super) fn u8f06(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8F06); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F06 BEQ $8F0D
    if n & 0xFF == 0 { return u8f0d(m, left - 3, a, x, y, f); }
    // 8F08 LDA #$24
    let t = 0x24;
    a = t; n = t;
    // 8F0A JSR $8F34
    m.push(0x8F); m.push(0x0C);
    return u8f34(m, left - 10, a, x, y, n | f & !NZ);
}

/// RockWall_Update@Exit
pub(super) fn u8f0d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8F0D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F0D RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8F0D) }; return to(m, left - 6, a, x, y, f, t);
}

/// Tree_Update
pub(super) fn u8f0e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8F0E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F0E JSR $8F5A
    m.push(0x8F); m.push(0x10);
    return u8f5a(m, left - 6, a, x, y, f);
}

pub(super) fn u8f11(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x8F11); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F11 BCS $8F3E
    if c != 0 { return u8f3e(m, left - 3, a, x, y, f); }
    // 8F13 LDY #$10
    let t = 0x10;
    y = t; n = t;
    // 8F15 LDA $00AC,Y
    let t = m.w(y + 0x00AC); left -= (y + 0xAC >> 8) as i32;
    a = t; n = t;
    // 8F18 CMP #$22
    let t = 0x22;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8F1A BEQ $8F24
    if n & 0xFF == 0 { return u8f24(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 8F1C INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 8F1D LDA $00AC,Y
    let t = m.w(y + 0x00AC); left -= (y + 0xAC >> 8) as i32;
    a = t; n = t;
    // 8F20 CMP #$22
    let t = 0x22;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8F22 BNE $8F3E
    if n & 0xFF != 0 { return u8f3e(m, left - 23, a, x, y, n | c << 16 | f & V); }
    return u8f24(m, left - 22, a, x, y, n | c << 16 | f & V);
}

/// Tree_Update@FoundFire
pub(super) fn u8f24(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x8F24); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F24 STY $00
    m.set_w(0x00, y);
    // 8F26 LDA $0028,Y
    let t = m.w(y + 0x0028); left -= (y + 0x28 >> 8) as i32;
    a = t; n = t;
    // 8F29 CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8F2B BCS $8F3E
    if c != 0 { return u8f3e(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 8F2D JSR $8F3F
    m.push(0x8F); m.push(0x2F);
    return u8f3f(m, left - 17, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8f30(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x8F30); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F30 BEQ $8F3E
    if n & 0xFF == 0 { return u8f3e(m, left - 3, a, x, y, f); }
    return u8f32(m, left - 2, a, x, y, f);
}

/// Secret_RevealAndFlagStairsObj
pub(super) fn u8f32(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x8F32); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F32 LDA #$70
    let t = 0x70;
    a = t; n = t;
    return u8f34(m, left - 2, a, x, y, n | f & !NZ);
}

/// Secret_RevealAndFlagTileObj
pub(super) fn u8f34(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8F34); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F34 JSR $8EE0
    m.push(0x8F); m.push(0x36);
    return u8ee0(m, left - 6, a, x, y, f);
}

pub(super) fn u8f37(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8F37); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F37 JSR $E6CE
    m.push(0x8F); m.push(0x39);
    return bank7::ue6ce(m, left - 6, a, x, y, f);
}

pub(super) fn u8f3a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8F3A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F3A ORA #$80
    let t = 0x80;
    a |= t; n = a;
    // 8F3C STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 2, a, x, y, n | f & !NZ, 0x8F3C) }
    return u8f3e(m, left - 8, a, x, y, n | f & !NZ);
}

/// Secret_RevealAndFlag_Return
pub(super) fn u8f3e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8F3E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F3E RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8F3E) }; return to(m, left - 6, a, x, y, f, t);
}

/// Collision_CheckTileObjWeapon
pub(super) fn u8f3f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0x8F3F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F3F LDA $0070,Y
    let t = m.w(y + 0x0070); left -= (y + 0x70 >> 8) as i32;
    a = t; n = t;
    // 8F42 CLC
    c = 0;
    // 8F43 ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8F45 STA $04
    m.set_w(0x04, a);
    // 8F47 LDA $0084,Y
    let t = m.w(y + 0x0084); left -= (y + 0x84 >> 8) as i32;
    a = t; n = t;
    // 8F4A CLC
    c = 0;
    // 8F4B ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8F4D STA $05
    m.set_w(0x05, a);
    // 8F4F JSR $7A2D
    m.push(0x8F); m.push(0x51);
    return to(m, left - 28, a, x, y, n | c << 16 | v, 0x7A2D);
}

pub(super) fn u8f52(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x8F52); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F52 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 8F54 JMP $7DFB
    return to(m, left - 5, a, x, y, n | f & !NZ, 0x7DFB);
}

/// Secret_IsForOtherQuest
pub(super) fn u8f5a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 43 { return out(m, left, a, x, y, f, 0x8F5A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F5A LDA $04CD
    let t = m.w(0x4CD);
    a = t; n = t;
    // 8F5D LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 8F5E LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 8F5F LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 8F60 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 8F61 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 8F62 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 8F63 BEQ $8F72
    if n & 0xFF == 0 { return u8f72(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // 8F65 TAY
    y = a; n = y;
    // 8F66 LDA $8F57,Y
    let t = m.p(y + 0x10F57); left -= (y + 0x57 >> 8) as i32;
    a = t; n = t;
    // 8F69 LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // 8F6B CMP $062D,Y
    let t = m.w(y + 0x062D); left -= (y + 0x2D >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8F6E BEQ $8F72
    if n & 0xFF == 0 { return u8f72(m, left - 34, a, x, y, n | c << 16 | f & V); }
    // 8F70 SEC
    c = 1;
    // 8F71 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 35, a, x, y, n | c << 16 | f & V, 0x8F71) }; return to(m, left - 41, a, x, y, n | c << 16 | f & V, t);
}

/// Secret_IsForOtherQuest@ReturnFalse
pub(super) fn u8f72(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x8F72); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F72 CLC
    c = 0;
    // 8F73 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 2, a, x, y, f & !C | c << 16, 0x8F73) }; return to(m, left - 8, a, x, y, f & !C | c << 16, t);
}

/// Dock_Update
pub(super) fn u8f76(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x8F76); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F76 LDA $0660
    let t = m.w(0x660);
    a = t; n = t;
    // 8F79 BEQ $8FAF
    if n & 0xFF == 0 { return u8faf(m, left - 7, a, x, y, n | f & !NZ); }
    // 8F7B LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 8F7D BNE $8FB0
    if n & 0xFF != 0 { return u8fb0(m, left - 13, a, x, y, n | f & !NZ); }
    // 8F7F LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 8F81 LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // 8F83 CPY #$55
    let t = 0x55;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 8F85 BEQ $8F89
    if n & 0xFF == 0 { return u8f89(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // 8F87 LDA #$60
    let t = 0x60;
    a = t; n = t;
    return u8f89(m, left - 23, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8f89(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x8F89); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F89 CMP $70
    let t = m.w(0x70);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8F8B BNE $8FAF
    if n & 0xFF != 0 { return u8faf(m, left - 6, a, x, y, n | c << 16 | f & V); }
    // 8F8D STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 8F8F LDY #$01
    let t = 0x01;
    y = t; n = t;
    // 8F91 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 8F93 CMP #$3D
    let t = 0x3D;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8F95 BEQ $8F9C
    if n & 0xFF == 0 { return u8f9c(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // 8F97 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 8F98 CMP #$7D
    let t = 0x7D;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8F9A BNE $8FAF
    if n & 0xFF != 0 { return u8faf(m, left - 25, a, x, y, n | c << 16 | f & V); }
    return u8f9c(m, left - 24, a, x, y, n | c << 16 | f & V);
}

/// Dock_Update@SetState
pub(super) fn u8f9c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x8F9C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8F9C STY $AC,X
    m.set_w(x + 0xAC & 0xFF, y);
    // 8F9E CLC
    c = 0;
    // 8F9F ADC #$06
    let t = 0x06;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 8FA1 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 8FA3 JSR $9081
    m.push(0x8F); m.push(0xA5);
    return u9081(m, left - 18, a, x, y, n | c << 16 | v);
}

pub(super) fn u8fa6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x8FA6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8FA6 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // 8FA8 STA $AC
    m.set_w(0xAC, a);
    // 8FAA LDA $8F73,Y
    let t = m.p(y + 0x10F73); left -= (y + 0x73 >> 8) as i32;
    a = t; n = t;
    // 8FAD STA $98
    m.set_w(0x98, a);
    return u8faf(m, left - 12, a, x, y, n | f & !NZ);
}

/// Dock_Update@Exit
pub(super) fn u8faf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8FAF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8FAF RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x8FAF) }; return to(m, left - 6, a, x, y, f, t);
}

/// Dock_Update@HandleOtherStates
pub(super) fn u8fb0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 37 { return out(m, left, a, x, y, f, 0x8FB0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8FB0 LDY $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    y = t; n = t;
    // 8FB2 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 8FB3 BEQ $8FC9
    if n & 0xFF == 0 { return u8fc9(m, left - 9, a, x, y, n | f & !NZ); }
    // 8FB5 DEC $84,X
    let i = x + 0x84 & 0xFF; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 8FB7 DEC $84
    let i = 0x84; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 8FB9 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 8FBB CMP #$3D
    let t = 0x3D;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8FBD BNE $8FDE
    if n & 0xFF != 0 { return u8fde(m, left - 27, a, x, y, n | c << 16 | f & V); }
    // 8FBF TXA
    a = x; n = a;
    // 8FC0 PHA
    m.push(a);
    // 8FC1 JSR $F182
    m.push(0x8F); m.push(0xC3);
    return bank7::uf182(m, left - 37, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u8fc4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8FC4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8FC4 PLA
    a = m.pull(); n = a;
    // 8FC5 TAX
    x = a; n = x;
    // 8FC6 JMP $8FD8
    return u8fd8(m, left - 9, a, x, y, n | f & !NZ);
}

/// Dock_Update@State1
pub(super) fn u8fc9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x8FC9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8FC9 INC $84,X
    let i = x + 0x84 & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8FCB INC $84
    let i = 0x84; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 8FCD LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 8FCF CMP #$7F
    let t = 0x7F;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 8FD1 BNE $8FDE
    if n & 0xFF != 0 { return u8fde(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // 8FD3 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 8FD5 STA $0394
    m.set_w(0x394, a);
    return u8fd8(m, left - 24, a, x, y, n | c << 16 | f & V);
}

/// Dock_Update@ResetLinkAndRaftStateAndDraw
pub(super) fn u8fd8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x8FD8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8FD8 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8FDA STA $AC
    m.set_w(0xAC, a);
    // 8FDC STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    return u8fde(m, left - 9, a, x, y, n | f & !NZ);
}

/// Dock_Update@Draw
pub(super) fn u8fde(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x8FDE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8FDE TXA
    a = x; n = a;
    // 8FDF PHA
    m.push(a);
    // 8FE0 JSR $F213
    m.push(0x8F); m.push(0xE2);
    return bank7::uf213(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn u8fe3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8FE3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8FE3 PLA
    a = m.pull(); n = a;
    // 8FE4 TAX
    x = a; n = x;
    // 8FE5 JSR $FA4F
    m.push(0x8F); m.push(0xE7);
    return bank7::ufa4f(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u8fe8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x8FE8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8FE8 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 8FEA LDY #$09
    let t = 0x09;
    y = t; n = t;
    // 8FEC JMP $790C
    return to(m, left - 7, a, x, y, n | f & !NZ, 0x790C);
}

/// Ghini_UpdateFlying
pub(super) fn u8fef(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x8FEF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8FEF LDA $066C
    let t = m.w(0x66C);
    a = t; n = t;
    // 8FF2 BNE $8FFA
    if n & 0xFF != 0 { return u8ffa(m, left - 7, a, x, y, n | f & !NZ); }
    // 8FF4 JSR $9005
    m.push(0x8F); m.push(0xF6);
    return u9005(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u8ff7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8FF7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8FF7 JSR $B288
    m.push(0x8F); m.push(0xF9);
    return ub288(m, left - 6, a, x, y, f);
}

pub(super) fn u8ffa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x8FFA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8FFA JSR $FA93
    m.push(0x8F); m.push(0xFC);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn u8ffd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x8FFD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 8FFD LDA $0437,X
    let t = m.w(x + 0x0437); left -= (x + 0x37 >> 8) as i32;
    a = t; n = t;
    // 9000 AND #$01
    let t = 0x01;
    a &= t; n = a;
    // 9002 JMP $8C8D
    return u8c8d(m, left - 9, a, x, y, n | f & !NZ);
}

/// Ghini_ControlFlight
pub(super) fn u9005(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x9005); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9005 LDA $0444,X
    let t = m.w(x + 0x0444); left -= (x + 0x44 >> 8) as i32;
    a = t; n = t;
    // 9008 JSR $E5E2
    m.push(0x90); m.push(0x0A);
    return bank7::ue5e2(m, left - 10, a, x, y, n | f & !NZ);
}

/// Ghini_DecideFlightState
pub(super) fn u9017(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x9017); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9017 LDY #$02
    let t = 0x02;
    y = t; n = t;
    // 9019 LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // 901B CMP #$A0
    let t = 0xA0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 901D BCS $9025
    if c != 0 { return u9025(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 901F INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 9020 CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9022 BCS $9025
    if c != 0 { return u9025(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // 9024 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return u9025(m, left - 18, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9025(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x9025); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9025 JMP $9077
    return u9077(m, left - 3, a, x, y, f);
}

/// Peahat_Update
pub(super) fn u9028(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x9028); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9028 LDA $C0,X
    let t = m.w(x + 0xC0 & 0xFF);
    a = t; n = t;
    // 902A BEQ $9032
    if n & 0xFF == 0 { return u9032(m, left - 7, a, x, y, n | f & !NZ); }
    // 902C JSR $EEB8
    m.push(0x90); m.push(0x2E);
    return bank7::ueeb8(m, left - 12, a, x, y, n | f & !NZ);
}

/// Peahat_Update@GoDrawAndCheckCollisions
pub(super) fn u902f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x902F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 902F JMP $903F
    return u903f(m, left - 3, a, x, y, f);
}

pub(super) fn u9032(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x9032); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9032 LDA $066C
    let t = m.w(0x66C);
    a = t; n = t;
    // 9035 ORA $3D,X
    let t = m.w(x + 0x3D & 0xFF);
    a |= t; n = a;
    // 9037 BNE $902F
    if n & 0xFF != 0 { return u902f(m, left - 11, a, x, y, n | f & !NZ); }
    // 9039 JSR $9057
    m.push(0x90); m.push(0x3B);
    return u9057(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn u903c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x903C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 903C JSR $B288
    m.push(0x90); m.push(0x3E);
    return ub288(m, left - 6, a, x, y, f);
}

/// Peahat_Update@DrawAndCheckCollisions
pub(super) fn u903f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x903F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 903F JSR $FA93
    m.push(0x90); m.push(0x41);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn u9042(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x9042); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9042 LDA $0437,X
    let t = m.w(x + 0x0437); left -= (x + 0x37 >> 8) as i32;
    a = t; n = t;
    // 9045 AND #$01
    let t = 0x01;
    a &= t; n = a;
    // 9047 JSR $77DB
    m.push(0x90); m.push(0x49);
    return to(m, left - 12, a, x, y, n | f & !NZ, 0x77DB);
}

pub(super) fn u904a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x904A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 904A LDA $0444,X
    let t = m.w(x + 0x0444); left -= (x + 0x44 >> 8) as i32;
    a = t; n = t;
    // 904D CMP #$05
    let t = 0x05;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 904F BEQ $9054
    if n & 0xFF == 0 { return u9054(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 9051 JMP $7AA7
    return to(m, left - 11, a, x, y, n | c << 16 | f & V, 0x7AA7);
}

pub(super) fn u9054(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x9054); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9054 JMP $79D0
    return to(m, left - 3, a, x, y, f, 0x79D0);
}

/// Peahat_ControlFlight
pub(super) fn u9057(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x9057); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9057 LDA $0444,X
    let t = m.w(x + 0x0444); left -= (x + 0x44 >> 8) as i32;
    a = t; n = t;
    // 905A JSR $E5E2
    m.push(0x90); m.push(0x5C);
    return bank7::ue5e2(m, left - 10, a, x, y, n | f & !NZ);
}

/// Peahat_DecideFlightState
pub(super) fn u9069(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x9069); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9069 LDY #$02
    let t = 0x02;
    y = t; n = t;
    // 906B LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // 906D CMP #$B0
    let t = 0xB0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 906F BCS $9077
    if c != 0 { return u9077(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 9071 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 9072 CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9074 BCS $9077
    if c != 0 { return u9077(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // 9076 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return u9077(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Flyer_SetFlyingStateAnd6Turns
pub(super) fn u9077(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x9077); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9077 TYA
    a = y; n = a;
    // 9078 STA $0444,X
    m.set_w(x + 0x0444, a);
    // 907B LDA #$06
    let t = 0x06;
    a = t; n = t;
    // 907D STA $042C,X
    m.set_w(x + 0x042C, a);
    // 9080 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 14, a, x, y, n | f & !NZ, 0x9080) }; return to(m, left - 20, a, x, y, n | f & !NZ, t);
}

/// Sfx_PlaySecretFoundTune
pub(super) fn u9081(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x9081); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9081 LDA #$04
    let t = 0x04;
    a = t; n = t;
    // 9083 STA $0602
    m.set_w(0x602, a);
    // 9086 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | f & !NZ, 0x9086) }; return to(m, left - 12, a, x, y, n | f & !NZ, t);
}

/// Wallmaster_Update
pub(super) fn u90e4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x90E4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 90E4 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 90E6 BEQ $90EB
    if n & 0xFF == 0 { return u90eb(m, left - 7, a, x, y, n | f & !NZ); }
    // 90E8 JMP $917D
    return u917d(m, left - 9, a, x, y, n | f & !NZ);
}

pub(super) fn u90eb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x90EB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 90EB LDA $29
    let t = m.w(0x29);
    a = t; n = t;
    // 90ED BNE $90F5
    if n & 0xFF != 0 { return u90f5(m, left - 6, a, x, y, n | f & !NZ); }
    // 90EF LDA $AC
    let t = m.w(0xAC);
    a = t; n = t;
    // 90F1 CMP #$40
    let t = 0x40;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 90F3 BNE $90F6
    if n & 0xFF != 0 { return u90f6(m, left - 13, a, x, y, n | c << 16 | f & V); }
    return u90f5(m, left - 12, a, x, y, n | c << 16 | f & V);
}

/// Wallmaster_Update@Exit
pub(super) fn u90f5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x90F5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 90F5 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x90F5) }; return to(m, left - 6, a, x, y, f, t);
}

/// Wallmaster_Update@CheckLinkAtWall
pub(super) fn u90f6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x90F6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 90F6 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 90F8 CMP #$29
    let t = 0x29;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 90FA BCC $9100
    if c == 0 { return u9100(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 90FC CMP #$C8
    let t = 0xC8;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 90FE BCC $910A
    if c == 0 { return u910a(m, left - 12, a, x, y, n | c << 16 | f & V); }
    return u9100(m, left - 11, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9100(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x9100); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9100 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 9102 CMP #$6D
    let t = 0x6D;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9104 BCC $90F5
    if c == 0 { return u90f5(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 9106 CMP #$B5
    let t = 0xB5;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9108 BCS $90F5
    if c != 0 { return u90f5(m, left - 13, a, x, y, n | c << 16 | f & V); }
    return u910a(m, left - 11, a, x, y, n | c << 16 | f & V);
}

/// Wallmaster_Update@CheckLeftAndRight
pub(super) fn u910a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x910A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 910A LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 910C CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 910E BEQ $9114
    if n & 0xFF == 0 { return u9114(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 9110 CMP #$D0
    let t = 0xD0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9112 BNE $9131
    if n & 0xFF != 0 { return u9131(m, left - 12, a, x, y, n | c << 16 | f & V); }
    return u9114(m, left - 11, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9114(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x9114); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9114 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 9116 STA $00
    m.set_w(0x00, a);
    // 9118 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 911A STA $01
    m.set_w(0x01, a);
    // 911C LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 911E STA $02
    m.set_w(0x02, a);
    // 9120 LDY #$20
    let t = 0x20;
    y = t; n = t;
    // 9122 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9124 JSR $9262
    m.push(0x91); m.push(0x26);
    return u9262(m, left - 27, a, x, y, n | f & !NZ);
}

pub(super) fn u9127(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x9127); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9127 LDA $04
    let t = m.w(0x04);
    a = t; n = t;
    // 9129 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 912B LDA $90E0,Y
    let t = m.p(y + 0x110E0); left -= (y + 0xE0 >> 8) as i32;
    a = t; n = t;
    // 912E JMP $9155
    return u9155(m, left - 14, a, x, y, n | f & !NZ);
}

/// Wallmaster_Update@CheckTopAndBottom
pub(super) fn u9131(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x9131); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9131 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 9133 CMP #$5D
    let t = 0x5D;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9135 BEQ $913B
    if n & 0xFF == 0 { return u913b(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // 9137 CMP #$BD
    let t = 0xBD;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9139 BNE $90F5
    if n & 0xFF != 0 { return u90f5(m, left - 13, a, x, y, n | c << 16 | f & V); }
    return u913b(m, left - 11, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u913b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x913B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 913B LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 913D STA $00
    m.set_w(0x00, a);
    // 913F LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 9141 STA $01
    m.set_w(0x01, a);
    // 9143 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 9145 STA $02
    m.set_w(0x02, a);
    // 9147 LDY #$5D
    let t = 0x5D;
    y = t; n = t;
    // 9149 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 914B JSR $9262
    m.push(0x91); m.push(0x4D);
    return u9262(m, left - 27, a, x, y, n | f & !NZ);
}

pub(super) fn u914e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x914E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 914E LDA $90E2,Y
    let t = m.p(y + 0x110E2); left -= (y + 0xE2 >> 8) as i32;
    a = t; n = t;
    // 9151 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 9153 LDA $04
    let t = m.w(0x04);
    a = t; n = t;
    return u9155(m, left - 11, a, x, y, n | f & !NZ);
}

/// Wallmaster_Update@SetUpToEmerge
pub(super) fn u9155(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 68 { return out(m, left, a, x, y, f, 0x9155); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9155 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 9157 LDY $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    y = t; n = t;
    // 915A LDA $90A0,Y
    let t = m.p(y + 0x110A0); left -= (y + 0xA0 >> 8) as i32;
    a = t; n = t;
    // 915D AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 915F STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 9161 LDA #$60
    let t = 0x60;
    a = t; n = t;
    // 9163 STA $29
    m.set_w(0x29, a);
    // 9165 LDA #$18
    let t = 0x18;
    a = t; n = t;
    // 9167 STA $03BC,X
    m.set_w(x + 0x03BC, a);
    // 916A LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 916C STA $03D0,X
    m.set_w(x + 0x03D0, a);
    // 916F LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9171 STA $0394,X
    m.set_w(x + 0x0394, a);
    // 9174 STA $041F,X
    m.set_w(x + 0x041F, a);
    // 9177 STA $03E4,X
    m.set_w(x + 0x03E4, a);
    // 917A INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 917C RTS
    let Some(t) = m.pull_return() else { return out(m, left - 60, a, x, y, n | f & !NZ, 0x917C) }; return to(m, left - 66, a, x, y, n | f & !NZ, t);
}

/// Wallmaster_State1Trip
pub(super) fn u917d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x917D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 917D LDA $C0,X
    let t = m.w(x + 0xC0 & 0xFF);
    a = t; n = t;
    // 917F BEQ $9187
    if n & 0xFF == 0 { return u9187(m, left - 7, a, x, y, n | f & !NZ); }
    // 9181 JSR $EEB8
    m.push(0x91); m.push(0x83);
    return bank7::ueeb8(m, left - 12, a, x, y, n | f & !NZ);
}

/// Wallmaster_State1Trip@GoCheckCaptureAndDraw
pub(super) fn u9184(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x9184); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9184 JMP $91D3
    return u91d3(m, left - 3, a, x, y, f);
}

/// Wallmaster_State1Trip@CheckStunned
pub(super) fn u9187(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x9187); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9187 LDA $066C
    let t = m.w(0x66C);
    a = t; n = t;
    // 918A ORA $3D,X
    let t = m.w(x + 0x3D & 0xFF);
    a |= t; n = a;
    // 918C BNE $9184
    if n & 0xFF != 0 { return u9184(m, left - 11, a, x, y, n | f & !NZ); }
    // 918E LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 9190 STA $0F
    m.set_w(0x0F, a);
    // 9192 JSR $F08D
    m.push(0x91); m.push(0x94);
    return bank7::uf08d(m, left - 23, a, x, y, n | f & !NZ);
}

pub(super) fn u9195(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x9195); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9195 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 9198 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 919A BEQ $91A0
    if n & 0xFF == 0 { return u91a0(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 919C CMP #$F0
    let t = 0xF0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 919E BNE $91D3
    if n & 0xFF != 0 { return u91d3(m, left - 13, a, x, y, n | c << 16 | f & V); }
    return u91a0(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u91a0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 59 { return out(m, left, a, x, y, f, 0x91A0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 91A0 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 91A2 STA $0394,X
    m.set_w(x + 0x0394, a);
    // 91A5 INC $0412,X
    let i = x + 0x0412; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 91A8 LDY $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    y = t; n = t;
    // 91AB LDA $90A0,Y
    let t = m.p(y + 0x110A0); left -= (y + 0xA0 >> 8) as i32;
    a = t; n = t;
    // 91AE AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 91B0 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 91B2 INC $041F,X
    let i = x + 0x041F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 91B5 LDA $041F,X
    let t = m.w(x + 0x041F); left -= (x + 0x1F >> 8) as i32;
    a = t; n = t;
    // 91B8 CMP #$07
    let t = 0x07;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 91BA BCC $91D3
    if c == 0 { return u91d3(m, left - 44, a, x, y, n | c << 16 | f & V); }
    // 91BC LDA $042C,X
    let t = m.w(x + 0x042C); left -= (x + 0x2C >> 8) as i32;
    a = t; n = t;
    // 91BF BEQ $91D0
    if n & 0xFF == 0 { return u91d0(m, left - 50, a, x, y, n | c << 16 | f & V); }
    // 91C1 JSR $828A
    m.push(0x91); m.push(0xC3);
    return u828a(m, left - 55, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u91c4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x91C4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 91C4 LDA #$03
    let t = 0x03;
    a = t; n = t;
    // 91C6 STA $12
    m.set_w(0x12, a);
    // 91C8 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 91CA STA $AC
    m.set_w(0xAC, a);
    // 91CC STA $11
    m.set_w(0x11, a);
    // 91CE STA $13
    m.set_w(0x13, a);
    return u91d0(m, left - 16, a, x, y, n | f & !NZ);
}

/// Wallmaster_State1Trip@SetState
pub(super) fn u91d0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x91D0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 91D0 STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // 91D2 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, f, 0x91D2) }; return to(m, left - 10, a, x, y, f, t);
}

/// Wallmaster_State1Trip@CheckCaptureAndDraw
pub(super) fn u91d3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x91D3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 91D3 LDA $042C,X
    let t = m.w(x + 0x042C); left -= (x + 0x2C >> 8) as i32;
    a = t; n = t;
    // 91D6 BNE $921D
    if n & 0xFF != 0 { return u921d(m, left - 8, a, x, y, n | f & !NZ); }
    // 91D8 JSR $79D0
    m.push(0x91); m.push(0xDA);
    return to(m, left - 12, a, x, y, n | f & !NZ, 0x79D0);
}

pub(super) fn u91db(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x91DB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 91DB LDA $042C,X
    let t = m.w(x + 0x042C); left -= (x + 0x2C >> 8) as i32;
    a = t; n = t;
    // 91DE BEQ $91E8
    if n & 0xFF == 0 { return u91e8(m, left - 7, a, x, y, n | f & !NZ); }
    // 91E0 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // 91E2 STA $AC
    m.set_w(0xAC, a);
    // 91E4 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 91E6 STA $C0
    m.set_w(0xC0, a);
    return u91e8(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn u91e8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x91E8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 91E8 LDA $0341
    let t = m.w(0x341);
    a = t; n = t;
    // 91EB PHA
    m.push(a);
    // 91EC JSR $9242
    m.push(0x91); m.push(0xEE);
    return u9242(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn u91ef(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x91EF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 91EF LDA $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    a = t; n = t;
    // 91F2 JSR $77DF
    m.push(0x91); m.push(0xF4);
    return to(m, left - 10, a, x, y, n | f & !NZ, 0x77DF);
}

pub(super) fn u91f5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x91F5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 91F5 PLA
    a = m.pull(); n = a;
    // 91F6 TAY
    y = a; n = y;
    // 91F7 LDA $77AB,Y
    let t = m.s(y + 0x17AB); left -= (y + 0xAB >> 8) as i32;
    a = t; n = t;
    // 91FA STA $00
    m.set_w(0x00, a);
    // 91FC LDA $77AC,Y
    let t = m.s(y + 0x17AC); left -= (y + 0xAC >> 8) as i32;
    a = t; n = t;
    return u91ff(m, left - 17, a, x, y, n | f & !NZ);
}

/// Wallmaster_State1Trip@PatchSprites
pub(super) fn u91ff(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x91FF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 91FF STA $01
    m.set_w(0x01, a);
    // 9201 JSR $929E
    m.push(0x92); m.push(0x03);
    return u929e(m, left - 9, a, x, y, f);
}

pub(super) fn u9204(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x9204); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9204 LDX $0340
    let t = m.w(0x340);
    x = t; n = t;
    // 9207 LDA $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    a = t; n = t;
    // 920A BEQ $921C
    if n & 0xFF == 0 { return u921c(m, left - 11, a, x, y, n | f & !NZ); }
    // 920C LDY $00
    let t = m.w(0x00);
    y = t; n = t;
    // 920E LDA $0201,Y
    let t = m.w(y + 0x0201); left -= (y + 0x01 >> 8) as i32;
    a = t; n = t;
    // 9211 CMP #$9C
    let t = 0x9C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9213 BEQ $9217
    if n & 0xFF == 0 { return u9217(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // 9215 LDY $01
    let t = m.w(0x01);
    y = t; n = t;
    return u9217(m, left - 24, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9217(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x9217); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9217 LDA #$AC
    let t = 0xAC;
    a = t; n = t;
    // 9219 STA $0201,Y
    m.set_w(y + 0x0201, a);
    return u921c(m, left - 7, a, x, y, n | f & !NZ);
}

/// Wallmaster_State1Trip@Exit
pub(super) fn u921c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x921C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 921C RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x921C) }; return to(m, left - 6, a, x, y, f, t);
}

/// Wallmaster_State1Trip@DrawWithCapturedLink
pub(super) fn u921d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x921D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 921D LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 921F STA $70
    m.set_w(0x70, a);
    // 9221 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 9223 STA $84
    m.set_w(0x84, a);
    // 9225 JSR $F213
    m.push(0x92); m.push(0x27);
    return bank7::uf213(m, left - 20, a, x, y, n | f & !NZ);
}

pub(super) fn u9228(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9228); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9228 JSR $6EFB
    m.push(0x92); m.push(0x2A);
    return to(m, left - 6, a, x, y, f, 0x6EFB);
}

pub(super) fn u922b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x922B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 922B LDX $0340
    let t = m.w(0x340);
    x = t; n = t;
    // 922E JSR $9242
    m.push(0x92); m.push(0x30);
    return u9242(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn u9231(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x9231); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9231 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 9233 STA $03E4,X
    m.set_w(x + 0x03E4, a);
    // 9236 JSR $8293
    m.push(0x92); m.push(0x38);
    return u8293(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn u9239(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9239); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9239 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // 923B STA $00
    m.set_w(0x00, a);
    // 923D LDA #$44
    let t = 0x44;
    a = t; n = t;
    // 923F JMP $91FF
    return u91ff(m, left - 10, a, x, y, n | f & !NZ);
}

/// Wallmaster_PrepareToDraw
pub(super) fn u9242(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9242); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9242 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 9244 JSR $FA89
    m.push(0x92); m.push(0x46);
    return bank7::ufa89(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u9247(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x9247); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9247 LDY $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    y = t; n = t;
    // 924A LDA $90A0,Y
    let t = m.p(y + 0x110A0); left -= (y + 0xA0 >> 8) as i32;
    a = t; n = t;
    // 924D AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 924F ORA #$01
    let t = 0x01;
    a |= t; n = a;
    // 9251 JSR $7988
    m.push(0x92); m.push(0x53);
    return to(m, left - 18, a, x, y, n | f & !NZ, 0x7988);
}

pub(super) fn u9254(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x9254); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9254 AND #$40
    let t = 0x40;
    a &= t; n = a;
    // 9256 BEQ $9261
    if n & 0xFF == 0 { return u9261(m, left - 5, a, x, y, n | f & !NZ); }
    // 9258 LDA $04
    let t = m.w(0x04);
    a = t; n = t;
    // 925A AND #$8F
    let t = 0x8F;
    a &= t; n = a;
    // 925C JSR $7988
    m.push(0x92); m.push(0x5E);
    return to(m, left - 15, a, x, y, n | f & !NZ, 0x7988);
}

pub(super) fn u925f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x925F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 925F INC $0F
    let i = 0x0F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u9261(m, left - 5, a, x, y, n | f & !NZ);
}

pub(super) fn u9261(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9261); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9261 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9261) }; return to(m, left - 6, a, x, y, f, t);
}

/// Wallmaster_CalcStartPosition
pub(super) fn u9262(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x9262); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9262 STA $0412,X
    m.set_w(x + 0x0412, a);
    // 9265 STY $03
    m.set_w(0x03, y);
    // 9267 LDA #$24
    let t = 0x24;
    a = t; n = t;
    // 9269 LDY $03F8
    let t = m.w(0x3F8);
    y = t; n = t;
    // 926C BEQ $9270
    if n & 0xFF == 0 { return u9270(m, left - 17, a, x, y, n | f & !NZ); }
    // 926E LDA #$32
    let t = 0x32;
    a = t; n = t;
    return u9270(m, left - 18, a, x, y, n | f & !NZ);
}

pub(super) fn u9270(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0x9270); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9270 LDY $98
    let t = m.w(0x98);
    y = t; n = t;
    // 9272 CPY $02
    let t = m.w(0x02);
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 9274 BNE $9286
    if n & 0xFF != 0 { return u9286(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 9276 PHA
    m.push(a);
    // 9277 LDA $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    a = t; n = t;
    // 927A CLC
    c = 0;
    // 927B ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 927D STA $0412,X
    m.set_w(x + 0x0412, a);
    // 9280 PLA
    a = m.pull(); n = a;
    // 9281 EOR #$FF
    let t = 0xFF;
    a ^= t; n = a;
    // 9283 CLC
    c = 0;
    // 9284 ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return u9286(m, left - 34, a, x, y, n | c << 16 | v);
}

/// Wallmaster_CalcStartPosition@AddMinor
pub(super) fn u9286(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0x9286); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9286 CLC
    c = 0;
    // 9287 ADC $00
    let t = m.w(0x00);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9289 STA $04
    m.set_w(0x04, a);
    // 928B LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 928D LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // 928F CMP $03
    let t = m.w(0x03);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9291 BEQ $929D
    if n & 0xFF == 0 { return u929d(m, left - 19, a, x, y, n | c << 16 | v); }
    // 9293 LDA $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    a = t; n = t;
    // 9296 CLC
    c = 0;
    // 9297 ADC #$10
    let t = 0x10;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9299 STA $0412,X
    m.set_w(x + 0x0412, a);
    // 929C INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return u929d(m, left - 33, a, x, y, n | c << 16 | v);
}

pub(super) fn u929d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x929D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 929D RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x929D) }; return to(m, left - 6, a, x, y, f, t);
}

/// Wallmaster_PutSpritesBehindBgIfNeeded
pub(super) fn u929e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x929E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 929E LDY $00
    let t = m.w(0x00);
    y = t; n = t;
    // 92A0 JSR $92A5
    m.push(0x92); m.push(0xA2);
    return u92a5(m, left - 9, a, x, y, n | f & !NZ);
}

pub(super) fn u92a3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x92A3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 92A3 LDY $01
    let t = m.w(0x01);
    y = t; n = t;
    return u92a5(m, left - 3, a, x, y, n | f & !NZ);
}

/// Wallmaster_PutSpriteBehindBgIfNeeded
pub(super) fn u92a5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x92A5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 92A5 LDX #$01
    let t = 0x01;
    x = t; n = t;
    return u92a7(m, left - 2, a, x, y, n | f & !NZ);
}

/// Wallmaster_PutSpriteBehindBgIfNeeded@LoopExtent
pub(super) fn u92a7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x92A7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 92A7 LDA $0203,Y
    let t = m.w(y + 0x0203); left -= (y + 0x03 >> 8) as i32;
    a = t; n = t;
    // 92AA CLC
    c = 0;
    // 92AB ADC $6EF9,X
    let t = m.s(x + 0x0EF9); left -= (x + 0xF9 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 92AE CMP #$E9
    let t = 0xE9;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 92B0 BCS $92B6
    if c != 0 { return u92b6(m, left - 15, a, x, y, n | c << 16 | v); }
    // 92B2 CMP #$18
    let t = 0x18;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 92B4 BCS $92BE
    if c != 0 { return u92be(m, left - 19, a, x, y, n | c << 16 | v); }
    return u92b6(m, left - 18, a, x, y, n | c << 16 | v);
}

/// Wallmaster_PutSpriteBehindBgIfNeeded@AddPriorityBit
pub(super) fn u92b6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x92B6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 92B6 LDA $0202,Y
    let t = m.w(y + 0x0202); left -= (y + 0x02 >> 8) as i32;
    a = t; n = t;
    // 92B9 ORA #$20
    let t = 0x20;
    a |= t; n = a;
    // 92BB STA $0202,Y
    m.set_w(y + 0x0202, a);
    return u92be(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn u92be(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x92BE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 92BE DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 92BF BPL $92A7
    if n & N == 0 { return u92a7(m, left - 5, a, x, y, n | f & !NZ); }
    // 92C1 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, n | f & !NZ, 0x92C1) }; return to(m, left - 10, a, x, y, n | f & !NZ, t);
}

/// Rope_Init
pub(super) fn u92c2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x92C2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 92C2 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 92C4 STA $0485,X
    m.set_w(x + 0x0485, a);
    // 92C7 LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // 92C9 LDA $062D,Y
    let t = m.w(y + 0x062D); left -= (y + 0x2D >> 8) as i32;
    a = t; n = t;
    // 92CC BEQ $92D3
    if n & 0xFF == 0 { return u92d3(m, left - 17, a, x, y, n | f & !NZ); }
    // 92CE LDA #$40
    let t = 0x40;
    a = t; n = t;
    // 92D0 STA $0485,X
    m.set_w(x + 0x0485, a);
    return u92d3(m, left - 23, a, x, y, n | f & !NZ);
}

pub(super) fn u92d3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x92D3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 92D3 JMP $8025
    return u8025(m, left - 3, a, x, y, f);
}

/// Rope_Update
pub(super) fn u92d6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x92D6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 92D6 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 92D8 STA $03F8,X
    m.set_w(x + 0x03F8, a);
    // 92DB PHA
    m.push(a);
    // 92DC LDA $066C
    let t = m.w(0x66C);
    a = t; n = t;
    // 92DF ORA $3D,X
    let t = m.w(x + 0x3D & 0xFF);
    a |= t; n = a;
    // 92E1 BNE $9304
    if n & 0xFF != 0 { return u9304(m, left - 24, a, x, y, n | f & !NZ); }
    // 92E3 JSR $EFD0
    m.push(0x92); m.push(0xE5);
    return bank7::uefd0(m, left - 28, a, x, y, n | f & !NZ);
}

pub(super) fn u92e6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x92E6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 92E6 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 92E9 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 92EB BNE $92F0
    if n & 0xFF != 0 { return u92f0(m, left - 9, a, x, y, n | f & !NZ); }
    // 92ED STA $0394,X
    m.set_w(x + 0x0394, a);
    return u92f0(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn u92f0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0x92F0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 92F0 LDA $03BC,X
    let t = m.w(x + 0x03BC); left -= (x + 0xBC >> 8) as i32;
    a = t; n = t;
    // 92F3 CMP #$60
    let t = 0x60;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 92F5 BEQ $9304
    if n & 0xFF == 0 { return u9304(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // 92F7 LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // 92F9 BNE $9304
    if n & 0xFF != 0 { return u9304(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // 92FB LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // 92FD AND #$3F
    let t = 0x3F;
    a &= t; n = a;
    // 92FF STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // 9301 JSR $F1DF
    m.push(0x93); m.push(0x03);
    return bank7::uf1df(m, left - 30, a, x, y, n | c << 16 | f & V);
}

/// Rope_Update@CheckSpeed
pub(super) fn u9304(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x9304); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9304 PLA
    a = m.pull(); n = a;
    // 9305 CMP $98,X
    let t = m.w(x + 0x98 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9307 BEQ $930E
    if n & 0xFF == 0 { return u930e(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 9309 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 930B STA $03BC,X
    m.set_w(x + 0x03BC, a);
    return u930e(m, left - 17, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u930e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0x930E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 930E LDA $03BC,X
    let t = m.w(x + 0x03BC); left -= (x + 0xBC >> 8) as i32;
    a = t; n = t;
    // 9311 CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9313 BNE $9337
    if n & 0xFF != 0 { return u9337(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 9315 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 9318 BNE $9337
    if n & 0xFF != 0 { return u9337(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 931A LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 931C SEC
    c = 1;
    // 931D SBC $70,X
    let t = m.w(x + 0x70 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 931F JSR $701F
    m.push(0x93); m.push(0x21);
    return to(m, left - 29, a, x, y, n | c << 16 | v, 0x701F);
}

pub(super) fn u9322(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x9322); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9322 CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9324 BCS $935F
    if c != 0 { return u935f(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 9326 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 9328 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 932A LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 932C CMP $84,X
    let t = m.w(x + 0x84 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 932E BCC $9332
    if c == 0 { return u9332(m, left - 20, a, x, y, n | c << 16 | f & V); }
    return u9330(m, left - 19, a, x, y, n | c << 16 | f & V);
}

/// Rope_Update@FlipDir
pub(super) fn u9330(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9330); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9330 LSR $98,X
    let i = x + 0x98 & 0xFF; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    return u9332(m, left - 6, a, x, y, n | c << 16 | f & V);
}

/// Rope_Update@Rush
pub(super) fn u9332(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x9332); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9332 LDA #$60
    let t = 0x60;
    a = t; n = t;
    // 9334 STA $03BC,X
    m.set_w(x + 0x03BC, a);
    return u9337(m, left - 7, a, x, y, n | f & !NZ);
}

/// Rope_Update@Animate
pub(super) fn u9337(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9337); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9337 LDA #$0A
    let t = 0x0A;
    a = t; n = t;
    // 9339 JSR $FA89
    m.push(0x93); m.push(0x3B);
    return bank7::ufa89(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u933c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x933C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 933C LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 933E AND #$02
    let t = 0x02;
    a &= t; n = a;
    // 9340 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9341 STA $0F
    m.set_w(0x0F, a);
    // 9343 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 9345 JSR $7988
    m.push(0x93); m.push(0x47);
    return to(m, left - 19, a, x, y, n | c << 16 | f & V, 0x7988);
}

pub(super) fn u9348(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x9348); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9348 LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // 934A LDA $062D,Y
    let t = m.w(y + 0x062D); left -= (y + 0x2D >> 8) as i32;
    a = t; n = t;
    // 934D BEQ $9356
    if n & 0xFF == 0 { return u9356(m, left - 10, a, x, y, n | f & !NZ); }
    // 934F LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 9351 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 9353 JSR $7988
    m.push(0x93); m.push(0x55);
    return to(m, left - 20, a, x, y, n | f & !NZ, 0x7988);
}

/// Rope_Update@Draw
pub(super) fn u9356(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x9356); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9356 LDA $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    a = t; n = t;
    // 9359 JSR $77DF
    m.push(0x93); m.push(0x5B);
    return to(m, left - 10, a, x, y, n | f & !NZ, 0x77DF);
}

pub(super) fn u935c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x935C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 935C JMP $79D0
    return to(m, left - 3, a, x, y, f, 0x79D0);
}

/// Rope_Update@CheckVertical
pub(super) fn u935f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x935F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 935F LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 9361 SEC
    c = 1;
    // 9362 SBC $84,X
    let t = m.w(x + 0x84 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9364 JSR $701F
    m.push(0x93); m.push(0x66);
    return to(m, left - 15, a, x, y, n | c << 16 | v, 0x701F);
}

pub(super) fn u9367(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x9367); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9367 CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9369 BCS $9337
    if c != 0 { return u9337(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 936B LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 936D STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 936F LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 9371 CMP $70,X
    let t = m.w(x + 0x70 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9373 BCS $9330
    if c != 0 { return u9330(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // 9375 BCC $9332
    if c == 0 { return u9332(m, left - 22, a, x, y, n | c << 16 | f & V); }
    return u9377(m, left - 21, a, x, y, n | c << 16 | f & V);
}

/// Stalfos_Update
pub(super) fn u9377(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9377); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9377 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 9379 JSR $806E
    m.push(0x93); m.push(0x7B);
    return u806e(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u937c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x937C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 937C JSR $79D0
    m.push(0x93); m.push(0x7E);
    return to(m, left - 6, a, x, y, f, 0x79D0);
}

pub(super) fn u937f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x937F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 937F LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 9381 JSR $8476
    m.push(0x93); m.push(0x83);
    return u8476(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u9384(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0x9384); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9384 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 9386 STA $01
    m.set_w(0x01, a);
    // 9388 LDY $16
    let t = m.w(0x16);
    y = t; n = t;
    // 938A LDA $062D,Y
    let t = m.w(y + 0x062D); left -= (y + 0x2D >> 8) as i32;
    a = t; n = t;
    // 938D BEQ $93E1
    if n & 0xFF == 0 { return u93e1(m, left - 15, a, x, y, n | f & !NZ); }
    // 938F LDA $0451,X
    let t = m.w(x + 0x0451); left -= (x + 0x51 >> 8) as i32;
    a = t; n = t;
    // 9392 BNE $939A
    if n & 0xFF != 0 { return u939a(m, left - 21, a, x, y, n | f & !NZ); }
    // 9394 LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // 9396 CMP #$F8
    let t = 0xF8;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9398 BCC $93E1
    if c == 0 { return u93e1(m, left - 29, a, x, y, n | c << 16 | f & V); }
    return u939a(m, left - 28, a, x, y, n | c << 16 | f & V);
}

/// Stalfos_Update@PrepareToShoot
pub(super) fn u939a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0x939A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 939A LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // 939C PHA
    m.push(a);
    // 939D LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 939F LDA $04F0,X
    let t = m.w(x + 0x04F0); left -= (x + 0xF0 >> 8) as i32;
    a = t; n = t;
    // 93A2 BNE $93B1
    if n & 0xFF != 0 { return u93b1(m, left - 15, a, x, y, n | f & !NZ); }
    // 93A4 LDY $0451,X
    let t = m.w(x + 0x0451); left -= (x + 0x51 >> 8) as i32;
    y = t; n = t;
    // 93A7 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 93A8 BPL $93B1
    if n & N == 0 { return u93b1(m, left - 23, a, x, y, n | f & !NZ); }
    // 93AA LDA $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    a = t; n = t;
    // 93AD BEQ $93DD
    if n & 0xFF == 0 { return u93dd(m, left - 29, a, x, y, n | f & !NZ); }
    // 93AF LDY #$30
    let t = 0x30;
    y = t; n = t;
    return u93b1(m, left - 30, a, x, y, n | f & !NZ);
}

/// Stalfos_Update@SetShootTimer
pub(super) fn u93b1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0x93B1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 93B1 TYA
    a = y; n = a;
    // 93B2 STA $0451,X
    m.set_w(x + 0x0451, a);
    // 93B5 BEQ $93DD
    if n & 0xFF == 0 { return u93dd(m, left - 10, a, x, y, n | f & !NZ); }
    // 93B7 CPY #$10
    let t = 0x10;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 93B9 BNE $93D9
    if n & 0xFF != 0 { return u93d9(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // 93BB LDA $066C
    let t = m.w(0x66C);
    a = t; n = t;
    // 93BE ORA $3D,X
    let t = m.w(x + 0x3D & 0xFF);
    a |= t; n = a;
    // 93C0 BNE $93D9
    if n & 0xFF != 0 { return u93d9(m, left - 24, a, x, y, n | c << 16 | f & V); }
    // 93C2 LDA #$57
    let t = 0x57;
    a = t; n = t;
    // 93C4 STA $00
    m.set_w(0x00, a);
    // 93C6 JSR $B179
    m.push(0x93); m.push(0xC8);
    return ub179(m, left - 34, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u93c9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x93C9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 93C9 BCC $93D2
    if c == 0 { return u93d2(m, left - 3, a, x, y, f); }
    // 93CB LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 93CD STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // 93CF DEC $0437,X
    let i = x + 0x0437; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return u93d2(m, left - 15, a, x, y, n | f & !NZ);
}

/// Stalfos_Update@CheckResult
pub(super) fn u93d2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x93D2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 93D2 BCC $93DD
    if c == 0 { return u93dd(m, left - 3, a, x, y, f); }
    // 93D4 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 93D6 STA $0412,X
    m.set_w(x + 0x0412, a);
    return u93d9(m, left - 9, a, x, y, n | f & !NZ);
}

/// Stalfos_Update@ZeroSpeed
pub(super) fn u93d9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x93D9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 93D9 PLA
    a = m.pull(); n = a;
    // 93DA LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 93DC PHA
    m.push(a);
    return u93dd(m, left - 9, a, x, y, n | f & !NZ);
}

/// Stalfos_Update@SetSpeed
pub(super) fn u93dd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x93DD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 93DD PLA
    a = m.pull(); n = a;
    // 93DE STA $03BC,X
    m.set_w(x + 0x03BC, a);
    return u93e1(m, left - 9, a, x, y, n | f & !NZ);
}

/// Stalfos_Update@Exit
pub(super) fn u93e1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x93E1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 93E1 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x93E1) }; return to(m, left - 6, a, x, y, f, t);
}

/// Moldorm_Init
pub(super) fn u93e2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x93E2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 93E2 LDY #$09
    let t = 0x09;
    y = t; n = t;
    return u93e4(m, left - 2, a, x, y, n | f & !NZ);
}

/// Moldorm_Init@LoopSegment
pub(super) fn u93e4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 145 { return out(m, left, a, x, y, f, 0x93E4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 93E4 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 93E6 STA $0071,Y
    m.set_w(y + 0x0071, a);
    // 93E9 LDA #$70
    let t = 0x70;
    a = t; n = t;
    // 93EB STA $0085,Y
    m.set_w(y + 0x0085, a);
    // 93EE LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 93F0 STA $0099,Y
    m.set_w(y + 0x0099, a);
    // 93F3 STA $03BD,Y
    m.set_w(y + 0x03BD, a);
    // 93F6 STA $0406,Y
    m.set_w(y + 0x0406, a);
    // 93F9 STA $0493,Y
    m.set_w(y + 0x0493, a);
    // 93FC LDA $04C0
    let t = m.w(0x4C0);
    a = t; n = t;
    // 93FF STA $04C0,Y
    m.set_w(y + 0x04C0, a);
    // 9402 LDA $0486
    let t = m.w(0x486);
    a = t; n = t;
    // 9405 STA $0486,Y
    m.set_w(y + 0x0486, a);
    // 9408 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 940A STA $0420,Y
    m.set_w(y + 0x0420, a);
    // 940D LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 940F STA $0445,Y
    m.set_w(y + 0x0445, a);
    // 9412 LDA #$41
    let t = 0x41;
    a = t; n = t;
    // 9414 STA $0350,Y
    m.set_w(y + 0x0350, a);
    // 9417 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 9418 BPL $93E4
    if n & N == 0 { return u93e4(m, left - 81, a, x, y, n | f & !NZ); }
    // 941A LDA $1D
    let t = m.w(0x1D);
    a = t; n = t;
    // 941C AND #$07
    let t = 0x07;
    a &= t; n = a;
    // 941E TAY
    y = a; n = y;
    // 941F LDA $B24E,Y
    let t = m.p(y + 0x1324E); left -= (y + 0x4E >> 8) as i32;
    a = t; n = t;
    // 9422 STA $9D
    m.set_w(0x9D, a);
    // 9424 STA $0385
    m.set_w(0x385, a);
    // 9427 LDA $22
    let t = m.w(0x22);
    a = t; n = t;
    // 9429 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // 942B TAY
    y = a; n = y;
    // 942C LDA $B24E,Y
    let t = m.p(y + 0x1324E); left -= (y + 0x4E >> 8) as i32;
    a = t; n = t;
    // 942F STA $A2
    m.set_w(0xA2, a);
    // 9431 STA $038A
    m.set_w(0x38A, a);
    // 9434 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 9436 STA $0431
    m.set_w(0x431, a);
    // 9439 STA $0436
    m.set_w(0x436, a);
    // 943C LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 943E STA $04D1
    m.set_w(0x4D1, a);
    // 9441 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 9443 STA $034E
    m.set_w(0x34E, a);
    // 9446 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 137, a, x, y, n | f & !NZ, 0x9446) }; return to(m, left - 143, a, x, y, n | f & !NZ, t);
}

/// Aquamentus_Init
pub(super) fn u9447(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0x9447); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9447 LDA #$E2
    let t = 0xE2;
    a = t; n = t;
    // 9449 STA $04B2,X
    m.set_w(x + 0x04B2, a);
    // 944C LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 944E STA $0601
    m.set_w(0x601, a);
    // 9451 LDA #$B0
    let t = 0xB0;
    a = t; n = t;
    // 9453 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 9455 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 9457 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 9459 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 25, a, x, y, n | f & !NZ, 0x9459) }; return to(m, left - 31, a, x, y, n | f & !NZ, t);
}

/// Digdogger_InitWith3Children
pub(super) fn u945a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 49 { return out(m, left, a, x, y, f, 0x945A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 945A LDA #$40
    let t = 0x40;
    a = t; n = t;
    // 945C STA $0601
    m.set_w(0x601, a);
    // 945F LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // 9461 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // 9463 TAY
    y = a; n = y;
    // 9464 LDA $B24E,Y
    let t = m.p(y + 0x1324E); left -= (y + 0x4E >> 8) as i32;
    a = t; n = t;
    // 9467 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 9469 LDA #$3F
    let t = 0x3F;
    a = t; n = t;
    // 946B STA $041F,X
    m.set_w(x + 0x041F, a);
    // 946E LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 9470 STA $0437,X
    m.set_w(x + 0x0437, a);
    // 9473 LDA #$03
    let t = 0x03;
    a = t; n = t;
    // 9475 STA $0507
    m.set_w(0x507, a);
    // 9478 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 42, a, x, y, n | f & !NZ, 0x9478) }; return to(m, left - 48, a, x, y, n | f & !NZ, t);
}

/// Digdogger_InitWith1Child
pub(super) fn u9479(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9479); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9479 JSR $945A
    m.push(0x94); m.push(0x7B);
    return u945a(m, left - 6, a, x, y, f);
}

pub(super) fn u947c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x947C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 947C LDA #$38
    let t = 0x38;
    a = t; n = t;
    // 947E STA $034F,X
    m.set_w(x + 0x034F, a);
    // 9481 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 9483 STA $0507
    m.set_w(0x507, a);
    // 9486 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 13, a, x, y, n | f & !NZ, 0x9486) }; return to(m, left - 19, a, x, y, n | f & !NZ, t);
}

/// Dodongo_Init
pub(super) fn u9487(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x9487); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9487 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 9489 STA $0601
    m.set_w(0x601, a);
    // 948C LDY #$01
    let t = 0x01;
    y = t; n = t;
    // 948E LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // 9490 CMP #$80
    let t = 0x80;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9492 BCC $9495
    if c == 0 { return u9495(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // 9494 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return u9495(m, left - 18, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9495(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9495); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9495 STY $98,X
    m.set_w(x + 0x98 & 0xFF, y);
    // 9497 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, f, 0x9497) }; return to(m, left - 10, a, x, y, f, t);
}

/// Moldorm_Update
pub(super) fn u9498(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x9498); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9498 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 949A BEQ $9501
    if n & 0xFF == 0 { return u9501(m, left - 8, a, x, y, n | f & !NZ); }
    // 949C LDA $066C
    let t = m.w(0x66C);
    a = t; n = t;
    // 949F BNE $94A7
    if n & 0xFF != 0 { return u94a7(m, left - 13, a, x, y, n | f & !NZ); }
    // 94A1 JSR $9502
    m.push(0x94); m.push(0xA3);
    return u9502(m, left - 18, a, x, y, n | f & !NZ);
}

pub(super) fn u94a4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x94A4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 94A4 JSR $B288
    m.push(0x94); m.push(0xA6);
    return ub288(m, left - 6, a, x, y, f);
}

pub(super) fn u94a7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x94A7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 94A7 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 94A9 STA $03
    m.set_w(0x03, a);
    // 94AB LDA #$44
    let t = 0x44;
    a = t; n = t;
    // 94AD JSR $7991
    m.push(0x94); m.push(0xAF);
    return to(m, left - 13, a, x, y, n | f & !NZ, 0x7991);
}

pub(super) fn u94b0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x94B0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 94B0 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 94B2 PHA
    m.push(a);
    // 94B3 LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // 94B5 PHA
    m.push(a);
    // 94B6 JSR $79D0
    m.push(0x94); m.push(0xB8);
    return to(m, left - 20, a, x, y, n | f & !NZ, 0x79D0);
}

pub(super) fn u94b9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 36 { return out(m, left, a, x, y, f, 0x94B9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 94B9 PLA
    a = m.pull(); n = a;
    // 94BA STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // 94BC PLA
    a = m.pull(); n = a;
    // 94BD STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 94BF LDA $0405,X
    let t = m.w(x + 0x0405); left -= (x + 0x05 >> 8) as i32;
    a = t; n = t;
    // 94C2 BEQ $9501
    if n & 0xFF == 0 { return u9501(m, left - 24, a, x, y, n | f & !NZ); }
    // 94C4 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 94C6 STA $0485,X
    m.set_w(x + 0x0485, a);
    // 94C9 JSR $979A
    m.push(0x94); m.push(0xCB);
    return u979a(m, left - 35, a, x, y, n | f & !NZ);
}

pub(super) fn u94cc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x94CC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 94CC LDY #$FF
    let t = 0xFF;
    y = t; n = t;
    // 94CE CPX #$06
    let t = 0x06;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 94D0 BCC $94D4
    if c == 0 { return u94d4(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // 94D2 LDY #$04
    let t = 0x04;
    y = t; n = t;
    return u94d4(m, left - 8, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u94d4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 67 { return out(m, left, a, x, y, f, 0x94D4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 94D4 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 94D5 LDA $0350,Y
    let t = m.w(y + 0x0350); left -= (y + 0x50 >> 8) as i32;
    a = t; n = t;
    // 94D8 CMP #$41
    let t = 0x41;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 94DA BNE $94D4
    if n & 0xFF != 0 { return u94d4(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 94DC LDA #$11
    let t = 0x11;
    a = t; n = t;
    // 94DE STA $0029,Y
    m.set_w(y + 0x0029, a);
    // 94E1 LDA $04F0,X
    let t = m.w(x + 0x04F0); left -= (x + 0xF0 >> 8) as i32;
    a = t; n = t;
    // 94E4 STA $04F1,Y
    m.set_w(y + 0x04F1, a);
    // 94E7 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 94E9 STA $0071,Y
    m.set_w(y + 0x0071, a);
    // 94EC LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 94EE STA $0085,Y
    m.set_w(y + 0x0085, a);
    // 94F1 CPY #$04
    let t = 0x04;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 94F3 BEQ $9501
    if n & 0xFF == 0 { return u9501(m, left - 50, a, x, y, n | c << 16 | f & V); }
    // 94F5 CPY #$09
    let t = 0x09;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 94F7 BEQ $9501
    if n & 0xFF == 0 { return u9501(m, left - 54, a, x, y, n | c << 16 | f & V); }
    // 94F9 LDA #$5D
    let t = 0x5D;
    a = t; n = t;
    // 94FB STA $0350,Y
    m.set_w(y + 0x0350, a);
    // 94FE JSR $FEDA
    m.push(0x95); m.push(0x00);
    return bank7::ufeda(m, left - 65, a, x, y, n | c << 16 | f & V);
}

/// Moldorm_Update@Exit
pub(super) fn u9501(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9501); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9501 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9501) }; return to(m, left - 6, a, x, y, f, t);
}

/// Moldorm_ControlFlight
pub(super) fn u9502(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x9502); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9502 LDA $0444,X
    let t = m.w(x + 0x0444); left -= (x + 0x44 >> 8) as i32;
    a = t; n = t;
    // 9505 JSR $E5E2
    m.push(0x95); m.push(0x07);
    return bank7::ue5e2(m, left - 10, a, x, y, n | f & !NZ);
}

/// Moldorm_Chase
pub(super) fn u9510(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x9510); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9510 CPX #$05
    let t = 0x05;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 9512 BEQ $9518
    if n & 0xFF == 0 { return u9518(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 9514 CPX #$0A
    let t = 0x0A;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 9516 BNE $956B
    if n & 0xFF != 0 { return u956b(m, left - 9, a, x, y, n | c << 16 | f & V); }
    return u9518(m, left - 8, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9518(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9518); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9518 JSR $B308
    m.push(0x95); m.push(0x1A);
    return ub308(m, left - 6, a, x, y, f);
}

pub(super) fn u951b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x951B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 951B LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // 951D BNE $953A
    if n & 0xFF != 0 { return u953a(m, left - 7, a, x, y, n | f & !NZ); }
    return u951f(m, left - 6, a, x, y, n | f & !NZ);
}

/// Moldorm_ChangeFlyingState
pub(super) fn u951f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x951F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 951F JSR $956C
    m.push(0x95); m.push(0x21);
    return u956c(m, left - 6, a, x, y, f);
}

pub(super) fn u9522(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x9522); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9522 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 9524 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // 9526 LDA $97,X
    let t = m.w(x + 0x97 & 0xFF);
    a = t; n = t;
    // 9528 BNE $953A
    if n & 0xFF != 0 { return u953a(m, left - 13, a, x, y, n | f & !NZ); }
    // 952A RTS
    let Some(t) = m.pull_return() else { return out(m, left - 12, a, x, y, n | f & !NZ, 0x952A) }; return to(m, left - 18, a, x, y, n | f & !NZ, t);
}

/// Moldorm_Wander
pub(super) fn u952b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x952B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 952B CPX #$05
    let t = 0x05;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 952D BEQ $9533
    if n & 0xFF == 0 { return u9533(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 952F CPX #$0A
    let t = 0x0A;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 9531 BNE $956B
    if n & 0xFF != 0 { return u956b(m, left - 9, a, x, y, n | c << 16 | f & V); }
    return u9533(m, left - 8, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9533(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9533); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9533 JSR $B378
    m.push(0x95); m.push(0x35);
    return ub378(m, left - 6, a, x, y, f);
}

pub(super) fn u9536(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x9536); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9536 LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // 9538 BEQ $951F
    if n & 0xFF == 0 { return u951f(m, left - 7, a, x, y, n | f & !NZ); }
    return u953a(m, left - 6, a, x, y, n | f & !NZ);
}

/// Moldorm_PropagateDirs
pub(super) fn u953a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x953A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 953A LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // 953C CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 953E BNE $956B
    if n & 0xFF != 0 { return u956b(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 9540 LDA $03BC,X
    let t = m.w(x + 0x03BC); left -= (x + 0xBC >> 8) as i32;
    a = t; n = t;
    // 9543 BEQ $954C
    if n & 0xFF == 0 { return u954c(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 9545 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 9547 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9549 STA $03BC,X
    m.set_w(x + 0x03BC, a);
    return u954c(m, left - 25, a, x, y, n | c << 16 | f & V);
}

/// Moldorm_PropagateDirs@SkipBounce
pub(super) fn u954c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x954C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 954C LDA #$04
    let t = 0x04;
    a = t; n = t;
    // 954E STA $00
    m.set_w(0x00, a);
    // 9550 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 9552 CPX #$05
    let t = 0x05;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 9554 BEQ $9558
    if n & 0xFF == 0 { return u9558(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 9556 LDY #$05
    let t = 0x05;
    y = t; n = t;
    return u9558(m, left - 13, a, x, y, n | c << 16 | f & V);
}

/// Moldorm_PropagateDirs@Loop
pub(super) fn u9558(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0x9558); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9558 LDA $0382,Y
    let t = m.w(y + 0x0382); left -= (y + 0x82 >> 8) as i32;
    a = t; n = t;
    // 955B STA $0381,Y
    m.set_w(y + 0x0381, a);
    // 955E STA $0099,Y
    m.set_w(y + 0x0099, a);
    // 9561 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 9562 DEC $00
    let i = 0x00; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 9564 BNE $9558
    if n & 0xFF != 0 { return u9558(m, left - 24, a, x, y, n | f & !NZ); }
    // 9566 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 9568 STA $0380,X
    m.set_w(x + 0x0380, a);
    return u956b(m, left - 32, a, x, y, n | f & !NZ);
}

/// Moldorm_PropagateDirs_Return
pub(super) fn u956b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x956B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 956B RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x956B) }; return to(m, left - 6, a, x, y, f, t);
}

/// Moldorm_DecideFlightState
pub(super) fn u956c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x956C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 956C LDY #$02
    let t = 0x02;
    y = t; n = t;
    // 956E LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // 9570 CMP #$40
    let t = 0x40;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9572 BCS $9575
    if c != 0 { return u9575(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 9574 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return u9575(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9575(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x9575); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9575 TYA
    a = y; n = a;
    // 9576 STA $0444,X
    m.set_w(x + 0x0444, a);
    // 9579 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 957B STA $042C,X
    m.set_w(x + 0x042C, a);
    // 957E RTS
    let Some(t) = m.pull_return() else { return out(m, left - 14, a, x, y, n | f & !NZ, 0x957E) }; return to(m, left - 20, a, x, y, n | f & !NZ, t);
}

/// Digdogger_HandleFlute
pub(super) fn u9587(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x9587); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9587 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 9588 BNE $9599
    if n & 0xFF != 0 { return u9599(m, left - 5, a, x, y, n | f & !NZ); }
    // 958A LDA $046B,X
    let t = m.w(x + 0x046B); left -= (x + 0x6B >> 8) as i32;
    a = t; n = t;
    // 958D BNE $95FC
    if n & 0xFF != 0 { return u95fc(m, left - 11, a, x, y, n | f & !NZ); }
    // 958F LDA #$40
    let t = 0x40;
    a = t; n = t;
    // 9591 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // 9593 INC $051B
    let i = 0x51B; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9596 JMP $9621
    return u9621(m, left - 25, a, x, y, n | f & !NZ);
}

/// Digdogger_HandleFlute@Shrinking
pub(super) fn u9599(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x9599); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9599 LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // 959B BEQ $95AE
    if n & 0xFF == 0 { return u95ae(m, left - 7, a, x, y, n | f & !NZ); }
    // 959D AND #$07
    let t = 0x07;
    a &= t; n = a;
    // 959F BNE $95AB
    if n & 0xFF != 0 { return u95ab(m, left - 11, a, x, y, n | f & !NZ); }
    // 95A1 LDA $046B,X
    let t = m.w(x + 0x046B); left -= (x + 0x6B >> 8) as i32;
    a = t; n = t;
    // 95A4 EOR #$01
    let t = 0x01;
    a ^= t; n = a;
    // 95A6 STA $046B,X
    m.set_w(x + 0x046B, a);
    // 95A9 BEQ $9621
    if n & 0xFF == 0 { return u9621(m, left - 25, a, x, y, n | f & !NZ); }
    return u95ab(m, left - 23, a, x, y, n | f & !NZ);
}

pub(super) fn u95ab(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x95AB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 95AB JMP $9658
    return u9658(m, left - 3, a, x, y, f);
}

/// Digdogger_HandleFlute@MakeChildren
pub(super) fn u95ae(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x95AE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 95AE DEC $051B
    let i = 0x51B; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 95B1 LDA $0507
    let t = m.w(0x507);
    a = t; n = t;
    // 95B4 STA $00
    m.set_w(0x00, a);
    // 95B6 STA $034E
    m.set_w(0x34E, a);
    // 95B9 TXA
    a = x; n = a;
    // 95BA PHA
    m.push(a);
    return u95bb(m, left - 22, a, x, y, n | f & !NZ);
}

/// Digdogger_HandleFlute@LoopMakeChild
pub(super) fn u95bb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x95BB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 95BB INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // 95BC JSR $945A
    m.push(0x95); m.push(0xBE);
    return u945a(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u95bf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 61 { return out(m, left, a, x, y, f, 0x95BF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 95BF LDA #$18
    let t = 0x18;
    a = t; n = t;
    // 95C1 STA $034F,X
    m.set_w(x + 0x034F, a);
    // 95C4 INC $0444,X
    let i = x + 0x0444; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 95C7 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 95C9 STA $046B,X
    m.set_w(x + 0x046B, a);
    // 95CC LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 95CE STA $045E,X
    m.set_w(x + 0x045E, a);
    // 95D1 LDA $71
    let t = m.w(0x71);
    a = t; n = t;
    // 95D3 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 95D5 LDA $85
    let t = m.w(0x85);
    a = t; n = t;
    // 95D7 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 95D9 DEC $00
    let i = 0x00; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 95DB BNE $95BB
    if n & 0xFF != 0 { return u95bb(m, left - 50, a, x, y, n | f & !NZ); }
    // 95DD PLA
    a = m.pull(); n = a;
    // 95DE TAX
    x = a; n = x;
    // 95DF JSR $B010
    m.push(0x95); m.push(0xE1);
    return ub010(m, left - 61, a, x, y, n | f & !NZ);
}

pub(super) fn u95e2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x95E2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 95E2 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 95E4 STA $034F,X
    m.set_w(x + 0x034F, a);
    // 95E7 JMP $9658
    return u9658(m, left - 10, a, x, y, n | f & !NZ);
}

/// Digdogger_TurnTowardTargetAndMove
pub(super) fn u95ea(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x95EA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 95EA JSR $B31A
    m.push(0x95); m.push(0xEC);
    return ub31a(m, left - 6, a, x, y, f);
}

pub(super) fn u95ed(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x95ED); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 95ED JMP $9610
    return u9610(m, left - 3, a, x, y, f);
}

/// Digdogger_Update
pub(super) fn u95f0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x95F0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 95F0 LDA $066C
    let t = m.w(0x66C);
    a = t; n = t;
    // 95F3 ORA $3D,X
    let t = m.w(x + 0x3D & 0xFF);
    a |= t; n = a;
    // 95F5 BNE $9613
    if n & 0xFF != 0 { return u9613(m, left - 12, a, x, y, n | f & !NZ); }
    // 95F7 LDY $051B
    let t = m.w(0x51B);
    y = t; n = t;
    // 95FA BNE $9587
    if n & 0xFF != 0 { return u9587(m, left - 17, a, x, y, n | f & !NZ); }
    return u95fc(m, left - 16, a, x, y, n | f & !NZ);
}

/// Digdogger_ChangeSpeedAndTurn
pub(super) fn u95fc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x95FC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 95FC JSR $968E
    m.push(0x95); m.push(0xFE);
    return u968e(m, left - 6, a, x, y, f);
}

pub(super) fn u95ff(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x95FF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 95FF LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // 9601 BNE $9610
    if n & 0xFF != 0 { return u9610(m, left - 7, a, x, y, n | f & !NZ); }
    // 9603 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 9605 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // 9607 LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // 9609 CMP #$80
    let t = 0x80;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 960B BCS $95EA
    if c != 0 { return u95ea(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // 960D JSR $B388
    m.push(0x96); m.push(0x0F);
    return ub388(m, left - 26, a, x, y, n | c << 16 | f & V);
}

/// Digdogger_MoveAndCheckCollisions
pub(super) fn u9610(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9610); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9610 JSR $96EB
    m.push(0x96); m.push(0x12);
    return u96eb(m, left - 6, a, x, y, f);
}

/// Digdogger_CheckCollisionsAndDraw
pub(super) fn u9613(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x9613); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9613 LDA $046B,X
    let t = m.w(x + 0x046B); left -= (x + 0x6B >> 8) as i32;
    a = t; n = t;
    // 9616 BEQ $9621
    if n & 0xFF == 0 { return u9621(m, left - 7, a, x, y, n | f & !NZ); }
    // 9618 JSR $B2CD
    m.push(0x96); m.push(0x1A);
    return ub2cd(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u961b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x961B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 961B JSR $79D0
    m.push(0x96); m.push(0x1D);
    return to(m, left - 6, a, x, y, f, 0x79D0);
}

pub(super) fn u961e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x961E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 961E JMP $9748
    return u9748(m, left - 3, a, x, y, f);
}

/// Digdogger_CheckBigCollisionsAndDraw
pub(super) fn u9621(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x9621); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9621 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 9623 PHA
    m.push(a);
    // 9624 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 9626 PHA
    m.push(a);
    // 9627 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9629 STA $0478,X
    m.set_w(x + 0x0478, a);
    return u962c(m, left - 21, a, x, y, n | f & !NZ);
}

/// Digdogger_CheckBigCollisionsAndDraw@LoopCornerCollision
pub(super) fn u962c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 41 { return out(m, left, a, x, y, f, 0x962C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 962C LDY $0478,X
    let t = m.w(x + 0x0478); left -= (x + 0x78 >> 8) as i32;
    y = t; n = t;
    // 962F LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 9631 CLC
    c = 0;
    // 9632 ADC $957F,Y
    let t = m.p(y + 0x1157F); left -= (y + 0x7F >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9635 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 9637 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 9639 CLC
    c = 0;
    // 963A ADC $9583,Y
    let t = m.p(y + 0x11583); left -= (y + 0x83 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 963D STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 963F JSR $B2CD
    m.push(0x96); m.push(0x41);
    return ub2cd(m, left - 38, a, x, y, n | c << 16 | v);
}

pub(super) fn u9642(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9642); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9642 JSR $79D0
    m.push(0x96); m.push(0x44);
    return to(m, left - 6, a, x, y, f, 0x79D0);
}

pub(super) fn u9645(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0x9645); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9645 INC $0478,X
    let i = x + 0x0478; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9648 LDA $0478,X
    let t = m.w(x + 0x0478); left -= (x + 0x78 >> 8) as i32;
    a = t; n = t;
    // 964B CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 964D BCC $962C
    if c == 0 { return u962c(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // 964F PLA
    a = m.pull(); n = a;
    // 9650 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 9652 PLA
    a = m.pull(); n = a;
    // 9653 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 9655 JSR $9748
    m.push(0x96); m.push(0x57);
    return u9748(m, left - 37, a, x, y, n | c << 16 | f & V);
}

/// Digdogger_DrawAsLittle
pub(super) fn u9658(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 70 { return out(m, left, a, x, y, f, 0x9658); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9658 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 965A PHA
    m.push(a);
    // 965B LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 965D PHA
    m.push(a);
    // 965E CLC
    c = 0;
    // 965F ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9661 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 9663 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 9665 CLC
    c = 0;
    // 9666 ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9668 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 966A LDA $046B,X
    let t = m.w(x + 0x046B); left -= (x + 0x6B >> 8) as i32;
    a = t; n = t;
    // 966D PHA
    m.push(a);
    // 966E LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 9671 PHA
    m.push(a);
    // 9672 LDA #$18
    let t = 0x18;
    a = t; n = t;
    // 9674 STA $034F,X
    m.set_w(x + 0x034F, a);
    // 9677 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 9679 STA $046B,X
    m.set_w(x + 0x046B, a);
    // 967C JSR $9748
    m.push(0x96); m.push(0x7E);
    return u9748(m, left - 68, a, x, y, n | c << 16 | v);
}

pub(super) fn u967f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 40 { return out(m, left, a, x, y, f, 0x967F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 967F PLA
    a = m.pull(); n = a;
    // 9680 STA $034F,X
    m.set_w(x + 0x034F, a);
    // 9683 PLA
    a = m.pull(); n = a;
    // 9684 STA $046B,X
    m.set_w(x + 0x046B, a);
    // 9687 PLA
    a = m.pull(); n = a;
    // 9688 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 968A PLA
    a = m.pull(); n = a;
    // 968B STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 968D RTS
    let Some(t) = m.pull_return() else { return out(m, left - 34, a, x, y, n | f & !NZ, 0x968D) }; return to(m, left - 40, a, x, y, n | f & !NZ, t);
}

/// Digdogger_ChangeSpeed
pub(super) fn u968e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x968E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 968E LDA $045E,X
    let t = m.w(x + 0x045E); left -= (x + 0x5E >> 8) as i32;
    a = t; n = t;
    // 9691 JSR $E5E2
    m.push(0x96); m.push(0x93);
    return bank7::ue5e2(m, left - 10, a, x, y, n | f & !NZ);
}

/// Digdogger_SpeedUp
pub(super) fn u9698(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x9698); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9698 INC $041F,X
    let i = x + 0x041F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 969B BNE $96A0
    if n & 0xFF != 0 { return u96a0(m, left - 10, a, x, y, n | f & !NZ); }
    // 969D INC $042C,X
    let i = x + 0x042C; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u96a0(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn u96a0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 36 { return out(m, left, a, x, y, f, 0x96A0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 96A0 LDA $041F,X
    let t = m.w(x + 0x041F); left -= (x + 0x1F >> 8) as i32;
    a = t; n = t;
    // 96A3 CMP $0437,X
    let t = m.w(x + 0x0437); left -= (x + 0x37 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 96A6 BNE $96EA
    if n & 0xFF != 0 { return u96ea(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 96A8 LDA $042C,X
    let t = m.w(x + 0x042C); left -= (x + 0x2C >> 8) as i32;
    a = t; n = t;
    // 96AB CMP $0444,X
    let t = m.w(x + 0x0444); left -= (x + 0x44 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 96AE BNE $96EA
    if n & 0xFF != 0 { return u96ea(m, left - 21, a, x, y, n | c << 16 | f & V); }
    // 96B0 INC $045E,X
    let i = x + 0x045E; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 96B3 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // 96B5 JMP $96DA
    return u96da(m, left - 32, a, x, y, n | c << 16 | f & V);
}

/// Digdogger_SlowDown
pub(super) fn u96b8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x96B8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 96B8 DEC $041F,X
    let i = x + 0x041F; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 96BB LDA $041F,X
    let t = m.w(x + 0x041F); left -= (x + 0x1F >> 8) as i32;
    a = t; n = t;
    // 96BE CMP #$FF
    let t = 0xFF;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 96C0 BNE $96C5
    if n & 0xFF != 0 { return u96c5(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // 96C2 DEC $042C,X
    let i = x + 0x042C; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return u96c5(m, left - 22, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u96c5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0x96C5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 96C5 LDA $041F,X
    let t = m.w(x + 0x041F); left -= (x + 0x1F >> 8) as i32;
    a = t; n = t;
    // 96C8 CMP $0437,X
    let t = m.w(x + 0x0437); left -= (x + 0x37 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 96CB BNE $96EA
    if n & 0xFF != 0 { return u96ea(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 96CD LDA $042C,X
    let t = m.w(x + 0x042C); left -= (x + 0x2C >> 8) as i32;
    a = t; n = t;
    // 96D0 CMP $0444,X
    let t = m.w(x + 0x0444); left -= (x + 0x44 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 96D3 BNE $96EA
    if n & 0xFF != 0 { return u96ea(m, left - 21, a, x, y, n | c << 16 | f & V); }
    // 96D5 DEC $045E,X
    let i = x + 0x045E; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 96D8 LDA #$80
    let t = 0x80;
    a = t; n = t;
    return u96da(m, left - 29, a, x, y, n | c << 16 | f & V);
}

/// Digdogger_SetTargetSpeed
pub(super) fn u96da(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0x96DA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 96DA STA $0437,X
    m.set_w(x + 0x0437, a);
    // 96DD LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 96DF STA $0444,X
    m.set_w(x + 0x0444, a);
    // 96E2 LDA $046B,X
    let t = m.w(x + 0x046B); left -= (x + 0x6B >> 8) as i32;
    a = t; n = t;
    // 96E5 BEQ $96EA
    if n & 0xFF == 0 { return u96ea(m, left - 19, a, x, y, n | f & !NZ); }
    // 96E7 INC $0444,X
    let i = x + 0x0444; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u96ea(m, left - 25, a, x, y, n | f & !NZ);
}

/// Digdogger_ChangeSpeed_Return
pub(super) fn u96ea(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x96EA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 96EA RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x96EA) }; return to(m, left - 6, a, x, y, f, t);
}

/// Digdogger_Move
pub(super) fn u96eb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 56 { return out(m, left, a, x, y, f, 0x96EB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 96EB LDA $041F,X
    let t = m.w(x + 0x041F); left -= (x + 0x1F >> 8) as i32;
    a = t; n = t;
    // 96EE AND #$E0
    let t = 0xE0;
    a &= t; n = a;
    // 96F0 CLC
    c = 0;
    // 96F1 ADC $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 96F4 STA $0412,X
    m.set_w(x + 0x0412, a);
    // 96F7 LDA $042C,X
    let t = m.w(x + 0x042C); left -= (x + 0x2C >> 8) as i32;
    a = t; n = t;
    // 96FA ADC #$00
    let t = 0x00;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 96FC STA $03
    m.set_w(0x03, a);
    // 96FE LDA #$A1
    let t = 0xA1;
    a = t; n = t;
    // 9700 STA $02
    m.set_w(0x02, a);
    // 9702 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 9704 BIT $02
    let t = m.w(0x02);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // 9706 BEQ $970F
    if n & 0xFF == 0 { return u970f(m, left - 41, a, x, y, n | c << 16 | v); }
    // 9708 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 970A CLC
    c = 0;
    // 970B ADC $03
    let t = m.w(0x03);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 970D STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    return u970f(m, left - 53, a, x, y, n | c << 16 | v);
}

/// Digdogger_Move@Left
pub(super) fn u970f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x970F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 970F LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 9711 ASL $02
    let i = 0x02; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    // 9713 BIT $02
    let t = m.w(0x02);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // 9715 BEQ $971D
    if n & 0xFF == 0 { return u971d(m, left - 15, a, x, y, n | c << 16 | v); }
    // 9717 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 9719 SBC $03
    let t = m.w(0x03);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 971B STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    return u971d(m, left - 25, a, x, y, n | c << 16 | v);
}

/// Digdogger_Move@Down
pub(super) fn u971d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x971D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 971D LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 971F ASL $02
    let i = 0x02; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    // 9721 BIT $02
    let t = m.w(0x02);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // 9723 BEQ $972B
    if n & 0xFF == 0 { return u972b(m, left - 15, a, x, y, n | c << 16 | v); }
    // 9725 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 9727 ADC $03
    let t = m.w(0x03);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9729 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    return u972b(m, left - 25, a, x, y, n | c << 16 | v);
}

/// Digdogger_Move@Up
pub(super) fn u972b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x972B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 972B LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 972D ASL $02
    let i = 0x02; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    // 972F BIT $02
    let t = m.w(0x02);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // 9731 BEQ $9739
    if n & 0xFF == 0 { return u9739(m, left - 15, a, x, y, n | c << 16 | v); }
    // 9733 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 9735 SBC $03
    let t = m.w(0x03);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9737 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    return u9739(m, left - 25, a, x, y, n | c << 16 | v);
}

/// Digdogger_Move@End
pub(super) fn u9739(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x9739); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9739 JMP $FA93
    return bank7::ufa93(m, left - 3, a, x, y, f);
}

/// Digdogger_Draw
pub(super) fn u9748(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9748); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9748 LDA #$06
    let t = 0x06;
    a = t; n = t;
    // 974A JSR $FA89
    m.push(0x97); m.push(0x4C);
    return bank7::ufa89(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u974d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x974D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 974D LDA $046B,X
    let t = m.w(x + 0x046B); left -= (x + 0x6B >> 8) as i32;
    a = t; n = t;
    // 9750 BNE $977D
    if n & 0xFF != 0 { return u977d(m, left - 7, a, x, y, n | f & !NZ); }
    // 9752 LDY #$00
    let t = 0x00;
    y = t; n = t;
    return u9754(m, left - 8, a, x, y, n | f & !NZ);
}

/// Digdogger_Draw@LoopPart
pub(super) fn u9754(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 39 { return out(m, left, a, x, y, f, 0x9754); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9754 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 9756 CLC
    c = 0;
    // 9757 ADC $973C,Y
    let t = m.p(y + 0x1173C); left -= (y + 0x3C >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 975A STA $00
    m.set_w(0x00, a);
    // 975C LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 975E CLC
    c = 0;
    // 975F ADC $9740,Y
    let t = m.p(y + 0x11740); left -= (y + 0x40 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9762 STA $01
    m.set_w(0x01, a);
    // 9764 LDA $9744,Y
    let t = m.p(y + 0x11744); left -= (y + 0x44 >> 8) as i32;
    a = t; n = t;
    // 9767 JSR $7988
    m.push(0x97); m.push(0x69);
    return to(m, left - 36, a, x, y, n | c << 16 | v, 0x7988);
}

pub(super) fn u976a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x976A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 976A TYA
    a = y; n = a;
    // 976B PHA
    m.push(a);
    // 976C AND #$01
    let t = 0x01;
    a &= t; n = a;
    // 976E STA $0F
    m.set_w(0x0F, a);
    // 9770 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9772 JSR $77DF
    m.push(0x97); m.push(0x74);
    return to(m, left - 18, a, x, y, n | f & !NZ, 0x77DF);
}

pub(super) fn u9775(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x9775); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9775 PLA
    a = m.pull(); n = a;
    // 9776 TAY
    y = a; n = y;
    // 9777 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 9778 CPY #$04
    let t = 0x04;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 977A BNE $9754
    if n & 0xFF != 0 { return u9754(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 977C RTS
    let Some(t) = m.pull_return() else { return out(m, left - 12, a, x, y, n | c << 16 | f & V, 0x977C) }; return to(m, left - 18, a, x, y, n | c << 16 | f & V, t);
}

/// Digdogger_Draw@DrawLittle
pub(super) fn u977d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x977D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 977D JSR $9AFB
    m.push(0x97); m.push(0x7F);
    return u9afb(m, left - 6, a, x, y, f);
}

pub(super) fn u9780(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9780); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9780 LDA $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    a = t; n = t;
    // 9783 JMP $77DB
    return to(m, left - 7, a, x, y, n | f & !NZ, 0x77DB);
}

/// Aquamentus_Update
pub(super) fn u9786(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x9786); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9786 LDA $066C
    let t = m.w(0x66C);
    a = t; n = t;
    // 9789 BNE $9791
    if n & 0xFF != 0 { return u9791(m, left - 7, a, x, y, n | f & !NZ); }
    // 978B JSR $97A2
    m.push(0x97); m.push(0x8D);
    return u97a2(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u978e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x978E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 978E JSR $97EF
    m.push(0x97); m.push(0x90);
    return u97ef(m, left - 6, a, x, y, f);
}

pub(super) fn u9791(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9791); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9791 JSR $984C
    m.push(0x97); m.push(0x93);
    return u984c(m, left - 6, a, x, y, f);
}

pub(super) fn u9794(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9794); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9794 JSR $79D0
    m.push(0x97); m.push(0x96);
    return to(m, left - 6, a, x, y, f, 0x79D0);
}

pub(super) fn u9797(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9797); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9797 JSR $8000
    m.push(0x97); m.push(0x99);
    return u8000(m, left - 6, a, x, y, f);
}

/// Obj_PlayBossDeathCryAndResetShove
pub(super) fn u979a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x979A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 979A JSR $800D
    m.push(0x97); m.push(0x9C);
    return u800d(m, left - 6, a, x, y, f);
}

pub(super) fn u979d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x979D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 979D JMP $EEE4
    return bank7::ueee4(m, left - 3, a, x, y, f);
}

/// Aquamentus_Move
pub(super) fn u97a2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 43 { return out(m, left, a, x, y, f, 0x97A2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 97A2 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 97A5 BNE $97B9
    if n & 0xFF != 0 { return u97b9(m, left - 7, a, x, y, n | f & !NZ); }
    // 97A7 LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // 97A9 PHA
    m.push(a);
    // 97AA AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 97AC ORA #$07
    let t = 0x07;
    a |= t; n = a;
    // 97AE STA $0394,X
    m.set_w(x + 0x0394, a);
    // 97B1 PLA
    a = m.pull(); n = a;
    // 97B2 AND #$01
    let t = 0x01;
    a &= t; n = a;
    // 97B4 TAY
    y = a; n = y;
    // 97B5 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 97B6 STY $98,X
    m.set_w(x + 0x98 & 0xFF, y);
    // 97B8 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 36, a, x, y, n | f & !NZ, 0x97B8) }; return to(m, left - 42, a, x, y, n | f & !NZ, t);
}

/// Aquamentus_Move@Move
pub(super) fn u97b9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0x97B9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 97B9 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 97BB AND #$07
    let t = 0x07;
    a &= t; n = a;
    // 97BD BNE $97EE
    if n & 0xFF != 0 { return u97ee(m, left - 8, a, x, y, n | f & !NZ); }
    // 97BF LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 97C1 CMP #$88
    let t = 0x88;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 97C3 BCS $97CF
    if c != 0 { return u97cf(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // 97C5 LDA #$88
    let t = 0x88;
    a = t; n = t;
    // 97C7 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 97C9 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 97CB STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 97CD BNE $97DB
    if n & 0xFF != 0 { return u97db(m, left - 30, a, x, y, n | c << 16 | f & V); }
    return u97cf(m, left - 29, a, x, y, n | c << 16 | f & V);
}

/// Aquamentus_Move@CheckRightLimit
pub(super) fn u97cf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x97CF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 97CF CMP #$C8
    let t = 0xC8;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 97D1 BCC $97E0
    if c == 0 { return u97e0(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 97D3 LDA #$C7
    let t = 0xC7;
    a = t; n = t;
    // 97D5 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 97D7 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 97D9 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    return u97db(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Aquamentus_Move@SetRemainingDistance
pub(super) fn u97db(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x97DB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 97DB LDA #$07
    let t = 0x07;
    a = t; n = t;
    // 97DD STA $0394,X
    m.set_w(x + 0x0394, a);
    return u97e0(m, left - 7, a, x, y, n | f & !NZ);
}

/// Aquamentus_Move@ApplySpeed
pub(super) fn u97e0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x97E0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 97E0 LDY $98,X
    let t = m.w(x + 0x98 & 0xFF);
    y = t; n = t;
    // 97E2 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 97E3 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 97E5 CLC
    c = 0;
    // 97E6 ADC $97A0,Y
    let t = m.p(y + 0x117A0); left -= (y + 0xA0 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 97E9 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 97EB DEC $0394,X
    let i = x + 0x0394; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return u97ee(m, left - 27, a, x, y, n | c << 16 | v);
}

/// Aquamentus_Move@Exit
pub(super) fn u97ee(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x97EE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 97EE RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x97EE) }; return to(m, left - 6, a, x, y, f, t);
}

/// Aquamentus_Shoot
pub(super) fn u97ef(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x97EF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 97EF LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // 97F1 BNE $9812
    if n & 0xFF != 0 { return u9812(m, left - 8, a, x, y, n | f & !NZ); }
    // 97F3 LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // 97F5 ORA #$70
    let t = 0x70;
    a |= t; n = a;
    // 97F7 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // 97F9 JSR $982F
    m.push(0x97); m.push(0xFB);
    return u982f(m, left - 22, a, x, y, n | f & !NZ);
}

pub(super) fn u97fc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x97FC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 97FC LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 97FE STA $0478,Y
    m.set_w(y + 0x0478, a);
    // 9801 JSR $982F
    m.push(0x98); m.push(0x03);
    return u982f(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn u9804(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x9804); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9804 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 9806 STA $0478,Y
    m.set_w(y + 0x0478, a);
    // 9809 JSR $982F
    m.push(0x98); m.push(0x0B);
    return u982f(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn u980c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x980C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 980C LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 980E STA $0478,Y
    m.set_w(y + 0x0478, a);
    // 9811 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 7, a, x, y, n | f & !NZ, 0x9811) }; return to(m, left - 13, a, x, y, n | f & !NZ, t);
}

/// Aquamentus_Shoot@SpreadOutFireballs
pub(super) fn u9812(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x9812); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9812 LDX #$0B
    let t = 0x0B;
    x = t; n = t;
    return u9814(m, left - 2, a, x, y, n | f & !NZ);
}

/// Aquamentus_Shoot@LoopObject
pub(super) fn u9814(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0x9814); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9814 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // 9817 CMP #$55
    let t = 0x55;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9819 BNE $9828
    if n & 0xFF != 0 { return u9828(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 981B LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 981D LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 981E BCS $9828
    if c != 0 { return u9828(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // 9820 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 9822 CLC
    c = 0;
    // 9823 ADC $0478,X
    let t = m.w(x + 0x0478); left -= (x + 0x78 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9826 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    return u9828(m, left - 29, a, x, y, n | c << 16 | v);
}

/// Aquamentus_Shoot@NextLoopObject
pub(super) fn u9828(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x9828); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9828 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // 9829 BPL $9814
    if n & N == 0 { return u9814(m, left - 5, a, x, y, n | f & !NZ); }
    // 982B LDX $0340
    let t = m.w(0x340);
    x = t; n = t;
    // 982E RTS
    let Some(t) = m.pull_return() else { return out(m, left - 8, a, x, y, n | f & !NZ, 0x982E) }; return to(m, left - 14, a, x, y, n | f & !NZ, t);
}

/// Fireball_ShootType55
pub(super) fn u982f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x982F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 982F LDA #$55
    let t = 0x55;
    a = t; n = t;
    // 9831 JMP $82AF
    return u82af(m, left - 5, a, x, y, n | f & !NZ);
}

/// Aquamentus_Draw
pub(super) fn u984c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x984C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 984C LDY #$05
    let t = 0x05;
    y = t; n = t;
    // 984E LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 9850 AND #$10
    let t = 0x10;
    a &= t; n = a;
    // 9852 BNE $9856
    if n & 0xFF != 0 { return u9856(m, left - 10, a, x, y, n | f & !NZ); }
    // 9854 LDY #$0B
    let t = 0x0B;
    y = t; n = t;
    return u9856(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn u9856(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9856); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9856 STY $0A
    m.set_w(0x0A, y);
    // 9858 LDA #$05
    let t = 0x05;
    a = t; n = t;
    // 985A STA $0B
    m.set_w(0x0B, a);
    return u985c(m, left - 8, a, x, y, n | f & !NZ);
}

/// Aquamentus_Draw@LoopSprite
pub(super) fn u985c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 67 { return out(m, left, a, x, y, f, 0x985C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 985C LDY $0B
    let t = m.w(0x0B);
    y = t; n = t;
    // 985E LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 9860 CLC
    c = 0;
    // 9861 ADC $9846,Y
    let t = m.p(y + 0x11846); left -= (y + 0x46 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9864 STA $00
    m.set_w(0x00, a);
    // 9866 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 9868 CLC
    c = 0;
    // 9869 ADC $9840,Y
    let t = m.p(y + 0x11840); left -= (y + 0x40 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 986C STA $01
    m.set_w(0x01, a);
    // 986E LDA $04F0,X
    let t = m.w(x + 0x04F0); left -= (x + 0xF0 >> 8) as i32;
    a = t; n = t;
    // 9871 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 9873 EOR #$03
    let t = 0x03;
    a ^= t; n = a;
    // 9875 STA $03
    m.set_w(0x03, a);
    // 9877 LDY $0A
    let t = m.w(0x0A);
    y = t; n = t;
    // 9879 LDA $9834,Y
    let t = m.p(y + 0x11834); left -= (y + 0x34 >> 8) as i32;
    a = t; n = t;
    // 987C CMP $9834
    let t = m.p(0x11834);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 987F BNE $9889
    if n & 0xFF != 0 { return u9889(m, left - 54, a, x, y, n | c << 16 | v); }
    // 9881 LDY $28,X
    let t = m.w(x + 0x28 & 0xFF);
    y = t; n = t;
    // 9883 CPY #$20
    let t = 0x20;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 9885 BCS $9889
    if c != 0 { return u9889(m, left - 62, a, x, y, n | c << 16 | v); }
    // 9887 LDA #$C0
    let t = 0xC0;
    a = t; n = t;
    return u9889(m, left - 63, a, x, y, n | c << 16 | v);
}

/// Aquamentus_Draw@WriteSprite
pub(super) fn u9889(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9889); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9889 JSR $9893
    m.push(0x98); m.push(0x8B);
    return u9893(m, left - 6, a, x, y, f);
}

pub(super) fn u988c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x988C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 988C DEC $0A
    let i = 0x0A; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 988E DEC $0B
    let i = 0x0B; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 9890 BPL $985C
    if n & N == 0 { return u985c(m, left - 13, a, x, y, n | f & !NZ); }
    // 9892 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 12, a, x, y, n | f & !NZ, 0x9892) }; return to(m, left - 18, a, x, y, n | f & !NZ, t);
}

/// Sprite_WriteBossSprite
pub(super) fn u9893(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 37 { return out(m, left, a, x, y, f, 0x9893); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9893 PHA
    m.push(a);
    // 9894 LDY $0341
    let t = m.w(0x341);
    y = t; n = t;
    // 9897 LDA $77AB,Y
    let t = m.s(y + 0x17AB); left -= (y + 0xAB >> 8) as i32;
    a = t; n = t;
    // 989A TAY
    y = a; n = y;
    // 989B PLA
    a = m.pull(); n = a;
    // 989C STA $0201,Y
    m.set_w(y + 0x0201, a);
    // 989F LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 98A1 STA $0203,Y
    m.set_w(y + 0x0203, a);
    // 98A4 LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // 98A6 JMP $79AF
    return to(m, left - 36, a, x, y, n | f & !NZ, 0x79AF);
}

/// Dodongo_Update
pub(super) fn u98a9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x98A9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98A9 JSR $98BD
    m.push(0x98); m.push(0xAB);
    return u98bd(m, left - 6, a, x, y, f);
}

pub(super) fn u98ac(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x98AC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98AC JSR $995F
    m.push(0x98); m.push(0xAE);
    return u995f(m, left - 6, a, x, y, f);
}

pub(super) fn u98af(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x98AF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98AF JSR $99B9
    m.push(0x98); m.push(0xB1);
    return u99b9(m, left - 6, a, x, y, f);
}

pub(super) fn u98b2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x98B2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98B2 JMP $9A84
    return u9a84(m, left - 3, a, x, y, f);
}

/// Dodongo_UpdateState
pub(super) fn u98bd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x98BD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98BD LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 98BF JSR $E5E2
    m.push(0x98); m.push(0xC1);
    return bank7::ue5e2(m, left - 10, a, x, y, n | f & !NZ);
}

/// Dodongo_State0Move
pub(super) fn u98c8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x98C8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98C8 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 98CA LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 98CC AND #$0D
    let t = 0x0D;
    a &= t; n = a;
    // 98CE BEQ $98D9
    if n & 0xFF == 0 { return u98d9(m, left - 11, a, x, y, n | f & !NZ); }
    // 98D0 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 98D2 CLC
    c = 0;
    // 98D3 ADC #$10
    let t = 0x10;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 98D5 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 98D7 LDY #$F0
    let t = 0xF0;
    y = t; n = t;
    return u98d9(m, left - 24, a, x, y, n | c << 16 | v);
}

/// Dodongo_State0Move@Move
pub(super) fn u98d9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x98D9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98D9 TYA
    a = y; n = a;
    // 98DA PHA
    m.push(a);
    // 98DB LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 98DD STA $041F,X
    m.set_w(x + 0x041F, a);
    // 98E0 JSR $8094
    m.push(0x98); m.push(0xE2);
    return u8094(m, left - 18, a, x, y, n | f & !NZ);
}

pub(super) fn u98e3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x98E3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98E3 PLA
    a = m.pull(); n = a;
    // 98E4 CLC
    c = 0;
    // 98E5 ADC $70,X
    let t = m.w(x + 0x70 & 0xFF);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 98E7 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 98E9 CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 98EB BCS $98F1
    if c != 0 { return u98f1(m, left - 19, a, x, y, n | c << 16 | v); }
    // 98ED LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 98EF STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    return u98f1(m, left - 24, a, x, y, n | c << 16 | v);
}

pub(super) fn u98f1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x98F1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98F1 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x98F1) }; return to(m, left - 6, a, x, y, f, t);
}

/// Dodongo_State2Stunned
pub(super) fn u98f2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x98F2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98F2 LDY $003D,X
    let t = m.w(x + 0x003D); left -= (x + 0x3D >> 8) as i32;
    y = t; n = t;
    // 98F5 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 98F6 BEQ $9958
    if n & 0xFF == 0 { return u9958(m, left - 10, a, x, y, n | f & !NZ); }
    // 98F8 BPL $98FF
    if n & N == 0 { return u98ff(m, left - 11, a, x, y, n | f & !NZ); }
    // 98FA LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 98FC STA $003D,X
    m.set_w(x + 0x003D, a);
    return u98ff(m, left - 17, a, x, y, n | f & !NZ);
}

pub(super) fn u98ff(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x98FF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98FF RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x98FF) }; return to(m, left - 6, a, x, y, f, t);
}

/// Dodongo_State1Bloated
pub(super) fn u9900(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x9900); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9900 LDA $042C,X
    let t = m.w(x + 0x042C); left -= (x + 0x2C >> 8) as i32;
    a = t; n = t;
    // 9903 JSR $E5E2
    m.push(0x99); m.push(0x05);
    return bank7::ue5e2(m, left - 10, a, x, y, n | f & !NZ);
}

/// Dodongo_State1Bloated_Wait
pub(super) fn u9910(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 56 { return out(m, left, a, x, y, f, 0x9910); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9910 LDY $045E,X
    let t = m.w(x + 0x045E); left -= (x + 0x5E >> 8) as i32;
    y = t; n = t;
    // 9913 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 9914 BEQ $9938
    if n & 0xFF == 0 { return u9938(m, left - 9, a, x, y, n | f & !NZ); }
    // 9916 BPL $994E
    if n & N == 0 { return u994e(m, left - 11, a, x, y, n | f & !NZ); }
    // 9918 LDY $042C,X
    let t = m.w(x + 0x042C); left -= (x + 0x2C >> 8) as i32;
    y = t; n = t;
    // 991B LDA $98BA,Y
    let t = m.p(y + 0x118BA); left -= (y + 0xBA >> 8) as i32;
    a = t; n = t;
    // 991E STA $045E,X
    m.set_w(x + 0x045E, a);
    // 9921 CPY #$00
    let t = 0x00;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 9923 BNE $994E
    if n & 0xFF != 0 { return u994e(m, left - 28, a, x, y, n | c << 16 | f & V); }
    // 9925 LDY #$10
    let t = 0x10;
    y = t; n = t;
    // 9927 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9929 STA $00AC,Y
    m.set_w(y + 0x00AC, a);
    // 992C LDA $0437,X
    let t = m.w(x + 0x0437); left -= (x + 0x37 >> 8) as i32;
    a = t; n = t;
    // 992F CLC
    c = 0;
    // 9930 ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9932 STA $0437,X
    m.set_w(x + 0x0437, a);
    // 9935 JMP $994E
    return u994e(m, left - 52, a, x, y, n | c << 16 | v);
}

/// Dodongo_State1Bloated_Wait@AdvanceSubstate
pub(super) fn u9938(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 32 { return out(m, left, a, x, y, f, 0x9938); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9938 INC $042C,X
    let i = x + 0x042C; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 993B LDA $042C,X
    let t = m.w(x + 0x042C); left -= (x + 0x2C >> 8) as i32;
    a = t; n = t;
    // 993E CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9940 BCC $994E
    if c == 0 { return u994e(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // 9942 LDY $0437,X
    let t = m.w(x + 0x0437); left -= (x + 0x37 >> 8) as i32;
    y = t; n = t;
    // 9945 CPY #$02
    let t = 0x02;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 9947 BCS $994E
    if c != 0 { return u994e(m, left - 24, a, x, y, n | c << 16 | f & V); }
    // 9949 LDA #$04
    let t = 0x04;
    a = t; n = t;
    // 994B STA $042C,X
    m.set_w(x + 0x042C, a);
    return u994e(m, left - 30, a, x, y, n | c << 16 | f & V);
}

/// Dodongo_State1Bloated_DecTimer
pub(super) fn u994e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x994E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 994E DEC $045E,X
    let i = x + 0x045E; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 9951 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 7, a, x, y, n | f & !NZ, 0x9951) }; return to(m, left - 13, a, x, y, n | f & !NZ, t);
}

/// Dodongo_State1Bloated_Die
pub(super) fn u9952(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9952); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9952 JSR $FEA6
    m.push(0x99); m.push(0x54);
    return bank7::ufea6(m, left - 6, a, x, y, f);
}

pub(super) fn u9955(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9955); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9955 JSR $B010
    m.push(0x99); m.push(0x57);
    return ub010(m, left - 6, a, x, y, f);
}

/// Dodongo_State1Bloated_End
pub(super) fn u9958(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9958); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9958 JSR $F855
    m.push(0x99); m.push(0x5A);
    return bank7::uf855(m, left - 6, a, x, y, f);
}

pub(super) fn u995b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x995B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 995B STA $042C,X
    m.set_w(x + 0x042C, a);
    // 995E RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, f, 0x995E) }; return to(m, left - 11, a, x, y, f, t);
}

/// Dodongo_CheckCollisions
pub(super) fn u995f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x995F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 995F JSR $998A
    m.push(0x99); m.push(0x61);
    return u998a(m, left - 6, a, x, y, f);
}

pub(super) fn u9962(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 36 { return out(m, left, a, x, y, f, 0x9962); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9962 LDA $04F0,X
    let t = m.w(x + 0x04F0); left -= (x + 0xF0 >> 8) as i32;
    a = t; n = t;
    // 9965 BNE $9980
    if n & 0xFF != 0 { return u9980(m, left - 7, a, x, y, n | f & !NZ); }
    // 9967 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 9969 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 996B BCS $9989
    if c != 0 { return u9989(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 996D LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 996F PHA
    m.push(a);
    // 9970 CLC
    c = 0;
    // 9971 ADC #$10
    let t = 0x10;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9973 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 9975 JSR $998A
    m.push(0x99); m.push(0x77);
    return u998a(m, left - 35, a, x, y, n | c << 16 | v);
}

pub(super) fn u9978(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x9978); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9978 PLA
    a = m.pull(); n = a;
    // 9979 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 997B LDA $04F0,X
    let t = m.w(x + 0x04F0); left -= (x + 0xF0 >> 8) as i32;
    a = t; n = t;
    // 997E BEQ $9989
    if n & 0xFF == 0 { return u9989(m, left - 15, a, x, y, n | f & !NZ); }
    return u9980(m, left - 14, a, x, y, n | f & !NZ);
}

/// Dodongo_CheckCollisions@Die
pub(super) fn u9980(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9980); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9980 JSR $9952
    m.push(0x99); m.push(0x82);
    return u9952(m, left - 6, a, x, y, f);
}

pub(super) fn u9983(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9983); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9983 LDA #$0A
    let t = 0x0A;
    a = t; n = t;
    // 9985 STA $50
    m.set_w(0x50, a);
    // 9987 STA $51
    m.set_w(0x51, a);
    return u9989(m, left - 8, a, x, y, n | f & !NZ);
}

/// Dodongo_CheckCollisions_Return
pub(super) fn u9989(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9989); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9989 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9989) }; return to(m, left - 6, a, x, y, f, t);
}

/// Dodongo_CheckCollisionsStandardSize
pub(super) fn u998a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x998A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 998A LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 998C STA $04B2,X
    m.set_w(x + 0x04B2, a);
    // 998F JSR $79D0
    m.push(0x99); m.push(0x91);
    return to(m, left - 13, a, x, y, n | f & !NZ, 0x79D0);
}

pub(super) fn u9992(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x9992); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9992 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 9994 CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9996 BNE $9989
    if n & 0xFF != 0 { return u9989(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 9998 LDA #$FE
    let t = 0xFE;
    a = t; n = t;
    // 999A STA $04B2,X
    m.set_w(x + 0x04B2, a);
    // 999D JSR $7A2D
    m.push(0x99); m.push(0x9F);
    return to(m, left - 21, a, x, y, n | c << 16 | f & V, 0x7A2D);
}

pub(super) fn u99a0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x99A0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 99A0 LDY #$0D
    let t = 0x0D;
    y = t; n = t;
    // 99A2 JMP $7D29
    return to(m, left - 5, a, x, y, n | f & !NZ, 0x7D29);
}

/// Dodongo_CheckBombHit
pub(super) fn u99b9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x99B9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 99B9 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 99BB BNE $99FA
    if n & 0xFF != 0 { return u99fa(m, left - 7, a, x, y, n | f & !NZ); }
    // 99BD LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 99BF CLC
    c = 0;
    // 99C0 ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 99C2 LDY $98,X
    let t = m.w(x + 0x98 & 0xFF);
    y = t; n = t;
    // 99C4 CPY #$04
    let t = 0x04;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 99C6 BCS $99CA
    if c != 0 { return u99ca(m, left - 23, a, x, y, n | c << 16 | v); }
    // 99C8 ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return u99ca(m, left - 24, a, x, y, n | c << 16 | v);
}

pub(super) fn u99ca(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 57 { return out(m, left, a, x, y, f, 0x99CA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 99CA STA $00
    m.set_w(0x00, a);
    // 99CC LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 99CE ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 99D0 STA $01
    m.set_w(0x01, a);
    // 99D2 LDY #$10
    let t = 0x10;
    y = t; n = t;
    // 99D4 LDA $0070,Y
    let t = m.w(y + 0x0070); left -= (y + 0x70 >> 8) as i32;
    a = t; n = t;
    // 99D7 ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 99D9 STA $02
    m.set_w(0x02, a);
    // 99DB LDA $0084,Y
    let t = m.w(y + 0x0084); left -= (y + 0x84 >> 8) as i32;
    a = t; n = t;
    // 99DE ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 99E0 STA $03
    m.set_w(0x03, a);
    // 99E2 LDA $00AC,Y
    let t = m.w(y + 0x00AC); left -= (y + 0xAC >> 8) as i32;
    a = t; n = t;
    // 99E5 BEQ $99FA
    if n & 0xFF == 0 { return u99fa(m, left - 39, a, x, y, n | c << 16 | v); }
    // 99E7 CMP #$12
    let t = 0x12;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 99E9 BEQ $99FB
    if n & 0xFF == 0 { return u99fb(m, left - 43, a, x, y, n | c << 16 | v); }
    // 99EB CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 99ED BCS $99FA
    if c != 0 { return u99fa(m, left - 47, a, x, y, n | c << 16 | v); }
    // 99EF LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 99F1 JSR $9A32
    m.push(0x99); m.push(0xF3);
    return u9a32(m, left - 54, a, x, y, n | c << 16 | v);
}

pub(super) fn u99f4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x99F4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 99F4 BNE $99FA
    if n & 0xFF != 0 { return u99fa(m, left - 3, a, x, y, f); }
    // 99F6 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 99F8 STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    return u99fa(m, left - 8, a, x, y, n | f & !NZ);
}

/// Dodongo_CheckBombHit@Exit
pub(super) fn u99fa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x99FA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 99FA RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x99FA) }; return to(m, left - 6, a, x, y, f, t);
}

/// Dodongo_TryEatBomb
pub(super) fn u99fb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x99FB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 99FB LDY #$01
    let t = 0x01;
    y = t; n = t;
    // 99FD JSR $9A32
    m.push(0x99); m.push(0xFF);
    return u9a32(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u9a00(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x9A00); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9A00 BNE $9A2D
    if n & 0xFF != 0 { return u9a2d(m, left - 3, a, x, y, f); }
    // 9A02 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 9A04 STA $00
    m.set_w(0x00, a);
    // 9A06 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 9A08 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9A09 TAY
    y = a; n = y;
    // 9A0A LDA $04
    let t = m.w(0x04);
    a = t; n = t;
    return u9a0c(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Dodongo_TryEatBomb@LoopLimit
pub(super) fn u9a0c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 52 { return out(m, left, a, x, y, f, 0x9A0C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9A0C CMP $99A5,Y
    let t = m.p(y + 0x119A5); left -= (y + 0xA5 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9A0F BMI $9A2D
    if n & N != 0 { return u9a2d(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // 9A11 CMP $99AA,Y
    let t = m.p(y + 0x119AA); left -= (y + 0xAA >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9A14 BPL $9A2D
    if n & N == 0 { return u9a2d(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 9A16 TYA
    a = y; n = a;
    // 9A17 CLC
    c = 0;
    // 9A18 ADC #$0A
    let t = 0x0A;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9A1A TAY
    y = a; n = y;
    // 9A1B LDA $05
    let t = m.w(0x05);
    a = t; n = t;
    // 9A1D DEC $00
    let i = 0x00; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 9A1F BPL $9A0C
    if n & N == 0 { return u9a0c(m, left - 31, a, x, y, n | c << 16 | v); }
    // 9A21 INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9A23 LDY #$10
    let t = 0x10;
    y = t; n = t;
    // 9A25 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9A27 STA $00AC,Y
    m.set_w(y + 0x00AC, a);
    // 9A2A STA $042C,X
    m.set_w(x + 0x042C, a);
    return u9a2d(m, left - 50, a, x, y, n | c << 16 | v);
}

/// Dodongo_TryEatBomb@Exit
pub(super) fn u9a2d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9A2D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9A2D RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9A2D) }; return to(m, left - 6, a, x, y, f, t);
}

/// Dodongo_IsBombInRange
pub(super) fn u9a32(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x9A32); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9A32 LDA $9A2E,Y
    let t = m.p(y + 0x11A2E); left -= (y + 0x2E >> 8) as i32;
    a = t; n = t;
    // 9A35 STA $06
    m.set_w(0x06, a);
    // 9A37 LDA $9A30,Y
    let t = m.p(y + 0x11A30); left -= (y + 0x30 >> 8) as i32;
    a = t; n = t;
    // 9A3A STA $07
    m.set_w(0x07, a);
    // 9A3C LDA #$03
    let t = 0x03;
    a = t; n = t;
    // 9A3E STA $08
    m.set_w(0x08, a);
    // 9A40 LDY #$01
    let t = 0x01;
    y = t; n = t;
    return u9a42(m, left - 21, a, x, y, n | f & !NZ);
}

/// Dodongo_IsBombInRange@LoopAxis
pub(super) fn u9a42(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0x9A42); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9A42 LDA $0000,Y
    let t = m.w(y + 0x0000);
    a = t; n = t;
    // 9A45 SEC
    c = 1;
    // 9A46 SBC $0002,Y
    let t = m.w(y + 0x0002); left -= (y + 0x02 >> 8) as i32;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9A49 CMP $06
    let t = m.w(0x06);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9A4B BPL $9A56
    if n & N == 0 { return u9a56(m, left - 16, a, x, y, n | c << 16 | v); }
    // 9A4D CMP $07
    let t = m.w(0x07);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9A4F BMI $9A56
    if n & N != 0 { return u9a56(m, left - 21, a, x, y, n | c << 16 | v); }
    // 9A51 STA $0004,Y
    m.set_w(y + 0x0004, a);
    // 9A54 LSR $08
    let i = 0x08; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    return u9a56(m, left - 30, a, x, y, n | c << 16 | v);
}

/// Dodongo_IsBombInRange@NextAxis
pub(super) fn u9a56(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x9A56); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9A56 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 9A57 BPL $9A42
    if n & N == 0 { return u9a42(m, left - 5, a, x, y, n | f & !NZ); }
    // 9A59 LDA $08
    let t = m.w(0x08);
    a = t; n = t;
    // 9A5B RTS
    let Some(t) = m.pull_return() else { return out(m, left - 7, a, x, y, n | f & !NZ, 0x9A5B) }; return to(m, left - 13, a, x, y, n | f & !NZ, t);
}

/// Dodongo_Draw
pub(super) fn u9a84(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9A84); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9A84 JSR $9AFB
    m.push(0x9A); m.push(0x86);
    return u9afb(m, left - 6, a, x, y, f);
}

pub(super) fn u9a87(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 48 { return out(m, left, a, x, y, f, 0x9A87); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9A87 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 9A89 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9A8A STA $00
    m.set_w(0x00, a);
    // 9A8C LDY $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    y = t; n = t;
    // 9A8E BEQ $9AB6
    if n & 0xFF == 0 { return u9ab6(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // 9A90 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 9A92 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 9A93 BNE $9AB8
    if n & 0xFF != 0 { return u9ab8(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // 9A95 LDY $042C,X
    let t = m.w(x + 0x042C); left -= (x + 0x2C >> 8) as i32;
    y = t; n = t;
    // 9A98 BEQ $9AB6
    if n & 0xFF == 0 { return u9ab6(m, left - 28, a, x, y, n | c << 16 | f & V); }
    // 9A9A CPY #$02
    let t = 0x02;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 9A9C BEQ $9AAB
    if n & 0xFF == 0 { return u9aab(m, left - 32, a, x, y, n | c << 16 | f & V); }
    // 9A9E CPY #$03
    let t = 0x03;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 9AA0 BEQ $9AAB
    if n & 0xFF == 0 { return u9aab(m, left - 36, a, x, y, n | c << 16 | f & V); }
    // 9AA2 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // 9AA4 CLC
    c = 0;
    // 9AA5 ADC #$14
    let t = 0x14;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9AA7 TAY
    y = a; n = y;
    // 9AA8 JMP $9AC3
    return u9ac3(m, left - 47, a, x, y, n | c << 16 | v);
}

/// Dodongo_Draw@DrawFlickering
pub(super) fn u9aab(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x9AAB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9AAB LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 9AAD AND #$02
    let t = 0x02;
    a &= t; n = a;
    // 9AAF BEQ $9B00
    if n & 0xFF == 0 { return u9b00(m, left - 9, a, x, y, n | f & !NZ); }
    // 9AB1 LDY $00
    let t = m.w(0x00);
    y = t; n = t;
    // 9AB3 JMP $9AC3
    return u9ac3(m, left - 13, a, x, y, n | f & !NZ);
}

/// Dodongo_Draw@DrawWalkingFast
pub(super) fn u9ab6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x9AB6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9AB6 LDA #$08
    let t = 0x08;
    a = t; n = t;
    return u9ab8(m, left - 2, a, x, y, n | f & !NZ);
}

/// Dodongo_Draw@DrawWalking
pub(super) fn u9ab8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x9AB8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9AB8 LDY $00
    let t = m.w(0x00);
    y = t; n = t;
    // 9ABA AND $15
    let t = m.w(0x15);
    a &= t; n = a;
    // 9ABC BEQ $9AC3
    if n & 0xFF == 0 { return u9ac3(m, left - 9, a, x, y, n | f & !NZ); }
    // 9ABE TYA
    a = y; n = a;
    // 9ABF CLC
    c = 0;
    // 9AC0 ADC #$05
    let t = 0x05;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9AC2 TAY
    y = a; n = y;
    return u9ac3(m, left - 16, a, x, y, n | c << 16 | v);
}

/// Dodongo_Draw@PrepareToDraw
pub(super) fn u9ac3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9AC3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9AC3 JSR $FA93
    m.push(0x9A); m.push(0xC5);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn u9ac6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x9AC6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9AC6 TYA
    a = y; n = a;
    // 9AC7 PHA
    m.push(a);
    // 9AC8 LDA $9A66,Y
    let t = m.p(y + 0x11A66); left -= (y + 0x66 >> 8) as i32;
    a = t; n = t;
    // 9ACB STA $0F
    m.set_w(0x0F, a);
    // 9ACD LDA $9A5C,Y
    let t = m.p(y + 0x11A5C); left -= (y + 0x5C >> 8) as i32;
    a = t; n = t;
    // 9AD0 CMP #$07
    let t = 0x07;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9AD2 BEQ $9AD8
    if n & 0xFF == 0 { return u9ad8(m, left - 21, a, x, y, n | c << 16 | f & V); }
    // 9AD4 CMP #$09
    let t = 0x09;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9AD6 BNE $9ADE
    if n & 0xFF != 0 { return u9ade(m, left - 25, a, x, y, n | c << 16 | f & V); }
    return u9ad8(m, left - 24, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9ad8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9AD8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9AD8 JSR $77DB
    m.push(0x9A); m.push(0xDA);
    return to(m, left - 6, a, x, y, f, 0x77DB);
}

pub(super) fn u9adb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x9ADB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9ADB JMP $9AE1
    return u9ae1(m, left - 3, a, x, y, f);
}

/// Dodongo_Draw@DrawNotMirrored
pub(super) fn u9ade(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9ADE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9ADE JSR $77DF
    m.push(0x9A); m.push(0xE0);
    return to(m, left - 6, a, x, y, f, 0x77DF);
}

/// Dodongo_Draw@DrawSecondHalf
pub(super) fn u9ae1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0x9AE1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9AE1 PLA
    a = m.pull(); n = a;
    // 9AE2 TAY
    y = a; n = y;
    // 9AE3 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 9AE5 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 9AE7 BEQ $9B00
    if n & 0xFF == 0 { return u9b00(m, left - 16, a, x, y, n | f & !NZ); }
    // 9AE9 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 9AEB CLC
    c = 0;
    // 9AEC ADC #$10
    let t = 0x10;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9AEE STA $00
    m.set_w(0x00, a);
    // 9AF0 JSR $9AFB
    m.push(0x9A); m.push(0xF2);
    return u9afb(m, left - 31, a, x, y, n | c << 16 | v);
}

pub(super) fn u9af3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9AF3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9AF3 LDA $9A5C,Y
    let t = m.p(y + 0x11A5C); left -= (y + 0x5C >> 8) as i32;
    a = t; n = t;
    // 9AF6 EOR #$01
    let t = 0x01;
    a ^= t; n = a;
    // 9AF8 JMP $77DF
    return to(m, left - 9, a, x, y, n | f & !NZ, 0x77DF);
}

/// Anim_SetSpriteDescriptorLevelPaletteRow
pub(super) fn u9afb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9AFB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9AFB LDA #$03
    let t = 0x03;
    a = t; n = t;
    // 9AFD JSR $7988
    m.push(0x9A); m.push(0xFF);
    return to(m, left - 8, a, x, y, n | f & !NZ, 0x7988);
}

/// Dodongo_Draw_Return
pub(super) fn u9b00(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9B00); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B00 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9B00) }; return to(m, left - 6, a, x, y, f, t);
}

/// Darknut_Init
pub(super) fn u9b20(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x9B20); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B20 LDA #$F6
    let t = 0xF6;
    a = t; n = t;
    // 9B22 STA $04B2,X
    m.set_w(x + 0x04B2, a);
    // 9B25 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 9B27 LDY $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    y = t; n = t;
    // 9B2A CPY #$0B
    let t = 0x0B;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 9B2C BEQ $9B30
    if n & 0xFF == 0 { return u9b30(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // 9B2E LDA #$28
    let t = 0x28;
    a = t; n = t;
    return u9b30(m, left - 19, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9b30(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9B30); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B30 STA $03BC,X
    m.set_w(x + 0x03BC, a);
    // 9B33 JMP $8025
    return u8025(m, left - 8, a, x, y, f);
}

/// Gibdo_Update
pub(super) fn u9b36(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9B36); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B36 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 9B38 JSR $806E
    m.push(0x9B); m.push(0x3A);
    return u806e(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u9b3b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9B3B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B3B JSR $79D0
    m.push(0x9B); m.push(0x3D);
    return to(m, left - 6, a, x, y, f, 0x79D0);
}

pub(super) fn u9b3e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9B3E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B3E LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 9B40 JSR $FA89
    m.push(0x9B); m.push(0x42);
    return bank7::ufa89(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u9b43(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9B43); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B43 JSR $FA72
    m.push(0x9B); m.push(0x45);
    return bank7::ufa72(m, left - 6, a, x, y, f);
}

pub(super) fn u9b46(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x9B46); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B46 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9B48 JMP $77DF
    return to(m, left - 5, a, x, y, n | f & !NZ, 0x77DF);
}

/// Darknut_Update
pub(super) fn u9b4b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9B4B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B4B LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 9B4D JSR $806E
    m.push(0x9B); m.push(0x4F);
    return u806e(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u9b50(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9B50); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B50 JSR $79D0
    m.push(0x9B); m.push(0x52);
    return to(m, left - 6, a, x, y, f, 0x79D0);
}

pub(super) fn u9b53(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x9B53); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B53 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9B55 STA $3D,X
    m.set_w(x + 0x3D & 0xFF, a);
    // 9B57 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 9B59 JSR $FA89
    m.push(0x9B); m.push(0x5B);
    return bank7::ufa89(m, left - 14, a, x, y, n | f & !NZ);
}

pub(super) fn u9b5c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x9B5C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B5C LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 9B5E CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9B60 BNE $9B64
    if n & 0xFF != 0 { return u9b64(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 9B62 INC $0F
    let i = 0x0F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u9b64(m, left - 13, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9b64(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x9B64); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B64 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9B65 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9B66 LDY $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    y = t; n = t;
    // 9B69 BEQ $9B76
    if n & 0xFF == 0 { return u9b76(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 9B6B CLC
    c = 0;
    // 9B6C ADC #$03
    let t = 0x03;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9B6E LDY $98,X
    let t = m.w(x + 0x98 & 0xFF);
    y = t; n = t;
    // 9B70 CPY #$08
    let t = 0x08;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 9B72 BNE $9B76
    if n & 0xFF != 0 { return u9b76(m, left - 23, a, x, y, n | c << 16 | v); }
    // 9B74 INC $0F
    let i = 0x0F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u9b76(m, left - 27, a, x, y, n | c << 16 | v);
}

/// Darknut_Update@Draw
pub(super) fn u9b76(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9B76); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B76 JSR $77DF
    m.push(0x9B); m.push(0x78);
    return to(m, left - 6, a, x, y, f, 0x77DF);
}

pub(super) fn u9b79(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9B79); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B79 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9B79) }; return to(m, left - 6, a, x, y, f, t);
}

/// PolsVoice_Update
pub(super) fn u9ba2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x9BA2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BA2 CPX #$01
    let t = 0x01;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // 9BA4 BNE $9BA6
    if n & 0xFF != 0 { return u9ba6(m, left - 5, a, x, y, n | c << 16 | f & V); }
    return u9ba6(m, left - 4, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9ba6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x9BA6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BA6 LDA $066C
    let t = m.w(0x66C);
    a = t; n = t;
    // 9BA9 ORA $3D,X
    let t = m.w(x + 0x3D & 0xFF);
    a |= t; n = a;
    // 9BAB BNE $9BFA
    if n & 0xFF != 0 { return u9bfa(m, left - 11, a, x, y, n | f & !NZ); }
    // 9BAD LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 9BAF LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9BB0 BCS $9C26
    if c != 0 { return u9c26(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // 9BB2 JSR $9CBD
    m.push(0x9B); m.push(0xB4);
    return u9cbd(m, left - 23, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9bb5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x9BB5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BB5 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 9BB7 BEQ $9BBF
    if n & 0xFF == 0 { return u9bbf(m, left - 7, a, x, y, n | f & !NZ); }
    // 9BB9 JSR $9C3A
    m.push(0x9B); m.push(0xBB);
    return u9c3a(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u9bbc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x9BBC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BBC JMP $9BCF
    return u9bcf(m, left - 3, a, x, y, f);
}

/// PolsVoice_Update@Walk
pub(super) fn u9bbf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0x9BBF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BBF LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 9BC2 BEQ $9BFD
    if n & 0xFF == 0 { return u9bfd(m, left - 7, a, x, y, n | f & !NZ); }
    // 9BC4 DEC $0394,X
    let i = x + 0x0394; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 9BC7 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 9BC9 CLC
    c = 0;
    // 9BCA ADC $9B84,Y
    let t = m.p(y + 0x11B84); left -= (y + 0x84 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9BCD STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    return u9bcf(m, left - 27, a, x, y, n | c << 16 | v);
}

/// PolsVoice_Update@CheckWalkability
pub(super) fn u9bcf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9BCF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BCF JSR $9C8F
    m.push(0x9B); m.push(0xD1);
    return u9c8f(m, left - 6, a, x, y, f);
}

pub(super) fn u9bd2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0x9BD2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BD2 BCC $9BFA
    if c == 0 { return u9bfa(m, left - 3, a, x, y, f); }
    // 9BD4 LDA $041F,X
    let t = m.w(x + 0x041F); left -= (x + 0x1F >> 8) as i32;
    a = t; n = t;
    // 9BD7 AND #$FC
    let t = 0xFC;
    a &= t; n = a;
    // 9BD9 CMP #$B0
    let t = 0xB0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9BDB BEQ $9BFD
    if n & 0xFF == 0 { return u9bfd(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 9BDD CMP #$F4
    let t = 0xF4;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9BDF BCS $9BFD
    if c != 0 { return u9bfd(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // 9BE1 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 9BE3 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 9BE5 BNE $9BF0
    if n & 0xFF != 0 { return u9bf0(m, left - 25, a, x, y, n | c << 16 | f & V); }
    // 9BE7 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 9BE9 EOR #$0C
    let t = 0x0C;
    a ^= t; n = a;
    // 9BEB STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 9BED JMP $9C26
    return u9c26(m, left - 37, a, x, y, n | c << 16 | f & V);
}

/// PolsVoice_Update@FlipHorizontally
pub(super) fn u9bf0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x9BF0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BF0 EOR #$03
    let t = 0x03;
    a ^= t; n = a;
    // 9BF2 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 9BF4 JSR $9CBD
    m.push(0x9B); m.push(0xF6);
    return u9cbd(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u9bf7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9BF7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BF7 JSR $9CBD
    m.push(0x9B); m.push(0xF9);
    return u9cbd(m, left - 6, a, x, y, f);
}

/// PolsVoice_Update@DrawAndCheckCollisions
pub(super) fn u9bfa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x9BFA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BFA JMP $9C26
    return u9c26(m, left - 3, a, x, y, f);
}

/// PolsVoice_Update@StartJump
pub(super) fn u9bfd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x9BFD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BFD LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 9BFF BNE $9C26
    if n & 0xFF != 0 { return u9c26(m, left - 7, a, x, y, n | f & !NZ); }
    // 9C01 INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9C03 LDY $98,X
    let t = m.w(x + 0x98 & 0xFF);
    y = t; n = t;
    // 9C05 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 9C06 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 9C08 CMP #$78
    let t = 0x78;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9C0A BCS $9C0E
    if c != 0 { return u9c0e(m, left - 27, a, x, y, n | c << 16 | f & V); }
    // 9C0C LDY #$03
    let t = 0x03;
    y = t; n = t;
    return u9c0e(m, left - 28, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9c0e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9C0E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C0E CMP #$A8
    let t = 0xA8;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9C10 BCC $9C14
    if c == 0 { return u9c14(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 9C12 LDY #$07
    let t = 0x07;
    y = t; n = t;
    return u9c14(m, left - 6, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9c14(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 32 { return out(m, left, a, x, y, f, 0x9C14); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C14 LDA $9B8E,Y
    let t = m.p(y + 0x11B8E); left -= (y + 0x8E >> 8) as i32;
    a = t; n = t;
    // 9C17 STA $0412,X
    m.set_w(x + 0x0412, a);
    // 9C1A LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 9C1C CLC
    c = 0;
    // 9C1D ADC $9B96,Y
    let t = m.p(y + 0x11B96); left -= (y + 0x96 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9C20 STA $042C,X
    m.set_w(x + 0x042C, a);
    // 9C23 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 9C24 STY $98,X
    m.set_w(x + 0x98 & 0xFF, y);
    return u9c26(m, left - 30, a, x, y, n | c << 16 | v);
}

/// PolsVoice_DrawAndCheckCollisions
pub(super) fn u9c26(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9C26); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C26 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 9C28 JSR $FA89
    m.push(0x9C); m.push(0x2A);
    return bank7::ufa89(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u9c2b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x9C2B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C2B LDA $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    a = t; n = t;
    // 9C2E JSR $77DB
    m.push(0x9C); m.push(0x30);
    return to(m, left - 10, a, x, y, n | f & !NZ, 0x77DB);
}

pub(super) fn u9c31(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x9C31); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C31 LDA #$FE
    let t = 0xFE;
    a = t; n = t;
    // 9C33 STA $04B2,X
    m.set_w(x + 0x04B2, a);
    // 9C36 JSR $79D0
    m.push(0x9C); m.push(0x38);
    return to(m, left - 13, a, x, y, n | f & !NZ, 0x79D0);
}

pub(super) fn u9c39(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9C39); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C39 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9C39) }; return to(m, left - 6, a, x, y, f, t);
}

/// PolsVoice_State1Jumping
pub(super) fn u9c3a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 132 { return out(m, left, a, x, y, f, 0x9C3A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C3A LDA $0444,X
    let t = m.w(x + 0x0444); left -= (x + 0x44 >> 8) as i32;
    a = t; n = t;
    // 9C3D CLC
    c = 0;
    // 9C3E ADC #$38
    let t = 0x38;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9C40 STA $0444,X
    m.set_w(x + 0x0444, a);
    // 9C43 LDA $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    a = t; n = t;
    // 9C46 ADC #$00
    let t = 0x00;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9C48 STA $0412,X
    m.set_w(x + 0x0412, a);
    // 9C4B CLC
    c = 0;
    // 9C4C ADC $84,X
    let t = m.w(x + 0x84 & 0xFF);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9C4E STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 9C50 LDA $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    a = t; n = t;
    // 9C53 BMI $9C8E
    if n & N != 0 { return u9c8e(m, left - 41, a, x, y, n | c << 16 | v); }
    // 9C55 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 9C57 CMP $042C,X
    let t = m.w(x + 0x042C); left -= (x + 0x2C >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9C5A BCC $9C8E
    if c == 0 { return u9c8e(m, left - 51, a, x, y, n | c << 16 | v); }
    // 9C5C LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9C5E STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // 9C60 STA $0444,X
    m.set_w(x + 0x0444, a);
    // 9C63 STA $0412,X
    m.set_w(x + 0x0412, a);
    // 9C66 LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // 9C68 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 9C6A TAY
    y = a; n = y;
    // 9C6B LDA $9B9E,Y
    let t = m.p(y + 0x11B9E); left -= (y + 0x9E >> 8) as i32;
    a = t; n = t;
    // 9C6E STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 9C70 LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // 9C72 AND #$40
    let t = 0x40;
    a &= t; n = a;
    // 9C74 ADC #$30
    let t = 0x30;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9C76 STA $0394,X
    m.set_w(x + 0x0394, a);
    // 9C79 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 9C7B CLC
    c = 0;
    // 9C7C ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9C7E AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 9C80 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 9C82 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 9C84 CLC
    c = 0;
    // 9C85 ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9C87 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 9C89 SEC
    c = 1;
    // 9C8A SBC #$03
    let t = 0x03;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9C8C STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    return u9c8e(m, left - 127, a, x, y, n | c << 16 | v);
}

/// PolsVoice_State1Jumping@Exit
pub(super) fn u9c8e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9C8E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C8E RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9C8E) }; return to(m, left - 6, a, x, y, f, t);
}

/// PolsVoice_IsSquareWalkable
pub(super) fn u9c8f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9C8F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C8F JSR $9CAE
    m.push(0x9C); m.push(0x91);
    return u9cae(m, left - 6, a, x, y, f);
}

pub(super) fn u9c92(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0x9C92); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C92 BCS $9CAD
    if c != 0 { return u9cad(m, left - 3, a, x, y, f); }
    // 9C94 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 9C96 PHA
    m.push(a);
    // 9C97 CLC
    c = 0;
    // 9C98 ADC #$0E
    let t = 0x0E;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9C9A STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 9C9C LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 9C9E PHA
    m.push(a);
    // 9C9F CLC
    c = 0;
    // 9CA0 ADC #$06
    let t = 0x06;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9CA2 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 9CA4 JSR $9CAE
    m.push(0x9C); m.push(0xA6);
    return u9cae(m, left - 38, a, x, y, n | c << 16 | v);
}

pub(super) fn u9ca7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x9CA7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9CA7 PLA
    a = m.pull(); n = a;
    // 9CA8 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 9CAA PLA
    a = m.pull(); n = a;
    // 9CAB STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    return u9cad(m, left - 16, a, x, y, n | f & !NZ);
}

/// PolsVoice_IsSquareWalkable@Exit
pub(super) fn u9cad(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9CAD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9CAD RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9CAD) }; return to(m, left - 6, a, x, y, f, t);
}

/// PolsVoice_GetCollidingTile
pub(super) fn u9cae(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9CAE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9CAE LDY #$00
    let t = 0x00;
    y = t; n = t;
    // 9CB0 JSR $EE10
    m.push(0x9C); m.push(0xB2);
    return bank7::uee10(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u9cb3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x9CB3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9CB3 LDA $049E,X
    let t = m.w(x + 0x049E); left -= (x + 0x9E >> 8) as i32;
    a = t; n = t;
    // 9CB6 CMP $034A
    let t = m.w(0x34A);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9CB9 STA $041F,X
    m.set_w(x + 0x041F, a);
    // 9CBC RTS
    let Some(t) = m.pull_return() else { return out(m, left - 13, a, x, y, n | c << 16 | f & V, 0x9CBC) }; return to(m, left - 19, a, x, y, n | c << 16 | f & V, t);
}

/// PolsVoice_MoveX
pub(super) fn u9cbd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x9CBD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9CBD LDY $98,X
    let t = m.w(x + 0x98 & 0xFF);
    y = t; n = t;
    // 9CBF DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 9CC0 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 9CC2 CLC
    c = 0;
    // 9CC3 ADC $9B7A,Y
    let t = m.p(y + 0x11B7A); left -= (y + 0x7A >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9CC6 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 9CC8 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 20, a, x, y, n | c << 16 | v, 0x9CC8) }; return to(m, left - 26, a, x, y, n | c << 16 | v, t);
}

/// LikeLike_Update
pub(super) fn u9cc9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x9CC9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9CC9 LDA $042C,X
    let t = m.w(x + 0x042C); left -= (x + 0x2C >> 8) as i32;
    a = t; n = t;
    // 9CCC BNE $9D17
    if n & 0xFF != 0 { return u9d17(m, left - 8, a, x, y, n | f & !NZ); }
    // 9CCE LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 9CD0 JSR $806E
    m.push(0x9C); m.push(0xD2);
    return u806e(m, left - 14, a, x, y, n | f & !NZ);
}

pub(super) fn u9cd3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 32 { return out(m, left, a, x, y, f, 0x9CD3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9CD3 DEC $03D0,X
    let i = x + 0x03D0; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 9CD6 BNE $9CE7
    if n & 0xFF != 0 { return u9ce7(m, left - 10, a, x, y, n | f & !NZ); }
    // 9CD8 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 9CDA STA $03D0,X
    m.set_w(x + 0x03D0, a);
    // 9CDD LDY $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    y = t; n = t;
    // 9CE0 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 9CE1 TYA
    a = y; n = a;
    // 9CE2 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 9CE4 STA $03E4,X
    m.set_w(x + 0x03E4, a);
    return u9ce7(m, left - 31, a, x, y, n | f & !NZ);
}

/// LikeLike_Update@Draw
pub(super) fn u9ce7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9CE7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9CE7 JSR $FA93
    m.push(0x9C); m.push(0xE9);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn u9cea(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x9CEA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9CEA LDA $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    a = t; n = t;
    // 9CED JSR $77DB
    m.push(0x9C); m.push(0xEF);
    return to(m, left - 10, a, x, y, n | f & !NZ, 0x77DB);
}

pub(super) fn u9cf0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9CF0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9CF0 JSR $79D0
    m.push(0x9C); m.push(0xF2);
    return to(m, left - 6, a, x, y, f, 0x79D0);
}

pub(super) fn u9cf3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 54 { return out(m, left, a, x, y, f, 0x9CF3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9CF3 LDA $042C,X
    let t = m.w(x + 0x042C); left -= (x + 0x2C >> 8) as i32;
    a = t; n = t;
    // 9CF6 BEQ $9D16
    if n & 0xFF == 0 { return u9d16(m, left - 8, a, x, y, n | f & !NZ); }
    // 9CF8 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 9CFA STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 9CFC LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 9CFE STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 9D00 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9D02 STA $28
    m.set_w(0x28, a);
    // 9D04 STA $0405
    m.set_w(0x405, a);
    // 9D07 STA $C0
    m.set_w(0xC0, a);
    // 9D09 STA $D3
    m.set_w(0xD3, a);
    // 9D0B STA $03E4,X
    m.set_w(x + 0x03E4, a);
    // 9D0E LDA #$04
    let t = 0x04;
    a = t; n = t;
    // 9D10 STA $03D0,X
    m.set_w(x + 0x03D0, a);
    // 9D13 INC $0512
    let i = 0x512; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u9d16(m, left - 53, a, x, y, n | f & !NZ);
}

/// LikeLike_Update@Exit
pub(super) fn u9d16(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9D16); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D16 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9D16) }; return to(m, left - 6, a, x, y, f, t);
}

/// LikeLike_Update@HandleCaptured
pub(super) fn u9d17(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 32 { return out(m, left, a, x, y, f, 0x9D17); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D17 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 9D19 CMP $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9D1C BCC $9D2A
    if c == 0 { return u9d2a(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 9D1E DEC $03D0,X
    let i = x + 0x03D0; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 9D21 BNE $9D2A
    if n & 0xFF != 0 { return u9d2a(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // 9D23 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // 9D24 STA $03D0,X
    m.set_w(x + 0x03D0, a);
    // 9D27 INC $03E4,X
    let i = x + 0x03E4; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u9d2a(m, left - 31, a, x, y, n | c << 16 | f & V);
}

/// LikeLike_Update@IncCaptureTime
pub(super) fn u9d2a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0x9D2A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D2A INC $042C,X
    let i = x + 0x042C; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9D2D LDA $042C,X
    let t = m.w(x + 0x042C); left -= (x + 0x2C >> 8) as i32;
    a = t; n = t;
    // 9D30 CMP #$60
    let t = 0x60;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9D32 BCC $9D3E
    if c == 0 { return u9d3e(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // 9D34 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9D36 STA $0676
    m.set_w(0x676, a);
    // 9D39 LDA #$C0
    let t = 0xC0;
    a = t; n = t;
    // 9D3B STA $042C,X
    m.set_w(x + 0x042C, a);
    return u9d3e(m, left - 28, a, x, y, n | c << 16 | f & V);
}

/// LikeLike_Update@DrawAfterCapture
pub(super) fn u9d3e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9D3E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D3E JSR $FA93
    m.push(0x9D); m.push(0x40);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn u9d41(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x9D41); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D41 LDA $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    a = t; n = t;
    // 9D44 JSR $8297
    m.push(0x9D); m.push(0x46);
    return u8297(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn u9d47(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9D47); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D47 JSR $79D0
    m.push(0x9D); m.push(0x49);
    return to(m, left - 6, a, x, y, f, 0x79D0);
}

pub(super) fn u9d4a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x9D4A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D4A LDA $0405,X
    let t = m.w(x + 0x0405); left -= (x + 0x05 >> 8) as i32;
    a = t; n = t;
    // 9D4D BEQ $9D16
    if n & 0xFF == 0 { return u9d16(m, left - 7, a, x, y, n | f & !NZ); }
    // 9D4F LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9D51 STA $0512
    m.set_w(0x512, a);
    // 9D54 JMP $828A
    return u828a(m, left - 15, a, x, y, n | f & !NZ);
}

/// Vire_Update
pub(super) fn u9d57(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9D57); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D57 JSR $9D82
    m.push(0x9D); m.push(0x59);
    return u9d82(m, left - 6, a, x, y, f);
}

pub(super) fn u9d5a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x9D5A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D5A LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 9D5C CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9D5E BCS $9D66
    if c != 0 { return u9d66(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 9D60 JSR $9DBD
    m.push(0x9D); m.push(0x62);
    return u9dbd(m, left - 14, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9d63(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x9D63); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D63 JMP $9DD1
    return u9dd1(m, left - 3, a, x, y, f);
}

/// Vire_Update@SplitUp
pub(super) fn u9d66(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x9D66); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D66 INC $034E
    let i = 0x34E; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9D69 JSR $FEB1
    m.push(0x9D); m.push(0x6B);
    return bank7::ufeb1(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u9d6c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x9D6C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D6C LDY #$01
    let t = 0x01;
    y = t; n = t;
    return u9d6e(m, left - 2, a, x, y, n | f & !NZ);
}

/// Vire_Update@LoopMakeKeese
pub(super) fn u9d6e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x9D6E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D6E TYA
    a = y; n = a;
    // 9D6F PHA
    m.push(a);
    // 9D70 JSR $FEBB
    m.push(0x9D); m.push(0x72);
    return bank7::ufebb(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn u9d73(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x9D73); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D73 BEQ $9D7C
    if n & 0xFF == 0 { return u9d7c(m, left - 3, a, x, y, f); }
    // 9D75 LDA #$1C
    let t = 0x1C;
    a = t; n = t;
    // 9D77 STA $00
    m.set_w(0x00, a);
    // 9D79 JSR $B195
    m.push(0x9D); m.push(0x7B);
    return ub195(m, left - 13, a, x, y, n | f & !NZ);
}

/// Vire_Update@NextLoopMakeKeese
pub(super) fn u9d7c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x9D7C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D7C PLA
    a = m.pull(); n = a;
    // 9D7D TAY
    y = a; n = y;
    // 9D7E DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 9D7F BPL $9D6E
    if n & N == 0 { return u9d6e(m, left - 11, a, x, y, n | f & !NZ); }
    // 9D81 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | f & !NZ, 0x9D81) }; return to(m, left - 16, a, x, y, n | f & !NZ, t);
}

/// Vire_UpdateState
pub(super) fn u9d82(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9D82); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D82 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 9D84 JSR $E5E2
    m.push(0x9D); m.push(0x86);
    return bank7::ue5e2(m, left - 10, a, x, y, n | f & !NZ);
}

/// Vire_State0Wander
pub(super) fn u9d9b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9D9B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D9B LDA #$80
    let t = 0x80;
    a = t; n = t;
    // 9D9D JSR $806E
    m.push(0x9D); m.push(0x9F);
    return u806e(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u9da0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0x9DA0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9DA0 LDA $066C
    let t = m.w(0x66C);
    a = t; n = t;
    // 9DA3 ORA $3D,X
    let t = m.w(x + 0x3D & 0xFF);
    a |= t; n = a;
    // 9DA5 BNE $9DBC
    if n & 0xFF != 0 { return u9dbc(m, left - 11, a, x, y, n | f & !NZ); }
    // 9DA7 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 9DA9 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 9DAB BEQ $9DBC
    if n & 0xFF == 0 { return u9dbc(m, left - 19, a, x, y, n | f & !NZ); }
    // 9DAD LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 9DB0 JSR $701F
    m.push(0x9D); m.push(0xB2);
    return to(m, left - 28, a, x, y, n | f & !NZ, 0x701F);
}

pub(super) fn u9db3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x9DB3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9DB3 TAY
    y = a; n = y;
    // 9DB4 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 9DB6 CLC
    c = 0;
    // 9DB7 ADC $9D8B,Y
    let t = m.p(y + 0x11D8B); left -= (y + 0x8B >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9DBA STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    return u9dbc(m, left - 16, a, x, y, n | c << 16 | v);
}

/// Vire_State0Wander@Exit
pub(super) fn u9dbc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9DBC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9DBC RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9DBC) }; return to(m, left - 6, a, x, y, f, t);
}

/// Vire_CheckCollisions
pub(super) fn u9dbd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x9DBD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9DBD LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 9DBF BNE $9DD0
    if n & 0xFF != 0 { return u9dd0(m, left - 7, a, x, y, n | f & !NZ); }
    // 9DC1 JSR $79D0
    m.push(0x9D); m.push(0xC3);
    return to(m, left - 12, a, x, y, n | f & !NZ, 0x79D0);
}

pub(super) fn u9dc4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x9DC4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9DC4 LDA $0405,X
    let t = m.w(x + 0x0405); left -= (x + 0x05 >> 8) as i32;
    a = t; n = t;
    // 9DC7 BNE $9DD0
    if n & 0xFF != 0 { return u9dd0(m, left - 7, a, x, y, n | f & !NZ); }
    // 9DC9 LDA $04F0,X
    let t = m.w(x + 0x04F0); left -= (x + 0xF0 >> 8) as i32;
    a = t; n = t;
    // 9DCC BEQ $9DD0
    if n & 0xFF == 0 { return u9dd0(m, left - 13, a, x, y, n | f & !NZ); }
    // 9DCE INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u9dd0(m, left - 18, a, x, y, n | f & !NZ);
}

/// Vire_CheckCollisions@Exit
pub(super) fn u9dd0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9DD0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9DD0 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9DD0) }; return to(m, left - 6, a, x, y, f, t);
}

/// Vire_Draw
pub(super) fn u9dd1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9DD1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9DD1 LDA #$0A
    let t = 0x0A;
    a = t; n = t;
    // 9DD3 JSR $FA89
    m.push(0x9D); m.push(0xD5);
    return bank7::ufa89(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn u9dd6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x9DD6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9DD6 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // 9DD8 AND #$08
    let t = 0x08;
    a &= t; n = a;
    // 9DDA LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9DDB LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9DDC CLC
    c = 0;
    // 9DDD ADC $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9DE0 JMP $77DB
    return to(m, left - 19, a, x, y, n | c << 16 | v, 0x77DB);
}

/// Wizzrobe_Blue_Update
pub(super) fn u9de3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x9DE3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9DE3 LDA $066C
    let t = m.w(0x66C);
    a = t; n = t;
    // 9DE6 BNE $9DF4
    if n & 0xFF != 0 { return u9df4(m, left - 7, a, x, y, n | f & !NZ); }
    // 9DE8 JSR $9DF7
    m.push(0x9D); m.push(0xEA);
    return u9df7(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u9deb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9DEB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9DEB JSR $9F58
    m.push(0x9D); m.push(0xED);
    return u9f58(m, left - 6, a, x, y, f);
}

/// Wizzrobe_DrawAndCheckCollisionsIntermittently
pub(super) fn u9dee(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x9DEE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9DEE LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 9DF1 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9DF2 BCS $9E17
    if c != 0 { return u9e17(m, left - 10, a, x, y, n | c << 16 | f & V); }
    return u9df4(m, left - 8, a, x, y, n | c << 16 | f & V);
}

/// Wizzrobe_JumpToDrawAndCheckCollisions
pub(super) fn u9df4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x9DF4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9DF4 JMP $A040
    return ua040(m, left - 3, a, x, y, f);
}

/// Wizzrobe_Blue_WalkOrTeleport
pub(super) fn u9df7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0x9DF7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9DF7 LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // 9DF9 BNE $9E0C
    if n & 0xFF != 0 { return u9e0c(m, left - 8, a, x, y, n | f & !NZ); }
    // 9DFB LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 9DFE BEQ $9E06
    if n & 0xFF == 0 { return u9e06(m, left - 13, a, x, y, n | f & !NZ); }
    // 9E00 DEC $0394,X
    let i = x + 0x0394; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 9E03 JMP $9E20
    return u9e20(m, left - 22, a, x, y, n | f & !NZ);
}

/// Wizzrobe_Blue_WalkOrTeleport@WalkAgain
pub(super) fn u9e06(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9E06); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E06 JSR $9EFC
    m.push(0x9E); m.push(0x08);
    return u9efc(m, left - 6, a, x, y, f);
}

pub(super) fn u9e09(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x9E09); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E09 JMP $9E62
    return u9e62(m, left - 3, a, x, y, f);
}

/// Wizzrobe_Blue_WalkOrTeleport@Walk
pub(super) fn u9e0c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x9E0C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E0C CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9E0E BCS $9E18
    if c != 0 { return u9e18(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 9E10 CMP #$01
    let t = 0x01;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9E12 BNE $9E17
    if n & 0xFF != 0 { return u9e17(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 9E14 JSR $9EBC
    m.push(0x9E); m.push(0x16);
    return u9ebc(m, left - 14, a, x, y, n | c << 16 | f & V);
}

/// Wizzrobe_Blue_WalkOrTeleport_Return
pub(super) fn u9e17(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9E17); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E17 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9E17) }; return to(m, left - 6, a, x, y, f, t);
}

/// Wizzrobe_Blue_WalkEveryOtherFrame
pub(super) fn u9e18(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9E18); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E18 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 9E1A LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9E1B BCS $9E5B
    if c != 0 { return u9e5b(m, left - 8, a, x, y, n | c << 16 | f & V); }
    return u9e1d(m, left - 7, a, x, y, n | c << 16 | f & V);
}

/// Wizzrobe_Blue_TurnSometimesAndMoveAndCheckTile
pub(super) fn u9e1d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9E1D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E1D JSR $9E58
    m.push(0x9E); m.push(0x1F);
    return u9e58(m, left - 6, a, x, y, f);
}

/// Wizzrobe_Blue_MoveAndCheckTile
pub(super) fn u9e20(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9E20); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E20 JSR $9E9D
    m.push(0x9E); m.push(0x22);
    return u9e9d(m, left - 6, a, x, y, f);
}

pub(super) fn u9e23(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9E23); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E23 JSR $9F2C
    m.push(0x9E); m.push(0x25);
    return u9f2c(m, left - 6, a, x, y, f);
}

pub(super) fn u9e26(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x9E26); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E26 BCC $9E57
    if c == 0 { return u9e57(m, left - 3, a, x, y, f); }
    // 9E28 LDA $041F,X
    let t = m.w(x + 0x041F); left -= (x + 0x1F >> 8) as i32;
    a = t; n = t;
    // 9E2B AND #$FC
    let t = 0xFC;
    a &= t; n = a;
    // 9E2D CMP #$B0
    let t = 0xB0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9E2F BEQ $9E35
    if n & 0xFF == 0 { return u9e35(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 9E31 CMP #$F4
    let t = 0xF4;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9E33 BCC $9E3D
    if c == 0 { return u9e3d(m, left - 17, a, x, y, n | c << 16 | f & V); }
    return u9e35(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Wizzrobe_Blue_MoveAndCheckTile@HitBlockOrWater
pub(super) fn u9e35(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9E35); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E35 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 9E38 BNE $9E17
    if n & 0xFF != 0 { return u9e17(m, left - 7, a, x, y, n | f & !NZ); }
    // 9E3A JMP $9EEB
    return u9eeb(m, left - 9, a, x, y, n | f & !NZ);
}

/// Wizzrobe_Blue_MoveAndCheckTile@HitWall
pub(super) fn u9e3d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x9E3D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E3D LDY $98,X
    let t = m.w(x + 0x98 & 0xFF);
    y = t; n = t;
    // 9E3F TYA
    a = y; n = a;
    // 9E40 AND #$0C
    let t = 0x0C;
    a &= t; n = a;
    // 9E42 BEQ $9E4A
    if n & 0xFF == 0 { return u9e4a(m, left - 11, a, x, y, n | f & !NZ); }
    // 9E44 TYA
    a = y; n = a;
    // 9E45 EOR #$0C
    let t = 0x0C;
    a ^= t; n = a;
    // 9E47 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 9E49 TAY
    y = a; n = y;
    return u9e4a(m, left - 20, a, x, y, n | f & !NZ);
}

/// Wizzrobe_Blue_MoveAndCheckTile@CheckHorizontal
pub(super) fn u9e4a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x9E4A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E4A TYA
    a = y; n = a;
    // 9E4B AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 9E4D BEQ $9E54
    if n & 0xFF == 0 { return u9e54(m, left - 7, a, x, y, n | f & !NZ); }
    // 9E4F TYA
    a = y; n = a;
    // 9E50 EOR #$03
    let t = 0x03;
    a ^= t; n = a;
    // 9E52 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    return u9e54(m, left - 14, a, x, y, n | f & !NZ);
}

/// Wizzrobe_Blue_MoveAndCheckTile@StepBack
pub(super) fn u9e54(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x9E54); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E54 JMP $9E9D
    return u9e9d(m, left - 3, a, x, y, f);
}

/// Wizzrobe_Blue_MoveAndCheckTile@Exit
pub(super) fn u9e57(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9E57); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E57 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9E57) }; return to(m, left - 6, a, x, y, f, t);
}

/// Wizzrobe_Blue_AdvanceCounterAndTurnTowardLinkIfNeeded
pub(super) fn u9e58(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x9E58); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E58 INC $0412,X
    let i = x + 0x0412; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return u9e5b(m, left - 7, a, x, y, n | f & !NZ);
}

/// Wizzrobe_Blue_TurnTowardLinkIfNeeded
pub(super) fn u9e5b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9E5B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E5B LDA $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    a = t; n = t;
    // 9E5E AND #$3F
    let t = 0x3F;
    a &= t; n = a;
    // 9E60 BNE $9EAF
    if n & 0xFF != 0 { return u9eaf(m, left - 9, a, x, y, n | f & !NZ); }
    return u9e62(m, left - 8, a, x, y, n | f & !NZ);
}

/// Wizzrobe_Blue_TurnTowardLink
pub(super) fn u9e62(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x9E62); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E62 LDA $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    a = t; n = t;
    // 9E65 AND #$40
    let t = 0x40;
    a &= t; n = a;
    // 9E67 BNE $9E75
    if n & 0xFF != 0 { return u9e75(m, left - 9, a, x, y, n | f & !NZ); }
    // 9E69 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 9E6B LDY $70,X
    let t = m.w(x + 0x70 & 0xFF);
    y = t; n = t;
    // 9E6D CPY $70
    let t = m.w(0x70);
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 9E6F BCS $9E72
    if c != 0 { return u9e72(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // 9E71 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    return u9e72(m, left - 21, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9e72(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x9E72); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E72 JMP $9E7E
    return u9e7e(m, left - 3, a, x, y, f);
}

/// Wizzrobe_Blue_TurnTowardLink@TurnVertically
pub(super) fn u9e75(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x9E75); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E75 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 9E77 LDY $84,X
    let t = m.w(x + 0x84 & 0xFF);
    y = t; n = t;
    // 9E79 CPY $84
    let t = m.w(0x84);
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 9E7B BCS $9E7E
    if c != 0 { return u9e7e(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // 9E7D LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    return u9e7e(m, left - 13, a, x, y, n | c << 16 | f & V);
}

/// Wizzrobe_Blue_TurnTowardLink@SetDir
pub(super) fn u9e7e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x9E7E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E7E CMP $98,X
    let t = m.w(x + 0x98 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9E80 BEQ $9EAF
    if n & 0xFF == 0 { return u9eaf(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // 9E82 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // 9E84 JMP $9F02
    return u9f02(m, left - 13, a, x, y, n | c << 16 | f & V);
}

/// Wizzrobe_Blue_Move
pub(super) fn u9e9d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0x9E9D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E9D LDY $98,X
    let t = m.w(x + 0x98 & 0xFF);
    y = t; n = t;
    // 9E9F LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 9EA1 CLC
    c = 0;
    // 9EA2 ADC $9E87,Y
    let t = m.p(y + 0x11E87); left -= (y + 0x87 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9EA5 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 9EA7 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 9EA9 CLC
    c = 0;
    // 9EAA ADC $9E92,Y
    let t = m.p(y + 0x11E92); left -= (y + 0x92 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9EAD STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    return u9eaf(m, left - 32, a, x, y, n | c << 16 | v);
}

/// Wizzrobe_Blue_Move_Return
pub(super) fn u9eaf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9EAF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9EAF RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9EAF) }; return to(m, left - 6, a, x, y, f, t);
}

/// Wizzrobe_Blue_ChooseTeleportTarget
pub(super) fn u9ebc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 62 { return out(m, left, a, x, y, f, 0x9EBC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9EBC LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // 9EBE AND #$03
    let t = 0x03;
    a &= t; n = a;
    // 9EC0 TAY
    y = a; n = y;
    // 9EC1 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 9EC3 PHA
    m.push(a);
    // 9EC4 CLC
    c = 0;
    // 9EC5 ADC $9EB0,Y
    let t = m.p(y + 0x11EB0); left -= (y + 0xB0 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9EC8 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 9ECA LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 9ECC PHA
    m.push(a);
    // 9ECD CLC
    c = 0;
    // 9ECE ADC $9EB4,Y
    let t = m.p(y + 0x11EB4); left -= (y + 0xB4 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9ED1 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 9ED3 TYA
    a = y; n = a;
    // 9ED4 PHA
    m.push(a);
    // 9ED5 LDA $9EB8,Y
    let t = m.p(y + 0x11EB8); left -= (y + 0xB8 >> 8) as i32;
    a = t; n = t;
    // 9ED8 TAY
    y = a; n = y;
    // 9ED9 JSR $9F2E
    m.push(0x9E); m.push(0xDB);
    return u9f2e(m, left - 59, a, x, y, n | c << 16 | v);
}

pub(super) fn u9edc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0x9EDC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9EDC PLA
    a = m.pull(); n = a;
    // 9EDD TAY
    y = a; n = y;
    // 9EDE PLA
    a = m.pull(); n = a;
    // 9EDF STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 9EE1 PLA
    a = m.pull(); n = a;
    // 9EE2 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 9EE4 BCS $9EFC
    if c != 0 { return u9efc(m, left - 25, a, x, y, n | f & !NZ); }
    // 9EE6 LDA $9EB8,Y
    let t = m.p(y + 0x11EB8); left -= (y + 0xB8 >> 8) as i32;
    a = t; n = t;
    // 9EE9 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    return u9eeb(m, left - 32, a, x, y, n | f & !NZ);
}

/// Wizzrobe_Blue_BeginTeleporting
pub(super) fn u9eeb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x9EEB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9EEB LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 9EED STA $0394,X
    m.set_w(x + 0x0394, a);
    // 9EF0 LDA $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    a = t; n = t;
    // 9EF3 EOR #$40
    let t = 0x40;
    a ^= t; n = a;
    // 9EF5 STA $0412,X
    m.set_w(x + 0x0412, a);
    // 9EF8 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9EFA BEQ $9F00
    if n & 0xFF == 0 { return u9f00(m, left - 24, a, x, y, n | f & !NZ); }
    return u9efc(m, left - 22, a, x, y, n | f & !NZ);
}

/// Wizzrobe_Blue_AlignWithNearestSquareAndRandomizeTimer
pub(super) fn u9efc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9EFC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9EFC LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // 9EFE ORA #$70
    let t = 0x70;
    a |= t; n = a;
    return u9f00(m, left - 6, a, x, y, n | f & !NZ);
}

pub(super) fn u9f00(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x9F00); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F00 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    return u9f02(m, left - 4, a, x, y, f);
}

/// Wizzrobe_Blue_AlignWithNearestSquare
pub(super) fn u9f02(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x9F02); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F02 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 9F04 CLC
    c = 0;
    // 9F05 ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9F07 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 9F09 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 9F0B LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 9F0D CLC
    c = 0;
    // 9F0E ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return u9f10(m, left - 22, a, x, y, n | c << 16 | v);
}

/// Wizzrobe_SetYAlignedToSquare
pub(super) fn u9f10(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x9F10); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F10 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 9F12 SEC
    c = 1;
    // 9F13 SBC #$03
    let t = 0x03;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9F15 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 9F17 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | c << 16 | v, 0x9F17) }; return to(m, left - 16, a, x, y, n | c << 16 | v, t);
}

/// Wizzrobe_GetCollidableTile
pub(super) fn u9f2c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x9F2C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F2C LDY $98,X
    let t = m.w(x + 0x98 & 0xFF);
    y = t; n = t;
    return u9f2e(m, left - 4, a, x, y, n | f & !NZ);
}

/// Wizzrobe_GetCollidableTileForDir
pub(super) fn u9f2e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 44 { return out(m, left, a, x, y, f, 0x9F2E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F2E DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // 9F2F LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 9F31 PHA
    m.push(a);
    // 9F32 CLC
    c = 0;
    // 9F33 ADC $9F18,Y
    let t = m.p(y + 0x11F18); left -= (y + 0x18 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9F36 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 9F38 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 9F3A PHA
    m.push(a);
    // 9F3B CLC
    c = 0;
    // 9F3C ADC $9F22,Y
    let t = m.p(y + 0x11F22); left -= (y + 0x22 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9F3F STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 9F41 JSR $9F4B
    m.push(0x9F); m.push(0x43);
    return u9f4b(m, left - 42, a, x, y, n | c << 16 | v);
}

pub(super) fn u9f44(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0x9F44); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F44 PLA
    a = m.pull(); n = a;
    // 9F45 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // 9F47 PLA
    a = m.pull(); n = a;
    // 9F48 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // 9F4A RTS
    let Some(t) = m.pull_return() else { return out(m, left - 16, a, x, y, n | f & !NZ, 0x9F4A) }; return to(m, left - 22, a, x, y, n | f & !NZ, t);
}

/// Wizzrobe_GetBaseCollidableTile
pub(super) fn u9f4b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9F4B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F4B JSR $EDF4
    m.push(0x9F); m.push(0x4D);
    return bank7::uedf4(m, left - 6, a, x, y, f);
}

pub(super) fn u9f4e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x9F4E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F4E LDA $049E,X
    let t = m.w(x + 0x049E); left -= (x + 0x9E >> 8) as i32;
    a = t; n = t;
    // 9F51 CMP $034A
    let t = m.w(0x34A);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9F54 STA $041F,X
    m.set_w(x + 0x041F, a);
    // 9F57 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 13, a, x, y, n | c << 16 | f & V, 0x9F57) }; return to(m, left - 19, a, x, y, n | c << 16 | f & V, t);
}

/// Wizzrobe_Blue_TryShooting
pub(super) fn u9f58(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 46 { return out(m, left, a, x, y, f, 0x9F58); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F58 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // 9F5B BNE $9F7E
    if n & 0xFF != 0 { return u9f7e(m, left - 7, a, x, y, n | f & !NZ); }
    // 9F5D LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // 9F5F AND #$1F
    let t = 0x1F;
    a &= t; n = a;
    // 9F61 BNE $9F7E
    if n & 0xFF != 0 { return u9f7e(m, left - 14, a, x, y, n | f & !NZ); }
    // 9F63 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // 9F65 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 9F67 STA $00
    m.set_w(0x00, a);
    // 9F69 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // 9F6B AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 9F6D CMP $00
    let t = m.w(0x00);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9F6F BNE $9F7F
    if n & 0xFF != 0 { return u9f7f(m, left - 33, a, x, y, n | c << 16 | f & V); }
    // 9F71 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // 9F73 LDY $70,X
    let t = m.w(x + 0x70 & 0xFF);
    y = t; n = t;
    // 9F75 CPY $70
    let t = m.w(0x70);
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 9F77 BCS $9F7A
    if c != 0 { return u9f7a(m, left - 44, a, x, y, n | c << 16 | f & V); }
    // 9F79 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    return u9f7a(m, left - 45, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9f7a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x9F7A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F7A CMP $98,X
    let t = m.w(x + 0x98 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9F7C BEQ $9F98
    if n & 0xFF == 0 { return u9f98(m, left - 7, a, x, y, n | c << 16 | f & V); }
    return u9f7e(m, left - 6, a, x, y, n | c << 16 | f & V);
}

/// Wizzrobe_Blue_TryShooting_Return
pub(super) fn u9f7e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9F7E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F7E RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9F7E) }; return to(m, left - 6, a, x, y, f, t);
}

/// Wizzrobe_Blue_TryShooting_CheckColumn
pub(super) fn u9f7f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0x9F7F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F7F LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // 9F81 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 9F83 STA $00
    m.set_w(0x00, a);
    // 9F85 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // 9F87 CMP $00
    let t = m.w(0x00);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9F89 BNE $9F7E
    if n & 0xFF != 0 { return u9f7e(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // 9F8B LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 9F8D LDY $84,X
    let t = m.w(x + 0x84 & 0xFF);
    y = t; n = t;
    // 9F8F CPY $84
    let t = m.w(0x84);
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 9F91 BCS $9F94
    if c != 0 { return u9f94(m, left - 29, a, x, y, n | c << 16 | f & V); }
    // 9F93 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    return u9f94(m, left - 30, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9f94(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x9F94); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F94 CMP $98,X
    let t = m.w(x + 0x98 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9F96 BNE $9F7E
    if n & 0xFF != 0 { return u9f7e(m, left - 7, a, x, y, n | c << 16 | f & V); }
    return u9f98(m, left - 6, a, x, y, n | c << 16 | f & V);
}

/// Wizzrobe_ShootMagicShot58
pub(super) fn u9f98(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x9F98); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F98 LDA #$58
    let t = 0x58;
    a = t; n = t;
    return u9f9a(m, left - 2, a, x, y, n | f & !NZ);
}

/// Wizzrobe_ShootMagicShot
pub(super) fn u9f9a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x9F9A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F9A STA $00
    m.set_w(0x00, a);
    // 9F9C LDA $066C
    let t = m.w(0x66C);
    a = t; n = t;
    // 9F9F BNE $9F7E
    if n & 0xFF != 0 { return u9f7e(m, left - 10, a, x, y, n | f & !NZ); }
    // 9FA1 LDA #$04
    let t = 0x04;
    a = t; n = t;
    // 9FA3 STA $0604
    m.set_w(0x604, a);
    // 9FA6 JMP $B180
    return ub180(m, left - 18, a, x, y, n | f & !NZ);
}

/// Wizzrobe_Red_Update
pub(super) fn u9fa9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x9FA9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9FA9 LDA $066C
    let t = m.w(0x66C);
    a = t; n = t;
    // 9FAC BEQ $9FB1
    if n & 0xFF == 0 { return u9fb1(m, left - 7, a, x, y, n | f & !NZ); }
    // 9FAE JMP $A040
    return ua040(m, left - 9, a, x, y, n | f & !NZ);
}

pub(super) fn u9fb1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0x9FB1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9FB1 INC $0412,X
    let i = x + 0x0412; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9FB4 DEC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 9FB6 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 9FB8 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9FB9 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9FBA LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9FBB LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9FBC LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9FBD LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9FBE JSR $E5E2
    m.push(0x9F); m.push(0xC0);
    return bank7::ue5e2(m, left - 35, a, x, y, n | c << 16 | f & V);
}

/// Wizzrobe_Red_State1FadeOut
pub(super) fn u9fed(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x9FED); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9FED LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // 9FEF CMP #$7F
    let t = 0x7F;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9FF1 BNE $9FF7
    if n & 0xFF != 0 { return u9ff7(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 9FF3 LDA #$4F
    let t = 0x4F;
    a = t; n = t;
    // 9FF5 STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    return u9ff7(m, left - 14, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9ff7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9FF7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9FF7 INC $0394,X
    let i = x + 0x0394; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9FFA JMP $9DEE
    return u9dee(m, left - 10, a, x, y, n | f & !NZ);
}

/// Wizzrobe_Red_State3Appear
pub(super) fn u9ffd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 68 { return out(m, left, a, x, y, f, 0x9FFD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9FFD LDY $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    y = t; n = t;
    // 9FFF INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A000 BNE $9FED
    if n & 0xFF != 0 { return u9fed(m, left - 10, a, x, y, n | f & !NZ); }
    // A002 LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // A004 PHA
    m.push(a);
    // A005 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // A007 TAY
    y = a; n = y;
    // A008 LDA $9FE9,Y
    let t = m.p(y + 0x11FE9); left -= (y + 0xE9 >> 8) as i32;
    a = t; n = t;
    // A00B STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // A00D PLA
    a = m.pull(); n = a;
    // A00E AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // A010 TAY
    y = a; n = y;
    // A011 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // A013 ADC $9FC9,Y
    let t = m.p(y + 0x11FC9); left -= (y + 0xC9 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A016 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // A018 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // A01A LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // A01C CLC
    c = 0;
    // A01D ADC #$03
    let t = 0x03;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A01F ADC $9FD9,Y
    let t = m.p(y + 0x11FD9); left -= (y + 0xD9 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A022 JSR $9F10
    m.push(0xA0); m.push(0x24);
    return u9f10(m, left - 65, a, x, y, n | c << 16 | v);
}

pub(super) fn ua025(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xA025); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A025 CMP #$5D
    let t = 0x5D;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A027 BCC $A032
    if c == 0 { return ua032(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A029 CMP #$C4
    let t = 0xC4;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A02B BCS $A032
    if c != 0 { return ua032(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // A02D JSR $9F2C
    m.push(0xA0); m.push(0x2F);
    return u9f2c(m, left - 14, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua030(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA030); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A030 BCC $A034
    if c == 0 { return ua034(m, left - 3, a, x, y, f); }
    return ua032(m, left - 2, a, x, y, f);
}

/// Wizzrobe_Red_State3Appear@Retry
pub(super) fn ua032(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA032); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A032 INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua034(m, left - 6, a, x, y, n | f & !NZ);
}

/// Wizzrobe_Red_State0Hidden
pub(super) fn ua034(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA034); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A034 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xA034) }; return to(m, left - 6, a, x, y, f, t);
}

/// Wizzrobe_Red_State2Solid
pub(super) fn ua035(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA035); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A035 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // A037 CMP #$B0
    let t = 0xB0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A039 BNE $A040
    if n & 0xFF != 0 { return ua040(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // A03B LDA #$59
    let t = 0x59;
    a = t; n = t;
    // A03D JSR $9F9A
    m.push(0xA0); m.push(0x3F);
    return u9f9a(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Wizzrobe_DrawAndCheckCollisions
pub(super) fn ua040(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xA040); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A040 LDA #$F6
    let t = 0xF6;
    a = t; n = t;
    // A042 STA $04B2,X
    m.set_w(x + 0x04B2, a);
    // A045 JSR $7A2D
    m.push(0xA0); m.push(0x47);
    return to(m, left - 13, a, x, y, n | f & !NZ, 0x7A2D);
}

pub(super) fn ua048(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xA048); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A048 LDA $04F0,X
    let t = m.w(x + 0x04F0); left -= (x + 0xF0 >> 8) as i32;
    a = t; n = t;
    // A04B BNE $A061
    if n & 0xFF != 0 { return ua061(m, left - 7, a, x, y, n | f & !NZ); }
    // A04D LDY #$0E
    let t = 0x0E;
    y = t; n = t;
    // A04F JSR $7C9D
    m.push(0xA0); m.push(0x51);
    return to(m, left - 14, a, x, y, n | f & !NZ, 0x7C9D);
}

pub(super) fn ua052(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA052); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A052 LDY #$10
    let t = 0x10;
    y = t; n = t;
    // A054 JSR $7CDC
    m.push(0xA0); m.push(0x56);
    return to(m, left - 8, a, x, y, n | f & !NZ, 0x7CDC);
}

pub(super) fn ua057(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA057); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A057 LDY #$11
    let t = 0x11;
    y = t; n = t;
    // A059 JSR $7CDC
    m.push(0xA0); m.push(0x5B);
    return to(m, left - 8, a, x, y, n | f & !NZ, 0x7CDC);
}

pub(super) fn ua05c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA05C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A05C LDY #$0D
    let t = 0x0D;
    y = t; n = t;
    // A05E JSR $7D29
    m.push(0xA0); m.push(0x60);
    return to(m, left - 8, a, x, y, n | f & !NZ, 0x7D29);
}

/// Wizzrobe_DrawAndCheckCollisions@CheckLink
pub(super) fn ua061(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA061); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A061 JSR $7AA7
    m.push(0xA0); m.push(0x63);
    return to(m, left - 6, a, x, y, f, 0x7AA7);
}

pub(super) fn ua064(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xA064); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A064 LDA $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    a = t; n = t;
    // A067 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A068 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A069 AND #$01
    let t = 0x01;
    a &= t; n = a;
    // A06B PHA
    m.push(a);
    // A06C JSR $FA93
    m.push(0xA0); m.push(0x6E);
    return bank7::ufa93(m, left - 19, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua06f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0xA06F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A06F LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // A071 AND #$08
    let t = 0x08;
    a &= t; n = a;
    // A073 BNE $A080
    if n & 0xFF != 0 { return ua080(m, left - 9, a, x, y, n | f & !NZ); }
    // A075 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // A077 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A078 AND #$01
    let t = 0x01;
    a &= t; n = a;
    // A07A STA $0F
    m.set_w(0x0F, a);
    // A07C PLA
    a = m.pull(); n = a;
    // A07D JMP $77DF
    return to(m, left - 26, a, x, y, n | c << 16 | f & V, 0x77DF);
}

/// Wizzrobe_DrawAndCheckCollisions@FacingUp
pub(super) fn ua080(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA080); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A080 PLA
    a = m.pull(); n = a;
    // A081 CLC
    c = 0;
    // A082 ADC #$02
    let t = 0x02;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A084 JMP $77DB
    return to(m, left - 11, a, x, y, n | c << 16 | v, 0x77DB);
}

/// Gleeok_Init
pub(super) fn ua08d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA08D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A08D LDA #$10
    let t = 0x10;
    a = t; n = t;
    // A08F STA $0601
    m.set_w(0x601, a);
    // A092 LDX #$05
    let t = 0x05;
    x = t; n = t;
    return ua094(m, left - 8, a, x, y, n | f & !NZ);
}

/// Gleeok_Init@NextSegment
pub(super) fn ua094(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 163 { return out(m, left, a, x, y, f, 0xA094); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A094 LDA #$7C
    let t = 0x7C;
    a = t; n = t;
    // A096 STA $0438,X
    m.set_w(x + 0x0438, a);
    // A099 STA $0452,X
    m.set_w(x + 0x0452, a);
    // A09C STA $046C,X
    m.set_w(x + 0x046C, a);
    // A09F STA $0395,X
    m.set_w(x + 0x0395, a);
    // A0A2 STA $71,X
    m.set_w(x + 0x71 & 0xFF, a);
    // A0A4 LDA $A087,X
    let t = m.p(x + 0x12087); left -= (x + 0x87 >> 8) as i32;
    a = t; n = t;
    // A0A7 STA $0445,X
    m.set_w(x + 0x0445, a);
    // A0AA STA $045F,X
    m.set_w(x + 0x045F, a);
    // A0AD STA $0479,X
    m.set_w(x + 0x0479, a);
    // A0B0 STA $03BD,X
    m.set_w(x + 0x03BD, a);
    // A0B3 STA $85,X
    m.set_w(x + 0x85 & 0xFF, a);
    // A0B5 LDA #$A0
    let t = 0xA0;
    a = t; n = t;
    // A0B7 STA $0486,X
    m.set_w(x + 0x0486, a);
    // A0BA LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A0BC STA $0406,X
    m.set_w(x + 0x0406, a);
    // A0BF STA $0494,X
    m.set_w(x + 0x0494, a);
    // A0C2 LDA #$FE
    let t = 0xFE;
    a = t; n = t;
    // A0C4 STA $04B3,X
    m.set_w(x + 0x04B3, a);
    // A0C7 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // A0C8 BPL $A094
    if n & N == 0 { return ua094(m, left - 85, a, x, y, n | f & !NZ); }
    // A0CA STX $0422
    m.set_w(0x422, x);
    // A0CD STX $0430
    m.set_w(0x430, x);
    // A0D0 STX $0383
    m.set_w(0x383, x);
    // A0D3 STX $03AC
    m.set_w(0x3AC, x);
    // A0D6 LDA #$03
    let t = 0x03;
    a = t; n = t;
    // A0D8 STA $0421
    m.set_w(0x421, a);
    // A0DB STA $042E
    m.set_w(0x42E, a);
    // A0DE STA $0382
    m.set_w(0x382, a);
    // A0E1 STA $03AA
    m.set_w(0x3AA, a);
    // A0E4 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A0E5 STA $0420
    m.set_w(0x420, a);
    // A0E8 STA $042D
    m.set_w(0x42D, a);
    // A0EB STA $0381
    m.set_w(0x381, a);
    // A0EE STA $03A9
    m.set_w(0x3A9, a);
    // A0F1 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A0F2 STA $0432
    m.set_w(0x432, a);
    // A0F5 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A0F6 STA $0386
    m.set_w(0x386, a);
    // A0F9 ADC $0432
    let t = m.w(0x432);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A0FC STA $03AE
    m.set_w(0x3AE, a);
    // A0FF RTS
    let Some(t) = m.pull_return() else { return out(m, left - 156, a, x, y, n | c << 16 | v, 0xA0FF) }; return to(m, left - 162, a, x, y, n | c << 16 | v, t);
}

/// Manhandla_Init
pub(super) fn ua10c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0xA10C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A10C LDA #$40
    let t = 0x40;
    a = t; n = t;
    // A10E STA $0601
    m.set_w(0x601, a);
    // A111 LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // A113 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // A115 TAY
    y = a; n = y;
    // A116 LDA $B24E,Y
    let t = m.p(y + 0x1324E); left -= (y + 0x4E >> 8) as i32;
    a = t; n = t;
    // A119 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // A11B LDY #$04
    let t = 0x04;
    y = t; n = t;
    return ua11d(m, left - 24, a, x, y, n | f & !NZ);
}

/// Manhandla_Init@NextSegment
pub(super) fn ua11d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 108 { return out(m, left, a, x, y, f, 0xA11D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A11D LDA $99
    let t = m.w(0x99);
    a = t; n = t;
    // A11F STA $0099,Y
    m.set_w(y + 0x0099, a);
    // A122 LDA #$3C
    let t = 0x3C;
    a = t; n = t;
    // A124 STA $0350,Y
    m.set_w(y + 0x0350, a);
    // A127 LDA #$E2
    let t = 0xE2;
    a = t; n = t;
    // A129 STA $04B3,Y
    m.set_w(y + 0x04B3, a);
    // A12C LDA $A100,Y
    let t = m.p(y + 0x12100);
    a = t; n = t;
    // A12F STA $0479,Y
    m.set_w(y + 0x0479, a);
    // A132 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A134 STA $0406,Y
    m.set_w(y + 0x0406, a);
    // A137 STA $0493,Y
    m.set_w(y + 0x0493, a);
    // A13A LDA $04C0
    let t = m.w(0x4C0);
    a = t; n = t;
    // A13D STA $04C0,Y
    m.set_w(y + 0x04C0, a);
    // A140 LDA $0486
    let t = m.w(0x486);
    a = t; n = t;
    // A143 STA $0486,Y
    m.set_w(y + 0x0486, a);
    // A146 LDA $75
    let t = m.w(0x75);
    a = t; n = t;
    // A148 CLC
    c = 0;
    // A149 ADC $A105,Y
    let t = m.p(y + 0x12105); left -= (y + 0x05 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A14C STA $0071,Y
    m.set_w(y + 0x0071, a);
    // A14F LDA $89
    let t = m.w(0x89);
    a = t; n = t;
    // A151 CLC
    c = 0;
    // A152 ADC $A107,Y
    let t = m.p(y + 0x12107); left -= (y + 0x07 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A155 STA $0085,Y
    m.set_w(y + 0x0085, a);
    // A158 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // A15A STA $0420,Y
    m.set_w(y + 0x0420, a);
    // A15D DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A15E BPL $A11D
    if n & N == 0 { return ua11d(m, left - 101, a, x, y, n | c << 16 | v); }
    // A160 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 100, a, x, y, n | c << 16 | v, 0xA160) }; return to(m, left - 106, a, x, y, n | c << 16 | v, t);
}

/// Gohma_Init
pub(super) fn ua161(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0xA161); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A161 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // A163 STA $0601
    m.set_w(0x601, a);
    // A166 LDA #$FB
    let t = 0xFB;
    a = t; n = t;
    // A168 STA $04B2,X
    m.set_w(x + 0x04B2, a);
    // A16B INC $0380,X
    let i = x + 0x0380; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A16E LDA #$80
    let t = 0x80;
    a = t; n = t;
    // A170 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // A172 LDA #$70
    let t = 0x70;
    a = t; n = t;
    // A174 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // A176 JMP $FED6
    return bank7::ufed6(m, left - 35, a, x, y, n | f & !NZ);
}

/// Gleeok_InitFlyingHead
pub(super) fn ua179(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA179); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A179 JSR $841D
    m.push(0xA1); m.push(0x7B);
    return u841d(m, left - 6, a, x, y, f);
}

pub(super) fn ua17c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xA17C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A17C LDA #$E0
    let t = 0xE0;
    a = t; n = t;
    // A17E STA $04D1
    m.set_w(0x4D1, a);
    // A181 LDA #$BF
    let t = 0xBF;
    a = t; n = t;
    // A183 STA $041F,X
    m.set_w(x + 0x041F, a);
    // A186 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 13, a, x, y, n | f & !NZ, 0xA186) }; return to(m, left - 19, a, x, y, n | f & !NZ, t);
}

/// Manhandla_Update
pub(super) fn ua187(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA187); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A187 CPX #$05
    let t = 0x05;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A189 BNE $A1CC
    if n & 0xFF != 0 { return ua1cc(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A18B LDA $0383
    let t = m.w(0x383);
    a = t; n = t;
    // A18E BEQ $A1AB
    if n & 0xFF == 0 { return ua1ab(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // A190 LDY #$04
    let t = 0x04;
    y = t; n = t;
    return ua192(m, left - 12, a, x, y, n | c << 16 | f & V);
}

/// Manhandla_Update@LoopSegment
pub(super) fn ua192(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 36 { return out(m, left, a, x, y, f, 0xA192); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A192 LDA $0420,Y
    let t = m.w(y + 0x0420); left -= (y + 0x20 >> 8) as i32;
    a = t; n = t;
    // A195 CLC
    c = 0;
    // A196 ADC #$80
    let t = 0x80;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A198 STA $0420,Y
    m.set_w(y + 0x0420, a);
    // A19B LDA $042D,Y
    let t = m.w(y + 0x042D); left -= (y + 0x2D >> 8) as i32;
    a = t; n = t;
    // A19E ADC #$00
    let t = 0x00;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A1A0 STA $042D,Y
    m.set_w(y + 0x042D, a);
    // A1A3 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A1A4 BPL $A192
    if n & N == 0 { return ua192(m, left - 29, a, x, y, n | c << 16 | v); }
    // A1A6 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A1A8 STA $0383
    m.set_w(0x383, a);
    return ua1ab(m, left - 34, a, x, y, n | c << 16 | v);
}

/// Manhandla_Update@BounceIfNeeded
pub(super) fn ua1ab(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA1AB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1AB LDA $0385
    let t = m.w(0x385);
    a = t; n = t;
    // A1AE BEQ $A1B3
    if n & 0xFF == 0 { return ua1b3(m, left - 7, a, x, y, n | f & !NZ); }
    // A1B0 JSR $A285
    m.push(0xA1); m.push(0xB2);
    return ua285(m, left - 12, a, x, y, n | f & !NZ);
}

/// Manhandla_Update@TurnIfNeeded
pub(super) fn ua1b3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0xA1B3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1B3 LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // A1B5 BNE $A1CC
    if n & 0xFF != 0 { return ua1cc(m, left - 7, a, x, y, n | f & !NZ); }
    // A1B7 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // A1B9 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // A1BB LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // A1BD CMP #$80
    let t = 0x80;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A1BF BCS $A21F
    if c != 0 { return ua21f(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // A1C1 JSR $B388
    m.push(0xA1); m.push(0xC3);
    return ub388(m, left - 26, a, x, y, n | c << 16 | f & V);
}

/// Manhandla_Update@CopyDirToHands
pub(super) fn ua1c4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xA1C4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1C4 LDA $9D
    let t = m.w(0x9D);
    a = t; n = t;
    // A1C6 STA $0385
    m.set_w(0x385, a);
    // A1C9 JSR $A285
    m.push(0xA1); m.push(0xCB);
    return ua285(m, left - 13, a, x, y, n | f & !NZ);
}

/// Manhandla_Update@MoveSegment
pub(super) fn ua1cc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA1CC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1CC CPX #$05
    let t = 0x05;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A1CE BNE $A1D5
    if n & 0xFF != 0 { return ua1d5(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A1D0 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // A1D2 STA $0384
    m.set_w(0x384, a);
    return ua1d5(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua1d5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA1D5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1D5 JSR $A28E
    m.push(0xA1); m.push(0xD7);
    return ua28e(m, left - 6, a, x, y, f);
}

pub(super) fn ua1d8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA1D8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1D8 JSR $A225
    m.push(0xA1); m.push(0xDA);
    return ua225(m, left - 6, a, x, y, f);
}

pub(super) fn ua1db(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xA1DB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1DB LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // A1DD CMP $0384
    let t = m.w(0x384);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A1E0 BEQ $A1E5
    if n & 0xFF == 0 { return ua1e5(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // A1E2 STA $0385
    m.set_w(0x385, a);
    return ua1e5(m, left - 14, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua1e5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 80 { return out(m, left, a, x, y, f, 0xA1E5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A1E5 LDA $0451,X
    let t = m.w(x + 0x0451); left -= (x + 0x51 >> 8) as i32;
    a = t; n = t;
    // A1E8 AND #$10
    let t = 0x10;
    a &= t; n = a;
    // A1EA LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A1EB LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A1EC LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A1ED LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A1EE STA $00
    m.set_w(0x00, a);
    // A1F0 LDA $0478,X
    let t = m.w(x + 0x0478); left -= (x + 0x78 >> 8) as i32;
    a = t; n = t;
    // A1F3 AND #$FE
    let t = 0xFE;
    a &= t; n = a;
    // A1F5 ORA $00
    let t = m.w(0x00);
    a |= t; n = a;
    // A1F7 STA $0478,X
    m.set_w(x + 0x0478, a);
    // A1FA CPX #$05
    let t = 0x05;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A1FC BEQ $A21C
    if n & 0xFF == 0 { return ua21c(m, left - 37, a, x, y, n | c << 16 | f & V); }
    // A1FE LDA $0478,X
    let t = m.w(x + 0x0478); left -= (x + 0x78 >> 8) as i32;
    a = t; n = t;
    // A201 CMP $0437,X
    let t = m.w(x + 0x0437); left -= (x + 0x37 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A204 BEQ $A21C
    if n & 0xFF == 0 { return ua21c(m, left - 46, a, x, y, n | c << 16 | f & V); }
    // A206 STA $0437,X
    m.set_w(x + 0x0437, a);
    // A209 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A20A BCS $A21C
    if c != 0 { return ua21c(m, left - 55, a, x, y, n | c << 16 | f & V); }
    // A20C LDA $19,X
    let t = m.w(x + 0x19 & 0xFF);
    a = t; n = t;
    // A20E CMP #$E0
    let t = 0xE0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A210 BCC $A21C
    if c == 0 { return ua21c(m, left - 63, a, x, y, n | c << 16 | f & V); }
    // A212 LDA $0356
    let t = m.w(0x356);
    a = t; n = t;
    // A215 BNE $A21C
    if n & 0xFF != 0 { return ua21c(m, left - 69, a, x, y, n | c << 16 | f & V); }
    // A217 LDA #$56
    let t = 0x56;
    a = t; n = t;
    // A219 JSR $82AF
    m.push(0xA2); m.push(0x1B);
    return u82af(m, left - 76, a, x, y, n | c << 16 | f & V);
}

/// Manhandla_Update@Draw
pub(super) fn ua21c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA21C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A21C JMP $A2EF
    return ua2ef(m, left - 3, a, x, y, f);
}

/// Manhandla_Update@TurnTowardTarget
pub(super) fn ua21f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA21F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A21F JSR $B31A
    m.push(0xA2); m.push(0x21);
    return ub31a(m, left - 6, a, x, y, f);
}

pub(super) fn ua222(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA222); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A222 JMP $A1C4
    return ua1c4(m, left - 3, a, x, y, f);
}

/// Manhandla_CheckCollisions
pub(super) fn ua225(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xA225); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A225 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // A227 PHA
    m.push(a);
    // A228 LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // A22A PHA
    m.push(a);
    // A22B JSR $79D0
    m.push(0xA2); m.push(0x2D);
    return to(m, left - 20, a, x, y, n | f & !NZ, 0x79D0);
}

pub(super) fn ua22e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0xA22E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A22E PLA
    a = m.pull(); n = a;
    // A22F STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // A231 PLA
    a = m.pull(); n = a;
    // A232 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // A234 CPX #$05
    let t = 0x05;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A236 BNE $A23D
    if n & 0xFF != 0 { return ua23d(m, left - 21, a, x, y, n | c << 16 | f & V); }
    // A238 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A23A STA $04F0,X
    m.set_w(x + 0x04F0, a);
    return ua23d(m, left - 27, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua23d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA23D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A23D JSR $8000
    m.push(0xA2); m.push(0x3F);
    return u8000(m, left - 6, a, x, y, f);
}

pub(super) fn ua240(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xA240); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A240 LDA $0405,X
    let t = m.w(x + 0x0405); left -= (x + 0x05 >> 8) as i32;
    a = t; n = t;
    // A243 BEQ $A27C
    if n & 0xFF == 0 { return ua27c(m, left - 7, a, x, y, n | f & !NZ); }
    // A245 JSR $EEE4
    m.push(0xA2); m.push(0x47);
    return bank7::ueee4(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn ua248(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA248); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A248 CPX #$05
    let t = 0x05;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A24A BNE $A252
    if n & 0xFF != 0 { return ua252(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A24C STA $0405,X
    m.set_w(x + 0x0405, a);
    // A24F JMP $A27C
    return ua27c(m, left - 12, a, x, y, n | c << 16 | f & V);
}

/// Manhandla_CheckCollisions@CountHands
pub(super) fn ua252(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xA252); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A252 LDY #$03
    let t = 0x03;
    y = t; n = t;
    // A254 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A256 STA $00
    m.set_w(0x00, a);
    return ua258(m, left - 7, a, x, y, n | f & !NZ);
}

/// Manhandla_CheckCollisions@LoopHand
pub(super) fn ua258(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xA258); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A258 LDA $0350,Y
    let t = m.w(y + 0x0350); left -= (y + 0x50 >> 8) as i32;
    a = t; n = t;
    // A25B CMP #$3C
    let t = 0x3C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A25D BNE $A261
    if n & 0xFF != 0 { return ua261(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // A25F INC $00
    let i = 0x00; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua261(m, left - 13, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua261(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xA261); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A261 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A262 BPL $A258
    if n & N == 0 { return ua258(m, left - 5, a, x, y, n | f & !NZ); }
    // A264 DEC $00
    let i = 0x00; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A266 BMI $A26A
    if n & N != 0 { return ua26a(m, left - 12, a, x, y, n | f & !NZ); }
    // A268 BNE $A27D
    if n & 0xFF != 0 { return ua27d(m, left - 14, a, x, y, n | f & !NZ); }
    return ua26a(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn ua26a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA26A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A26A JSR $B010
    m.push(0xA2); m.push(0x6C);
    return ub010(m, left - 6, a, x, y, f);
}

pub(super) fn ua26d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xA26D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A26D LDA #$5D
    let t = 0x5D;
    a = t; n = t;
    // A26F STA $0354
    m.set_w(0x354, a);
    // A272 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // A274 STA $040A
    m.set_w(0x40A, a);
    // A277 STA $2D
    m.set_w(0x2D, a);
    return ua279(m, left - 15, a, x, y, n | f & !NZ);
}

/// Manhandla_CheckCollisions@FlagHandDied
pub(super) fn ua279(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA279); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A279 INC $0383
    let i = 0x383; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua27c(m, left - 6, a, x, y, n | f & !NZ);
}

/// Manhandla_CheckCollisions@Exit
pub(super) fn ua27c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA27C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A27C RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xA27C) }; return to(m, left - 6, a, x, y, f, t);
}

/// Manhandla_CheckCollisions@MakeDeadDummy
pub(super) fn ua27d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA27D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A27D LDA #$5D
    let t = 0x5D;
    a = t; n = t;
    // A27F STA $034F,X
    m.set_w(x + 0x034F, a);
    // A282 JMP $A279
    return ua279(m, left - 10, a, x, y, n | f & !NZ);
}

/// Manhandla_SetAllSegmentsDirection
pub(super) fn ua285(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xA285); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A285 LDY #$04
    let t = 0x04;
    y = t; n = t;
    return ua287(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn ua287(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xA287); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A287 STA $0099,Y
    m.set_w(y + 0x0099, a);
    // A28A DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A28B BPL $A287
    if n & N == 0 { return ua287(m, left - 10, a, x, y, n | f & !NZ); }
    // A28D RTS
    let Some(t) = m.pull_return() else { return out(m, left - 9, a, x, y, n | f & !NZ, 0xA28D) }; return to(m, left - 15, a, x, y, n | f & !NZ, t);
}

/// Manhandla_Move
pub(super) fn ua28e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 56 { return out(m, left, a, x, y, f, 0xA28E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A28E LDA $041F,X
    let t = m.w(x + 0x041F); left -= (x + 0x1F >> 8) as i32;
    a = t; n = t;
    // A291 AND #$E0
    let t = 0xE0;
    a &= t; n = a;
    // A293 CLC
    c = 0;
    // A294 ADC $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A297 STA $0412,X
    m.set_w(x + 0x0412, a);
    // A29A LDA $042C,X
    let t = m.w(x + 0x042C); left -= (x + 0x2C >> 8) as i32;
    a = t; n = t;
    // A29D ADC #$00
    let t = 0x00;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A29F STA $03
    m.set_w(0x03, a);
    // A2A1 LDA #$A1
    let t = 0xA1;
    a = t; n = t;
    // A2A3 STA $02
    m.set_w(0x02, a);
    // A2A5 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // A2A7 BIT $02
    let t = m.w(0x02);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // A2A9 BEQ $A2B2
    if n & 0xFF == 0 { return ua2b2(m, left - 41, a, x, y, n | c << 16 | v); }
    // A2AB LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // A2AD CLC
    c = 0;
    // A2AE ADC $03
    let t = m.w(0x03);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A2B0 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    return ua2b2(m, left - 53, a, x, y, n | c << 16 | v);
}

/// Manhandla_Move@Left
pub(super) fn ua2b2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0xA2B2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2B2 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // A2B4 ASL $02
    let i = 0x02; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    // A2B6 BIT $02
    let t = m.w(0x02);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // A2B8 BEQ $A2C0
    if n & 0xFF == 0 { return ua2c0(m, left - 15, a, x, y, n | c << 16 | v); }
    // A2BA LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // A2BC SBC $03
    let t = m.w(0x03);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A2BE STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    return ua2c0(m, left - 25, a, x, y, n | c << 16 | v);
}

/// Manhandla_Move@Down
pub(super) fn ua2c0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0xA2C0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2C0 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // A2C2 ASL $02
    let i = 0x02; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    // A2C4 BIT $02
    let t = m.w(0x02);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // A2C6 BEQ $A2CE
    if n & 0xFF == 0 { return ua2ce(m, left - 15, a, x, y, n | c << 16 | v); }
    // A2C8 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // A2CA ADC $03
    let t = m.w(0x03);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A2CC STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    return ua2ce(m, left - 25, a, x, y, n | c << 16 | v);
}

/// Manhandla_Move@Up
pub(super) fn ua2ce(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0xA2CE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2CE LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // A2D0 ASL $02
    let i = 0x02; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    // A2D2 BIT $02
    let t = m.w(0x02);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // A2D4 BEQ $A2DC
    if n & 0xFF == 0 { return ua2dc(m, left - 15, a, x, y, n | c << 16 | v); }
    // A2D6 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // A2D8 SBC $03
    let t = m.w(0x03);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A2DA STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    return ua2dc(m, left - 25, a, x, y, n | c << 16 | v);
}

/// Manhandla_Move@IncFrameAccum
pub(super) fn ua2dc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0xA2DC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2DC LDA $19,X
    let t = m.w(x + 0x19 & 0xFF);
    a = t; n = t;
    // A2DE AND #$03
    let t = 0x03;
    a &= t; n = a;
    // A2E0 CLC
    c = 0;
    // A2E1 ADC $03
    let t = m.w(0x03);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A2E3 ADC $0451,X
    let t = m.w(x + 0x0451); left -= (x + 0x51 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A2E6 STA $0451,X
    m.set_w(x + 0x0451, a);
    // A2E9 JSR $B2CD
    m.push(0xA2); m.push(0xEB);
    return ub2cd(m, left - 26, a, x, y, n | c << 16 | v);
}

pub(super) fn ua2ec(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA2EC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2EC JMP $FA93
    return bank7::ufa93(m, left - 3, a, x, y, f);
}

/// Manhandla_Draw
pub(super) fn ua2ef(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA2EF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2EF JSR $FA93
    m.push(0xA2); m.push(0xF1);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn ua2f2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xA2F2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2F2 LDA $0478,X
    let t = m.w(x + 0x0478); left -= (x + 0x78 >> 8) as i32;
    a = t; n = t;
    // A2F5 PHA
    m.push(a);
    // A2F6 AND #$80
    let t = 0x80;
    a &= t; n = a;
    // A2F8 ORA #$01
    let t = 0x01;
    a |= t; n = a;
    // A2FA JSR $7988
    m.push(0xA2); m.push(0xFC);
    return to(m, left - 17, a, x, y, n | f & !NZ, 0x7988);
}

pub(super) fn ua2fd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA2FD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A2FD PLA
    a = m.pull(); n = a;
    // A2FE PHA
    m.push(a);
    // A2FF AND #$40
    let t = 0x40;
    a &= t; n = a;
    // A301 BEQ $A305
    if n & 0xFF == 0 { return ua305(m, left - 12, a, x, y, n | f & !NZ); }
    // A303 INC $0F
    let i = 0x0F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua305(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn ua305(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xA305); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A305 PLA
    a = m.pull(); n = a;
    // A306 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // A308 CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A30A BEQ $A313
    if n & 0xFF == 0 { return ua313(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // A30C CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A30E BEQ $A313
    if n & 0xFF == 0 { return ua313(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // A310 JMP $77DB
    return to(m, left - 17, a, x, y, n | c << 16 | f & V, 0x77DB);
}

pub(super) fn ua313(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA313); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A313 JMP $77DF
    return to(m, left - 3, a, x, y, f, 0x77DF);
}

/// Gohma_Update
pub(super) fn ua316(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0xA316); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A316 LDA $0451,X
    let t = m.w(x + 0x0451); left -= (x + 0x51 >> 8) as i32;
    a = t; n = t;
    // A319 BNE $A331
    if n & 0xFF != 0 { return ua331(m, left - 7, a, x, y, n | f & !NZ); }
    // A31B LDA #$01
    let t = 0x01;
    a = t; n = t;
    // A31D LDY $18,X
    let t = m.w(x + 0x18 & 0xFF);
    y = t; n = t;
    // A31F CPY #$B0
    let t = 0xB0;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // A321 BCS $A329
    if c != 0 { return ua329(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // A323 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A324 CPY #$60
    let t = 0x60;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // A326 BCS $A329
    if c != 0 { return ua329(m, left - 23, a, x, y, n | c << 16 | f & V); }
    // A328 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    return ua329(m, left - 24, a, x, y, n | c << 16 | f & V);
}

/// Gohma_Update@ChangeDir
pub(super) fn ua329(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xA329); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A329 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // A32B INC $0451,X
    let i = x + 0x0451; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A32E JMP $A380
    return ua380(m, left - 14, a, x, y, n | f & !NZ);
}

/// Gohma_Update@Move
pub(super) fn ua331(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 43 { return out(m, left, a, x, y, f, 0xA331); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A331 LDA $041F,X
    let t = m.w(x + 0x041F); left -= (x + 0x1F >> 8) as i32;
    a = t; n = t;
    // A334 CLC
    c = 0;
    // A335 ADC #$80
    let t = 0x80;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A337 STA $041F,X
    m.set_w(x + 0x041F, a);
    // A33A BCC $A380
    if c == 0 { return ua380(m, left - 16, a, x, y, n | c << 16 | v); }
    // A33C INC $0412,X
    let i = x + 0x0412; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A33F LDA #$01
    let t = 0x01;
    a = t; n = t;
    // A341 STA $02
    m.set_w(0x02, a);
    // A343 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // A345 BIT $02
    let t = m.w(0x02);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // A347 BEQ $A34B
    if n & 0xFF == 0 { return ua34b(m, left - 37, a, x, y, n | c << 16 | v); }
    // A349 INC $70,X
    let i = x + 0x70 & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua34b(m, left - 42, a, x, y, n | c << 16 | v);
}

pub(super) fn ua34b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA34B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A34B ASL $02
    let i = 0x02; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    // A34D BIT $02
    let t = m.w(0x02);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // A34F BEQ $A353
    if n & 0xFF == 0 { return ua353(m, left - 11, a, x, y, n | c << 16 | v); }
    // A351 DEC $70,X
    let i = x + 0x70 & 0xFF; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return ua353(m, left - 16, a, x, y, n | c << 16 | v);
}

pub(super) fn ua353(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA353); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A353 ASL $02
    let i = 0x02; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    // A355 BIT $02
    let t = m.w(0x02);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // A357 BEQ $A35B
    if n & 0xFF == 0 { return ua35b(m, left - 11, a, x, y, n | c << 16 | v); }
    // A359 INC $84,X
    let i = x + 0x84 & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ua35b(m, left - 16, a, x, y, n | c << 16 | v);
}

pub(super) fn ua35b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA35B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A35B ASL $02
    let i = 0x02; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    // A35D BIT $02
    let t = m.w(0x02);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // A35F BEQ $A363
    if n & 0xFF == 0 { return ua363(m, left - 11, a, x, y, n | c << 16 | v); }
    // A361 DEC $84,X
    let i = x + 0x84 & 0xFF; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return ua363(m, left - 16, a, x, y, n | c << 16 | v);
}

pub(super) fn ua363(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xA363); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A363 LDA $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    a = t; n = t;
    // A366 CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A368 BNE $A380
    if n & 0xFF != 0 { return ua380(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // A36A LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A36C STA $0412,X
    m.set_w(x + 0x0412, a);
    // A36F JSR $B2E2
    m.push(0xA3); m.push(0x71);
    return ub2e2(m, left - 21, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua372(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xA372); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A372 LDA $045E,X
    let t = m.w(x + 0x045E); left -= (x + 0x5E >> 8) as i32;
    a = t; n = t;
    // A375 INC $045E,X
    let i = x + 0x045E; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A378 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A379 BCC $A380
    if c == 0 { return ua380(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // A37B LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A37D STA $0451,X
    m.set_w(x + 0x0451, a);
    return ua380(m, left - 22, a, x, y, n | c << 16 | f & V);
}

/// Gohma_Update@AnimateEye
pub(super) fn ua380(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0xA380); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A380 LDA $042C,X
    let t = m.w(x + 0x042C); left -= (x + 0x2C >> 8) as i32;
    a = t; n = t;
    // A383 BNE $A391
    if n & 0xFF != 0 { return ua391(m, left - 7, a, x, y, n | f & !NZ); }
    // A385 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // A387 STA $0444,X
    m.set_w(x + 0x0444, a);
    // A38A LDA #$C0
    let t = 0xC0;
    a = t; n = t;
    // A38C ORA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a |= t; n = a;
    // A38E STA $042C,X
    m.set_w(x + 0x042C, a);
    return ua391(m, left - 24, a, x, y, n | f & !NZ);
}

/// Gohma_Update@DecNextOpenEyeCounter
pub(super) fn ua391(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xA391); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A391 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // A393 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A394 BCC $A399
    if c == 0 { return ua399(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // A396 DEC $042C,X
    let i = x + 0x042C; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return ua399(m, left - 14, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua399(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0xA399); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A399 LDA $0444,X
    let t = m.w(x + 0x0444); left -= (x + 0x44 >> 8) as i32;
    a = t; n = t;
    // A39C BEQ $A3C8
    if n & 0xFF == 0 { return ua3c8(m, left - 7, a, x, y, n | f & !NZ); }
    // A39E DEC $0444,X
    let i = x + 0x0444; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A3A1 LDY #$02
    let t = 0x02;
    y = t; n = t;
    // A3A3 CMP #$70
    let t = 0x70;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A3A5 BCS $A3AC
    if c != 0 { return ua3ac(m, left - 20, a, x, y, n | c << 16 | f & V); }
    // A3A7 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A3A9 BCC $A3AC
    if c == 0 { return ua3ac(m, left - 24, a, x, y, n | c << 16 | f & V); }
    // A3AB INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return ua3ac(m, left - 25, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua3ac(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xA3AC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3AC TYA
    a = y; n = a;
    return ua3ad(m, left - 2, a, x, y, n | f & !NZ);
}

/// Gohma_Update@SetEyeStateAndShoot
pub(super) fn ua3ad(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xA3AD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3AD STA $046B,X
    m.set_w(x + 0x046B, a);
    return ua3b0(m, left - 5, a, x, y, f);
}

/// Gohma_Update@ShootAnimateCollide
pub(super) fn ua3b0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xA3B0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3B0 DEC $0380,X
    let i = x + 0x0380; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A3B3 BNE $A3BF
    if n & 0xFF != 0 { return ua3bf(m, left - 10, a, x, y, n | f & !NZ); }
    // A3B5 LDA #$41
    let t = 0x41;
    a = t; n = t;
    // A3B7 STA $0380,X
    m.set_w(x + 0x0380, a);
    // A3BA LDA #$56
    let t = 0x56;
    a = t; n = t;
    // A3BC JSR $82AF
    m.push(0xA3); m.push(0xBE);
    return u82af(m, left - 24, a, x, y, n | f & !NZ);
}

/// Gohma_Update@AnimateAndCheckCollisions
pub(super) fn ua3bf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA3BF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3BF LDA $046B,X
    let t = m.w(x + 0x046B); left -= (x + 0x6B >> 8) as i32;
    a = t; n = t;
    // A3C2 JSR $A3E3
    m.push(0xA3); m.push(0xC4);
    return ua3e3(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn ua3c5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA3C5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3C5 JMP $A422
    return ua422(m, left - 3, a, x, y, f);
}

/// Gohma_Update@AnimateClosedEye
pub(super) fn ua3c8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0xA3C8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3C8 INC $0478,X
    let i = x + 0x0478; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A3CB LDA $0478,X
    let t = m.w(x + 0x0478); left -= (x + 0x78 >> 8) as i32;
    a = t; n = t;
    // A3CE CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A3D0 BNE $A3B0
    if n & 0xFF != 0 { return ua3b0(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // A3D2 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A3D4 STA $0478,X
    m.set_w(x + 0x0478, a);
    // A3D7 LDA $046B,X
    let t = m.w(x + 0x046B); left -= (x + 0x6B >> 8) as i32;
    a = t; n = t;
    // A3DA AND #$01
    let t = 0x01;
    a &= t; n = a;
    // A3DC EOR #$01
    let t = 0x01;
    a ^= t; n = a;
    // A3DE JMP $A3AD
    return ua3ad(m, left - 33, a, x, y, n | c << 16 | f & V);
}

/// Gohma_AnimateAndDraw
pub(super) fn ua3e3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xA3E3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3E3 PHA
    m.push(a);
    // A3E4 JSR $FA93
    m.push(0xA3); m.push(0xE6);
    return bank7::ufa93(m, left - 9, a, x, y, f);
}

pub(super) fn ua3e7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA3E7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3E7 JSR $A419
    m.push(0xA3); m.push(0xE9);
    return ua419(m, left - 6, a, x, y, f);
}

pub(super) fn ua3ea(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA3EA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3EA PLA
    a = m.pull(); n = a;
    // A3EB JSR $77DB
    m.push(0xA3); m.push(0xED);
    return to(m, left - 10, a, x, y, n | f & !NZ, 0x77DB);
}

pub(super) fn ua3ee(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA3EE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3EE LDA #$10
    let t = 0x10;
    a = t; n = t;
    // A3F0 JSR $FA89
    m.push(0xA3); m.push(0xF2);
    return bank7::ufa89(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ua3f3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA3F3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3F3 LDY #$01
    let t = 0x01;
    y = t; n = t;
    // A3F5 JSR $A3FA
    m.push(0xA3); m.push(0xF7);
    return ua3fa(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ua3f8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xA3F8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3F8 LDY #$00
    let t = 0x00;
    y = t; n = t;
    return ua3fa(m, left - 2, a, x, y, n | f & !NZ);
}

/// Gohma_DrawLegsOneSide
pub(super) fn ua3fa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0xA3FA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A3FA LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // A3FC CLC
    c = 0;
    // A3FD ADC $A3E1,Y
    let t = m.p(y + 0x123E1); left -= (y + 0xE1 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A400 STA $00
    m.set_w(0x00, a);
    // A402 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // A404 STA $01
    m.set_w(0x01, a);
    // A406 JSR $A419
    m.push(0xA4); m.push(0x08);
    return ua419(m, left - 26, a, x, y, n | c << 16 | v);
}

pub(super) fn ua409(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA409); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A409 JSR $FA72
    m.push(0xA4); m.push(0x0B);
    return bank7::ufa72(m, left - 6, a, x, y, f);
}

pub(super) fn ua40c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xA40C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A40C TYA
    a = y; n = a;
    // A40D CLC
    c = 0;
    // A40E ADC $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A411 AND #$01
    let t = 0x01;
    a &= t; n = a;
    // A413 CLC
    c = 0;
    // A414 ADC #$04
    let t = 0x04;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A416 JMP $77DF
    return to(m, left - 17, a, x, y, n | c << 16 | v, 0x77DF);
}

/// Gohma_SetSpriteAttributes
pub(super) fn ua419(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA419); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A419 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // A41C SEC
    c = 1;
    // A41D SBC #$32
    let t = 0x32;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A41F JMP $7988
    return to(m, left - 11, a, x, y, n | c << 16 | v, 0x7988);
}

/// Gohma_CheckCollisions
pub(super) fn ua422(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xA422); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A422 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // A424 PHA
    m.push(a);
    // A425 SEC
    c = 1;
    // A426 SBC #$10
    let t = 0x10;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A428 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // A42A LDA #$05
    let t = 0x05;
    a = t; n = t;
    // A42C STA $0F
    m.set_w(0x0F, a);
    return ua42e(m, left - 20, a, x, y, n | c << 16 | v);
}

/// Gohma_CheckCollisions@LoopPart
pub(super) fn ua42e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA42E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A42E JSR $79D0
    m.push(0xA4); m.push(0x30);
    return to(m, left - 6, a, x, y, f, 0x79D0);
}

pub(super) fn ua431(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0xA431); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A431 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // A433 CLC
    c = 0;
    // A434 ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A436 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // A438 DEC $0F
    let i = 0x0F; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A43A BNE $A42E
    if n & 0xFF != 0 { return ua42e(m, left - 20, a, x, y, n | c << 16 | v); }
    // A43C PLA
    a = m.pull(); n = a;
    // A43D STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // A43F RTS
    let Some(t) = m.pull_return() else { return out(m, left - 27, a, x, y, n | c << 16 | v, 0xA43F) }; return to(m, left - 33, a, x, y, n | c << 16 | v, t);
}

/// Gohma_HandleWeaponCollision
pub(super) fn ua440(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xA440); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A440 CPY #$12
    let t = 0x12;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // A442 BNE $A44E
    if n & 0xFF != 0 { return ua44e(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A444 LDA #$28
    let t = 0x28;
    a = t; n = t;
    // A446 STA $00AC,Y
    m.set_w(y + 0x00AC, a);
    // A449 LDA #$04
    let t = 0x04;
    a = t; n = t;
    // A44B STA $03D0,Y
    m.set_w(y + 0x03D0, a);
    return ua44e(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Gohma_HandleWeaponCollision@CheckHitEye
pub(super) fn ua44e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA44E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A44E LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // A450 CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A452 BEQ $A458
    if n & 0xFF == 0 { return ua458(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // A454 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A456 BNE $A471
    if n & 0xFF != 0 { return ua471(m, left - 12, a, x, y, n | c << 16 | f & V); }
    return ua458(m, left - 11, a, x, y, n | c << 16 | f & V);
}

/// Gohma_HandleWeaponCollision@CheckEyeOpen
pub(super) fn ua458(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xA458); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A458 LDA $046B,X
    let t = m.w(x + 0x046B); left -= (x + 0x6B >> 8) as i32;
    a = t; n = t;
    // A45B CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A45D BNE $A471
    if n & 0xFF != 0 { return ua471(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // A45F LDA $0098,Y
    let t = m.w(y + 0x0098); left -= (y + 0x98 >> 8) as i32;
    a = t; n = t;
    // A462 CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A464 BNE $A471
    if n & 0xFF != 0 { return ua471(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // A466 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // A468 STA $0601
    m.set_w(0x601, a);
    // A46B JSR $7C54
    m.push(0xA4); m.push(0x6D);
    return to(m, left - 28, a, x, y, n | c << 16 | f & V, 0x7C54);
}

pub(super) fn ua46e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA46E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A46E JSR $800D
    m.push(0xA4); m.push(0x70);
    return u800d(m, left - 6, a, x, y, f);
}

/// Gohma_HandleWeaponCollision@PlayParryTune
pub(super) fn ua471(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA471); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A471 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // A473 STA $0604
    m.set_w(0x604, a);
    // A476 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | f & !NZ, 0xA476) }; return to(m, left - 12, a, x, y, n | f & !NZ, t);
}

/// Gleeok_UpdateFlyingHead
pub(super) fn ua477(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA477); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A477 JSR $A4AC
    m.push(0xA4); m.push(0x79);
    return ua4ac(m, left - 6, a, x, y, f);
}

pub(super) fn ua47a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA47A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A47A JSR $B288
    m.push(0xA4); m.push(0x7C);
    return ub288(m, left - 6, a, x, y, f);
}

pub(super) fn ua47d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0xA47D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A47D LDA $0437,X
    let t = m.w(x + 0x0437); left -= (x + 0x37 >> 8) as i32;
    a = t; n = t;
    // A480 AND #$01
    let t = 0x01;
    a &= t; n = a;
    // A482 BNE $A494
    if n & 0xFF != 0 { return ua494(m, left - 9, a, x, y, n | f & !NZ); }
    // A484 LDA $19,X
    let t = m.w(x + 0x19 & 0xFF);
    a = t; n = t;
    // A486 CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A488 BCS $A494
    if c != 0 { return ua494(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // A48A LDA $035A
    let t = m.w(0x35A);
    a = t; n = t;
    // A48D BNE $A494
    if n & 0xFF != 0 { return ua494(m, left - 23, a, x, y, n | c << 16 | f & V); }
    // A48F LDA #$56
    let t = 0x56;
    a = t; n = t;
    // A491 JSR $82AF
    m.push(0xA4); m.push(0x93);
    return u82af(m, left - 30, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua494(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA494); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A494 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // A496 JSR $FA89
    m.push(0xA4); m.push(0x98);
    return bank7::ufa89(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ua499(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA499); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A499 LDA $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    a = t; n = t;
    // A49C JSR $77DB
    m.push(0xA4); m.push(0x9E);
    return to(m, left - 10, a, x, y, n | f & !NZ, 0x77DB);
}

pub(super) fn ua49f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA49F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A49F JSR $79D0
    m.push(0xA4); m.push(0xA1);
    return to(m, left - 6, a, x, y, f, 0x79D0);
}

pub(super) fn ua4a2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA4A2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4A2 JSR $FEDA
    m.push(0xA4); m.push(0xA4);
    return bank7::ufeda(m, left - 6, a, x, y, f);
}

pub(super) fn ua4a5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA4A5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4A5 JSR $EEE6
    m.push(0xA4); m.push(0xA7);
    return bank7::ueee6(m, left - 6, a, x, y, f);
}

pub(super) fn ua4a8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA4A8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4A8 STA $04F0,X
    m.set_w(x + 0x04F0, a);
    // A4AB RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, f, 0xA4AB) }; return to(m, left - 11, a, x, y, f, t);
}

/// Gleeok_ControlFlyingHeadFlight
pub(super) fn ua4ac(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA4AC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4AC LDA $0444,X
    let t = m.w(x + 0x0444); left -= (x + 0x44 >> 8) as i32;
    a = t; n = t;
    // A4AF JSR $E5E2
    m.push(0xA4); m.push(0xB1);
    return bank7::ue5e2(m, left - 10, a, x, y, n | f & !NZ);
}

/// Flyer_GleeokHeadDecideState
pub(super) fn ua4ba(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA4BA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4BA LDY #$02
    let t = 0x02;
    y = t; n = t;
    // A4BC LDA $19,X
    let t = m.w(x + 0x19 & 0xFF);
    a = t; n = t;
    // A4BE CMP #$D0
    let t = 0xD0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A4C0 BCC $A4C3
    if c == 0 { return ua4c3(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // A4C2 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return ua4c3(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua4c3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA4C3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4C3 JMP $84C1
    return u84c1(m, left - 3, a, x, y, f);
}

/// Gleeok_Update
pub(super) fn ua4de(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA4DE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4DE JSR $A825
    m.push(0xA4); m.push(0xE0);
    return ua825(m, left - 6, a, x, y, f);
}

pub(super) fn ua4e1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA4E1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4E1 LDA $0350
    let t = m.w(0x350);
    a = t; n = t;
    // A4E4 SEC
    c = 1;
    // A4E5 SBC #$42
    let t = 0x42;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A4E7 STA $04D7
    m.set_w(0x4D7, a);
    return ua4ea(m, left - 12, a, x, y, n | c << 16 | v);
}

/// Gleeok_Update@LoopNeck
pub(super) fn ua4ea(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xA4EA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4EA LDY $04D7
    let t = m.w(0x4D7);
    y = t; n = t;
    // A4ED LDA $E6BE,Y
    let t = m.p(y + 0x1E6BE); left -= (y + 0xBE >> 8) as i32;
    a = t; n = t;
    // A4F0 BIT $0511
    let t = m.w(0x511);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // A4F3 BEQ $A4F8
    if n & 0xFF == 0 { return ua4f8(m, left - 15, a, x, y, n | c << 16 | v); }
    // A4F5 JMP $A547
    return ua547(m, left - 17, a, x, y, n | c << 16 | v);
}

pub(super) fn ua4f8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA4F8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4F8 JSR $A54D
    m.push(0xA4); m.push(0xFA);
    return ua54d(m, left - 6, a, x, y, f);
}

/// Gleeok_Update@LoadNeckBytes
pub(super) fn ua4fb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 56 { return out(m, left, a, x, y, f, 0xA4FB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A4FB LDA ($00),Y
    let p = m.pointer(0x00); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left, a, x, y, f, 0xA4FB) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A4FD STA $0071,Y
    m.set_w(y + 0x0071, a);
    // A500 LDA ($02),Y
    let p = m.pointer(0x02); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 10, a, x, y, n | f & !NZ, 0xA500) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A502 STA $0085,Y
    m.set_w(y + 0x0085, a);
    // A505 LDA ($04),Y
    let p = m.pointer(0x04); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 20, a, x, y, n | f & !NZ, 0xA505) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // A507 STA $0413,Y
    m.set_w(y + 0x0413, a);
    // A50A DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A50B BPL $A4FB
    if n & N == 0 { return ua4fb(m, left - 36, a, x, y, n | f & !NZ); }
    // A50D LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // A50F AND #$03
    let t = 0x03;
    a &= t; n = a;
    // A511 STA $00
    m.set_w(0x00, a);
    // A513 CPX $00
    let t = m.w(0x00);
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A515 BNE $A52F
    if n & 0xFF != 0 { return ua52f(m, left - 48, a, x, y, n | c << 16 | f & V); }
    // A517 JSR $A576
    m.push(0xA5); m.push(0x19);
    return ua576(m, left - 53, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua51a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA51A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A51A JSR $A7A4
    m.push(0xA5); m.push(0x1C);
    return ua7a4(m, left - 6, a, x, y, f);
}

pub(super) fn ua51d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xA51D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A51D LDX #$05
    let t = 0x05;
    x = t; n = t;
    // A51F LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // A521 CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A523 BCS $A52F
    if c != 0 { return ua52f(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // A525 LDA $035A
    let t = m.w(0x35A);
    a = t; n = t;
    // A528 BNE $A52F
    if n & 0xFF != 0 { return ua52f(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // A52A LDA #$56
    let t = 0x56;
    a = t; n = t;
    // A52C JSR $82AF
    m.push(0xA5); m.push(0x2E);
    return u82af(m, left - 24, a, x, y, n | c << 16 | f & V);
}

/// Gleeok_Update@DrawAndCheckCollisions
pub(super) fn ua52f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA52F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A52F JSR $A6E5
    m.push(0xA5); m.push(0x31);
    return ua6e5(m, left - 6, a, x, y, f);
}

pub(super) fn ua532(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA532); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A532 JSR $A54D
    m.push(0xA5); m.push(0x34);
    return ua54d(m, left - 6, a, x, y, f);
}

/// Gleeok_Update@SaveNeckBytes
pub(super) fn ua535(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0xA535); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A535 LDA $0071,Y
    let t = m.w(y + 0x0071); left -= (y + 0x71 >> 8) as i32;
    a = t; n = t;
    // A538 STA ($00),Y
    if !m.write_at(m.pointer(0x00) + y & 0xFFFF, a) { return out(m, left - 4, a, x, y, n | f & !NZ, 0xA538) }
    // A53A LDA $0085,Y
    let t = m.w(y + 0x0085); left -= (y + 0x85 >> 8) as i32;
    a = t; n = t;
    // A53D STA ($02),Y
    if !m.write_at(m.pointer(0x02) + y & 0xFFFF, a) { return out(m, left - 14, a, x, y, n | f & !NZ, 0xA53D) }
    // A53F LDA $0413,Y
    let t = m.w(y + 0x0413); left -= (y + 0x13 >> 8) as i32;
    a = t; n = t;
    // A542 STA ($04),Y
    if !m.write_at(m.pointer(0x04) + y & 0xFFFF, a) { return out(m, left - 24, a, x, y, n | f & !NZ, 0xA542) }
    // A544 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A545 BPL $A535
    if n & N == 0 { return ua535(m, left - 35, a, x, y, n | f & !NZ); }
    return ua547(m, left - 34, a, x, y, n | f & !NZ);
}

/// Gleeok_Update@NextLoopNeck
pub(super) fn ua547(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xA547); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A547 DEC $04D7
    let i = 0x4D7; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A54A BPL $A4EA
    if n & N == 0 { return ua4ea(m, left - 10, a, x, y, n | f & !NZ); }
    // A54C RTS
    let Some(t) = m.pull_return() else { return out(m, left - 8, a, x, y, n | f & !NZ, 0xA54C) }; return to(m, left - 14, a, x, y, n | f & !NZ, t);
}

/// Gleeok_FetchNeckAddrs
pub(super) fn ua54d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 60 { return out(m, left, a, x, y, f, 0xA54D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A54D LDX $04D7
    let t = m.w(0x4D7);
    x = t; n = t;
    // A550 LDA $A4C6,X
    let t = m.p(x + 0x124C6); left -= (x + 0xC6 >> 8) as i32;
    a = t; n = t;
    // A553 STA $00
    m.set_w(0x00, a);
    // A555 LDA $A4CA,X
    let t = m.p(x + 0x124CA); left -= (x + 0xCA >> 8) as i32;
    a = t; n = t;
    // A558 STA $01
    m.set_w(0x01, a);
    // A55A LDA $A4CE,X
    let t = m.p(x + 0x124CE); left -= (x + 0xCE >> 8) as i32;
    a = t; n = t;
    // A55D STA $02
    m.set_w(0x02, a);
    // A55F LDA $A4D2,X
    let t = m.p(x + 0x124D2); left -= (x + 0xD2 >> 8) as i32;
    a = t; n = t;
    // A562 STA $03
    m.set_w(0x03, a);
    // A564 LDA $A4D6,X
    let t = m.p(x + 0x124D6); left -= (x + 0xD6 >> 8) as i32;
    a = t; n = t;
    // A567 STA $04
    m.set_w(0x04, a);
    // A569 LDA $A4DA,X
    let t = m.p(x + 0x124DA); left -= (x + 0xDA >> 8) as i32;
    a = t; n = t;
    // A56C STA $05
    m.set_w(0x05, a);
    // A56E LDY #$05
    let t = 0x05;
    y = t; n = t;
    // A570 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 48, a, x, y, n | f & !NZ, 0xA570) }; return to(m, left - 54, a, x, y, n | f & !NZ, t);
}

/// Gleeok_MoveNeck_DivideBy4Unsigned
pub(super) fn ua571(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xA571); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A571 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A572 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A573 JMP $A585
    return ua585(m, left - 7, a, x, y, n | c << 16 | f & V);
}

/// Gleeok_MoveNeck
pub(super) fn ua576(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA576); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A576 LDA $75
    let t = m.w(0x75);
    a = t; n = t;
    // A578 SEC
    c = 1;
    // A579 SBC $71
    let t = m.w(0x71);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A57B BPL $A571
    if n & N == 0 { return ua571(m, left - 11, a, x, y, n | c << 16 | v); }
    // A57D JSR $7021
    m.push(0xA5); m.push(0x7F);
    return to(m, left - 16, a, x, y, n | c << 16 | v, 0x7021);
}

pub(super) fn ua580(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA580); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A580 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A581 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A582 JSR $7021
    m.push(0xA5); m.push(0x84);
    return to(m, left - 10, a, x, y, n | c << 16 | f & V, 0x7021);
}

/// Gleeok_MoveNeck_StoreRefDistance
pub(super) fn ua585(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA585); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A585 STA $04D8
    m.set_w(0x4D8, a);
    // A588 JSR $701F
    m.push(0xA5); m.push(0x8A);
    return to(m, left - 10, a, x, y, f, 0x701F);
}

pub(super) fn ua58b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA58B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A58B LDX #$00
    let t = 0x00;
    x = t; n = t;
    // A58D JSR $A621
    m.push(0xA5); m.push(0x8F);
    return ua621(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ua590(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xA590); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A590 LDA $89
    let t = m.w(0x89);
    a = t; n = t;
    // A592 SEC
    c = 1;
    // A593 SBC $85
    let t = m.w(0x85);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A595 JSR $701F
    m.push(0xA5); m.push(0x97);
    return to(m, left - 14, a, x, y, n | c << 16 | v, 0x701F);
}

pub(super) fn ua598(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA598); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A598 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A599 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // A59A INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // A59B JSR $A621
    m.push(0xA5); m.push(0x9D);
    return ua621(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua59e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xA59E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A59E LDX #$00
    let t = 0x00;
    x = t; n = t;
    return ua5a0(m, left - 2, a, x, y, n | f & !NZ);
}

/// Gleeok_MoveNeck_StoreRefDistance@KeepSegsNearNeighbors
pub(super) fn ua5a0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA5A0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5A0 LDA $71,X
    let t = m.w(x + 0x71 & 0xFF);
    a = t; n = t;
    // A5A2 SEC
    c = 1;
    // A5A3 SBC $72,X
    let t = m.w(x + 0x72 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A5A5 JSR $701F
    m.push(0xA5); m.push(0xA7);
    return to(m, left - 16, a, x, y, n | c << 16 | v, 0x701F);
}

pub(super) fn ua5a8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xA5A8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5A8 CMP $04DD
    let t = m.w(0x4DD);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A5AB BCC $A5BC
    if c == 0 { return ua5bc(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // A5AD LDA $72,X
    let t = m.w(x + 0x72 & 0xFF);
    a = t; n = t;
    // A5AF TAY
    y = a; n = y;
    // A5B0 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A5B1 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A5B2 CMP $71,X
    let t = m.w(x + 0x71 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A5B4 BCC $A5BA
    if c == 0 { return ua5ba(m, left - 23, a, x, y, n | c << 16 | f & V); }
    // A5B6 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A5B7 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A5B8 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A5B9 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    return ua5ba(m, left - 30, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua5ba(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xA5BA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5BA STY $72,X
    m.set_w(x + 0x72 & 0xFF, y);
    return ua5bc(m, left - 4, a, x, y, f);
}

/// Gleeok_MoveNeck_StoreRefDistance@CheckDistanceV
pub(super) fn ua5bc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA5BC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5BC LDA $85,X
    let t = m.w(x + 0x85 & 0xFF);
    a = t; n = t;
    // A5BE SEC
    c = 1;
    // A5BF SBC $86,X
    let t = m.w(x + 0x86 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A5C1 JSR $701F
    m.push(0xA5); m.push(0xC3);
    return to(m, left - 16, a, x, y, n | c << 16 | v, 0x701F);
}

pub(super) fn ua5c4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xA5C4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5C4 CMP $04DE
    let t = m.w(0x4DE);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A5C7 BCC $A5D8
    if c == 0 { return ua5d8(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // A5C9 LDA $86,X
    let t = m.w(x + 0x86 & 0xFF);
    a = t; n = t;
    // A5CB TAY
    y = a; n = y;
    // A5CC INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A5CD INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A5CE CMP $85,X
    let t = m.w(x + 0x85 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A5D0 BCC $A5D6
    if c == 0 { return ua5d6(m, left - 23, a, x, y, n | c << 16 | f & V); }
    // A5D2 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A5D3 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A5D4 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A5D5 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    return ua5d6(m, left - 30, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua5d6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xA5D6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5D6 STY $86,X
    m.set_w(x + 0x86 & 0xFF, y);
    return ua5d8(m, left - 4, a, x, y, f);
}

/// Gleeok_MoveNeck_StoreRefDistance@NextKeepSegsNearNeighbors
pub(super) fn ua5d8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA5D8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5D8 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // A5D9 CPX #$04
    let t = 0x04;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A5DB BNE $A5A0
    if n & 0xFF != 0 { return ua5a0(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // A5DD LDX #$00
    let t = 0x00;
    x = t; n = t;
    return ua5df(m, left - 8, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua5df(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA5DF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5DF JSR $A643
    m.push(0xA5); m.push(0xE1);
    return ua643(m, left - 6, a, x, y, f);
}

pub(super) fn ua5e2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA5E2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5E2 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // A5E3 CPX #$03
    let t = 0x03;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A5E5 BCC $A5DF
    if c == 0 { return ua5df(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // A5E7 LDX #$02
    let t = 0x02;
    x = t; n = t;
    return ua5e9(m, left - 8, a, x, y, n | c << 16 | f & V);
}

/// Gleeok_MoveNeck_StoreRefDistance@KeepSegsNearRefPoint
pub(super) fn ua5e9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xA5E9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5E9 TXA
    a = x; n = a;
    // A5EA TAY
    y = a; n = y;
    // A5EB LDA $71
    let t = m.w(0x71);
    a = t; n = t;
    return ua5ed(m, left - 7, a, x, y, n | f & !NZ);
}

pub(super) fn ua5ed(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0xA5ED); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5ED CLC
    c = 0;
    // A5EE ADC $04D8
    let t = m.w(0x4D8);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A5F1 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A5F2 BPL $A5ED
    if n & N == 0 { return ua5ed(m, left - 11, a, x, y, n | c << 16 | v); }
    // A5F4 LDY $72,X
    let t = m.w(x + 0x72 & 0xFF);
    y = t; n = t;
    // A5F6 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A5F7 CMP $72,X
    let t = m.w(x + 0x72 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A5F9 BCS $A5FD
    if c != 0 { return ua5fd(m, left - 23, a, x, y, n | c << 16 | v); }
    // A5FB DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A5FC DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    return ua5fd(m, left - 26, a, x, y, n | c << 16 | v);
}

/// Gleeok_MoveNeck_StoreRefDistance@NextKeepSegsNearRefPoint
pub(super) fn ua5fd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA5FD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A5FD STY $72,X
    m.set_w(x + 0x72 & 0xFF, y);
    // A5FF DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // A600 BPL $A5E9
    if n & N == 0 { return ua5e9(m, left - 10, a, x, y, n | f & !NZ); }
    // A602 LDX #$01
    let t = 0x01;
    x = t; n = t;
    return ua604(m, left - 10, a, x, y, n | f & !NZ);
}

/// Gleeok_MoveNeck_StoreRefDistance@KeepSegsBetweenNeighbors
pub(super) fn ua604(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0xA604); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A604 LDA $87,X
    let t = m.w(x + 0x87 & 0xFF);
    a = t; n = t;
    // A606 CMP $86,X
    let t = m.w(x + 0x86 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A608 BCS $A613
    if c != 0 { return ua613(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // A60A CMP $88,X
    let t = m.w(x + 0x88 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A60C BCS $A61D
    if c != 0 { return ua61d(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // A60E INC $87,X
    let i = x + 0x87 & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A610 JMP $A61D
    return ua61d(m, left - 25, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua613(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xA613); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A613 CMP $86,X
    let t = m.w(x + 0x86 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A615 BCC $A61D
    if c == 0 { return ua61d(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // A617 CMP $88,X
    let t = m.w(x + 0x88 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A619 BCC $A61D
    if c == 0 { return ua61d(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // A61B DEC $87,X
    let i = x + 0x87 & 0xFF; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return ua61d(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Gleeok_MoveNeck_StoreRefDistance@NextKeepSegsBetweenNeighbors
pub(super) fn ua61d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA61D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A61D DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // A61E BPL $A604
    if n & N == 0 { return ua604(m, left - 5, a, x, y, n | f & !NZ); }
    // A620 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, n | f & !NZ, 0xA620) }; return to(m, left - 10, a, x, y, n | f & !NZ, t);
}

/// Gleeok_CalcSegmentLimits
pub(super) fn ua621(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA621); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A621 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A623 BCC $A627
    if c == 0 { return ua627(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A625 LDA #$04
    let t = 0x04;
    a = t; n = t;
    return ua627(m, left - 6, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua627(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xA627); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A627 STA $04D9,X
    m.set_w(x + 0x04D9, a);
    // A62A CLC
    c = 0;
    // A62B ADC #$04
    let t = 0x04;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A62D CMP #$08
    let t = 0x08;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A62F BCC $A633
    if c == 0 { return ua633(m, left - 14, a, x, y, n | c << 16 | v); }
    // A631 LDA #$08
    let t = 0x08;
    a = t; n = t;
    return ua633(m, left - 15, a, x, y, n | c << 16 | v);
}

pub(super) fn ua633(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xA633); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A633 STA $04DB,X
    m.set_w(x + 0x04DB, a);
    // A636 CLC
    c = 0;
    // A637 ADC #$04
    let t = 0x04;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A639 CMP #$0B
    let t = 0x0B;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A63B BCC $A63F
    if c == 0 { return ua63f(m, left - 14, a, x, y, n | c << 16 | v); }
    // A63D LDA #$0B
    let t = 0x0B;
    a = t; n = t;
    return ua63f(m, left - 15, a, x, y, n | c << 16 | v);
}

pub(super) fn ua63f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA63F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A63F STA $04DD,X
    m.set_w(x + 0x04DD, a);
    // A642 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 5, a, x, y, f, 0xA642) }; return to(m, left - 11, a, x, y, f, t);
}

/// Gleeok_StretchNeck
pub(super) fn ua643(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xA643); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A643 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // A645 LDA $73,X
    let t = m.w(x + 0x73 & 0xFF);
    a = t; n = t;
    // A647 SEC
    c = 1;
    // A648 SBC $73,X
    let t = m.w(x + 0x73 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A64A JSR $701F
    m.push(0xA6); m.push(0x4C);
    return to(m, left - 18, a, x, y, n | c << 16 | v, 0x701F);
}

pub(super) fn ua64d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA64D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A64D CMP $04D9
    let t = m.w(0x4D9);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A650 BCC $A653
    if c == 0 { return ua653(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // A652 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return ua653(m, left - 8, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua653(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA653); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A653 CMP $04DB
    let t = m.w(0x4DB);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A656 BCC $A659
    if c == 0 { return ua659(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // A658 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return ua659(m, left - 8, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua659(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA659); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A659 LDA $87,X
    let t = m.w(x + 0x87 & 0xFF);
    a = t; n = t;
    // A65B SEC
    c = 1;
    // A65C SBC $86,X
    let t = m.w(x + 0x86 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A65E JSR $701F
    m.push(0xA6); m.push(0x60);
    return to(m, left - 16, a, x, y, n | c << 16 | v, 0x701F);
}

pub(super) fn ua661(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA661); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A661 CMP $04DA
    let t = m.w(0x4DA);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A664 BCC $A669
    if c == 0 { return ua669(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // A666 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A667 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A668 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return ua669(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua669(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA669); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A669 CMP $04DC
    let t = m.w(0x4DC);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A66C BCC $A671
    if c == 0 { return ua671(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // A66E INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A66F INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A670 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return ua671(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua671(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA671); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A671 TYA
    a = y; n = a;
    // A672 JSR $E5E2
    m.push(0xA6); m.push(0x74);
    return bank7::ue5e2(m, left - 8, a, x, y, n | f & !NZ);
}

/// Gleeok_ExpandSegment
pub(super) fn ua687(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xA687); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A687 LDA $18
    let t = m.w(0x18);
    a = t; n = t;
    // A689 BPL $A6AA
    if n & N == 0 { return ua6aa(m, left - 6, a, x, y, n | f & !NZ); }
    // A68B LDA $86,X
    let t = m.w(x + 0x86 & 0xFF);
    a = t; n = t;
    // A68D TAY
    y = a; n = y;
    // A68E INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A68F INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A690 CMP $87,X
    let t = m.w(x + 0x87 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A692 BEQ $A696
    if n & 0xFF == 0 { return ua696(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // A694 BCS $A69A
    if c != 0 { return ua69a(m, left - 24, a, x, y, n | c << 16 | f & V); }
    return ua696(m, left - 23, a, x, y, n | c << 16 | f & V);
}

/// Gleeok_StepSegmentYMinus2
pub(super) fn ua696(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA696); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A696 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A697 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A698 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A699 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    return ua69a(m, left - 8, a, x, y, n | f & !NZ);
}

/// Gleeok_StoreSegmentY
pub(super) fn ua69a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xA69A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A69A STY $86,X
    m.set_w(x + 0x86 & 0xFF, y);
    return ua69c(m, left - 4, a, x, y, f);
}

/// Gleeok_IgnoreSegment
pub(super) fn ua69c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA69C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A69C RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xA69C) }; return to(m, left - 6, a, x, y, f, t);
}

/// Gleeok_ContractSegmentY
pub(super) fn ua69d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xA69D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A69D LDA $86,X
    let t = m.w(x + 0x86 & 0xFF);
    a = t; n = t;
    // A69F TAY
    y = a; n = y;
    // A6A0 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A6A1 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A6A2 CMP $87,X
    let t = m.w(x + 0x87 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A6A4 BEQ $A69A
    if n & 0xFF == 0 { return ua69a(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // A6A6 BCC $A69A
    if c == 0 { return ua69a(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // A6A8 BCS $A696
    if c != 0 { return ua696(m, left - 21, a, x, y, n | c << 16 | f & V); }
    return ua6aa(m, left - 20, a, x, y, n | c << 16 | f & V);
}

/// Gleeok_ExpandSegmentX
pub(super) fn ua6aa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xA6AA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6AA LDA $72,X
    let t = m.w(x + 0x72 & 0xFF);
    a = t; n = t;
    // A6AC TAY
    y = a; n = y;
    // A6AD INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A6AE INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A6AF CMP $73,X
    let t = m.w(x + 0x73 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A6B1 BCS $A6C2
    if c != 0 { return ua6c2(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // A6B3 BCC $A6BE
    if c == 0 { return ua6be(m, left - 19, a, x, y, n | c << 16 | f & V); }
    return ua6b5(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Gleeok_ContractSegmentX
pub(super) fn ua6b5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xA6B5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6B5 LDA $72,X
    let t = m.w(x + 0x72 & 0xFF);
    a = t; n = t;
    // A6B7 TAY
    y = a; n = y;
    // A6B8 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A6B9 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A6BA CMP $73,X
    let t = m.w(x + 0x73 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A6BC BCC $A6C2
    if c == 0 { return ua6c2(m, left - 17, a, x, y, n | c << 16 | f & V); }
    return ua6be(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Gleeok_StepSegmentXMinus2
pub(super) fn ua6be(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA6BE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6BE DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A6BF DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A6C0 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A6C1 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    return ua6c2(m, left - 8, a, x, y, n | f & !NZ);
}

/// Gleeok_StoreSegmentX
pub(super) fn ua6c2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA6C2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6C2 STY $72,X
    m.set_w(x + 0x72 & 0xFF, y);
    // A6C4 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, f, 0xA6C4) }; return to(m, left - 10, a, x, y, f, t);
}

/// Gleeok_ContractSegmentXOrY
pub(super) fn ua6c5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA6C5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6C5 LDA $18
    let t = m.w(0x18);
    a = t; n = t;
    // A6C7 BPL $A6B5
    if n & N == 0 { return ua6b5(m, left - 6, a, x, y, n | f & !NZ); }
    // A6C9 BMI $A69D
    if n & N != 0 { return ua69d(m, left - 8, a, x, y, n | f & !NZ); }
    return ua6cb(m, left - 7, a, x, y, n | f & !NZ);
}

/// Gleeok_WriteHeadOrBaseSpriteAndCheckCollisions
pub(super) fn ua6cb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0xA6CB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6CB LDY #$03
    let t = 0x03;
    y = t; n = t;
    // A6CD STY $03
    m.set_w(0x03, y);
    // A6CF PHA
    m.push(a);
    // A6D0 LDA $04D7
    let t = m.w(0x4D7);
    a = t; n = t;
    // A6D3 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A6D4 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A6D5 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A6D6 CPX #$05
    let t = 0x05;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A6D8 BEQ $A6DD
    if n & 0xFF == 0 { return ua6dd(m, left - 23, a, x, y, n | c << 16 | f & V); }
    // A6DA CLC
    c = 0;
    // A6DB ADC #$20
    let t = 0x20;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return ua6dd(m, left - 26, a, x, y, n | c << 16 | v);
}

pub(super) fn ua6dd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA6DD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6DD TAY
    y = a; n = y;
    // A6DE PLA
    a = m.pull(); n = a;
    // A6DF JSR $79A5
    m.push(0xA6); m.push(0xE1);
    return to(m, left - 12, a, x, y, n | f & !NZ, 0x79A5);
}

pub(super) fn ua6e2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA6E2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6E2 JMP $A6FA
    return ua6fa(m, left - 3, a, x, y, f);
}

/// Gleeok_DrawNeckAndCheckCollisions
pub(super) fn ua6e5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xA6E5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6E5 LDX #$05
    let t = 0x05;
    x = t; n = t;
    return ua6e7(m, left - 2, a, x, y, n | f & !NZ);
}

/// Gleeok_DrawSegmentAndCheckCollisions
pub(super) fn ua6e7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA6E7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6E7 LDA #$DA
    let t = 0xDA;
    a = t; n = t;
    // A6E9 CPX #$05
    let t = 0x05;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A6EB BNE $A6EF
    if n & 0xFF != 0 { return ua6ef(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // A6ED LDA #$DC
    let t = 0xDC;
    a = t; n = t;
    return ua6ef(m, left - 8, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua6ef(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xA6EF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6EF CPX #$05
    let t = 0x05;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A6F1 BEQ $A6CB
    if n & 0xFF == 0 { return ua6cb(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A6F3 CPX #$01
    let t = 0x01;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A6F5 BEQ $A6CB
    if n & 0xFF == 0 { return ua6cb(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // A6F7 JSR $798D
    m.push(0xA6); m.push(0xF9);
    return to(m, left - 14, a, x, y, n | c << 16 | f & V, 0x798D);
}

/// Gleeok_CheckSegmentCollisions
pub(super) fn ua6fa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xA6FA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A6FA CPX #$05
    let t = 0x05;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A6FC BEQ $A705
    if n & 0xFF == 0 { return ua705(m, left - 6, a, x, y, n | c << 16 | f & V); }
    // A6FE CPX #$01
    let t = 0x01;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A700 BEQ $A705
    if n & 0xFF == 0 { return ua705(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // A702 JMP $A784
    return ua784(m, left - 11, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua705(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA705); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A705 JSR $79D0
    m.push(0xA7); m.push(0x07);
    return to(m, left - 6, a, x, y, f, 0x79D0);
}

pub(super) fn ua708(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xA708); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A708 LDA $00C0,X
    let t = m.w(x + 0x00C0); left -= (x + 0xC0 >> 8) as i32;
    a = t; n = t;
    // A70B BEQ $A715
    if n & 0xFF == 0 { return ua715(m, left - 7, a, x, y, n | f & !NZ); }
    // A70D LDA #$06
    let t = 0x06;
    a = t; n = t;
    // A70F STA $04E6
    m.set_w(0x4E6, a);
    // A712 STA $0510
    m.set_w(0x510, a);
    return ua715(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn ua715(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA715); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A715 JSR $EEE4
    m.push(0xA7); m.push(0x17);
    return bank7::ueee4(m, left - 6, a, x, y, f);
}

pub(super) fn ua718(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA718); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A718 CPX #$01
    let t = 0x01;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A71A BEQ $A781
    if n & 0xFF == 0 { return ua781(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A71C JSR $8000
    m.push(0xA7); m.push(0x1E);
    return u8000(m, left - 10, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua71f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 61 { return out(m, left, a, x, y, f, 0xA71F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A71F LDA $0405,X
    let t = m.w(x + 0x0405); left -= (x + 0x05 >> 8) as i32;
    a = t; n = t;
    // A722 BEQ $A784
    if n & 0xFF == 0 { return ua784(m, left - 7, a, x, y, n | f & !NZ); }
    // A724 LDA #$60
    let t = 0x60;
    a = t; n = t;
    // A726 STA $0485,X
    m.set_w(x + 0x0485, a);
    // A729 TXA
    a = x; n = a;
    // A72A PHA
    m.push(a);
    // A72B CPX #$05
    let t = 0x05;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A72D BNE $A748
    if n & 0xFF != 0 { return ua748(m, left - 23, a, x, y, n | c << 16 | f & V); }
    // A72F LDA $04D7
    let t = m.w(0x4D7);
    a = t; n = t;
    // A732 CLC
    c = 0;
    // A733 ADC #$07
    let t = 0x07;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A735 TAX
    x = a; n = x;
    // A736 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // A738 STA $0492,X
    m.set_w(x + 0x0492, a);
    // A73B LDA $75
    let t = m.w(0x75);
    a = t; n = t;
    // A73D STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // A73F LDA $89
    let t = m.w(0x89);
    a = t; n = t;
    // A741 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // A743 LDA #$46
    let t = 0x46;
    a = t; n = t;
    // A745 STA $034F,X
    m.set_w(x + 0x034F, a);
    return ua748(m, left - 60, a, x, y, n | c << 16 | v);
}

/// Gleeok_CheckSegmentCollisions@HideNeckSprites
pub(super) fn ua748(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 54 { return out(m, left, a, x, y, f, 0xA748); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A748 PLA
    a = m.pull(); n = a;
    // A749 TAX
    x = a; n = x;
    // A74A LDA $04D7
    let t = m.w(0x4D7);
    a = t; n = t;
    // A74D ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A74E ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A74F ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A750 TAY
    y = a; n = y;
    // A751 LDA #$F8
    let t = 0xF8;
    a = t; n = t;
    // A753 STA $0200,Y
    m.set_w(y + 0x0200, a);
    // A756 STA $0220,Y
    m.set_w(y + 0x0220, a);
    // A759 LDY $04D7
    let t = m.w(0x4D7);
    y = t; n = t;
    // A75C LDA $E6BE,Y
    let t = m.p(y + 0x1E6BE); left -= (y + 0xBE >> 8) as i32;
    a = t; n = t;
    // A75F ORA $0511
    let t = m.w(0x511);
    a |= t; n = a;
    // A762 STA $0511
    m.set_w(0x511, a);
    // A765 STA $00
    m.set_w(0x00, a);
    // A767 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A769 LDY #$04
    let t = 0x04;
    y = t; n = t;
    return ua76b(m, left - 53, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua76b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xA76B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A76B LSR $00
    let i = 0x00; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    // A76D ADC #$00
    let t = 0x00;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A76F DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A770 BNE $A76B
    if n & 0xFF != 0 { return ua76b(m, left - 12, a, x, y, n | c << 16 | v); }
    // A772 STA $00
    m.set_w(0x00, a);
    // A774 LDA $0350
    let t = m.w(0x350);
    a = t; n = t;
    // A777 SEC
    c = 1;
    // A778 SBC #$41
    let t = 0x41;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A77A CMP $00
    let t = m.w(0x00);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A77C BEQ $A78C
    if n & 0xFF == 0 { return ua78c(m, left - 28, a, x, y, n | c << 16 | v); }
    // A77E JMP $FEDA
    return bank7::ufeda(m, left - 30, a, x, y, n | c << 16 | v);
}

/// Gleeok_CheckSegmentCollisions@ResetMetastate
pub(super) fn ua781(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA781); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A781 JSR $FEDA
    m.push(0xA7); m.push(0x83);
    return bank7::ufeda(m, left - 6, a, x, y, f);
}

/// Gleeok_CheckSegmentCollisions@NextLoopSegment
pub(super) fn ua784(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xA784); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A784 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // A785 CPX #$01
    let t = 0x01;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A787 BCC $A7FA
    if c == 0 { return ua7fa(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // A789 JMP $A6E7
    return ua6e7(m, left - 9, a, x, y, n | c << 16 | f & V);
}

/// Gleeok_CheckSegmentCollisions@BossDied
pub(super) fn ua78c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA78C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A78C JSR $7512
    m.push(0xA7); m.push(0x8E);
    return to(m, left - 6, a, x, y, f, 0x7512);
}

pub(super) fn ua78f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA78F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A78F JSR $B010
    m.push(0xA7); m.push(0x91);
    return ub010(m, left - 6, a, x, y, f);
}

pub(super) fn ua792(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA792); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A792 LDA #$11
    let t = 0x11;
    a = t; n = t;
    // A794 STA $0406
    m.set_w(0x406, a);
    // A797 LDY #$01
    let t = 0x01;
    y = t; n = t;
    return ua799(m, left - 8, a, x, y, n | f & !NZ);
}

/// Gleeok_CheckSegmentCollisions@ClearSlots
pub(super) fn ua799(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xA799); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A799 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A79B STA $0350,Y
    m.set_w(y + 0x0350, a);
    // A79E INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A79F CPY #$0A
    let t = 0x0A;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // A7A1 BCC $A799
    if c == 0 { return ua799(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // A7A3 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 13, a, x, y, n | c << 16 | f & V, 0xA7A3) }; return to(m, left - 19, a, x, y, n | c << 16 | f & V, t);
}

/// Gleeok_MoveHead
pub(super) fn ua7a4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0xA7A4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A7A4 LDA $0418
    let t = m.w(0x418);
    a = t; n = t;
    // A7A7 BNE $A7FB
    if n & 0xFF != 0 { return ua7fb(m, left - 7, a, x, y, n | f & !NZ); }
    // A7A9 LDA $75
    let t = m.w(0x75);
    a = t; n = t;
    // A7AB LDY $0415
    let t = m.w(0x415);
    y = t; n = t;
    // A7AE JSR $A7FF
    m.push(0xA7); m.push(0xB0);
    return ua7ff(m, left - 19, a, x, y, n | f & !NZ);
}

pub(super) fn ua7b1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xA7B1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A7B1 STA $75
    m.set_w(0x75, a);
    // A7B3 LDA $89
    let t = m.w(0x89);
    a = t; n = t;
    // A7B5 LDY $0416
    let t = m.w(0x416);
    y = t; n = t;
    // A7B8 JSR $A7FF
    m.push(0xA7); m.push(0xBA);
    return ua7ff(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn ua7bb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 53 { return out(m, left, a, x, y, f, 0xA7BB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A7BB STA $89
    m.set_w(0x89, a);
    // A7BD INC $0417
    let i = 0x417; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A7C0 LDA $0417
    let t = m.w(0x417);
    a = t; n = t;
    // A7C3 CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A7C5 BCC $A7FA
    if c == 0 { return ua7fa(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // A7C7 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A7C9 STA $0417
    m.set_w(0x417, a);
    // A7CC INC $0413
    let i = 0x413; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A7CF LDA $0413
    let t = m.w(0x413);
    a = t; n = t;
    // A7D2 CMP #$0C
    let t = 0x0C;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A7D4 BCC $A7E3
    if c == 0 { return ua7e3(m, left - 38, a, x, y, n | c << 16 | f & V); }
    // A7D6 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A7D8 STA $0413
    m.set_w(0x413, a);
    // A7DB LDA $0415
    let t = m.w(0x415);
    a = t; n = t;
    // A7DE EOR #$FF
    let t = 0xFF;
    a ^= t; n = a;
    // A7E0 STA $0415
    m.set_w(0x415, a);
    return ua7e3(m, left - 53, a, x, y, n | c << 16 | f & V);
}

/// Gleeok_MoveHead@CheckVertical
pub(super) fn ua7e3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xA7E3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A7E3 INC $0414
    let i = 0x414; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A7E6 LDA $0414
    let t = m.w(0x414);
    a = t; n = t;
    // A7E9 CMP #$06
    let t = 0x06;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A7EB BCC $A7FA
    if c == 0 { return ua7fa(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // A7ED LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A7EF STA $0414
    m.set_w(0x414, a);
    // A7F2 LDA $0416
    let t = m.w(0x416);
    a = t; n = t;
    // A7F5 EOR #$FF
    let t = 0xFF;
    a ^= t; n = a;
    // A7F7 STA $0416
    m.set_w(0x416, a);
    return ua7fa(m, left - 30, a, x, y, n | c << 16 | f & V);
}

/// Gleeok_MoveHead_Return
pub(super) fn ua7fa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA7FA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A7FA RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xA7FA) }; return to(m, left - 6, a, x, y, f, t);
}

/// Gleeok_DecHeadDelay
pub(super) fn ua7fb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA7FB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A7FB DEC $0418
    let i = 0x418; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A7FE RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | f & !NZ, 0xA7FE) }; return to(m, left - 12, a, x, y, n | f & !NZ, t);
}

/// Gleeok_ChangeCoordinateBySpeedFlag
pub(super) fn ua7ff(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xA7FF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A7FF BNE $A805
    if n & 0xFF != 0 { return ua805(m, left - 3, a, x, y, f); }
    // A801 CLC
    c = 0;
    // A802 ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A804 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | c << 16 | v, 0xA804) }; return to(m, left - 12, a, x, y, n | c << 16 | v, t);
}

/// Gleeok_ChangeCoordinateBySpeedFlag@Subtract
pub(super) fn ua805(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA805); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A805 SEC
    c = 1;
    // A806 SBC #$01
    let t = 0x01;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A808 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, n | c << 16 | v, 0xA808) }; return to(m, left - 10, a, x, y, n | c << 16 | v, t);
}

/// Gleeok_DecAnimTimerAndDrawBody
pub(super) fn ua81f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xA81F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A81F DEC $04E6
    let i = 0x4E6; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A822 JMP $A844
    return ua844(m, left - 9, a, x, y, n | f & !NZ);
}

/// Gleeok_DrawBody
pub(super) fn ua825(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xA825); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A825 LDA $04E6
    let t = m.w(0x4E6);
    a = t; n = t;
    // A828 BNE $A81F
    if n & 0xFF != 0 { return ua81f(m, left - 7, a, x, y, n | f & !NZ); }
    // A82A LDA #$10
    let t = 0x10;
    a = t; n = t;
    // A82C LDY $0510
    let t = m.w(0x510);
    y = t; n = t;
    // A82F BEQ $A836
    if n & 0xFF == 0 { return ua836(m, left - 15, a, x, y, n | f & !NZ); }
    // A831 DEC $0510
    let i = 0x510; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // A834 LDA #$06
    let t = 0x06;
    a = t; n = t;
    return ua836(m, left - 22, a, x, y, n | f & !NZ);
}

pub(super) fn ua836(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xA836); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A836 STA $04E6
    m.set_w(0x4E6, a);
    // A839 LDA $04E7
    let t = m.w(0x4E7);
    a = t; n = t;
    // A83C CLC
    c = 0;
    // A83D ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A83F AND #$03
    let t = 0x03;
    a &= t; n = a;
    // A841 STA $04E7
    m.set_w(0x4E7, a);
    return ua844(m, left - 18, a, x, y, n | c << 16 | v);
}

/// Gleeok_WriteBodySprites
pub(super) fn ua844(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xA844); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A844 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A846 STA $06
    m.set_w(0x06, a);
    // A848 LDY $04E7
    let t = m.w(0x4E7);
    y = t; n = t;
    // A84B LDX $A81B,Y
    let t = m.p(y + 0x1281B); left -= (y + 0x1B >> 8) as i32;
    x = t; n = t;
    return ua84e(m, left - 13, a, x, y, n | f & !NZ);
}

/// Gleeok_WriteBodySprites@LoopDrawRow
pub(super) fn ua84e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xA84E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A84E LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A850 STA $07
    m.set_w(0x07, a);
    return ua852(m, left - 5, a, x, y, n | f & !NZ);
}

/// Gleeok_WriteBodySprites@LoopDrawColumn
pub(super) fn ua852(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 47 { return out(m, left, a, x, y, f, 0xA852); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A852 LDY $0341
    let t = m.w(0x341);
    y = t; n = t;
    // A855 LDA $77AB,Y
    let t = m.s(y + 0x17AB); left -= (y + 0xAB >> 8) as i32;
    a = t; n = t;
    // A858 TAY
    y = a; n = y;
    // A859 LDA $06
    let t = m.w(0x06);
    a = t; n = t;
    // A85B ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A85C ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A85D ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A85E ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A85F ADC #$57
    let t = 0x57;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A861 STA $0200,Y
    m.set_w(y + 0x0200, a);
    // A864 LDA $A809,X
    let t = m.p(x + 0x12809); left -= (x + 0x09 >> 8) as i32;
    a = t; n = t;
    // A867 STA $0201,Y
    m.set_w(y + 0x0201, a);
    // A86A LDA $04F5
    let t = m.w(0x4F5);
    a = t; n = t;
    // A86D BNE $A871
    if n & 0xFF != 0 { return ua871(m, left - 44, a, x, y, n | c << 16 | v); }
    // A86F LDA #$03
    let t = 0x03;
    a = t; n = t;
    return ua871(m, left - 45, a, x, y, n | c << 16 | v);
}

pub(super) fn ua871(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0xA871); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A871 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // A873 STA $0202,Y
    m.set_w(y + 0x0202, a);
    // A876 LDA $07
    let t = m.w(0x07);
    a = t; n = t;
    // A878 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A879 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A87A ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // A87B ADC #$74
    let t = 0x74;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A87D STA $0203,Y
    m.set_w(y + 0x0203, a);
    // A880 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // A881 JSR $6E36
    m.push(0xA8); m.push(0x83);
    return to(m, left - 31, a, x, y, n | c << 16 | v, 0x6E36);
}

pub(super) fn ua884(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xA884); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A884 INC $07
    let i = 0x07; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A886 LDA $07
    let t = m.w(0x07);
    a = t; n = t;
    // A888 CMP #$03
    let t = 0x03;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A88A BCC $A852
    if c == 0 { return ua852(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // A88C INC $06
    let i = 0x06; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A88E LDA $06
    let t = m.w(0x06);
    a = t; n = t;
    // A890 CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A892 BCC $A84E
    if c == 0 { return ua84e(m, left - 25, a, x, y, n | c << 16 | f & V); }
    // A894 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 24, a, x, y, n | c << 16 | f & V, 0xA894) }; return to(m, left - 30, a, x, y, n | c << 16 | f & V, t);
}

/// Zelda_Init
pub(super) fn ua8ca(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xA8CA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A8CA LDX #$05
    let t = 0x05;
    x = t; n = t;
    return ua8cc(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn ua8cc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 41 { return out(m, left, a, x, y, f, 0xA8CC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A8CC LDA $A8BF,X
    let t = m.p(x + 0x128BF); left -= (x + 0xBF >> 8) as i32;
    a = t; n = t;
    // A8CF STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // A8D1 LDA $A8C4,X
    let t = m.p(x + 0x128C4); left -= (x + 0xC4 >> 8) as i32;
    a = t; n = t;
    // A8D4 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // A8D6 LDA #$3F
    let t = 0x3F;
    a = t; n = t;
    // A8D8 STA $034F,X
    m.set_w(x + 0x034F, a);
    // A8DB DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // A8DC BNE $A8CC
    if n & 0xFF != 0 { return ua8cc(m, left - 28, a, x, y, n | f & !NZ); }
    // A8DE LDA #$37
    let t = 0x37;
    a = t; n = t;
    // A8E0 STA $0350
    m.set_w(0x350, a);
    // A8E3 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 33, a, x, y, n | f & !NZ, 0xA8E3) }; return to(m, left - 39, a, x, y, n | f & !NZ, t);
}

/// Lanmola_Init
pub(super) fn ua8e4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xA8E4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A8E4 LDY #$09
    let t = 0x09;
    y = t; n = t;
    return ua8e6(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn ua8e6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 106 { return out(m, left, a, x, y, f, 0xA8E6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A8E6 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // A8E8 STA $0071,Y
    m.set_w(y + 0x0071, a);
    // A8EB LDA #$8D
    let t = 0x8D;
    a = t; n = t;
    // A8ED STA $0085,Y
    m.set_w(y + 0x0085, a);
    // A8F0 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // A8F2 STA $0099,Y
    m.set_w(y + 0x0099, a);
    // A8F5 STA $0406,Y
    m.set_w(y + 0x0406, a);
    // A8F8 STA $0493,Y
    m.set_w(y + 0x0493, a);
    // A8FB LDA $04C0
    let t = m.w(0x4C0);
    a = t; n = t;
    // A8FE STA $04C0,Y
    m.set_w(y + 0x04C0, a);
    // A901 LDA $0486
    let t = m.w(0x486);
    a = t; n = t;
    // A904 STA $0486,Y
    m.set_w(y + 0x0486, a);
    // A907 LDA $0350
    let t = m.w(0x350);
    a = t; n = t;
    // A90A STA $0350,Y
    m.set_w(y + 0x0350, a);
    // A90D DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // A90E BPL $A8E6
    if n & N == 0 { return ua8e6(m, left - 64, a, x, y, n | f & !NZ); }
    // A910 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // A912 STA $9D
    m.set_w(0x9D, a);
    // A914 STA $0385
    m.set_w(0x385, a);
    // A917 STA $A2
    m.set_w(0xA2, a);
    // A919 STA $038A
    m.set_w(0x38A, a);
    // A91C LDA $0350
    let t = m.w(0x350);
    a = t; n = t;
    // A91F STA $04E7
    m.set_w(0x4E7, a);
    // A922 SEC
    c = 1;
    // A923 SBC #$39
    let t = 0x39;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // A925 STA $04E6
    m.set_w(0x4E6, a);
    // A928 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // A92A STA $034E
    m.set_w(0x34E, a);
    // A92D RTS
    let Some(t) = m.pull_return() else { return out(m, left - 100, a, x, y, n | c << 16 | v, 0xA92D) }; return to(m, left - 106, a, x, y, n | c << 16 | v, t);
}

/// Patra_Init
pub(super) fn ua92e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 60 { return out(m, left, a, x, y, f, 0xA92E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A92E LDA #$FE
    let t = 0xFE;
    a = t; n = t;
    // A930 STA $04B2,X
    m.set_w(x + 0x04B2, a);
    // A933 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // A935 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // A937 LDA #$70
    let t = 0x70;
    a = t; n = t;
    // A939 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // A93B LDA #$08
    let t = 0x08;
    a = t; n = t;
    // A93D STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // A93F LDA #$1F
    let t = 0x1F;
    a = t; n = t;
    // A941 STA $041F,X
    m.set_w(x + 0x041F, a);
    // A944 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // A946 STA $04D1
    m.set_w(0x4D1, a);
    // A949 STA $0601
    m.set_w(0x601, a);
    // A94C LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // A94E STA $29,X
    m.set_w(x + 0x29 & 0xFF, a);
    // A950 LDA #$25
    let t = 0x25;
    a = t; n = t;
    // A952 LDY $0350
    let t = m.w(0x350);
    y = t; n = t;
    // A955 CPY #$47
    let t = 0x47;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // A957 BEQ $A95B
    if n & 0xFF == 0 { return ua95b(m, left - 59, a, x, y, n | c << 16 | f & V); }
    // A959 LDA #$26
    let t = 0x26;
    a = t; n = t;
    return ua95b(m, left - 60, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua95b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xA95B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A95B LDY #$02
    let t = 0x02;
    y = t; n = t;
    // A95D STA $00
    m.set_w(0x00, a);
    return ua95f(m, left - 5, a, x, y, n | f & !NZ);
}

pub(super) fn ua95f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0xA95F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A95F LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // A961 STA $034F,Y
    m.set_w(y + 0x034F, a);
    // A964 LDA #$FE
    let t = 0xFE;
    a = t; n = t;
    // A966 STA $04B2,Y
    m.set_w(y + 0x04B2, a);
    // A969 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // A96A CPY #$0A
    let t = 0x0A;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // A96C BNE $A95F
    if n & 0xFF != 0 { return ua95f(m, left - 22, a, x, y, n | c << 16 | f & V); }
    // A96E RTS
    let Some(t) = m.pull_return() else { return out(m, left - 21, a, x, y, n | c << 16 | f & V, 0xA96E) }; return to(m, left - 27, a, x, y, n | c << 16 | f & V, t);
}

/// Ganon_Init
pub(super) fn ua96f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0xA96F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A96F LDA #$FA
    let t = 0xFA;
    a = t; n = t;
    // A971 STA $04B2,X
    m.set_w(x + 0x04B2, a);
    // A974 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // A976 STA $AC
    m.set_w(0xAC, a);
    // A978 STA $28
    m.set_w(0x28, a);
    // A97A LDA #$02
    let t = 0x02;
    a = t; n = t;
    // A97C STA $0601
    m.set_w(0x601, a);
    // A97F LDA #$10
    let t = 0x10;
    a = t; n = t;
    // A981 JSR $6D7C
    m.push(0xA9); m.push(0x83);
    return to(m, left - 29, a, x, y, n | f & !NZ, 0x6D7C);
}

pub(super) fn ua984(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xA984); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A984 JMP $FED6
    return bank7::ufed6(m, left - 3, a, x, y, f);
}

/// Zelda_Update
pub(super) fn ua987(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA987); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A987 JSR $79CA
    m.push(0xA9); m.push(0x89);
    return to(m, left - 6, a, x, y, f, 0x79CA);
}

pub(super) fn ua98a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 60 { return out(m, left, a, x, y, f, 0xA98A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A98A LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // A98C BNE $A9B8
    if n & 0xFF != 0 { return ua9b8(m, left - 7, a, x, y, n | f & !NZ); }
    // A98E LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // A990 CMP #$70
    let t = 0x70;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A992 BCC $A9B7
    if c == 0 { return ua9b7(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // A994 CMP #$81
    let t = 0x81;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A996 BCS $A9B7
    if c != 0 { return ua9b7(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // A998 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // A99A CMP #$95
    let t = 0x95;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // A99C BNE $A9B7
    if n & 0xFF != 0 { return ua9b7(m, left - 25, a, x, y, n | c << 16 | f & V); }
    // A99E INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // A9A0 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // A9A2 STA $AC
    m.set_w(0xAC, a);
    // A9A4 LDA #$88
    let t = 0x88;
    a = t; n = t;
    // A9A6 STA $70
    m.set_w(0x70, a);
    // A9A8 STA $84
    m.set_w(0x84, a);
    // A9AA LDA #$02
    let t = 0x02;
    a = t; n = t;
    // A9AC STA $98
    m.set_w(0x98, a);
    // A9AE LDA #$06
    let t = 0x06;
    a = t; n = t;
    // A9B0 STA $0600
    m.set_w(0x600, a);
    // A9B3 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // A9B5 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    return ua9b7(m, left - 60, a, x, y, n | c << 16 | f & V);
}

/// Zelda_Update_Return
pub(super) fn ua9b7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA9B7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A9B7 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xA9B7) }; return to(m, left - 6, a, x, y, f, t);
}

/// Zelda_State1WaitForEnding
pub(super) fn ua9b8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA9B8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A9B8 JSR $F229
    m.push(0xA9); m.push(0xBA);
    return bank7::uf229(m, left - 6, a, x, y, f);
}

pub(super) fn ua9bb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0xA9BB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A9BB LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // A9BD BNE $A9B7
    if n & 0xFF != 0 { return ua9b7(m, left - 7, a, x, y, n | f & !NZ); }
    // A9BF STA $11
    m.set_w(0x11, a);
    // A9C1 STA $13
    m.set_w(0x13, a);
    // A9C3 STA $AC
    m.set_w(0xAC, a);
    // A9C5 LDA #$13
    let t = 0x13;
    a = t; n = t;
    // A9C7 STA $12
    m.set_w(0x12, a);
    // A9C9 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // A9CB STA $7C
    m.set_w(0x7C, a);
    // A9CD LDA #$01
    let t = 0x01;
    a = t; n = t;
    // A9CF STA $7D
    m.set_w(0x7D, a);
    // A9D1 LDA #$24
    let t = 0x24;
    a = t; n = t;
    // A9D3 STA $0A
    m.set_w(0x0A, a);
    // A9D5 JMP $E8D8
    return bank7::ue8d8(m, left - 38, a, x, y, n | f & !NZ);
}

/// FirePrison_Update
pub(super) fn ua9d8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA9D8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A9D8 LDA #$06
    let t = 0x06;
    a = t; n = t;
    // A9DA JSR $8476
    m.push(0xA9); m.push(0xDC);
    return u8476(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn ua9dd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA9DD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A9DD JSR $79D0
    m.push(0xA9); m.push(0xDF);
    return to(m, left - 6, a, x, y, f, 0x79D0);
}

pub(super) fn ua9e0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xA9E0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A9E0 LDA $0405,X
    let t = m.w(x + 0x0405); left -= (x + 0x05 >> 8) as i32;
    a = t; n = t;
    // A9E3 BEQ $A9EA
    if n & 0xFF == 0 { return ua9ea(m, left - 7, a, x, y, n | f & !NZ); }
    return ua9e5(m, left - 6, a, x, y, n | f & !NZ);
}

/// DeadDummy_SetObjType
pub(super) fn ua9e5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xA9E5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A9E5 LDA #$5D
    let t = 0x5D;
    a = t; n = t;
    // A9E7 STA $034F,X
    m.set_w(x + 0x034F, a);
    return ua9ea(m, left - 7, a, x, y, n | f & !NZ);
}

/// FirePrison_Update_Return
pub(super) fn ua9ea(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA9EA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A9EA RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xA9EA) }; return to(m, left - 6, a, x, y, f, t);
}

/// Lanmola_Update
pub(super) fn ua9eb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xA9EB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A9EB LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // A9ED BEQ $A9EA
    if n & 0xFF == 0 { return ua9ea(m, left - 7, a, x, y, n | f & !NZ); }
    // A9EF LDA $066C
    let t = m.w(0x66C);
    a = t; n = t;
    // A9F2 BNE $AA02
    if n & 0xFF != 0 { return uaa02(m, left - 14, a, x, y, n | f & !NZ); }
    // A9F4 JSR $AB24
    m.push(0xA9); m.push(0xF6);
    return uab24(m, left - 18, a, x, y, n | f & !NZ);
}

pub(super) fn ua9f7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xA9F7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A9F7 CPX #$05
    let t = 0x05;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A9F9 BEQ $A9FF
    if n & 0xFF == 0 { return ua9ff(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // A9FB CPX #$0A
    let t = 0x0A;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // A9FD BNE $AA02
    if n & 0xFF != 0 { return uaa02(m, left - 10, a, x, y, n | c << 16 | f & V); }
    return ua9ff(m, left - 8, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ua9ff(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xA9FF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // A9FF JSR $AA70
    m.push(0xAA); m.push(0x01);
    return uaa70(m, left - 6, a, x, y, f);
}

/// Lanmola_Update@DrawAndCheckCollisions
pub(super) fn uaa02(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 36 { return out(m, left, a, x, y, f, 0xAA02); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA02 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // AA04 PHA
    m.push(a);
    // AA05 CLC
    c = 0;
    // AA06 ADC #$04
    let t = 0x04;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AA08 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // AA0A LDA $04E6
    let t = m.w(0x4E6);
    a = t; n = t;
    // AA0D EOR #$03
    let t = 0x03;
    a ^= t; n = a;
    // AA0F STA $03
    m.set_w(0x03, a);
    // AA11 LDA #$9E
    let t = 0x9E;
    a = t; n = t;
    // AA13 CPX #$05
    let t = 0x05;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // AA15 BEQ $AA1D
    if n & 0xFF == 0 { return uaa1d(m, left - 31, a, x, y, n | c << 16 | v); }
    // AA17 CPX #$0A
    let t = 0x0A;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // AA19 BEQ $AA1D
    if n & 0xFF == 0 { return uaa1d(m, left - 35, a, x, y, n | c << 16 | v); }
    // AA1B LDA #$A0
    let t = 0xA0;
    a = t; n = t;
    return uaa1d(m, left - 36, a, x, y, n | c << 16 | v);
}

/// Lanmola_Update@Draw
pub(super) fn uaa1d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAA1D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA1D JSR $7991
    m.push(0xAA); m.push(0x1F);
    return to(m, left - 6, a, x, y, f, 0x7991);
}

pub(super) fn uaa20(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xAA20); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA20 PLA
    a = m.pull(); n = a;
    // AA21 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // AA23 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // AA25 PHA
    m.push(a);
    // AA26 JSR $79D0
    m.push(0xAA); m.push(0x28);
    return to(m, left - 21, a, x, y, n | f & !NZ, 0x79D0);
}

pub(super) fn uaa29(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xAA29); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA29 PLA
    a = m.pull(); n = a;
    // AA2A STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // AA2C LDA $0405,X
    let t = m.w(x + 0x0405); left -= (x + 0x05 >> 8) as i32;
    a = t; n = t;
    // AA2F BEQ $A9EA
    if n & 0xFF == 0 { return ua9ea(m, left - 16, a, x, y, n | f & !NZ); }
    // AA31 JSR $EEE4
    m.push(0xAA); m.push(0x33);
    return bank7::ueee4(m, left - 20, a, x, y, n | f & !NZ);
}

pub(super) fn uaa34(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xAA34); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA34 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // AA36 STA $0485,X
    m.set_w(x + 0x0485, a);
    // AA39 LDY #$FF
    let t = 0xFF;
    y = t; n = t;
    // AA3B CPX #$06
    let t = 0x06;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // AA3D BCC $AA41
    if c == 0 { return uaa41(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // AA3F LDY #$04
    let t = 0x04;
    y = t; n = t;
    return uaa41(m, left - 15, a, x, y, n | c << 16 | f & V);
}

/// Lanmola_Update@FindTail
pub(super) fn uaa41(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 66 { return out(m, left, a, x, y, f, 0xAA41); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA41 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // AA42 LDA $0350,Y
    let t = m.w(y + 0x0350); left -= (y + 0x50 >> 8) as i32;
    a = t; n = t;
    // AA45 CMP $04E7
    let t = m.w(0x4E7);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AA48 BNE $AA41
    if n & 0xFF != 0 { return uaa41(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // AA4A LDA #$11
    let t = 0x11;
    a = t; n = t;
    // AA4C STA $0029,Y
    m.set_w(y + 0x0029, a);
    // AA4F LDA $04F0,X
    let t = m.w(x + 0x04F0); left -= (x + 0xF0 >> 8) as i32;
    a = t; n = t;
    // AA52 STA $04F1,Y
    m.set_w(y + 0x04F1, a);
    // AA55 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // AA57 STA $0071,Y
    m.set_w(y + 0x0071, a);
    // AA5A LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // AA5C STA $0085,Y
    m.set_w(y + 0x0085, a);
    // AA5F CPY #$04
    let t = 0x04;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // AA61 BEQ $A9EA
    if n & 0xFF == 0 { return ua9ea(m, left - 52, a, x, y, n | c << 16 | f & V); }
    // AA63 CPY #$09
    let t = 0x09;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // AA65 BEQ $A9EA
    if n & 0xFF == 0 { return ua9ea(m, left - 56, a, x, y, n | c << 16 | f & V); }
    // AA67 LDA #$5D
    let t = 0x5D;
    a = t; n = t;
    // AA69 STA $0350,Y
    m.set_w(y + 0x0350, a);
    // AA6C JMP $FEDA
    return bank7::ufeda(m, left - 64, a, x, y, n | c << 16 | f & V);
}

/// Lanmola_UpdateHead_Return
pub(super) fn uaa6f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAA6F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA6F RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xAA6F) }; return to(m, left - 6, a, x, y, f, t);
}

/// Lanmola_UpdateHead
pub(super) fn uaa70(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0xAA70); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA70 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // AA72 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // AA74 BNE $AA6F
    if n & 0xFF != 0 { return uaa6f(m, left - 9, a, x, y, n | f & !NZ); }
    // AA76 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // AA78 CLC
    c = 0;
    // AA79 ADC #$03
    let t = 0x03;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AA7B AND #$07
    let t = 0x07;
    a &= t; n = a;
    // AA7D BNE $AA6F
    if n & 0xFF != 0 { return uaa6f(m, left - 21, a, x, y, n | c << 16 | v); }
    // AA7F LDA #$04
    let t = 0x04;
    a = t; n = t;
    // AA81 STA $00
    m.set_w(0x00, a);
    // AA83 LDY #$00
    let t = 0x00;
    y = t; n = t;
    // AA85 CPX #$05
    let t = 0x05;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // AA87 BEQ $AA8B
    if n & 0xFF == 0 { return uaa8b(m, left - 32, a, x, y, n | c << 16 | v); }
    // AA89 LDY #$05
    let t = 0x05;
    y = t; n = t;
    return uaa8b(m, left - 33, a, x, y, n | c << 16 | v);
}

/// Lanmola_UpdateHead@PropagateDirs
pub(super) fn uaa8b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 88 { return out(m, left, a, x, y, f, 0xAA8B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AA8B LDA $009A,Y
    let t = m.w(y + 0x009A); left -= (y + 0x9A >> 8) as i32;
    a = t; n = t;
    // AA8E STA $0099,Y
    m.set_w(y + 0x0099, a);
    // AA91 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // AA92 DEC $00
    let i = 0x00; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // AA94 BNE $AA8B
    if n & 0xFF != 0 { return uaa8b(m, left - 19, a, x, y, n | f & !NZ); }
    // AA96 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // AA98 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // AA9A BNE $AAF9
    if n & 0xFF != 0 { return uaaf9(m, left - 27, a, x, y, n | f & !NZ); }
    // AA9C LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // AA9E CLC
    c = 0;
    // AA9F ADC #$03
    let t = 0x03;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AAA1 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // AAA3 BNE $AAF9
    if n & 0xFF != 0 { return uaaf9(m, left - 39, a, x, y, n | c << 16 | v); }
    // AAA5 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // AAA7 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // AAA8 AND #$05
    let t = 0x05;
    a &= t; n = a;
    // AAAA STA $00
    m.set_w(0x00, a);
    // AAAC LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // AAAE ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AAAF AND #$0A
    let t = 0x0A;
    a &= t; n = a;
    // AAB1 ORA $00
    let t = m.w(0x00);
    a |= t; n = a;
    // AAB3 EOR #$0F
    let t = 0x0F;
    a ^= t; n = a;
    // AAB5 STA $050F
    m.set_w(0x50F, a);
    // AAB8 LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // AABA CMP #$80
    let t = 0x80;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AABC BCC $AAFA
    if c == 0 { return uaafa(m, left - 75, a, x, y, n | c << 16 | v); }
    // AABE LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // AAC0 LDY $19,X
    let t = m.w(x + 0x19 & 0xFF);
    y = t; n = t;
    // AAC2 CPY #$80
    let t = 0x80;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // AAC4 BCS $AAD8
    if c != 0 { return uaad8(m, left - 87, a, x, y, n | c << 16 | v); }
    return uaac6(m, left - 86, a, x, y, n | c << 16 | v);
}

/// Lanmola_UpdateHead@LoopFindPerpendicular
pub(super) fn uaac6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAAC6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AAC6 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // AAC7 BCC $AACB
    if c == 0 { return uaacb(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // AAC9 LDA #$08
    let t = 0x08;
    a = t; n = t;
    return uaacb(m, left - 6, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uaacb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xAACB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AACB BIT $050F
    let t = m.w(0x50F);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // AACE BEQ $AAC6
    if n & 0xFF == 0 { return uaac6(m, left - 7, a, x, y, n | c << 16 | v); }
    // AAD0 CPY #$40
    let t = 0x40;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // AAD2 BCS $AAD8
    if c != 0 { return uaad8(m, left - 11, a, x, y, n | c << 16 | v); }
    // AAD4 LDY #$40
    let t = 0x40;
    y = t; n = t;
    // AAD6 BCC $AAC6
    if c == 0 { return uaac6(m, left - 15, a, x, y, n | c << 16 | v); }
    return uaad8(m, left - 14, a, x, y, n | c << 16 | v);
}

/// Lanmola_UpdateHead@SetDirAndCheckTiles
pub(super) fn uaad8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xAAD8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AAD8 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // AADA STA $0F
    m.set_w(0x0F, a);
    // AADC JSR $6FB8
    m.push(0xAA); m.push(0xDE);
    return to(m, left - 13, a, x, y, f, 0x6FB8);
}

pub(super) fn uaadf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAADF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AADF LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // AAE1 BNE $AAF1
    if n & 0xFF != 0 { return uaaf1(m, left - 6, a, x, y, n | f & !NZ); }
    return uaae3(m, left - 5, a, x, y, n | f & !NZ);
}

/// Lanmola_UpdateHead@FindNonOpposite
pub(super) fn uaae3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0xAAE3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AAE3 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    return uaae5(m, left - 4, a, x, y, n | f & !NZ);
}

/// Lanmola_UpdateHead@LoopFindNonOpposite
pub(super) fn uaae5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAAE5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AAE5 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // AAE6 BCC $AAEA
    if c == 0 { return uaaea(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // AAE8 LDA #$08
    let t = 0x08;
    a = t; n = t;
    return uaaea(m, left - 6, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uaaea(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xAAEA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AAEA BIT $050F
    let t = m.w(0x50F);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // AAED BNE $AAD8
    if n & 0xFF != 0 { return uaad8(m, left - 7, a, x, y, n | c << 16 | v); }
    // AAEF BEQ $AAE5
    if n & 0xFF == 0 { return uaae5(m, left - 9, a, x, y, n | c << 16 | v); }
    return uaaf1(m, left - 8, a, x, y, n | c << 16 | v);
}

/// Lanmola_UpdateHead@CheckTileCollision
pub(super) fn uaaf1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAAF1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AAF1 JSR $EDFA
    m.push(0xAA); m.push(0xF3);
    return bank7::uedfa(m, left - 6, a, x, y, f);
}

pub(super) fn uaaf4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xAAF4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AAF4 CMP $034A
    let t = m.w(0x34A);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AAF7 BCS $AAE3
    if c != 0 { return uaae3(m, left - 7, a, x, y, n | c << 16 | f & V); }
    return uaaf9(m, left - 6, a, x, y, n | c << 16 | f & V);
}

/// Lanmola_UpdateHead@Exit
pub(super) fn uaaf9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAAF9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AAF9 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xAAF9) }; return to(m, left - 6, a, x, y, f, t);
}

/// Lanmola_UpdateHead@TurnTowardLink
pub(super) fn uaafa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xAAFA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AAFA LDA #$01
    let t = 0x01;
    a = t; n = t;
    // AAFC STA $02
    m.set_w(0x02, a);
    // AAFE LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // AB00 SEC
    c = 1;
    // AB01 SBC $70,X
    let t = m.w(x + 0x70 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AB03 BCS $AB07
    if c != 0 { return uab07(m, left - 17, a, x, y, n | c << 16 | v); }
    // AB05 ASL $02
    let i = 0x02; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    return uab07(m, left - 21, a, x, y, n | c << 16 | v);
}

pub(super) fn uab07(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xAB07); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB07 LDA #$04
    let t = 0x04;
    a = t; n = t;
    // AB09 STA $03
    m.set_w(0x03, a);
    // AB0B LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // AB0D SEC
    c = 1;
    // AB0E SBC $84,X
    let t = m.w(x + 0x84 & 0xFF);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AB10 BCS $AB14
    if c != 0 { return uab14(m, left - 17, a, x, y, n | c << 16 | v); }
    // AB12 ASL $03
    let i = 0x03; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    return uab14(m, left - 21, a, x, y, n | c << 16 | v);
}

pub(super) fn uab14(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xAB14); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB14 LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // AB16 BIT $050F
    let t = m.w(0x50F);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // AB19 BEQ $AB1F
    if n & 0xFF == 0 { return uab1f(m, left - 10, a, x, y, n | c << 16 | v); }
    // AB1B BIT $98
    let t = m.w(0x98);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // AB1D BNE $AB21
    if n & 0xFF != 0 { return uab21(m, left - 15, a, x, y, n | c << 16 | v); }
    return uab1f(m, left - 14, a, x, y, n | c << 16 | v);
}

/// Lanmola_UpdateHead@SetVertical
pub(super) fn uab1f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xAB1F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB1F LDA $03
    let t = m.w(0x03);
    a = t; n = t;
    return uab21(m, left - 3, a, x, y, n | f & !NZ);
}

/// Lanmola_UpdateHead@TestDir
pub(super) fn uab21(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xAB21); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB21 JMP $AAD8
    return uaad8(m, left - 3, a, x, y, f);
}

/// Lanmola_Move
pub(super) fn uab24(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0xAB24); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB24 LDA #$A1
    let t = 0xA1;
    a = t; n = t;
    // AB26 STA $02
    m.set_w(0x02, a);
    // AB28 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // AB2A BIT $02
    let t = m.w(0x02);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // AB2C BEQ $AB36
    if n & 0xFF == 0 { return uab36(m, left - 15, a, x, y, n | c << 16 | v); }
    // AB2E LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // AB30 CLC
    c = 0;
    // AB31 ADC $04E6
    let t = m.w(0x4E6);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AB34 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    return uab36(m, left - 28, a, x, y, n | c << 16 | v);
}

/// Lanmola_Move@Left
pub(super) fn uab36(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0xAB36); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB36 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // AB38 ASL $02
    let i = 0x02; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    // AB3A BIT $02
    let t = m.w(0x02);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // AB3C BEQ $AB45
    if n & 0xFF == 0 { return uab45(m, left - 15, a, x, y, n | c << 16 | v); }
    // AB3E LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // AB40 SBC $04E6
    let t = m.w(0x4E6);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AB43 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    return uab45(m, left - 26, a, x, y, n | c << 16 | v);
}

/// Lanmola_Move@Down
pub(super) fn uab45(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0xAB45); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB45 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // AB47 ASL $02
    let i = 0x02; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    // AB49 BIT $02
    let t = m.w(0x02);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // AB4B BEQ $AB54
    if n & 0xFF == 0 { return uab54(m, left - 15, a, x, y, n | c << 16 | v); }
    // AB4D LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // AB4F ADC $04E6
    let t = m.w(0x4E6);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AB52 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    return uab54(m, left - 26, a, x, y, n | c << 16 | v);
}

/// Lanmola_Move@Up
pub(super) fn uab54(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0xAB54); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB54 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // AB56 ASL $02
    let i = 0x02; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    // AB58 BIT $02
    let t = m.w(0x02);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // AB5A BEQ $AB63
    if n & 0xFF == 0 { return uab63(m, left - 15, a, x, y, n | c << 16 | v); }
    // AB5C LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // AB5E SBC $04E6
    let t = m.w(0x4E6);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AB61 STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    return uab63(m, left - 26, a, x, y, n | c << 16 | v);
}

/// Lanmola_Move@Exit
pub(super) fn uab63(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAB63); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB63 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xAB63) }; return to(m, left - 6, a, x, y, f, t);
}

/// Patra_Update
pub(super) fn uab66(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAB66); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB66 JSR $ABAE
    m.push(0xAB); m.push(0x68);
    return uabae(m, left - 6, a, x, y, f);
}

pub(super) fn uab69(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xAB69); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB69 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // AB6B STA $046B,X
    m.set_w(x + 0x046B, a);
    // AB6E STA $0478,X
    m.set_w(x + 0x0478, a);
    // AB71 JSR $B288
    m.push(0xAB); m.push(0x73);
    return ub288(m, left - 18, a, x, y, n | f & !NZ);
}

pub(super) fn uab74(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xAB74); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB74 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // AB76 JSR $8476
    m.push(0xAB); m.push(0x78);
    return u8476(m, left - 8, a, x, y, n | f & !NZ);
}

pub(super) fn uab79(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xAB79); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB79 LDY #$08
    let t = 0x08;
    y = t; n = t;
    return uab7b(m, left - 2, a, x, y, n | f & !NZ);
}

/// Patra_Update@LoopChildren
pub(super) fn uab7b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xAB7B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB7B LDA $0350,Y
    let t = m.w(y + 0x0350); left -= (y + 0x50 >> 8) as i32;
    a = t; n = t;
    // AB7E CMP #$25
    let t = 0x25;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AB80 BEQ $AB95
    if n & 0xFF == 0 { return uab95(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // AB82 CMP #$26
    let t = 0x26;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AB84 BEQ $AB95
    if n & 0xFF == 0 { return uab95(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // AB86 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // AB87 BNE $AB7B
    if n & 0xFF != 0 { return uab7b(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // AB89 JSR $79D0
    m.push(0xAB); m.push(0x8B);
    return to(m, left - 22, a, x, y, n | c << 16 | f & V, 0x79D0);
}

pub(super) fn uab8c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAB8C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB8C JSR $8000
    m.push(0xAB); m.push(0x8E);
    return u8000(m, left - 6, a, x, y, f);
}

pub(super) fn uab8f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAB8F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB8F JSR $800D
    m.push(0xAB); m.push(0x91);
    return u800d(m, left - 6, a, x, y, f);
}

pub(super) fn uab92(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xAB92); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB92 JMP $AB98
    return uab98(m, left - 3, a, x, y, f);
}

/// Patra_Update@CheckLinkCollision
pub(super) fn uab95(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAB95); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB95 JSR $7AA7
    m.push(0xAB); m.push(0x97);
    return to(m, left - 6, a, x, y, f, 0x7AA7);
}

/// Patra_Update@TryChangeManeuver
pub(super) fn uab98(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0xAB98); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AB98 LDA $29,X
    let t = m.w(x + 0x29 & 0xFF);
    a = t; n = t;
    // AB9A ORA $0397
    let t = m.w(0x397);
    a |= t; n = a;
    // AB9D BNE $ABAD
    if n & 0xFF != 0 { return uabad(m, left - 11, a, x, y, n | f & !NZ); }
    // AB9F LDA $045E,X
    let t = m.w(x + 0x045E); left -= (x + 0x5E >> 8) as i32;
    a = t; n = t;
    // ABA2 EOR #$01
    let t = 0x01;
    a ^= t; n = a;
    // ABA4 STA $045E,X
    m.set_w(x + 0x045E, a);
    // ABA7 TYA
    a = y; n = a;
    // ABA8 LDA $AB64,Y
    let t = m.p(y + 0x12B64); left -= (y + 0x64 >> 8) as i32;
    a = t; n = t;
    // ABAB STA $29,X
    m.set_w(x + 0x29 & 0xFF, a);
    return uabad(m, left - 31, a, x, y, n | f & !NZ);
}

/// Patra_Update@Exit
pub(super) fn uabad(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xABAD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABAD RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xABAD) }; return to(m, left - 6, a, x, y, f, t);
}

/// Patra_ControlFlight
pub(super) fn uabae(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xABAE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABAE LDA $0444,X
    let t = m.w(x + 0x0444); left -= (x + 0x44 >> 8) as i32;
    a = t; n = t;
    // ABB1 JSR $E5E2
    m.push(0xAB); m.push(0xB3);
    return bank7::ue5e2(m, left - 10, a, x, y, n | f & !NZ);
}

/// Patra_DecideFlightState
pub(super) fn uabbc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xABBC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABBC LDY #$02
    let t = 0x02;
    y = t; n = t;
    // ABBE LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // ABC0 CMP #$40
    let t = 0x40;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // ABC2 BCS $ABC5
    if c != 0 { return uabc5(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // ABC4 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return uabc5(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uabc5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xABC5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABC5 TYA
    a = y; n = a;
    // ABC6 STA $0444,X
    m.set_w(x + 0x0444, a);
    // ABC9 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // ABCB STA $042C,X
    m.set_w(x + 0x042C, a);
    // ABCE RTS
    let Some(t) = m.pull_return() else { return out(m, left - 14, a, x, y, n | f & !NZ, 0xABCE) }; return to(m, left - 20, a, x, y, n | f & !NZ, t);
}

/// Patra_UpdateChild
pub(super) fn uabda(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 36 { return out(m, left, a, x, y, f, 0xABDA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABDA LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // ABDC BNE $AC1D
    if n & 0xFF != 0 { return uac1d(m, left - 8, a, x, y, n | f & !NZ); }
    // ABDE CPX #$02
    let t = 0x02;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // ABE0 BEQ $ABF3
    if n & 0xFF == 0 { return uabf3(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // ABE2 LDA $AE
    let t = m.w(0xAE);
    a = t; n = t;
    // ABE4 BEQ $AC1C
    if n & 0xFF == 0 { return uac1c(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // ABE6 TXA
    a = x; n = a;
    // ABE7 SEC
    c = 1;
    // ABE8 SBC #$03
    let t = 0x03;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // ABEA TAY
    y = a; n = y;
    // ABEB LDA $0396
    let t = m.w(0x396);
    a = t; n = t;
    // ABEE CMP $ABCF,Y
    let t = m.p(y + 0x12BCF); left -= (y + 0xCF >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // ABF1 BNE $AC1C
    if n & 0xFF != 0 { return uac1c(m, left - 35, a, x, y, n | c << 16 | v); }
    return uabf3(m, left - 33, a, x, y, n | c << 16 | v);
}

/// Patra_UpdateChild@Ready
pub(super) fn uabf3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xABF3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABF3 CPX #$09
    let t = 0x09;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // ABF5 BNE $ABF9
    if n & 0xFF != 0 { return uabf9(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // ABF7 INC $AD
    let i = 0xAD; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return uabf9(m, left - 9, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uabf9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 39 { return out(m, left, a, x, y, f, 0xABF9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ABF9 INC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // ABFB LDA #$80
    let t = 0x80;
    a = t; n = t;
    // ABFD STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // ABFF LDA #$18
    let t = 0x18;
    a = t; n = t;
    // AC01 STA $0394,X
    m.set_w(x + 0x0394, a);
    // AC04 LDA $71
    let t = m.w(0x71);
    a = t; n = t;
    // AC06 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // AC08 LDA #$2C
    let t = 0x2C;
    a = t; n = t;
    // AC0A LDY $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    y = t; n = t;
    // AC0D CPY #$25
    let t = 0x25;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // AC0F BEQ $AC13
    if n & 0xFF == 0 { return uac13(m, left - 37, a, x, y, n | c << 16 | f & V); }
    // AC11 LDA #$18
    let t = 0x18;
    a = t; n = t;
    return uac13(m, left - 38, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uac13(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xAC13); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC13 STA $00
    m.set_w(0x00, a);
    // AC15 LDA $85
    let t = m.w(0x85);
    a = t; n = t;
    // AC17 SEC
    c = 1;
    // AC18 SBC $00
    let t = m.w(0x00);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AC1A STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    return uac1c(m, left - 15, a, x, y, n | c << 16 | v);
}

/// Patra_UpdateChild@Exit
pub(super) fn uac1c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAC1C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC1C RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xAC1C) }; return to(m, left - 6, a, x, y, f, t);
}

/// Patra_UpdateChild_State1Orbit
pub(super) fn uac1d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 46 { return out(m, left, a, x, y, f, 0xAC1D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC1D LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // AC1F CLC
    c = 0;
    // AC20 ADC $046C
    let t = m.w(0x46C);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AC23 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // AC25 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // AC27 CLC
    c = 0;
    // AC28 ADC $0479
    let t = m.w(0x479);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AC2B STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // AC2D LDA #$00
    let t = 0x00;
    a = t; n = t;
    // AC2F STA $0B
    m.set_w(0x0B, a);
    // AC31 LDA #$70
    let t = 0x70;
    a = t; n = t;
    // AC33 LDY $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    y = t; n = t;
    // AC36 CPY #$25
    let t = 0x25;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // AC38 BEQ $AC3C
    if n & 0xFF == 0 { return uac3c(m, left - 44, a, x, y, n | c << 16 | v); }
    // AC3A LDA #$60
    let t = 0x60;
    a = t; n = t;
    return uac3c(m, left - 45, a, x, y, n | c << 16 | v);
}

pub(super) fn uac3c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAC3C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC3C JSR $B459
    m.push(0xAC); m.push(0x3E);
    return ub459(m, left - 6, a, x, y, f);
}

pub(super) fn uac3f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0xAC3F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC3F LDY $045F
    let t = m.w(0x45F);
    y = t; n = t;
    // AC42 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // AC45 CMP #$25
    let t = 0x25;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AC47 BNE $AC55
    if n & 0xFF != 0 { return uac55(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // AC49 LDA $ABD6,Y
    let t = m.p(y + 0x12BD6); left -= (y + 0xD6 >> 8) as i32;
    a = t; n = t;
    // AC4C PHA
    m.push(a);
    // AC4D LDA $ABD8,Y
    let t = m.p(y + 0x12BD8); left -= (y + 0xD8 >> 8) as i32;
    a = t; n = t;
    // AC50 TAY
    y = a; n = y;
    // AC51 PLA
    a = m.pull(); n = a;
    // AC52 JMP $AC59
    return uac59(m, left - 32, a, x, y, n | c << 16 | f & V);
}

/// Patra_UpdateChild_State1Orbit@UsePatraChild2Bits
pub(super) fn uac55(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xAC55); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC55 LDA $ABD7,Y
    let t = m.p(y + 0x12BD7); left -= (y + 0xD7 >> 8) as i32;
    a = t; n = t;
    // AC58 TAY
    y = a; n = y;
    return uac59(m, left - 6, a, x, y, n | f & !NZ);
}

/// Patra_UpdateChild_State1Orbit@Rotate
pub(super) fn uac59(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAC59); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC59 JSR $B3BD
    m.push(0xAC); m.push(0x5B);
    return ub3bd(m, left - 6, a, x, y, f);
}

pub(super) fn uac5c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xAC5C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC5C STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // AC5E JSR $AC71
    m.push(0xAC); m.push(0x60);
    return uac71(m, left - 10, a, x, y, f);
}

pub(super) fn uac61(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xAC61); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC61 LDA $AD
    let t = m.w(0xAD);
    a = t; n = t;
    // AC63 BEQ $AC70
    if n & 0xFF == 0 { return uac70(m, left - 6, a, x, y, n | f & !NZ); }
    // AC65 JSR $79D0
    m.push(0xAC); m.push(0x67);
    return to(m, left - 11, a, x, y, n | f & !NZ, 0x79D0);
}

pub(super) fn uac68(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xAC68); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC68 LDA $0405,X
    let t = m.w(x + 0x0405); left -= (x + 0x05 >> 8) as i32;
    a = t; n = t;
    // AC6B BEQ $AC70
    if n & 0xFF == 0 { return uac70(m, left - 7, a, x, y, n | f & !NZ); }
    // AC6D JSR $A9E5
    m.push(0xAC); m.push(0x6F);
    return ua9e5(m, left - 12, a, x, y, n | f & !NZ);
}

/// Patra_UpdateChild_State1Orbit@Exit
pub(super) fn uac70(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAC70); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC70 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xAC70) }; return to(m, left - 6, a, x, y, f, t);
}

/// Patra_DrawChild
pub(super) fn uac71(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAC71); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC71 JSR $7986
    m.push(0xAC); m.push(0x73);
    return to(m, left - 6, a, x, y, f, 0x7986);
}

pub(super) fn uac74(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAC74); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC74 JSR $FA89
    m.push(0xAC); m.push(0x76);
    return bank7::ufa89(m, left - 6, a, x, y, f);
}

pub(super) fn uac77(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xAC77); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC77 LDA $03E4,X
    let t = m.w(x + 0x03E4); left -= (x + 0xE4 >> 8) as i32;
    a = t; n = t;
    // AC7A JMP $77DF
    return to(m, left - 7, a, x, y, n | f & !NZ, 0x77DF);
}

/// Ganon_Update
pub(super) fn uac7d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xAC7D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC7D LDA $0445
    let t = m.w(0x445);
    a = t; n = t;
    // AC80 JSR $E5E2
    m.push(0xAC); m.push(0x82);
    return bank7::ue5e2(m, left - 10, a, x, y, n | f & !NZ);
}

/// Ganon_ScenePhase0_LiftInDark
pub(super) fn uac89(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xAC89); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC89 LDA #$1B
    let t = 0x1B;
    a = t; n = t;
    // AC8B STA $0505
    m.set_w(0x505, a);
    // AC8E LDA $28
    let t = m.w(0x28);
    a = t; n = t;
    // AC90 BNE $ACBC
    if n & 0xFF != 0 { return uacbc(m, left - 12, a, x, y, n | f & !NZ); }
    // AC92 TXA
    a = x; n = a;
    // AC93 PHA
    m.push(a);
    // AC94 JSR $B1BE
    m.push(0xAC); m.push(0x96);
    return ub1be(m, left - 22, a, x, y, n | f & !NZ);
}

pub(super) fn uac97(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0xAC97); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AC97 PLA
    a = m.pull(); n = a;
    // AC98 TAX
    x = a; n = x;
    // AC99 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // AC9B STA $051E
    m.set_w(0x51E, a);
    // AC9E LDA $051C
    let t = m.w(0x51C);
    a = t; n = t;
    // ACA1 CMP #$C0
    let t = 0xC0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // ACA3 BNE $ACAA
    if n & 0xFF != 0 { return uacaa(m, left - 21, a, x, y, n | c << 16 | f & V); }
    // ACA5 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // ACA7 STA $0600
    m.set_w(0x600, a);
    return uacaa(m, left - 26, a, x, y, n | c << 16 | f & V);
}

/// Ganon_ScenePhase0_LiftInDark@CheckFadeCycle
pub(super) fn uacaa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xACAA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ACAA LDA $051C
    let t = m.w(0x51C);
    a = t; n = t;
    // ACAD AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // ACAF CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // ACB1 BNE $ACDC
    if n & 0xFF != 0 { return uacdc(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // ACB3 LDA #$C0
    let t = 0xC0;
    a = t; n = t;
    // ACB5 STA $28
    m.set_w(0x28, a);
    // ACB7 INC $0445
    let i = 0x445; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // ACBA BNE $ACDC
    if n & 0xFF != 0 { return uacdc(m, left - 24, a, x, y, n | c << 16 | f & V); }
    return uacbc(m, left - 23, a, x, y, n | c << 16 | f & V);
}

/// Ganon_ScenePhase0_LiftInDark@CheckTimeToShout
pub(super) fn uacbc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xACBC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ACBC CMP #$01
    let t = 0x01;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // ACBE BNE $ACC5
    if n & 0xFF != 0 { return uacc5(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // ACC0 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // ACC2 STA $0601
    m.set_w(0x601, a);
    return uacc5(m, left - 10, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uacc5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xACC5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ACC5 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xACC5) }; return to(m, left - 6, a, x, y, f, t);
}

/// Ganon_ScenePhase1_LiftInLight
pub(super) fn uacc6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xACC6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ACC6 LDA #$1B
    let t = 0x1B;
    a = t; n = t;
    // ACC8 STA $0505
    m.set_w(0x505, a);
    // ACCB LDA $28
    let t = m.w(0x28);
    a = t; n = t;
    // ACCD BNE $ACDC
    if n & 0xFF != 0 { return uacdc(m, left - 12, a, x, y, n | f & !NZ); }
    // ACCF STA $AC
    m.set_w(0xAC, a);
    // ACD1 STA $0505
    m.set_w(0x505, a);
    // ACD4 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // ACD6 STA $0600
    m.set_w(0x600, a);
    // ACD9 INC $0445
    let i = 0x445; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return uacdc(m, left - 30, a, x, y, n | f & !NZ);
}

/// Ganon_DrawBodyFrame0
pub(super) fn uacdc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xACDC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ACDC LDA #$00
    let t = 0x00;
    a = t; n = t;
    // ACDE STA $046B,X
    m.set_w(x + 0x046B, a);
    // ACE1 JMP $AEB5
    return uaeb5(m, left - 10, a, x, y, n | f & !NZ);
}

/// Ganon_ScenePhase2_Fight
pub(super) fn uace4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xACE4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ACE4 LDA $042C,X
    let t = m.w(x + 0x042C); left -= (x + 0x2C >> 8) as i32;
    a = t; n = t;
    // ACE7 BNE $AD4D
    if n & 0xFF != 0 { return uad4d(m, left - 8, a, x, y, n | f & !NZ); }
    // ACE9 JSR $AEE4
    m.push(0xAC); m.push(0xEB);
    return uaee4(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn uacec(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xACEC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ACEC JSR $8000
    m.push(0xAC); m.push(0xEE);
    return u8000(m, left - 6, a, x, y, f);
}

pub(super) fn uacef(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xACEF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ACEF LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // ACF1 BNE $AD2F
    if n & 0xFF != 0 { return uad2f(m, left - 8, a, x, y, n | f & !NZ); }
    // ACF3 LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // ACF5 BEQ $AD0A
    if n & 0xFF == 0 { return uad0a(m, left - 14, a, x, y, n | f & !NZ); }
    // ACF7 CMP #$01
    let t = 0x01;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // ACF9 BNE $AD49
    if n & 0xFF != 0 { return uad49(m, left - 18, a, x, y, n | c << 16 | f & V); }
    return uacfb(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Ganon_RandomizeLocation
pub(super) fn uacfb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0xACFB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ACFB LDA #$A0
    let t = 0xA0;
    a = t; n = t;
    // ACFD STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // ACFF LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // AD01 AND #$01
    let t = 0x01;
    a &= t; n = a;
    // AD03 TAY
    y = a; n = y;
    // AD04 LDA $AD2D,Y
    let t = m.p(y + 0x12D2D); left -= (y + 0x2D >> 8) as i32;
    a = t; n = t;
    // AD07 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // AD09 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 21, a, x, y, n | f & !NZ, 0xAD09) }; return to(m, left - 27, a, x, y, n | f & !NZ, t);
}

/// Ganon_MoveAndShoot
pub(super) fn uad0a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xAD0A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AD0A INC $046B,X
    let i = x + 0x046B; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // AD0D LDA $046B,X
    let t = m.w(x + 0x046B); left -= (x + 0x6B >> 8) as i32;
    a = t; n = t;
    // AD10 CMP #$06
    let t = 0x06;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AD12 BNE $AD19
    if n & 0xFF != 0 { return uad19(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // AD14 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // AD16 STA $046B,X
    m.set_w(x + 0x046B, a);
    return uad19(m, left - 22, a, x, y, n | c << 16 | f & V);
}

/// Ganon_MoveAndShoot@Move
pub(super) fn uad19(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xAD19); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AD19 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // AD1B STA $0394,X
    m.set_w(x + 0x0394, a);
    // AD1E JSR $9E1D
    m.push(0xAD); m.push(0x20);
    return u9e1d(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn uad21(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xAD21); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AD21 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // AD23 AND #$3F
    let t = 0x3F;
    a &= t; n = a;
    // AD25 BNE $AD2C
    if n & 0xFF != 0 { return uad2c(m, left - 8, a, x, y, n | f & !NZ); }
    // AD27 LDA #$56
    let t = 0x56;
    a = t; n = t;
    // AD29 JSR $82AF
    m.push(0xAD); m.push(0x2B);
    return u82af(m, left - 15, a, x, y, n | f & !NZ);
}

/// Ganon_MoveAndShoot@Exit
pub(super) fn uad2c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAD2C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AD2C RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xAD2C) }; return to(m, left - 6, a, x, y, f, t);
}

/// Ganon_UpdateBrownState
pub(super) fn uad2f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xAD2F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AD2F LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // AD31 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // AD32 BCC $AD3E
    if c == 0 { return uad3e(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // AD34 DEC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // AD36 BNE $AD3E
    if n & 0xFF != 0 { return uad3e(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // AD38 JSR $ACFB
    m.push(0xAD); m.push(0x3A);
    return uacfb(m, left - 21, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uad3b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xAD3B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AD3B JMP $AF71
    return uaf71(m, left - 3, a, x, y, f);
}

/// Ganon_UpdateBrownState@Draw
pub(super) fn uad3e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xAD3E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AD3E LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // AD40 CMP #$30
    let t = 0x30;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AD42 BCS $AD49
    if c != 0 { return uad49(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // AD44 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // AD46 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // AD47 BCC $AD4C
    if c == 0 { return uad4c(m, left - 16, a, x, y, n | c << 16 | f & V); }
    return uad49(m, left - 15, a, x, y, n | c << 16 | f & V);
}

/// Ganon_DrawBodyAndReturn
pub(super) fn uad49(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAD49); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AD49 JSR $AEB5
    m.push(0xAD); m.push(0x4B);
    return uaeb5(m, left - 6, a, x, y, f);
}

pub(super) fn uad4c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAD4C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AD4C RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xAD4C) }; return to(m, left - 6, a, x, y, f, t);
}

/// Ganon_UpdateDying
pub(super) fn uad4d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xAD4D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AD4D INC $042C,X
    let i = x + 0x042C; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // AD50 LDA $042C,X
    let t = m.w(x + 0x042C); left -= (x + 0x2C >> 8) as i32;
    a = t; n = t;
    // AD53 BNE $AD5A
    if n & 0xFF != 0 { return uad5a(m, left - 14, a, x, y, n | f & !NZ); }
    // AD55 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // AD57 STA $042C,X
    m.set_w(x + 0x042C, a);
    return uad5a(m, left - 20, a, x, y, n | f & !NZ);
}

pub(super) fn uad5a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xAD5A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AD5A CMP #$50
    let t = 0x50;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AD5C BCC $AD49
    if c == 0 { return uad49(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // AD5E BNE $AD7A
    if n & 0xFF != 0 { return uad7a(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // AD60 JSR $AF75
    m.push(0xAD); m.push(0x62);
    return uaf75(m, left - 12, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uad63(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0xAD63); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AD63 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // AD65 ADC #$07
    let t = 0x07;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AD67 STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // AD69 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // AD6B ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AD6D STA $84,X
    m.set_w(x + 0x84 & 0xFF, a);
    // AD6F JSR $ADB1
    m.push(0xAD); m.push(0x71);
    return uadb1(m, left - 26, a, x, y, n | c << 16 | v);
}

pub(super) fn uad72(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAD72); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AD72 JSR $B010
    m.push(0xAD); m.push(0x74);
    return ub010(m, left - 6, a, x, y, f);
}

pub(super) fn uad75(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAD75); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AD75 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // AD77 STA $0600
    m.set_w(0x600, a);
    return uad7a(m, left - 6, a, x, y, n | f & !NZ);
}

/// Ganon_UpdateDying@HandleAshes
pub(super) fn uad7a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAD7A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AD7A JSR $AF9F
    m.push(0xAD); m.push(0x7C);
    return uaf9f(m, left - 6, a, x, y, f);
}

pub(super) fn uad7d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xAD7D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AD7D LDA $042C,X
    let t = m.w(x + 0x042C); left -= (x + 0x2C >> 8) as i32;
    a = t; n = t;
    // AD80 CMP #$A0
    let t = 0xA0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AD82 BCC $ADEB
    if c == 0 { return uadeb(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // AD84 BNE $AD94
    if n & 0xFF != 0 { return uad94(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // AD86 JSR $AFA7
    m.push(0xAD); m.push(0x88);
    return uafa7(m, left - 16, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uad89(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xAD89); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AD89 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // AD8B STA $83
    m.set_w(0x83, a);
    // AD8D LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // AD8F STA $97
    m.set_w(0x97, a);
    // AD91 INC $034F
    let i = 0x34F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return uad94(m, left - 20, a, x, y, n | f & !NZ);
}

/// Ganon_UpdateDying@Exit
pub(super) fn uad94(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAD94); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AD94 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xAD94) }; return to(m, left - 6, a, x, y, f, t);
}

/// Ganon_SetUpBurstRays
pub(super) fn uadb1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xADB1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ADB1 LDY #$07
    let t = 0x07;
    y = t; n = t;
    return uadb3(m, left - 2, a, x, y, n | f & !NZ);
}

/// Ganon_SetUpBurstRays@LoopRay
pub(super) fn uadb3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 44 { return out(m, left, a, x, y, f, 0xADB3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ADB3 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // ADB5 CLC
    c = 0;
    // ADB6 ADC #$04
    let t = 0x04;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // ADB8 STA $0072,Y
    m.set_w(y + 0x0072, a);
    // ADBB LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // ADBD ADC #$04
    let t = 0x04;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // ADBF STA $0086,Y
    m.set_w(y + 0x0086, a);
    // ADC2 LDA $AD95,Y
    let t = m.p(y + 0x12D95); left -= (y + 0x95 >> 8) as i32;
    a = t; n = t;
    // ADC5 STA $009A,Y
    m.set_w(y + 0x009A, a);
    // ADC8 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // ADC9 BPL $ADB3
    if n & N == 0 { return uadb3(m, left - 38, a, x, y, n | c << 16 | v); }
    // ADCB RTS
    let Some(t) = m.pull_return() else { return out(m, left - 37, a, x, y, n | c << 16 | v, 0xADCB) }; return to(m, left - 43, a, x, y, n | c << 16 | v, t);
}

/// Ganon_DrawCloud
pub(super) fn uadcc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0xADCC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ADCC LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // ADCE PHA
    m.push(a);
    // ADCF LDA $01
    let t = m.w(0x01);
    a = t; n = t;
    // ADD1 PHA
    m.push(a);
    // ADD2 LDA #$0C
    let t = 0x0C;
    a = t; n = t;
    // ADD4 LDY $0478,X
    let t = m.w(x + 0x0478); left -= (x + 0x78 >> 8) as i32;
    y = t; n = t;
    // ADD7 CPY #$06
    let t = 0x06;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // ADD9 BCS $ADDD
    if c != 0 { return uaddd(m, left - 23, a, x, y, n | c << 16 | f & V); }
    // ADDB LDA #$0D
    let t = 0x0D;
    a = t; n = t;
    return uaddd(m, left - 24, a, x, y, n | c << 16 | f & V);
}

pub(super) fn uaddd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xADDD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ADDD LDY #$00
    let t = 0x00;
    y = t; n = t;
    // ADDF STY $0F
    m.set_w(0x0F, y);
    // ADE1 JSR $77DB
    m.push(0xAD); m.push(0xE3);
    return to(m, left - 11, a, x, y, n | f & !NZ, 0x77DB);
}

pub(super) fn uade4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xADE4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ADE4 PLA
    a = m.pull(); n = a;
    // ADE5 STA $01
    m.set_w(0x01, a);
    // ADE7 PLA
    a = m.pull(); n = a;
    // ADE8 STA $00
    m.set_w(0x00, a);
    // ADEA RTS
    let Some(t) = m.pull_return() else { return out(m, left - 14, a, x, y, n | f & !NZ, 0xADEA) }; return to(m, left - 20, a, x, y, n | f & !NZ, t);
}

/// Ganon_DrawBurst
pub(super) fn uadeb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xADEB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ADEB LDA $0478,X
    let t = m.w(x + 0x0478); left -= (x + 0x78 >> 8) as i32;
    a = t; n = t;
    // ADEE BEQ $ADF9
    if n & 0xFF == 0 { return uadf9(m, left - 7, a, x, y, n | f & !NZ); }
    // ADF0 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // ADF2 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // ADF4 BNE $ADF9
    if n & 0xFF != 0 { return uadf9(m, left - 14, a, x, y, n | f & !NZ); }
    // ADF6 DEC $0478,X
    let i = x + 0x0478; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return uadf9(m, left - 20, a, x, y, n | f & !NZ);
}

/// Ganon_DrawBurst@DrawClouds
pub(super) fn uadf9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xADF9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ADF9 JSR $AE6D
    m.push(0xAD); m.push(0xFB);
    return uae6d(m, left - 6, a, x, y, f);
}

pub(super) fn uadfc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xADFC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ADFC JSR $AE7F
    m.push(0xAD); m.push(0xFE);
    return uae7f(m, left - 6, a, x, y, f);
}

pub(super) fn uadff(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xADFF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // ADFF JSR $ADCC
    m.push(0xAE); m.push(0x01);
    return uadcc(m, left - 6, a, x, y, f);
}

pub(super) fn uae02(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAE02); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE02 JSR $AE76
    m.push(0xAE); m.push(0x04);
    return uae76(m, left - 6, a, x, y, f);
}

pub(super) fn uae05(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAE05); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE05 JSR $ADCC
    m.push(0xAE); m.push(0x07);
    return uadcc(m, left - 6, a, x, y, f);
}

pub(super) fn uae08(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAE08); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE08 JSR $AE6D
    m.push(0xAE); m.push(0x0A);
    return uae6d(m, left - 6, a, x, y, f);
}

pub(super) fn uae0b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAE0B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE0B JSR $AE88
    m.push(0xAE); m.push(0x0D);
    return uae88(m, left - 6, a, x, y, f);
}

pub(super) fn uae0e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAE0E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE0E JSR $ADCC
    m.push(0xAE); m.push(0x10);
    return uadcc(m, left - 6, a, x, y, f);
}

pub(super) fn uae11(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAE11); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE11 JSR $AE76
    m.push(0xAE); m.push(0x13);
    return uae76(m, left - 6, a, x, y, f);
}

pub(super) fn uae14(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAE14); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE14 JSR $ADCC
    m.push(0xAE); m.push(0x16);
    return uadcc(m, left - 6, a, x, y, f);
}

pub(super) fn uae17(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xAE17); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE17 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // AE19 STA $00
    m.set_w(0x00, a);
    // AE1B JSR $AE7F
    m.push(0xAE); m.push(0x1D);
    return uae7f(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn uae1e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAE1E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE1E JSR $ADCC
    m.push(0xAE); m.push(0x20);
    return uadcc(m, left - 6, a, x, y, f);
}

pub(super) fn uae21(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAE21); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE21 JSR $AE88
    m.push(0xAE); m.push(0x23);
    return uae88(m, left - 6, a, x, y, f);
}

pub(super) fn uae24(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAE24); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE24 JSR $ADCC
    m.push(0xAE); m.push(0x26);
    return uadcc(m, left - 6, a, x, y, f);
}

pub(super) fn uae27(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAE27); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE27 JSR $AE6D
    m.push(0xAE); m.push(0x29);
    return uae6d(m, left - 6, a, x, y, f);
}

pub(super) fn uae2a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xAE2A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE2A LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // AE2C STA $01
    m.set_w(0x01, a);
    // AE2E JSR $ADCC
    m.push(0xAE); m.push(0x30);
    return uadcc(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn uae31(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAE31); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE31 JSR $AE76
    m.push(0xAE); m.push(0x33);
    return uae76(m, left - 6, a, x, y, f);
}

pub(super) fn uae34(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAE34); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE34 JSR $ADCC
    m.push(0xAE); m.push(0x36);
    return uadcc(m, left - 6, a, x, y, f);
}

pub(super) fn uae37(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xAE37); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE37 LDA $0340
    let t = m.w(0x340);
    a = t; n = t;
    // AE3A PHA
    m.push(a);
    // AE3B LDX #$02
    let t = 0x02;
    x = t; n = t;
    return uae3d(m, left - 9, a, x, y, n | f & !NZ);
}

/// Ganon_DrawBurst@LoopRay
pub(super) fn uae3d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xAE3D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE3D STX $0340
    m.set_w(0x340, x);
    // AE40 CPX #$05
    let t = 0x05;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // AE42 BCC $AE4E
    if c == 0 { return uae4e(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // AE44 CPX #$07
    let t = 0x07;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // AE46 BEQ $AE4E
    if n & 0xFF == 0 { return uae4e(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // AE48 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // AE4A AND #$03
    let t = 0x03;
    a &= t; n = a;
    // AE4C BEQ $AE51
    if n & 0xFF == 0 { return uae51(m, left - 20, a, x, y, n | c << 16 | f & V); }
    return uae4e(m, left - 19, a, x, y, n | c << 16 | f & V);
}

/// Ganon_DrawBurst@Move
pub(super) fn uae4e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAE4E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE4E JSR $9E9D
    m.push(0xAE); m.push(0x50);
    return u9e9d(m, left - 6, a, x, y, f);
}

pub(super) fn uae51(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAE51); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE51 JSR $FA93
    m.push(0xAE); m.push(0x53);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn uae54(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0xAE54); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE54 LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // AE56 AND #$03
    let t = 0x03;
    a &= t; n = a;
    // AE58 ORA $AD9D,X
    let t = m.p(x + 0x12D9D); left -= (x + 0x9D >> 8) as i32;
    a |= t; n = a;
    // AE5B STA $03
    m.set_w(0x03, a);
    // AE5D LDA $ADA7,X
    let t = m.p(x + 0x12DA7); left -= (x + 0xA7 >> 8) as i32;
    a = t; n = t;
    // AE60 JSR $7991
    m.push(0xAE); m.push(0x62);
    return to(m, left - 22, a, x, y, n | f & !NZ, 0x7991);
}

pub(super) fn uae63(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xAE63); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE63 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // AE64 CPX #$0A
    let t = 0x0A;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // AE66 BCC $AE3D
    if c == 0 { return uae3d(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // AE68 PLA
    a = m.pull(); n = a;
    // AE69 STA $0340
    m.set_w(0x340, a);
    // AE6C RTS
    let Some(t) = m.pull_return() else { return out(m, left - 14, a, x, y, n | c << 16 | f & V, 0xAE6C) }; return to(m, left - 20, a, x, y, n | c << 16 | f & V, t);
}

/// Ganon_GetCurCloudLeft
pub(super) fn uae6d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xAE6D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE6D LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // AE6F SEC
    c = 1;
    // AE70 SBC $0478,X
    let t = m.w(x + 0x0478); left -= (x + 0x78 >> 8) as i32;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AE73 STA $00
    m.set_w(0x00, a);
    // AE75 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 13, a, x, y, n | c << 16 | v, 0xAE75) }; return to(m, left - 19, a, x, y, n | c << 16 | v, t);
}

/// Ganon_GetCurCloudRight
pub(super) fn uae76(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xAE76); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE76 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // AE78 CLC
    c = 0;
    // AE79 ADC $0478,X
    let t = m.w(x + 0x0478); left -= (x + 0x78 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AE7C STA $00
    m.set_w(0x00, a);
    // AE7E RTS
    let Some(t) = m.pull_return() else { return out(m, left - 13, a, x, y, n | c << 16 | v, 0xAE7E) }; return to(m, left - 19, a, x, y, n | c << 16 | v, t);
}

/// Ganon_GetCurCloudTop
pub(super) fn uae7f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xAE7F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE7F LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // AE81 SEC
    c = 1;
    // AE82 SBC $0478,X
    let t = m.w(x + 0x0478); left -= (x + 0x78 >> 8) as i32;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AE85 STA $01
    m.set_w(0x01, a);
    // AE87 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 13, a, x, y, n | c << 16 | v, 0xAE87) }; return to(m, left - 19, a, x, y, n | c << 16 | v, t);
}

/// Ganon_GetCurCloudBottom
pub(super) fn uae88(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xAE88); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AE88 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // AE8A CLC
    c = 0;
    // AE8B ADC $0478,X
    let t = m.w(x + 0x0478); left -= (x + 0x78 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AE8E STA $01
    m.set_w(0x01, a);
    // AE90 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 13, a, x, y, n | c << 16 | v, 0xAE90) }; return to(m, left - 19, a, x, y, n | c << 16 | v, t);
}

/// Ganon_DrawBody
pub(super) fn uaeb5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xAEB5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AEB5 LDY #$03
    let t = 0x03;
    y = t; n = t;
    return uaeb7(m, left - 2, a, x, y, n | f & !NZ);
}

/// Ganon_DrawBody@LoopQuarter
pub(super) fn uaeb7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 69 { return out(m, left, a, x, y, f, 0xAEB7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AEB7 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // AEB9 CLC
    c = 0;
    // AEBA ADC $AEA9,Y
    let t = m.p(y + 0x12EA9); left -= (y + 0xA9 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AEBD STA $00
    m.set_w(0x00, a);
    // AEBF LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // AEC1 CLC
    c = 0;
    // AEC2 ADC $AEAD,Y
    let t = m.p(y + 0x12EAD); left -= (y + 0xAD >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AEC5 STA $01
    m.set_w(0x01, a);
    // AEC7 LDA $AEB1,Y
    let t = m.p(y + 0x12EB1); left -= (y + 0xB1 >> 8) as i32;
    a = t; n = t;
    // AECA STA $0F
    m.set_w(0x0F, a);
    // AECC TYA
    a = y; n = a;
    // AECD PHA
    m.push(a);
    // AECE STA $07
    m.set_w(0x07, a);
    // AED0 LDA $046B,X
    let t = m.w(x + 0x046B); left -= (x + 0x6B >> 8) as i32;
    a = t; n = t;
    // AED3 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AED4 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // AED5 ADC $07
    let t = m.w(0x07);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AED7 TAY
    y = a; n = y;
    // AED8 LDA $AE91,Y
    let t = m.p(y + 0x12E91); left -= (y + 0x91 >> 8) as i32;
    a = t; n = t;
    // AEDB JSR $77DF
    m.push(0xAE); m.push(0xDD);
    return to(m, left - 64, a, x, y, n | c << 16 | v, 0x77DF);
}

pub(super) fn uaede(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xAEDE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AEDE PLA
    a = m.pull(); n = a;
    // AEDF TAY
    y = a; n = y;
    // AEE0 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // AEE1 BPL $AEB7
    if n & N == 0 { return uaeb7(m, left - 11, a, x, y, n | f & !NZ); }
    // AEE3 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | f & !NZ, 0xAEE3) }; return to(m, left - 16, a, x, y, n | f & !NZ, t);
}

/// Ganon_CheckCollisions
pub(super) fn uaee4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 48 { return out(m, left, a, x, y, f, 0xAEE4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AEE4 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // AEE6 CLC
    c = 0;
    // AEE7 ADC #$10
    let t = 0x10;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AEE9 STA $02
    m.set_w(0x02, a);
    // AEEB LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // AEED CLC
    c = 0;
    // AEEE ADC #$10
    let t = 0x10;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // AEF0 STA $03
    m.set_w(0x03, a);
    // AEF2 LDA $04F0
    let t = m.w(0x4F0);
    a = t; n = t;
    // AEF5 BNE $AF04
    if n & 0xFF != 0 { return uaf04(m, left - 30, a, x, y, n | c << 16 | v); }
    // AEF7 STA $06
    m.set_w(0x06, a);
    // AEF9 STA $09
    m.set_w(0x09, a);
    // AEFB STA $0C
    m.set_w(0x0C, a);
    // AEFD LDY #$00
    let t = 0x00;
    y = t; n = t;
    // AEFF STY $00
    m.set_w(0x00, y);
    // AF01 JSR $7AC5
    m.push(0xAF); m.push(0x03);
    return to(m, left - 48, a, x, y, n | c << 16 | v, 0x7AC5);
}

/// Ganon_CheckCollisions@SkipLinkCollision
pub(super) fn uaf04(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xAF04); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF04 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // AF06 BNE $AF33
    if n & 0xFF != 0 { return uaf33(m, left - 7, a, x, y, n | f & !NZ); }
    // AF08 LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // AF0A BNE $AF32
    if n & 0xFF != 0 { return uaf32(m, left - 13, a, x, y, n | f & !NZ); }
    // AF0C LDY #$0D
    let t = 0x0D;
    y = t; n = t;
    // AF0E JSR $7D29
    m.push(0xAF); m.push(0x10);
    return to(m, left - 20, a, x, y, n | f & !NZ, 0x7D29);
}

pub(super) fn uaf11(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0xAF11); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF11 LDA $0405,X
    let t = m.w(x + 0x0405); left -= (x + 0x05 >> 8) as i32;
    a = t; n = t;
    // AF14 BEQ $AF20
    if n & 0xFF == 0 { return uaf20(m, left - 7, a, x, y, n | f & !NZ); }
    // AF16 LDA #$F0
    let t = 0xF0;
    a = t; n = t;
    // AF18 STA $0485,X
    m.set_w(x + 0x0485, a);
    // AF1B DEC $AC,X
    let i = x + 0xAC & 0xFF; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // AF1D JSR $AF6D
    m.push(0xAF); m.push(0x1F);
    return uaf6d(m, left - 25, a, x, y, n | f & !NZ);
}

/// Ganon_CheckCollisions@CheckHarmed
pub(super) fn uaf20(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xAF20); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF20 LDA $04F0,X
    let t = m.w(x + 0x04F0); left -= (x + 0xF0 >> 8) as i32;
    a = t; n = t;
    // AF23 BEQ $AF2C
    if n & 0xFF == 0 { return uaf2c(m, left - 7, a, x, y, n | f & !NZ); }
    // AF25 JSR $8000
    m.push(0xAF); m.push(0x27);
    return u8000(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn uaf28(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAF28); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF28 LDA #$40
    let t = 0x40;
    a = t; n = t;
    // AF2A STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    return uaf2c(m, left - 6, a, x, y, n | f & !NZ);
}

/// Ganon_CheckCollisions@UndoDeath
pub(super) fn uaf2c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAF2C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF2C JSR $FEDA
    m.push(0xAF); m.push(0x2E);
    return bank7::ufeda(m, left - 6, a, x, y, f);
}

pub(super) fn uaf2f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAF2F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF2F JSR $7C96
    m.push(0xAF); m.push(0x31);
    return to(m, left - 6, a, x, y, f, 0x7C96);
}

/// Ganon_CheckCollisions@Exit
pub(super) fn uaf32(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAF32); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF32 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xAF32) }; return to(m, left - 6, a, x, y, f, t);
}

/// Ganon_CheckCollisions@CheckArrowCollision
pub(super) fn uaf33(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xAF33); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF33 LDA $0659
    let t = m.w(0x659);
    a = t; n = t;
    // AF36 CMP #$02
    let t = 0x02;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AF38 BNE $AF32
    if n & 0xFF != 0 { return uaf32(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // AF3A LDA #$00
    let t = 0x00;
    a = t; n = t;
    // AF3C STA $06
    m.set_w(0x06, a);
    // AF3E LDY #$12
    let t = 0x12;
    y = t; n = t;
    // AF40 LDA $00AC,Y
    let t = m.w(y + 0x00AC); left -= (y + 0xAC >> 8) as i32;
    a = t; n = t;
    // AF43 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // AF45 BNE $AF32
    if n & 0xFF != 0 { return uaf32(m, left - 24, a, x, y, n | c << 16 | f & V); }
    // AF47 JSR $7D5F
    m.push(0xAF); m.push(0x49);
    return to(m, left - 29, a, x, y, n | c << 16 | f & V, 0x7D5F);
}

pub(super) fn uaf4a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 32 { return out(m, left, a, x, y, f, 0xAF4A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF4A LDA $06
    let t = m.w(0x06);
    a = t; n = t;
    // AF4C BEQ $AF32
    if n & 0xFF == 0 { return uaf32(m, left - 6, a, x, y, n | f & !NZ); }
    // AF4E INC $042C,X
    let i = x + 0x042C; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // AF51 LDA #$28
    let t = 0x28;
    a = t; n = t;
    // AF53 STA $04F0,X
    m.set_w(x + 0x04F0, a);
    // AF56 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // AF58 STA $0478,X
    m.set_w(x + 0x0478, a);
    // AF5B RTS
    let Some(t) = m.pull_return() else { return out(m, left - 26, a, x, y, n | f & !NZ, 0xAF5B) }; return to(m, left - 32, a, x, y, n | f & !NZ, t);
}

/// Ganon_AppendPaletteRowTransferRecord_Brown
pub(super) fn uaf6d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xAF6D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF6D LDY #$02
    let t = 0x02;
    y = t; n = t;
    // AF6F BNE $AF77
    if n & 0xFF != 0 { return uaf77(m, left - 5, a, x, y, n | f & !NZ); }
    return uaf71(m, left - 4, a, x, y, n | f & !NZ);
}

/// Ganon_AppendPaletteRowTransferRecord_Blue
pub(super) fn uaf71(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xAF71); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF71 LDY #$05
    let t = 0x05;
    y = t; n = t;
    // AF73 BNE $AF77
    if n & 0xFF != 0 { return uaf77(m, left - 5, a, x, y, n | f & !NZ); }
    return uaf75(m, left - 4, a, x, y, n | f & !NZ);
}

/// Ganon_AppendPaletteRowTransferRecord_Triforce
pub(super) fn uaf75(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xAF75); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF75 LDY #$08
    let t = 0x08;
    y = t; n = t;
    return uaf77(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn uaf77(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xAF77); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF77 TYA
    a = y; n = a;
    // AF78 PHA
    m.push(a);
    // AF79 LDX $0301
    let t = m.w(0x301);
    x = t; n = t;
    // AF7C LDY #$00
    let t = 0x00;
    y = t; n = t;
    return uaf7e(m, left - 11, a, x, y, n | f & !NZ);
}

/// Ganon_AppendPaletteRowTransferRecord_Triforce@CopyBytes
pub(super) fn uaf7e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 30 { return out(m, left, a, x, y, f, 0xAF7E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF7E LDA $AF5C,Y
    let t = m.p(y + 0x12F5C); left -= (y + 0x5C >> 8) as i32;
    a = t; n = t;
    // AF81 STA $0302,X
    m.set_w(x + 0x0302, a);
    // AF84 INX
    x = x.wrapping_add(1) & 0xFF; n = x;
    // AF85 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // AF86 CPY #$08
    let t = 0x08;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // AF88 BNE $AF7E
    if n & 0xFF != 0 { return uaf7e(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // AF8A STX $0301
    m.set_w(0x301, x);
    // AF8D PLA
    a = m.pull(); n = a;
    // AF8E TAY
    y = a; n = y;
    // AF8F LDX #$02
    let t = 0x02;
    x = t; n = t;
    return uaf91(m, left - 29, a, x, y, n | c << 16 | f & V);
}

/// Ganon_AppendPaletteRowTransferRecord_Triforce@OverwriteColors
pub(super) fn uaf91(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 26 { return out(m, left, a, x, y, f, 0xAF91); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF91 LDA $AF64,Y
    let t = m.p(y + 0x12F64); left -= (y + 0x64 >> 8) as i32;
    a = t; n = t;
    // AF94 STA $0306,X
    m.set_w(x + 0x0306, a);
    // AF97 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // AF98 DEX
    x = x.wrapping_sub(1) & 0xFF; n = x;
    // AF99 BPL $AF91
    if n & N == 0 { return uaf91(m, left - 16, a, x, y, n | f & !NZ); }
    // AF9B LDX $0340
    let t = m.w(0x340);
    x = t; n = t;
    // AF9E RTS
    let Some(t) = m.pull_return() else { return out(m, left - 19, a, x, y, n | f & !NZ, 0xAF9E) }; return to(m, left - 25, a, x, y, n | f & !NZ, t);
}

/// Ganon_DrawAshes
pub(super) fn uaf9f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAF9F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AF9F JSR $FA93
    m.push(0xAF); m.push(0xA1);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn uafa2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xAFA2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AFA2 LDA #$0B
    let t = 0x0B;
    a = t; n = t;
    // AFA4 JMP $77DF
    return to(m, left - 5, a, x, y, n | f & !NZ, 0x77DF);
}

/// Ganon_ActivateRoomItem
pub(super) fn uafa7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xAFA7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AFA7 LDA $BF
    let t = m.w(0xBF);
    a = t; n = t;
    // AFA9 BEQ $AFB9
    if n & 0xFF == 0 { return uafb9(m, left - 6, a, x, y, n | f & !NZ); }
    // AFAB JSR $7314
    m.push(0xAF); m.push(0xAD);
    return to(m, left - 11, a, x, y, n | f & !NZ, 0x7314);
}

pub(super) fn uafae(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xAFAE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AFAE BNE $AFB9
    if n & 0xFF != 0 { return uafb9(m, left - 3, a, x, y, f); }
    // AFB0 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // AFB2 STA $BF
    m.set_w(0xBF, a);
    // AFB4 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // AFB6 STA $0602
    m.set_w(0x602, a);
    return uafb9(m, left - 13, a, x, y, n | f & !NZ);
}

/// Ganon_ActivateRoomItem@Exit
pub(super) fn uafb9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xAFB9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // AFB9 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xAFB9) }; return to(m, left - 6, a, x, y, f, t);
}

/// Obj_ExtractStartHp
pub(super) fn ub000(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xB000); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B000 PHA
    m.push(a);
    // B001 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // B003 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // B004 BCS $B00A
    if c != 0 { return ub00a(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // B006 PLA
    a = m.pull(); n = a;
    // B007 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // B009 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 16, a, x, y, n | c << 16 | f & V, 0xB009) }; return to(m, left - 22, a, x, y, n | c << 16 | f & V, t);
}

/// Obj_ExtractStartHp@OddType
pub(super) fn ub00a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xB00A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B00A PLA
    a = m.pull(); n = a;
    // B00B ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // B00C ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // B00D ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // B00E ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // B00F RTS
    let Some(t) = m.pull_return() else { return out(m, left - 12, a, x, y, n | c << 16 | f & V, 0xB00F) }; return to(m, left - 18, a, x, y, n | c << 16 | f & V, t);
}

/// Sample_PlayBossDeathCry
pub(super) fn ub010(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xB010); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B010 LDA #$02
    let t = 0x02;
    a = t; n = t;
    // B012 STA $0601
    m.set_w(0x601, a);
    // B015 LDA #$80
    let t = 0x80;
    a = t; n = t;
    // B017 STA $0603
    m.set_w(0x603, a);
    // B01A RTS
    let Some(t) = m.pull_return() else { return out(m, left - 12, a, x, y, n | f & !NZ, 0xB01A) }; return to(m, left - 18, a, x, y, n | f & !NZ, t);
}

/// Drop_SetUpItem
pub(super) fn ub06a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xB06A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B06A LDA #$00
    let t = 0x00;
    a = t; n = t;
    // B06C STA $01
    m.set_w(0x01, a);
    // B06E LDA $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    a = t; n = t;
    // B071 LDY #$06
    let t = 0x06;
    y = t; n = t;
    return ub073(m, left - 11, a, x, y, n | f & !NZ);
}

/// Drop_SetUpItem@FindNoDropType
pub(super) fn ub073(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xB073); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B073 CMP $B01B,Y
    let t = m.p(y + 0x1301B); left -= (y + 0x1B >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B076 BEQ $B0F5
    if n & 0xFF == 0 { return ub0f5(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // B078 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // B079 BPL $B073
    if n & N == 0 { return ub073(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // B07B LDY #$05
    let t = 0x05;
    y = t; n = t;
    return ub07d(m, left - 12, a, x, y, n | c << 16 | f & V);
}

/// Drop_SetUpItem@FindDrop0Type
pub(super) fn ub07d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xB07D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B07D CMP $B022,Y
    let t = m.p(y + 0x13022); left -= (y + 0x22 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B080 BEQ $B09F
    if n & 0xFF == 0 { return ub09f(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // B082 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // B083 BPL $B07D
    if n & N == 0 { return ub07d(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // B085 INC $01
    let i = 0x01; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // B087 LDY #$08
    let t = 0x08;
    y = t; n = t;
    return ub089(m, left - 17, a, x, y, n | c << 16 | f & V);
}

/// Drop_SetUpItem@FindDrop1Type
pub(super) fn ub089(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xB089); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B089 CMP $B028,Y
    let t = m.p(y + 0x13028); left -= (y + 0x28 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B08C BEQ $B09F
    if n & 0xFF == 0 { return ub09f(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // B08E DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // B08F BPL $B089
    if n & N == 0 { return ub089(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // B091 INC $01
    let i = 0x01; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // B093 LDY #$08
    let t = 0x08;
    y = t; n = t;
    return ub095(m, left - 17, a, x, y, n | c << 16 | f & V);
}

/// Drop_SetUpItem@FindDrop2Type
pub(super) fn ub095(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xB095); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B095 CMP $B031,Y
    let t = m.p(y + 0x13031); left -= (y + 0x31 >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B098 BEQ $B09F
    if n & 0xFF == 0 { return ub09f(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // B09A DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // B09B BPL $B095
    if n & N == 0 { return ub095(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // B09D INC $01
    let i = 0x01; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ub09f(m, left - 15, a, x, y, n | c << 16 | f & V);
}

/// Drop_SetUpItem@Found
pub(super) fn ub09f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xB09F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B09F CPX #$01
    let t = 0x01;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // B0A1 BNE $B0AB
    if n & 0xFF != 0 { return ub0ab(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // B0A3 CMP #$2A
    let t = 0x2A;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B0A5 BEQ $B0F5
    if n & 0xFF == 0 { return ub0f5(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // B0A7 CMP #$30
    let t = 0x30;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B0A9 BEQ $B0F5
    if n & 0xFF == 0 { return ub0f5(m, left - 13, a, x, y, n | c << 16 | f & V); }
    return ub0ab(m, left - 12, a, x, y, n | c << 16 | f & V);
}

/// Drop_SetUpItem@LookUpItem
pub(super) fn ub0ab(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 50 { return out(m, left, a, x, y, f, 0xB0AB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B0AB LDY $01
    let t = m.w(0x01);
    y = t; n = t;
    // B0AD LDA $B03A,Y
    let t = m.p(y + 0x1303A); left -= (y + 0x3A >> 8) as i32;
    a = t; n = t;
    // B0B0 CLC
    c = 0;
    // B0B1 ADC $052A
    let t = m.w(0x52A);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B0B4 TAY
    y = a; n = y;
    // B0B5 LDA $B042,Y
    let t = m.p(y + 0x13042); left -= (y + 0x42 >> 8) as i32;
    a = t; n = t;
    // B0B8 STA $00
    m.set_w(0x00, a);
    // B0BA LDA #$23
    let t = 0x23;
    a = t; n = t;
    // B0BC LDY $0627
    let t = m.w(0x627);
    y = t; n = t;
    // B0BF CPY #$10
    let t = 0x10;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // B0C1 BEQ $B0D1
    if n & 0xFF == 0 { return ub0d1(m, left - 33, a, x, y, n | c << 16 | v); }
    // B0C3 LDA $50
    let t = m.w(0x50);
    a = t; n = t;
    // B0C5 CMP #$0A
    let t = 0x0A;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B0C7 BCC $B0DB
    if c == 0 { return ub0db(m, left - 40, a, x, y, n | c << 16 | v); }
    // B0C9 LDA #$0F
    let t = 0x0F;
    a = t; n = t;
    // B0CB LDY $51
    let t = m.w(0x51);
    y = t; n = t;
    // B0CD BEQ $B0D1
    if n & 0xFF == 0 { return ub0d1(m, left - 47, a, x, y, n | c << 16 | v); }
    // B0CF LDA #$00
    let t = 0x00;
    a = t; n = t;
    return ub0d1(m, left - 48, a, x, y, n | c << 16 | v);
}

/// Drop_SetUpItem@SetHelpItem
pub(super) fn ub0d1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xB0D1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B0D1 STA $00
    m.set_w(0x00, a);
    // B0D3 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // B0D5 STA $50
    m.set_w(0x50, a);
    // B0D7 STA $51
    m.set_w(0x51, a);
    // B0D9 BEQ $B0E4
    if n & 0xFF == 0 { return ub0e4(m, left - 14, a, x, y, n | f & !NZ); }
    return ub0db(m, left - 13, a, x, y, n | f & !NZ);
}

/// Drop_SetUpItem@RandomlyCancel
pub(super) fn ub0db(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xB0DB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B0DB LDY $01
    let t = m.w(0x01);
    y = t; n = t;
    // B0DD LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // B0DF CMP $B03E,Y
    let t = m.p(y + 0x1303E); left -= (y + 0x3E >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B0E2 BCS $B0F5
    if c != 0 { return ub0f5(m, left - 14, a, x, y, n | c << 16 | f & V); }
    return ub0e4(m, left - 13, a, x, y, n | c << 16 | f & V);
}

/// Drop_SetUpItem@Commit
pub(super) fn ub0e4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xB0E4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B0E4 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // B0E6 STA $03A8,X
    m.set_w(x + 0x03A8, a);
    // B0E9 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // B0EB STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // B0ED CMP #$23
    let t = 0x23;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B0EF BNE $B0F4
    if n & 0xFF != 0 { return ub0f4(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // B0F1 JMP $B1F4
    return ub1f4(m, left - 21, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub0f4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB0F4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B0F4 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB0F4) }; return to(m, left - 6, a, x, y, f, t);
}

/// Drop_SetUpItem@FreeSlot
pub(super) fn ub0f5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xB0F5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B0F5 JMP $B15F
    return ub15f(m, left - 3, a, x, y, f);
}

/// Drop_UpdateItem
pub(super) fn ub0fc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xB0FC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B0FC LDA $15
    let t = m.w(0x15);
    a = t; n = t;
    // B0FE LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // B0FF BCC $B104
    if c == 0 { return ub104(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // B101 DEC $03A8,X
    let i = x + 0x03A8; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return ub104(m, left - 14, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub104(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0xB104); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B104 LDA $03A8,X
    let t = m.w(x + 0x03A8); left -= (x + 0xA8 >> 8) as i32;
    a = t; n = t;
    // B107 BEQ $B15F
    if n & 0xFF == 0 { return ub15f(m, left - 7, a, x, y, n | f & !NZ); }
    // B109 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // B10B CMP #$23
    let t = 0x23;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B10D BEQ $B115
    if n & 0xFF == 0 { return ub115(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // B10F JSR $E70E
    m.push(0xB1); m.push(0x11);
    return bank7::ue70e(m, left - 20, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub112(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xB112); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B112 JMP $B118
    return ub118(m, left - 3, a, x, y, f);
}

/// Drop_UpdateItem@AnimateFairy
pub(super) fn ub115(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB115); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B115 JSR $B21D
    m.push(0xB1); m.push(0x17);
    return ub21d(m, left - 6, a, x, y, f);
}

pub(super) fn ub118(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xB118); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B118 LDA $AC
    let t = m.w(0xAC);
    a = t; n = t;
    // B11A AND #$C0
    let t = 0xC0;
    a &= t; n = a;
    // B11C CMP #$40
    let t = 0x40;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B11E BEQ $B15E
    if n & 0xFF == 0 { return ub15e(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // B120 LDA #$04
    let t = 0x04;
    a = t; n = t;
    // B122 STA $0D
    m.set_w(0x0D, a);
    return ub124(m, left - 14, a, x, y, n | c << 16 | f & V);
}

/// Drop_UpdateItem@LoopItemTaker
pub(super) fn ub124(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 47 { return out(m, left, a, x, y, f, 0xB124); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B124 LDA $70
    let t = m.w(0x70);
    a = t; n = t;
    // B126 PHA
    m.push(a);
    // B127 LDA $84
    let t = m.w(0x84);
    a = t; n = t;
    // B129 PHA
    m.push(a);
    // B12A LDY $0D
    let t = m.w(0x0D);
    y = t; n = t;
    // B12C LDX $B0F7,Y
    let t = m.p(y + 0x130F7); left -= (y + 0xF7 >> 8) as i32;
    x = t; n = t;
    // B12F LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // B131 STA $70
    m.set_w(0x70, a);
    // B133 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // B135 STA $84
    m.set_w(0x84, a);
    // B137 CPX #$00
    let t = 0x00;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // B139 BEQ $B141
    if n & 0xFF == 0 { return ub141(m, left - 38, a, x, y, n | c << 16 | f & V); }
    // B13B LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // B13D BEQ $B14B
    if n & 0xFF == 0 { return ub14b(m, left - 44, a, x, y, n | c << 16 | f & V); }
    // B13F BMI $B14B
    if n & N != 0 { return ub14b(m, left - 46, a, x, y, n | c << 16 | f & V); }
    return ub141(m, left - 45, a, x, y, n | c << 16 | f & V);
}

/// Drop_UpdateItem@TryToTake
pub(super) fn ub141(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xB141); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B141 LDX $0340
    let t = m.w(0x340);
    x = t; n = t;
    // B144 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // B146 STA $04
    m.set_w(0x04, a);
    // B148 JSR $733F
    m.push(0xB1); m.push(0x4A);
    return to(m, left - 17, a, x, y, n | f & !NZ, 0x733F);
}

/// Drop_UpdateItem@SkipTaking
pub(super) fn ub14b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 34 { return out(m, left, a, x, y, f, 0xB14B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B14B PLA
    a = m.pull(); n = a;
    // B14C STA $84
    m.set_w(0x84, a);
    // B14E PLA
    a = m.pull(); n = a;
    // B14F STA $70
    m.set_w(0x70, a);
    // B151 LDX $0340
    let t = m.w(0x340);
    x = t; n = t;
    // B154 LDA $AC,X
    let t = m.w(x + 0xAC & 0xFF);
    a = t; n = t;
    // B156 CMP #$FF
    let t = 0xFF;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B158 BEQ $B15F
    if n & 0xFF == 0 { return ub15f(m, left - 27, a, x, y, n | c << 16 | f & V); }
    // B15A DEC $0D
    let i = 0x0D; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // B15C BNE $B124
    if n & 0xFF != 0 { return ub124(m, left - 34, a, x, y, n | c << 16 | f & V); }
    return ub15e(m, left - 33, a, x, y, n | c << 16 | f & V);
}

/// Drop_UpdateItem@Exit
pub(super) fn ub15e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB15E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B15E RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB15E) }; return to(m, left - 6, a, x, y, f, t);
}

/// Obj_DestroyMonster_Bank4
pub(super) fn ub15f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xB15F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B15F LDA #$00
    let t = 0x00;
    a = t; n = t;
    // B161 STA $034F,X
    m.set_w(x + 0x034F, a);
    // B164 JSR $EEE6
    m.push(0xB1); m.push(0x66);
    return bank7::ueee6(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn ub167(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0xB167); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B167 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // B169 STA $AC,X
    m.set_w(x + 0xAC & 0xFF, a);
    // B16B STA $04F0,X
    m.set_w(x + 0x04F0, a);
    // B16E LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // B170 STA $0492,X
    m.set_w(x + 0x0492, a);
    // B173 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // B175 STA $0405,X
    m.set_w(x + 0x0405, a);
    // B178 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 27, a, x, y, n | f & !NZ, 0xB178) }; return to(m, left - 33, a, x, y, n | f & !NZ, t);
}

/// Shooter_ShootIfWanted
pub(super) fn ub179(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB179); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B179 STA $00
    m.set_w(0x00, a);
    // B17B LDA $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    a = t; n = t;
    // B17E BEQ $B1BC
    if n & 0xFF == 0 { return ub1bc(m, left - 10, a, x, y, n | f & !NZ); }
    return ub180(m, left - 9, a, x, y, n | f & !NZ);
}

/// Shooter_ShootLimited
pub(super) fn ub180(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB180); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B180 JSR $FEBB
    m.push(0xB1); m.push(0x82);
    return bank7::ufebb(m, left - 6, a, x, y, f);
}

pub(super) fn ub183(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xB183); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B183 BEQ $B1BC
    if n & 0xFF == 0 { return ub1bc(m, left - 3, a, x, y, f); }
    // B185 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // B187 CMP #$53
    let t = 0x53;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B189 BCC $B195
    if c == 0 { return ub195(m, left - 10, a, x, y, n | c << 16 | f & V); }
    // B18B LDA $034C
    let t = m.w(0x34C);
    a = t; n = t;
    // B18E CMP #$04
    let t = 0x04;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B190 BCS $B1BC
    if c != 0 { return ub1bc(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // B192 INC $034C
    let i = 0x34C; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ub195(m, left - 23, a, x, y, n | c << 16 | f & V);
}

/// Shooter_Shoot
pub(super) fn ub195(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xB195); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B195 LDX $59
    let t = m.w(0x59);
    x = t; n = t;
    // B197 LDA $00
    let t = m.w(0x00);
    a = t; n = t;
    // B199 JSR $FEB3
    m.push(0xB1); m.push(0x9B);
    return bank7::ufeb3(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn ub19c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 56 { return out(m, left, a, x, y, f, 0xB19C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B19C LDY $59
    let t = m.w(0x59);
    y = t; n = t;
    // B19E LDX $0340
    let t = m.w(0x340);
    x = t; n = t;
    // B1A1 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // B1A3 STA $00AC,Y
    m.set_w(y + 0x00AC, a);
    // B1A6 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // B1A8 STA $0028,Y
    m.set_w(y + 0x0028, a);
    // B1AB LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // B1AD STA $0098,Y
    m.set_w(y + 0x0098, a);
    // B1B0 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // B1B2 STA $0070,Y
    m.set_w(y + 0x0070, a);
    // B1B5 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // B1B7 STA $0084,Y
    m.set_w(y + 0x0084, a);
    // B1BA SEC
    c = 1;
    // B1BB RTS
    let Some(t) = m.pull_return() else { return out(m, left - 50, a, x, y, n | c << 16 | f & V, 0xB1BB) }; return to(m, left - 56, a, x, y, n | c << 16 | f & V, t);
}

/// Shooter_ReturnDidNotShoot
pub(super) fn ub1bc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xB1BC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B1BC CLC
    c = 0;
    // B1BD RTS
    let Some(t) = m.pull_return() else { return out(m, left - 2, a, x, y, f & !C | c << 16, 0xB1BD) }; return to(m, left - 8, a, x, y, f & !C | c << 16, t);
}

/// Candle_UpdateRoomLight
pub(super) fn ub1be(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xB1BE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B1BE LDA $051F
    let t = m.w(0x51F);
    a = t; n = t;
    // B1C1 JSR $E5E2
    m.push(0xB1); m.push(0xC3);
    return bank7::ue5e2(m, left - 10, a, x, y, n | f & !NZ);
}

/// Candle_State0Begin
pub(super) fn ub1ca(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xB1CA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B1CA LDY $EB
    let t = m.w(0xEB);
    y = t; n = t;
    // B1CC JSR $B1EA
    m.push(0xB1); m.push(0xCE);
    return ub1ea(m, left - 9, a, x, y, n | f & !NZ);
}

pub(super) fn ub1cf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xB1CF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B1CF BEQ $B1DC
    if n & 0xFF == 0 { return ub1dc(m, left - 3, a, x, y, f); }
    // B1D1 LDA #$C0
    let t = 0xC0;
    a = t; n = t;
    // B1D3 STA $051C
    m.set_w(0x51C, a);
    // B1D6 INC $051E
    let i = 0x51E; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ub1d9(m, left - 14, a, x, y, n | f & !NZ);
}

/// Candle_IncState
pub(super) fn ub1d9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB1D9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B1D9 INC $051F
    let i = 0x51F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ub1dc(m, left - 6, a, x, y, n | f & !NZ);
}

/// Candle_State2Done
pub(super) fn ub1dc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB1DC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B1DC RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB1DC) }; return to(m, left - 6, a, x, y, f, t);
}

/// Candle_StopBrightening
pub(super) fn ub1dd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xB1DD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B1DD LDA #$00
    let t = 0x00;
    a = t; n = t;
    // B1DF STA $051E
    m.set_w(0x51E, a);
    // B1E2 BEQ $B1D9
    if n & 0xFF == 0 { return ub1d9(m, left - 9, a, x, y, n | f & !NZ); }
    return ub1e4(m, left - 8, a, x, y, n | f & !NZ);
}

/// Candle_State1Brightening
pub(super) fn ub1e4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB1E4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B1E4 JSR $74B7
    m.push(0xB1); m.push(0xE6);
    return to(m, left - 6, a, x, y, f, 0x74B7);
}

pub(super) fn ub1e7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0xB1E7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B1E7 BEQ $B1DD
    if n & 0xFF == 0 { return ub1dd(m, left - 3, a, x, y, f); }
    // B1E9 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 2, a, x, y, f, 0xB1E9) }; return to(m, left - 8, a, x, y, f, t);
}

/// Room_IsDark_Bank4
pub(super) fn ub1ea(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xB1EA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B1EA LDA $10
    let t = m.w(0x10);
    a = t; n = t;
    // B1EC BEQ $B1F3
    if n & 0xFF == 0 { return ub1f3(m, left - 6, a, x, y, n | f & !NZ); }
    // B1EE LDA $6A7E,Y
    let t = m.s(y + 0x0A7E); left -= (y + 0x7E >> 8) as i32;
    a = t; n = t;
    // B1F1 AND #$80
    let t = 0x80;
    a &= t; n = a;
    return ub1f3(m, left - 11, a, x, y, n | f & !NZ);
}

pub(super) fn ub1f3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB1F3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B1F3 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB1F3) }; return to(m, left - 6, a, x, y, f, t);
}

/// Fairy_Init
pub(super) fn ub1f4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xB1F4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B1F4 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // B1F6 STA $0602
    m.set_w(0x602, a);
    // B1F9 JSR $B20B
    m.push(0xB1); m.push(0xFB);
    return ub20b(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn ub1fc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0xB1FC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B1FC LDA #$08
    let t = 0x08;
    a = t; n = t;
    // B1FE STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    // B200 LDA #$7F
    let t = 0x7F;
    a = t; n = t;
    // B202 STA $041F,X
    m.set_w(x + 0x041F, a);
    // B205 LDA #$A0
    let t = 0xA0;
    a = t; n = t;
    // B207 STA $04D1
    m.set_w(0x4D1, a);
    // B20A RTS
    let Some(t) = m.pull_return() else { return out(m, left - 19, a, x, y, n | f & !NZ, 0xB20A) }; return to(m, left - 25, a, x, y, n | f & !NZ, t);
}

/// Flyer_ResetState
pub(super) fn ub20b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0xB20B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B20B LDA #$00
    let t = 0x00;
    a = t; n = t;
    // B20D STA $0412,X
    m.set_w(x + 0x0412, a);
    // B210 STA $042C,X
    m.set_w(x + 0x042C, a);
    // B213 STA $0437,X
    m.set_w(x + 0x0437, a);
    // B216 STA $0444,X
    m.set_w(x + 0x0444, a);
    // B219 STA $04F0,X
    m.set_w(x + 0x04F0, a);
    // B21C RTS
    let Some(t) = m.pull_return() else { return out(m, left - 27, a, x, y, n | f & !NZ, 0xB21C) }; return to(m, left - 33, a, x, y, n | f & !NZ, t);
}

/// Fairy_Update
pub(super) fn ub21d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB21D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B21D JSR $B235
    m.push(0xB2); m.push(0x1F);
    return ub235(m, left - 6, a, x, y, f);
}

pub(super) fn ub220(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB220); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B220 JSR $B288
    m.push(0xB2); m.push(0x22);
    return ub288(m, left - 6, a, x, y, f);
}

/// Fairy_Draw
pub(super) fn ub223(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB223); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B223 JSR $FA93
    m.push(0xB2); m.push(0x25);
    return bank7::ufa93(m, left - 6, a, x, y, f);
}

pub(super) fn ub226(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB226); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B226 JSR $7986
    m.push(0xB2); m.push(0x28);
    return to(m, left - 6, a, x, y, f, 0x7986);
}

pub(super) fn ub229(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xB229); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B229 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // B22A AND $15
    let t = m.w(0x15);
    a &= t; n = a;
    // B22C LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // B22D LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // B22E STA $0C
    m.set_w(0x0C, a);
    // B230 LDY #$14
    let t = 0x14;
    y = t; n = t;
    // B232 JMP $7915
    return to(m, left - 17, a, x, y, n | c << 16 | f & V, 0x7915);
}

/// Fairy_ControlFlight
pub(super) fn ub235(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB235); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B235 LDA $0444,X
    let t = m.w(x + 0x0444); left -= (x + 0x44 >> 8) as i32;
    a = t; n = t;
    // B238 JSR $E5E2
    m.push(0xB2); m.push(0x3A);
    return bank7::ue5e2(m, left - 10, a, x, y, n | f & !NZ);
}

/// Fairy_DecideFlightState
pub(super) fn ub243(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0xB243); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B243 LDA #$03
    let t = 0x03;
    a = t; n = t;
    // B245 STA $0444,X
    m.set_w(x + 0x0444, a);
    // B248 LDA #$06
    let t = 0x06;
    a = t; n = t;
    // B24A STA $042C,X
    m.set_w(x + 0x042C, a);
    return ub24d(m, left - 14, a, x, y, n | f & !NZ);
}

/// Fairy_DoNothingInFlightState2
pub(super) fn ub24d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB24D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B24D RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB24D) }; return to(m, left - 6, a, x, y, f, t);
}

/// Flyer_State5Delay
pub(super) fn ub256(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xB256); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B256 LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // B258 BNE $B25F
    if n & 0xFF != 0 { return ub25f(m, left - 7, a, x, y, n | f & !NZ); }
    // B25A LDA #$00
    let t = 0x00;
    a = t; n = t;
    // B25C STA $0444,X
    m.set_w(x + 0x0444, a);
    return ub25f(m, left - 13, a, x, y, n | f & !NZ);
}

pub(super) fn ub25f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB25F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B25F RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB25F) }; return to(m, left - 6, a, x, y, f, t);
}

/// Flyer_State4SlowDown
pub(super) fn ub260(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xB260); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B260 DEC $041F,X
    let i = x + 0x041F; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // B263 JMP $B269
    return ub269(m, left - 10, a, x, y, n | f & !NZ);
}

/// Flyer_State0SpeedUp
pub(super) fn ub266(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xB266); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B266 INC $041F,X
    let i = x + 0x041F; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ub269(m, left - 7, a, x, y, n | f & !NZ);
}

pub(super) fn ub269(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xB269); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B269 LDA $041F,X
    let t = m.w(x + 0x041F); left -= (x + 0x1F >> 8) as i32;
    a = t; n = t;
    // B26C AND #$E0
    let t = 0xE0;
    a &= t; n = a;
    // B26E BNE $B27E
    if n & 0xFF != 0 { return ub27e(m, left - 9, a, x, y, n | f & !NZ); }
    // B270 LDA $18,X
    let t = m.w(x + 0x18 & 0xFF);
    a = t; n = t;
    // B272 AND #$3F
    let t = 0x3F;
    a &= t; n = a;
    // B274 ORA #$40
    let t = 0x40;
    a |= t; n = a;
    // B276 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    // B278 LDA #$05
    let t = 0x05;
    a = t; n = t;
    return ub27a(m, left - 22, a, x, y, n | f & !NZ);
}

/// Flyer_SetFlyingState
pub(super) fn ub27a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xB27A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B27A STA $0444,X
    m.set_w(x + 0x0444, a);
    return ub27d(m, left - 5, a, x, y, f);
}

pub(super) fn ub27d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB27D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B27D RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB27D) }; return to(m, left - 6, a, x, y, f, t);
}

/// Flyer_CompareMaxSpeed
pub(super) fn ub27e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB27E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B27E CMP $04D1
    let t = m.w(0x4D1);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B281 BCC $B27D
    if c == 0 { return ub27d(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // B283 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // B285 JMP $B27A
    return ub27a(m, left - 11, a, x, y, n | c << 16 | f & V);
}

/// Flyer_Move
pub(super) fn ub288(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 48 { return out(m, left, a, x, y, f, 0xB288); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B288 LDA $041F,X
    let t = m.w(x + 0x041F); left -= (x + 0x1F >> 8) as i32;
    a = t; n = t;
    // B28B AND #$E0
    let t = 0xE0;
    a &= t; n = a;
    // B28D CLC
    c = 0;
    // B28E ADC $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B291 STA $0412,X
    m.set_w(x + 0x0412, a);
    // B294 BCC $B2CC
    if c == 0 { return ub2cc(m, left - 20, a, x, y, n | c << 16 | v); }
    // B296 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // B298 STA $02
    m.set_w(0x02, a);
    // B29A LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // B29C BIT $02
    let t = m.w(0x02);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // B29E BEQ $B2A5
    if n & 0xFF == 0 { return ub2a5(m, left - 34, a, x, y, n | c << 16 | v); }
    // B2A0 INC $70,X
    let i = x + 0x70 & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // B2A2 INC $046B,X
    let i = x + 0x046B; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ub2a5(m, left - 46, a, x, y, n | c << 16 | v);
}

/// Flyer_Move@Left
pub(super) fn ub2a5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xB2A5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B2A5 ASL $02
    let i = 0x02; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    // B2A7 BIT $02
    let t = m.w(0x02);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // B2A9 BEQ $B2B0
    if n & 0xFF == 0 { return ub2b0(m, left - 11, a, x, y, n | c << 16 | v); }
    // B2AB DEC $70,X
    let i = x + 0x70 & 0xFF; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // B2AD DEC $046B,X
    let i = x + 0x046B; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return ub2b0(m, left - 23, a, x, y, n | c << 16 | v);
}

/// Flyer_Move@Down
pub(super) fn ub2b0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xB2B0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B2B0 ASL $02
    let i = 0x02; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    // B2B2 BIT $02
    let t = m.w(0x02);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // B2B4 BEQ $B2BB
    if n & 0xFF == 0 { return ub2bb(m, left - 11, a, x, y, n | c << 16 | v); }
    // B2B6 INC $84,X
    let i = x + 0x84 & 0xFF; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // B2B8 INC $0478,X
    let i = x + 0x0478; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ub2bb(m, left - 23, a, x, y, n | c << 16 | v);
}

/// Flyer_Move@Up
pub(super) fn ub2bb(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 23 { return out(m, left, a, x, y, f, 0xB2BB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B2BB ASL $02
    let i = 0x02; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    // B2BD BIT $02
    let t = m.w(0x02);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // B2BF BEQ $B2C6
    if n & 0xFF == 0 { return ub2c6(m, left - 11, a, x, y, n | c << 16 | v); }
    // B2C1 DEC $84,X
    let i = x + 0x84 & 0xFF; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // B2C3 DEC $0478,X
    let i = x + 0x0478; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return ub2c6(m, left - 23, a, x, y, n | c << 16 | v);
}

/// Flyer_Move@CountPixelAndBound
pub(super) fn ub2c6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xB2C6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B2C6 INC $0437,X
    let i = x + 0x0437; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // B2C9 JSR $B2CD
    m.push(0xB2); m.push(0xCB);
    return ub2cd(m, left - 13, a, x, y, n | f & !NZ);
}

/// Flyer_Move@Exit
pub(super) fn ub2cc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB2CC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B2CC RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB2CC) }; return to(m, left - 6, a, x, y, f, t);
}

/// Flyer_BoundByRoom
pub(super) fn ub2cd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0xB2CD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B2CD LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // B2CF STA $0F
    m.set_w(0x0F, a);
    // B2D1 JSR $6F29
    m.push(0xB2); m.push(0xD3);
    return to(m, left - 13, a, x, y, n | f & !NZ, 0x6F29);
}

pub(super) fn ub2d4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xB2D4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B2D4 LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // B2D7 CMP #$20
    let t = 0x20;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B2D9 BEQ $B2DE
    if n & 0xFF == 0 { return ub2de(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // B2DB JSR $6F73
    m.push(0xB2); m.push(0xDD);
    return to(m, left - 14, a, x, y, n | c << 16 | f & V, 0x6F73);
}

pub(super) fn ub2de(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB2DE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B2DE LDA $0F
    let t = m.w(0x0F);
    a = t; n = t;
    // B2E0 BNE $B2F8
    if n & 0xFF != 0 { return ub2f8(m, left - 6, a, x, y, n | f & !NZ); }
    return ub2e2(m, left - 5, a, x, y, n | f & !NZ);
}

/// Dir_ReverseObjDir8
pub(super) fn ub2e2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB2E2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B2E2 JSR $B39F
    m.push(0xB2); m.push(0xE4);
    return ub39f(m, left - 6, a, x, y, f);
}

pub(super) fn ub2e5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0xB2E5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B2E5 TYA
    a = y; n = a;
    // B2E6 CLC
    c = 0;
    // B2E7 ADC #$04
    let t = 0x04;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B2E9 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // B2EB TAY
    y = a; n = y;
    // B2EC LDA $034F,X
    let t = m.w(x + 0x034F); left -= (x + 0x4F >> 8) as i32;
    a = t; n = t;
    // B2EF CMP #$41
    let t = 0x41;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B2F1 BEQ $B2F9
    if n & 0xFF == 0 { return ub2f9(m, left - 19, a, x, y, n | c << 16 | v); }
    // B2F3 LDA $B24E,Y
    let t = m.p(y + 0x1324E); left -= (y + 0x4E >> 8) as i32;
    a = t; n = t;
    // B2F6 STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    return ub2f8(m, left - 26, a, x, y, n | c << 16 | v);
}

/// Flyer_BoundByRoom_Return
pub(super) fn ub2f8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB2F8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B2F8 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB2F8) }; return to(m, left - 6, a, x, y, f, t);
}

/// Moldorm_DeferBounce
pub(super) fn ub2f9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xB2F9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B2F9 CPX #$05
    let t = 0x05;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // B2FB BEQ $B301
    if n & 0xFF == 0 { return ub301(m, left - 6, a, x, y, n | c << 16 | f & V); }
    // B2FD CPX #$0A
    let t = 0x0A;
    c = u32::from(x >= t); n = x.wrapping_sub(t) & 0xFF;
    // B2FF BNE $B307
    if n & 0xFF != 0 { return ub307(m, left - 9, a, x, y, n | c << 16 | f & V); }
    return ub301(m, left - 8, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub301(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xB301); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B301 LDA $B24E,Y
    let t = m.p(y + 0x1324E); left -= (y + 0x4E >> 8) as i32;
    a = t; n = t;
    // B304 STA $03BC,X
    m.set_w(x + 0x03BC, a);
    return ub307(m, left - 9, a, x, y, n | f & !NZ);
}

/// Moldorm_DeferBounce_Return
pub(super) fn ub307(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB307); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B307 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB307) }; return to(m, left - 6, a, x, y, f, t);
}

/// Flyer_State2Chase
pub(super) fn ub308(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0xB308); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B308 LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // B30A BNE $B307
    if n & 0xFF != 0 { return ub307(m, left - 7, a, x, y, n | f & !NZ); }
    // B30C DEC $042C,X
    let i = x + 0x042C; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // B30F BNE $B316
    if n & 0xFF != 0 { return ub316(m, left - 16, a, x, y, n | f & !NZ); }
    return ub311(m, left - 15, a, x, y, n | f & !NZ);
}

/// Flyer_GoToState1Decide
pub(super) fn ub311(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0xB311); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B311 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // B313 JMP $B27A
    return ub27a(m, left - 5, a, x, y, n | f & !NZ);
}

/// Flyer_State2Chase_DelayAndTurn
pub(super) fn ub316(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB316); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B316 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // B318 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    return ub31a(m, left - 6, a, x, y, n | f & !NZ);
}

/// Dir_TurnObjTowardTarget8
pub(super) fn ub31a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0xB31A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B31A LDY #$00
    let t = 0x00;
    y = t; n = t;
    // B31C STY $00
    m.set_w(0x00, y);
    // B31E INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // B31F LDA $61
    let t = m.w(0x61);
    a = t; n = t;
    // B321 CMP $70,X
    let t = m.w(x + 0x70 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B323 BEQ $B32A
    if n & 0xFF == 0 { return ub32a(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // B325 BCS $B328
    if c != 0 { return ub328(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // B327 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return ub328(m, left - 20, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub328(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0xB328); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B328 STY $00
    m.set_w(0x00, y);
    return ub32a(m, left - 3, a, x, y, f);
}

/// Dir_TurnObjTowardTarget8@CalcVertical
pub(super) fn ub32a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0xB32A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B32A LDY #$01
    let t = 0x01;
    y = t; n = t;
    // B32C LDA $62
    let t = m.w(0x62);
    a = t; n = t;
    // B32E CMP $84,X
    let t = m.w(x + 0x84 & 0xFF);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B330 BEQ $B33C
    if n & 0xFF == 0 { return ub33c(m, left - 12, a, x, y, n | c << 16 | f & V); }
    // B332 BCS $B335
    if c != 0 { return ub335(m, left - 14, a, x, y, n | c << 16 | f & V); }
    // B334 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return ub335(m, left - 15, a, x, y, n | c << 16 | f & V);
}

pub(super) fn ub335(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0xB335); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B335 TYA
    a = y; n = a;
    // B336 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // B337 ASL A
    let t = a; c = t >> 7; let t = t << 1 & 0xFF; a = t; n = t;
    // B338 ORA $00
    let t = m.w(0x00);
    a |= t; n = a;
    // B33A STA $00
    m.set_w(0x00, a);
    return ub33c(m, left - 12, a, x, y, n | c << 16 | f & V);
}

/// Dir_TurnObjTowardTarget8@SkipVertical
pub(super) fn ub33c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB33C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B33C JSR $B39F
    m.push(0xB3); m.push(0x3E);
    return ub39f(m, left - 6, a, x, y, f);
}

pub(super) fn ub33f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0xB33F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B33F LDA #$03
    let t = 0x03;
    a = t; n = t;
    // B341 STA $01
    m.set_w(0x01, a);
    // B343 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return ub344(m, left - 7, a, x, y, n | f & !NZ);
}

/// Dir_TurnObjTowardTarget8@CheckNearTarget
pub(super) fn ub344(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 32 { return out(m, left, a, x, y, f, 0xB344); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B344 TYA
    a = y; n = a;
    // B345 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // B347 TAY
    y = a; n = y;
    // B348 LDA $B24E,Y
    let t = m.p(y + 0x1324E); left -= (y + 0x4E >> 8) as i32;
    a = t; n = t;
    // B34B CMP $00
    let t = m.w(0x00);
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B34D BEQ $B36F
    if n & 0xFF == 0 { return ub36f(m, left - 16, a, x, y, n | c << 16 | f & V); }
    // B34F DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // B350 DEC $01
    let i = 0x01; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // B352 BNE $B344
    if n & 0xFF != 0 { return ub344(m, left - 25, a, x, y, n | c << 16 | f & V); }
    // B354 LDA #$03
    let t = 0x03;
    a = t; n = t;
    // B356 STA $01
    m.set_w(0x01, a);
    // B358 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return ub359(m, left - 31, a, x, y, n | c << 16 | f & V);
}

/// Dir_TurnObjTowardTarget8_ScanCandidates
pub(super) fn ub359(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xB359); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B359 TYA
    a = y; n = a;
    // B35A AND #$07
    let t = 0x07;
    a &= t; n = a;
    // B35C TAY
    y = a; n = y;
    // B35D LDA $B24E,Y
    let t = m.p(y + 0x1324E); left -= (y + 0x4E >> 8) as i32;
    a = t; n = t;
    // B360 BIT $00
    let t = m.w(0x00);
    n = a & t | (t & 0x80) << 1; v = (t & 0x40) << 11;
    // B362 BNE $B370
    if n & 0xFF != 0 { return ub370(m, left - 16, a, x, y, n | c << 16 | v); }
    return ub364(m, left - 15, a, x, y, n | c << 16 | v);
}

/// Dir_TurnObjTowardTarget8_NextCandidate
pub(super) fn ub364(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB364); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B364 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // B365 DEC $01
    let i = 0x01; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // B367 BNE $B359
    if n & 0xFF != 0 { return ub359(m, left - 10, a, x, y, n | f & !NZ); }
    // B369 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    return ub36a(m, left - 11, a, x, y, n | f & !NZ);
}

/// Dir_SetObjDir8FromIndex
pub(super) fn ub36a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xB36A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B36A LDA $B24E,Y
    let t = m.p(y + 0x1324E); left -= (y + 0x4E >> 8) as i32;
    a = t; n = t;
    // B36D STA $98,X
    m.set_w(x + 0x98 & 0xFF, a);
    return ub36f(m, left - 8, a, x, y, n | f & !NZ);
}

/// Dir_TurnObjTowardTarget8_Return
pub(super) fn ub36f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB36F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B36F RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB36F) }; return to(m, left - 6, a, x, y, f, t);
}

/// Dir_TurnObjTowardTarget8_TestCandidate
pub(super) fn ub370(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xB370); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B370 ORA $00
    let t = m.w(0x00);
    a |= t; n = a;
    // B372 CMP #$07
    let t = 0x07;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B374 BCS $B364
    if c != 0 { return ub364(m, left - 8, a, x, y, n | c << 16 | f & V); }
    // B376 BCC $B36A
    if c == 0 { return ub36a(m, left - 10, a, x, y, n | c << 16 | f & V); }
    return ub378(m, left - 9, a, x, y, n | c << 16 | f & V);
}

/// Flyer_State3Wander
pub(super) fn ub378(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xB378); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B378 LDA $28,X
    let t = m.w(x + 0x28 & 0xFF);
    a = t; n = t;
    // B37A BNE $B3AC
    if n & 0xFF != 0 { return ub3ac(m, left - 7, a, x, y, n | f & !NZ); }
    // B37C DEC $042C,X
    let i = x + 0x042C; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // B37F BNE $B384
    if n & 0xFF != 0 { return ub384(m, left - 16, a, x, y, n | f & !NZ); }
    // B381 JMP $B311
    return ub311(m, left - 18, a, x, y, n | f & !NZ);
}

pub(super) fn ub384(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB384); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B384 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // B386 STA $28,X
    m.set_w(x + 0x28 & 0xFF, a);
    return ub388(m, left - 6, a, x, y, n | f & !NZ);
}

/// Dir_TurnObjRandomly8
pub(super) fn ub388(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB388); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B388 JSR $B39F
    m.push(0xB3); m.push(0x8A);
    return ub39f(m, left - 6, a, x, y, f);
}

pub(super) fn ub38b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0xB38B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B38B LDA $19,X
    let t = m.w(x + 0x19 & 0xFF);
    a = t; n = t;
    // B38D CMP #$A0
    let t = 0xA0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B38F BCS $B398
    if c != 0 { return ub398(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // B391 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // B392 CMP #$50
    let t = 0x50;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B394 BCS $B398
    if c != 0 { return ub398(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // B396 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // B397 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    return ub398(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Dir_TurnObjRandomly8@SetDir
pub(super) fn ub398(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0xB398); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B398 TYA
    a = y; n = a;
    // B399 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // B39B TAY
    y = a; n = y;
    // B39C JMP $B36A
    return ub36a(m, left - 9, a, x, y, n | f & !NZ);
}

/// Dir_GetObjDir8Index
pub(super) fn ub39f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0xB39F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B39F LDY #$07
    let t = 0x07;
    y = t; n = t;
    return ub3a1(m, left - 2, a, x, y, n | f & !NZ);
}

pub(super) fn ub3a1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0xB3A1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B3A1 LDA $98,X
    let t = m.w(x + 0x98 & 0xFF);
    a = t; n = t;
    // B3A3 CMP $B24E,Y
    let t = m.p(y + 0x1324E); left -= (y + 0x4E >> 8) as i32;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B3A6 BEQ $B3AC
    if n & 0xFF == 0 { return ub3ac(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // B3A8 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // B3A9 BPL $B3A1
    if n & N == 0 { return ub3a1(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // B3AB INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    return ub3ac(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Dir_GetObjDir8Index_Return
pub(super) fn ub3ac(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0xB3AC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B3AC RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0xB3AC) }; return to(m, left - 6, a, x, y, f, t);
}

/// Obj_MoveAlongOrbit
pub(super) fn ub3bd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 37 { return out(m, left, a, x, y, f, 0xB3BD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B3BD STA $06
    m.set_w(0x06, a);
    // B3BF STY $05
    m.set_w(0x05, y);
    // B3C1 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // B3C4 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // B3C6 TAY
    y = a; n = y;
    // B3C7 LDA $B3AD,Y
    let t = m.p(y + 0x133AD); left -= (y + 0xAD >> 8) as i32;
    a = t; n = t;
    // B3CA STA $00
    m.set_w(0x00, a);
    // B3CC LDA $03BC,X
    let t = m.w(x + 0x03BC); left -= (x + 0xBC >> 8) as i32;
    a = t; n = t;
    // B3CF LDY $05
    let t = m.w(0x05);
    y = t; n = t;
    // B3D1 JSR $B43A
    m.push(0xB3); m.push(0xD3);
    return ub43a(m, left - 34, a, x, y, n | f & !NZ);
}

pub(super) fn ub3d4(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 36 { return out(m, left, a, x, y, f, 0xB3D4); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B3D4 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // B3D7 AND #$18
    let t = 0x18;
    a &= t; n = a;
    // B3D9 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B3DB BCC $B3ED
    if c == 0 { return ub3ed(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // B3DD LDA $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    a = t; n = t;
    // B3E0 SEC
    c = 1;
    // B3E1 SBC $02
    let t = m.w(0x02);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B3E3 STA $0412,X
    m.set_w(x + 0x0412, a);
    // B3E6 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // B3E8 SBC $03
    let t = m.w(0x03);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B3EA JMP $B3FA
    return ub3fa(m, left - 34, a, x, y, n | c << 16 | v);
}

/// Obj_MoveAlongOrbit@AddToX
pub(super) fn ub3ed(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 22 { return out(m, left, a, x, y, f, 0xB3ED); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B3ED LDA $0412,X
    let t = m.w(x + 0x0412); left -= (x + 0x12 >> 8) as i32;
    a = t; n = t;
    // B3F0 CLC
    c = 0;
    // B3F1 ADC $02
    let t = m.w(0x02);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B3F3 STA $0412,X
    m.set_w(x + 0x0412, a);
    // B3F6 LDA $70,X
    let t = m.w(x + 0x70 & 0xFF);
    a = t; n = t;
    // B3F8 ADC $03
    let t = m.w(0x03);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return ub3fa(m, left - 21, a, x, y, n | c << 16 | v);
}

/// Obj_MoveAlongOrbit@SetXRotateY
pub(super) fn ub3fa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 39 { return out(m, left, a, x, y, f, 0xB3FA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B3FA STA $70,X
    m.set_w(x + 0x70 & 0xFF, a);
    // B3FC LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // B3FF CLC
    c = 0;
    // B400 ADC #$08
    let t = 0x08;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B402 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // B404 TAY
    y = a; n = y;
    // B405 LDA $B3AD,Y
    let t = m.p(y + 0x133AD); left -= (y + 0xAD >> 8) as i32;
    a = t; n = t;
    // B408 STA $00
    m.set_w(0x00, a);
    // B40A LDA $03BC,X
    let t = m.w(x + 0x03BC); left -= (x + 0xBC >> 8) as i32;
    a = t; n = t;
    // B40D LDY $06
    let t = m.w(0x06);
    y = t; n = t;
    // B40F JSR $B43A
    m.push(0xB4); m.push(0x11);
    return ub43a(m, left - 36, a, x, y, n | c << 16 | v);
}

pub(super) fn ub412(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 43 { return out(m, left, a, x, y, f, 0xB412); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B412 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // B415 SEC
    c = 1;
    // B416 SBC #$08
    let t = 0x08;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B418 AND #$18
    let t = 0x18;
    a &= t; n = a;
    // B41A CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // B41C BCC $B42C
    if c == 0 { return ub42c(m, left - 15, a, x, y, n | c << 16 | v); }
    // B41E LDA $041F,X
    let t = m.w(x + 0x041F); left -= (x + 0x1F >> 8) as i32;
    a = t; n = t;
    // B421 SEC
    c = 1;
    // B422 SBC $02
    let t = m.w(0x02);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B424 STA $041F,X
    m.set_w(x + 0x041F, a);
    // B427 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // B429 SBC $03
    let t = m.w(0x03);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B42B RTS
    let Some(t) = m.pull_return() else { return out(m, left - 35, a, x, y, n | c << 16 | v, 0xB42B) }; return to(m, left - 41, a, x, y, n | c << 16 | v, t);
}

/// Obj_MoveAlongOrbit@AddToY
pub(super) fn ub42c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0xB42C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B42C LDA $041F,X
    let t = m.w(x + 0x041F); left -= (x + 0x1F >> 8) as i32;
    a = t; n = t;
    // B42F CLC
    c = 0;
    // B430 ADC $02
    let t = m.w(0x02);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B432 STA $041F,X
    m.set_w(x + 0x041F, a);
    // B435 LDA $84,X
    let t = m.w(x + 0x84 & 0xFF);
    a = t; n = t;
    // B437 ADC $03
    let t = m.w(0x03);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B439 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 21, a, x, y, n | c << 16 | v, 0xB439) }; return to(m, left - 27, a, x, y, n | c << 16 | v, t);
}

/// Math_ShiftMultiply
pub(super) fn ub43a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0xB43A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B43A STA $01
    m.set_w(0x01, a);
    // B43C LDA #$00
    let t = 0x00;
    a = t; n = t;
    // B43E STA $02
    m.set_w(0x02, a);
    // B440 STA $03
    m.set_w(0x03, a);
    return ub442(m, left - 11, a, x, y, n | f & !NZ);
}

/// Math_ShiftMultiply@Loop
pub(super) fn ub442(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 35 { return out(m, left, a, x, y, f, 0xB442); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B442 ASL $02
    let i = 0x02; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    // B444 ROL $03
    let i = 0x03; let t = m.w(i); let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; m.set_w(i, t); n = t;
    // B446 ASL $00
    let i = 0x00; let t = m.w(i); c = t >> 7; let t = t << 1 & 0xFF; m.set_w(i, t); n = t;
    // B448 BCC $B455
    if c == 0 { return ub455(m, left - 18, a, x, y, n | c << 16 | f & V); }
    // B44A LDA $02
    let t = m.w(0x02);
    a = t; n = t;
    // B44C CLC
    c = 0;
    // B44D ADC $01
    let t = m.w(0x01);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B44F STA $02
    m.set_w(0x02, a);
    // B451 BCC $B455
    if c == 0 { return ub455(m, left - 31, a, x, y, n | c << 16 | v); }
    // B453 INC $03
    let i = 0x03; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    return ub455(m, left - 35, a, x, y, n | c << 16 | v);
}

/// Math_ShiftMultiply@Next
pub(super) fn ub455(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0xB455); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B455 DEY
    y = y.wrapping_sub(1) & 0xFF; n = y;
    // B456 BNE $B442
    if n & 0xFF != 0 { return ub442(m, left - 5, a, x, y, n | f & !NZ); }
    // B458 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, n | f & !NZ, 0xB458) }; return to(m, left - 10, a, x, y, n | f & !NZ, t);
}

/// Obj_DecreaseOrbitAngle
pub(super) fn ub459(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 39 { return out(m, left, a, x, y, f, 0xB459); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // B459 STA $0A
    m.set_w(0x0A, a);
    // B45B LDA $0380,X
    let t = m.w(x + 0x0380); left -= (x + 0x80 >> 8) as i32;
    a = t; n = t;
    // B45E SEC
    c = 1;
    // B45F SBC $0A
    let t = m.w(0x0A);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B461 STA $0380,X
    m.set_w(x + 0x0380, a);
    // B464 LDA $0394,X
    let t = m.w(x + 0x0394); left -= (x + 0x94 >> 8) as i32;
    a = t; n = t;
    // B467 SBC $0B
    let t = m.w(0x0B);
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // B469 AND #$1F
    let t = 0x1F;
    a &= t; n = a;
    // B46B STA $0394,X
    m.set_w(x + 0x0394, a);
    // B46E RTS
    let Some(t) = m.pull_return() else { return out(m, left - 31, a, x, y, n | c << 16 | v, 0xB46E) }; return to(m, left - 37, a, x, y, n | c << 16 | v, t);
}
