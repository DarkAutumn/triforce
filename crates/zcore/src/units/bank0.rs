// Written by `cargo run -p units -- write` from the ROM and zelda-asm's labels; never edited. See `zcore::units`.
use super::*;

/// Audio_Drive
pub(super) fn u9825(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x9825); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9825 LDA $E0
    let t = m.w(0xE0);
    a = t; n = t;
    // 9827 BEQ $9835
    if n & 0xFF == 0 { return u9835(m, left - 6, a, x, y, n | f & !NZ); }
    // 9829 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 982B STA $4015
    left = m.chip_write(left - 10, 0x4015, a);
    return u982e(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u982e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x982E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 982E LDA #$0F
    let t = 0x0F;
    a = t; n = t;
    // 9830 STA $4015
    left = m.chip_write(left - 5, 0x4015, a);
    return u9833(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9833(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x9833); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9833 BNE $9846
    if n & 0xFF != 0 { return u9846(m, left - 3, a, x, y, f); }
    return u9835(m, left - 2, a, x, y, f);
}

/// Audio_Drive@Play
pub(super) fn u9835(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9835); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9835 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    // 9837 STA $4017
    left = m.chip_write(left - 5, 0x4017, a);
    return u983a(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u983a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x983A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 983A JSR $9AD5
    m.push(0x98); m.push(0x3C);
    return u9ad5(m, left - 6, a, x, y, f);
}

pub(super) fn u983d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x983D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 983D JSR $99A0
    m.push(0x98); m.push(0x3F);
    return u99a0(m, left - 6, a, x, y, f);
}

pub(super) fn u9840(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9840); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9840 JSR $9B85
    m.push(0x98); m.push(0x42);
    return u9b85(m, left - 6, a, x, y, f);
}

pub(super) fn u9843(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9843); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9843 JSR $9C6B
    m.push(0x98); m.push(0x45);
    return u9c6b(m, left - 6, a, x, y, f);
}

/// Audio_Drive@Paused
pub(super) fn u9846(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9846); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9846 JSR $98CC
    m.push(0x98); m.push(0x48);
    return u98cc(m, left - 6, a, x, y, f);
}

pub(super) fn u9849(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x9849); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9849 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 984B STA $0604
    m.set_w(0x604, a);
    // 984E STA $0603
    m.set_w(0x603, a);
    // 9851 STA $0602
    m.set_w(0x602, a);
    // 9854 STA $0601
    m.set_w(0x601, a);
    // 9857 STA $0600
    m.set_w(0x600, a);
    // 985A RTS
    let Some(t) = m.pull_return() else { return out(m, left - 22, a, x, y, n | f & !NZ, 0x985A) }; return to(m, left - 28, a, x, y, n | f & !NZ, t);
}

/// Audio_DriveTune0_SilenceSong
pub(super) fn u98c9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x98C9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98C9 JMP $9D46
    return u9d46(m, left - 3, a, x, y, f);
}

/// Audio_DriveTune0
pub(super) fn u98cc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x98CC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98CC LDA $0604
    let t = m.w(0x604);
    a = t; n = t;
    // 98CF BMI $98C9
    if n & N != 0 { return u98c9(m, left - 7, a, x, y, n | f & !NZ); }
    // 98D1 BEQ $98DC
    if n & 0xFF == 0 { return u98dc(m, left - 9, a, x, y, n | f & !NZ); }
    // 98D3 CMP #$40
    let t = 0x40;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 98D5 BNE $98E2
    if n & 0xFF != 0 { return u98e2(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 98D7 LDX $0605
    let t = m.w(0x605);
    x = t; n = t;
    // 98DA BEQ $98E2
    if n & 0xFF == 0 { return u98e2(m, left - 19, a, x, y, n | c << 16 | f & V); }
    return u98dc(m, left - 18, a, x, y, n | c << 16 | f & V);
}

/// Audio_DriveTune0@CheckCurrentTune
pub(super) fn u98dc(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x98DC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98DC LDA $0605
    let t = m.w(0x605);
    a = t; n = t;
    // 98DF BNE $98F1
    if n & 0xFF != 0 { return u98f1(m, left - 7, a, x, y, n | f & !NZ); }
    // 98E1 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 6, a, x, y, n | f & !NZ, 0x98E1) }; return to(m, left - 12, a, x, y, n | f & !NZ, t);
}

/// Audio_DriveTune0@ChangeTune
pub(super) fn u98e2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x98E2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98E2 STA $0605
    m.set_w(0x605, a);
    // 98E5 LDY #$00
    let t = 0x00;
    y = t; n = t;
    return u98e7(m, left - 6, a, x, y, n | f & !NZ);
}

pub(super) fn u98e7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x98E7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98E7 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 98E8 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 98E9 BCC $98E7
    if c == 0 { return u98e7(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // 98EB LDA $985A,Y
    let t = m.p(y + 0x0185A); left -= (y + 0x5A >> 8) as i32;
    a = t; n = t;
    // 98EE STA $060E
    m.set_w(0x60E, a);
    return u98f1(m, left - 14, a, x, y, n | c << 16 | f & V);
}

/// Audio_DriveTune0@KeepPlaying
pub(super) fn u98f1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 25 { return out(m, left, a, x, y, f, 0x98F1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 98F1 LDY $060E
    let t = m.w(0x60E);
    y = t; n = t;
    // 98F4 INC $060E
    let i = 0x60E; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 98F7 LDA $985B,Y
    let t = m.p(y + 0x0185B); left -= (y + 0x5B >> 8) as i32;
    a = t; n = t;
    // 98FA BMI $9911
    if n & N != 0 { return u9911(m, left - 18, a, x, y, n | f & !NZ); }
    // 98FC BNE $991D
    if n & 0xFF != 0 { return u991d(m, left - 20, a, x, y, n | f & !NZ); }
    // 98FE LDX #$90
    let t = 0x90;
    x = t; n = t;
    // 9900 STX $4000
    left = m.chip_write(left - 23, 0x4000, x);
    return u9903(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9903(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9903); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9903 LDX #$18
    let t = 0x18;
    x = t; n = t;
    // 9905 STX $4003
    left = m.chip_write(left - 5, 0x4003, x);
    return u9908(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9908(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9908); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9908 LDX #$00
    let t = 0x00;
    x = t; n = t;
    // 990A STX $4002
    left = m.chip_write(left - 5, 0x4002, x);
    return u990d(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u990d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x990D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 990D STX $0605
    m.set_w(0x605, x);
    // 9910 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 4, a, x, y, f, 0x9910) }; return to(m, left - 10, a, x, y, f, t);
}

/// Audio_DriveTune0@PrepNote
pub(super) fn u9911(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x9911); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9911 STA $4000
    left = m.chip_write(left - 3, 0x4000, a);
    return u9914(m, left, a, x, y, f);
}

pub(super) fn u9914(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x9914); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9914 LDY $060E
    let t = m.w(0x60E);
    y = t; n = t;
    // 9917 INC $060E
    let i = 0x60E; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 991A LDA $985B,Y
    let t = m.p(y + 0x0185B); left -= (y + 0x5B >> 8) as i32;
    a = t; n = t;
    return u991d(m, left - 14, a, x, y, n | f & !NZ);
}

/// Audio_DriveTune0@PlayNote
pub(super) fn u991d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x991D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 991D JSR $9C0D
    m.push(0x99); m.push(0x1F);
    return u9c0d(m, left - 6, a, x, y, f);
}

pub(super) fn u9920(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9920); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9920 LDA #$7F
    let t = 0x7F;
    a = t; n = t;
    // 9922 STA $4001
    left = m.chip_write(left - 5, 0x4001, a);
    return u9925(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9925(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9925); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9925 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9925) }; return to(m, left - 6, a, x, y, f, t);
}

/// Sample_Silence
pub(super) fn u9926(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9926); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9926 LDA #$0F
    let t = 0x0F;
    a = t; n = t;
    // 9928 STA $4015
    left = m.chip_write(left - 5, 0x4015, a);
    return u992b(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u992b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x992B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 992B LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 992D STA $0608
    m.set_w(0x608, a);
    // 9930 STA $0607
    m.set_w(0x607, a);
    // 9933 STA $061A
    m.set_w(0x61A, a);
    // 9936 STA $05F6
    m.set_w(0x5F6, a);
    // 9939 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 18, a, x, y, n | f & !NZ, 0x9939) }; return to(m, left - 24, a, x, y, n | f & !NZ, t);
}

/// Sfx_StartArrow
pub(super) fn u993a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x993A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 993A STY $0606
    m.set_w(0x606, y);
    // 993D LDA #$05
    let t = 0x05;
    a = t; n = t;
    // 993F STA $69
    m.set_w(0x69, a);
    // 9941 LDA $0604
    let t = m.w(0x604);
    a = t; n = t;
    // 9944 AND #$EF
    let t = 0xEF;
    a &= t; n = a;
    // 9946 BNE $994B
    if n & 0xFF != 0 { return u994b(m, left - 18, a, x, y, n | f & !NZ); }
    // 9948 STA $0604
    m.set_w(0x604, a);
    return u994b(m, left - 21, a, x, y, n | f & !NZ);
}

/// Sfx_ContinueArrow
pub(super) fn u994b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x994B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 994B LDY $69
    let t = m.w(0x69);
    y = t; n = t;
    // 994D LDA $9FBB,Y
    let t = m.p(y + 0x01FBB); left -= (y + 0xBB >> 8) as i32;
    a = t; n = t;
    // 9950 BNE $996E
    if n & 0xFF != 0 { return u996e(m, left - 10, a, x, y, n | f & !NZ); }
    return u9952(m, left - 9, a, x, y, n | f & !NZ);
}

/// Sfx_StartStairs
pub(super) fn u9952(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x9952); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9952 STY $0606
    m.set_w(0x606, y);
    // 9955 LDA #$38
    let t = 0x38;
    a = t; n = t;
    // 9957 STA $69
    m.set_w(0x69, a);
    return u9959(m, left - 9, a, x, y, n | f & !NZ);
}

pub(super) fn u9959(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x9959); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9959 LDA #$0D
    let t = 0x0D;
    a = t; n = t;
    // 995B STA $68
    m.set_w(0x68, a);
    return u995d(m, left - 5, a, x, y, n | f & !NZ);
}

/// Sfx_ContinueStairs
pub(super) fn u995d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x995D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 995D DEC $68
    let i = 0x68; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 995F LDY $68
    let t = m.w(0x68);
    y = t; n = t;
    // 9961 BEQ $9959
    if n & 0xFF == 0 { return u9959(m, left - 11, a, x, y, n | f & !NZ); }
    // 9963 CPY #$07
    let t = 0x07;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 9965 BCC $996B
    if c == 0 { return u996b(m, left - 15, a, x, y, n | c << 16 | f & V); }
    // 9967 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 9969 BNE $997B
    if n & 0xFF != 0 { return u997b(m, left - 19, a, x, y, n | c << 16 | f & V); }
    return u996b(m, left - 18, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u996b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x996B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 996B LDA $9EF8,Y
    let t = m.p(y + 0x01EF8); left -= (y + 0xF8 >> 8) as i32;
    a = t; n = t;
    return u996e(m, left - 4, a, x, y, n | f & !NZ);
}

/// Sfx_PlayNote
pub(super) fn u996e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x996E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 996E TAX
    x = a; n = x;
    // 996F AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 9971 STA $400E
    left = m.chip_write(left - 7, 0x400E, a);
    return u9974(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9974(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x9974); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9974 TXA
    a = x; n = a;
    // 9975 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9976 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9977 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9978 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9979 ORA #$10
    let t = 0x10;
    a |= t; n = a;
    return u997b(m, left - 12, a, x, y, n | c << 16 | f & V);
}

/// Sfx_SetVolumeAndLength
pub(super) fn u997b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x997B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 997B STA $400C
    left = m.chip_write(left - 3, 0x400C, a);
    return u997e(m, left, a, x, y, f);
}

pub(super) fn u997e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x997E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 997E LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 9980 STA $400F
    left = m.chip_write(left - 5, 0x400F, a);
    return u9983(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9983(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x9983); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9983 DEC $69
    let i = 0x69; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return u9985(m, left - 5, a, x, y, n | f & !NZ);
}

/// Sfx_SilenceIfEnded
pub(super) fn u9985(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9985); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9985 BNE $9991
    if n & 0xFF != 0 { return u9991(m, left - 3, a, x, y, f); }
    // 9987 LDA #$F0
    let t = 0xF0;
    a = t; n = t;
    // 9989 STA $400C
    left = m.chip_write(left - 7, 0x400C, a);
    return u998c(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u998c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x998C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 998C LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 998E STA $0606
    m.set_w(0x606, a);
    return u9991(m, left - 6, a, x, y, n | f & !NZ);
}

pub(super) fn u9991(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9991); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9991 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9991) }; return to(m, left - 6, a, x, y, f, t);
}

/// Sfx_StartSword
pub(super) fn u9992(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x9992); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9992 STY $0606
    m.set_w(0x606, y);
    // 9995 LDA #$0A
    let t = 0x0A;
    a = t; n = t;
    // 9997 STA $69
    m.set_w(0x69, a);
    return u9999(m, left - 9, a, x, y, n | f & !NZ);
}

/// Sfx_ContinueSword
pub(super) fn u9999(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x9999); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9999 LDY $69
    let t = m.w(0x69);
    y = t; n = t;
    // 999B LDA $9FB1,Y
    let t = m.p(y + 0x01FB1); left -= (y + 0xB1 >> 8) as i32;
    a = t; n = t;
    // 999E BNE $996E
    if n & 0xFF != 0 { return u996e(m, left - 10, a, x, y, n | f & !NZ); }
    return u99a0(m, left - 9, a, x, y, n | f & !NZ);
}

/// Sfx_Drive
pub(super) fn u99a0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 88 { return out(m, left, a, x, y, f, 0x99A0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 99A0 LDY $0603
    let t = m.w(0x603);
    y = t; n = t;
    // 99A3 BMI $9926
    if n & N != 0 { return u9926(m, left - 7, a, x, y, n | f & !NZ); }
    // 99A5 LDA $0606
    let t = m.w(0x606);
    a = t; n = t;
    // 99A8 LSR $0603
    let i = 0x603; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    // 99AB BCS $9992
    if c != 0 { return u9992(m, left - 19, a, x, y, n | c << 16 | f & V); }
    // 99AD LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 99AE BCS $9999
    if c != 0 { return u9999(m, left - 23, a, x, y, n | c << 16 | f & V); }
    // 99B0 LSR $0603
    let i = 0x603; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    // 99B3 BCS $993A
    if c != 0 { return u993a(m, left - 31, a, x, y, n | c << 16 | f & V); }
    // 99B5 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 99B6 BCS $994B
    if c != 0 { return u994b(m, left - 35, a, x, y, n | c << 16 | f & V); }
    // 99B8 LSR $0603
    let i = 0x603; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    // 99BB BCS $99E7
    if c != 0 { return u99e7(m, left - 43, a, x, y, n | c << 16 | f & V); }
    // 99BD LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 99BE BCS $99EE
    if c != 0 { return u99ee(m, left - 47, a, x, y, n | c << 16 | f & V); }
    // 99C0 LSR $0603
    let i = 0x603; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    // 99C3 BCS $9952
    if c != 0 { return u9952(m, left - 55, a, x, y, n | c << 16 | f & V); }
    // 99C5 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 99C6 BCS $995D
    if c != 0 { return u995d(m, left - 59, a, x, y, n | c << 16 | f & V); }
    // 99C8 LSR $0603
    let i = 0x603; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    // 99CB BCS $99D9
    if c != 0 { return u99d9(m, left - 67, a, x, y, n | c << 16 | f & V); }
    // 99CD LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 99CE BCS $99E0
    if c != 0 { return u99e0(m, left - 71, a, x, y, n | c << 16 | f & V); }
    // 99D0 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 99D1 BCS $9A09
    if c != 0 { return u9a09(m, left - 76, a, x, y, n | c << 16 | f & V); }
    // 99D3 LSR $0603
    let i = 0x603; let t = m.w(i); c = t & 1; let t = t >> 1; m.set_w(i, t); n = t;
    // 99D6 BCS $99FD
    if c != 0 { return u99fd(m, left - 83, a, x, y, n | c << 16 | f & V); }
    // 99D8 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 82, a, x, y, n | c << 16 | f & V, 0x99D8) }; return to(m, left - 88, a, x, y, n | c << 16 | f & V, t);
}

/// Sfx_Drive@PlayBombSfx
pub(super) fn u99d9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x99D9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 99D9 STY $0606
    m.set_w(0x606, y);
    // 99DC LDA #$18
    let t = 0x18;
    a = t; n = t;
    // 99DE STA $69
    m.set_w(0x69, a);
    return u99e0(m, left - 9, a, x, y, n | f & !NZ);
}

/// Sfx_Drive@ContinueBombSfx
pub(super) fn u99e0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x99E0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 99E0 LDY $69
    let t = m.w(0x69);
    y = t; n = t;
    // 99E2 LDA $9A3C,Y
    let t = m.p(y + 0x01A3C); left -= (y + 0x3C >> 8) as i32;
    a = t; n = t;
    // 99E5 BNE $996E
    if n & 0xFF != 0 { return u996e(m, left - 10, a, x, y, n | f & !NZ); }
    return u99e7(m, left - 9, a, x, y, n | f & !NZ);
}

/// Sfx_Drive@PlayFlameSfx
pub(super) fn u99e7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x99E7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 99E7 STY $0606
    m.set_w(0x606, y);
    // 99EA LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 99EC STA $69
    m.set_w(0x69, a);
    return u99ee(m, left - 9, a, x, y, n | f & !NZ);
}

/// Sfx_Drive@ContinueFlameSfx
pub(super) fn u99ee(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x99EE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 99EE LDA $69
    let t = m.w(0x69);
    a = t; n = t;
    // 99F0 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 99F1 TAY
    y = a; n = y;
    // 99F2 LDX #$0E
    let t = 0x0E;
    x = t; n = t;
    // 99F4 STX $400E
    left = m.chip_write(left - 12, 0x400E, x);
    return u99f7(m, left, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u99f7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x99F7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 99F7 LDA $9FC0,Y
    let t = m.p(y + 0x01FC0); left -= (y + 0xC0 >> 8) as i32;
    a = t; n = t;
    // 99FA JMP $997B
    return u997b(m, left - 7, a, x, y, n | f & !NZ);
}

/// Sfx_Drive@PlaySeaSfx
pub(super) fn u99fd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x99FD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 99FD STY $0606
    m.set_w(0x606, y);
    // 9A00 LDA #$D0
    let t = 0xD0;
    a = t; n = t;
    // 9A02 STA $05F3
    m.set_w(0x5F3, a);
    // 9A05 LDA #$10
    let t = 0x10;
    a = t; n = t;
    // 9A07 STA $68
    m.set_w(0x68, a);
    return u9a09(m, left - 15, a, x, y, n | f & !NZ);
}

/// Sfx_Drive@ContinueSeaSfx
pub(super) fn u9a09(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x9A09); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9A09 LDA $05F3
    let t = m.w(0x5F3);
    a = t; n = t;
    // 9A0C CMP #$BF
    let t = 0xBF;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9A0E BCC $9A14
    if c == 0 { return u9a14(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 9A10 INC $68
    let i = 0x68; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9A12 BNE $9A28
    if n & 0xFF != 0 { return u9a28(m, left - 16, a, x, y, n | c << 16 | f & V); }
    return u9a14(m, left - 15, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9a14(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 28 { return out(m, left, a, x, y, f, 0x9A14); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9A14 LDA $05F3
    let t = m.w(0x5F3);
    a = t; n = t;
    // 9A17 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9A18 BCC $9A28
    if c == 0 { return u9a28(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 9A1A LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9A1B BCC $9A28
    if c == 0 { return u9a28(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 9A1D LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9A1E BCC $9A28
    if c == 0 { return u9a28(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // 9A20 LDA $68
    let t = m.w(0x68);
    a = t; n = t;
    // 9A22 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9A24 BEQ $9A28
    if n & 0xFF == 0 { return u9a28(m, left - 24, a, x, y, n | c << 16 | f & V); }
    // 9A26 DEC $68
    let i = 0x68; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return u9a28(m, left - 28, a, x, y, n | c << 16 | f & V);
}

/// Sfx_Drive@SetSeaSfxParams
pub(super) fn u9a28(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x9A28); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9A28 LDA $68
    let t = m.w(0x68);
    a = t; n = t;
    // 9A2A STA $400C
    left = m.chip_write(left - 6, 0x400C, a);
    return u9a2d(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9a2d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9A2D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9A2D LDX #$03
    let t = 0x03;
    x = t; n = t;
    // 9A2F STX $400E
    left = m.chip_write(left - 5, 0x400E, x);
    return u9a32(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9a32(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9A32); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9A32 LDA #$08
    let t = 0x08;
    a = t; n = t;
    // 9A34 STA $400F
    left = m.chip_write(left - 5, 0x400F, a);
    return u9a37(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9a37(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x9A37); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9A37 DEC $05F3
    let i = 0x5F3; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 9A3A JMP $9985
    return u9985(m, left - 9, a, x, y, n | f & !NZ);
}

/// Audio_DriveTune1
pub(super) fn u9ad5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x9AD5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9AD5 LDA $0602
    let t = m.w(0x602);
    a = t; n = t;
    // 9AD8 BMI $9AE2
    if n & N != 0 { return u9ae2(m, left - 7, a, x, y, n | f & !NZ); }
    // 9ADA BNE $9AE7
    if n & 0xFF != 0 { return u9ae7(m, left - 9, a, x, y, n | f & !NZ); }
    // 9ADC LDA $0607
    let t = m.w(0x607);
    a = t; n = t;
    // 9ADF BNE $9AFA
    if n & 0xFF != 0 { return u9afa(m, left - 15, a, x, y, n | f & !NZ); }
    // 9AE1 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 14, a, x, y, n | f & !NZ, 0x9AE1) }; return to(m, left - 20, a, x, y, n | f & !NZ, t);
}

/// Audio_DriveTune1@SilenceThenPlay
pub(super) fn u9ae2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9AE2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9AE2 JSR $9D46
    m.push(0x9A); m.push(0xE4);
    return u9d46(m, left - 6, a, x, y, f);
}

pub(super) fn u9ae5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x9AE5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9AE5 LDA #$80
    let t = 0x80;
    a = t; n = t;
    return u9ae7(m, left - 2, a, x, y, n | f & !NZ);
}

/// Audio_DriveTune1@ChangeTune
pub(super) fn u9ae7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9AE7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9AE7 STA $0607
    m.set_w(0x607, a);
    // 9AEA LDY #$00
    let t = 0x00;
    y = t; n = t;
    return u9aec(m, left - 6, a, x, y, n | f & !NZ);
}

pub(super) fn u9aec(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x9AEC); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9AEC INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 9AED LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9AEE BCC $9AEC
    if c == 0 { return u9aec(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // 9AF0 LDA $9A54,Y
    let t = m.p(y + 0x01A54); left -= (y + 0x54 >> 8) as i32;
    a = t; n = t;
    // 9AF3 STA $0618
    m.set_w(0x618, a);
    // 9AF6 LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 9AF8 STA $6F
    m.set_w(0x6F, a);
    return u9afa(m, left - 19, a, x, y, n | c << 16 | f & V);
}

/// Audio_DriveTune1@KeepPlaying
pub(super) fn u9afa(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 40 { return out(m, left, a, x, y, f, 0x9AFA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9AFA DEC $6F
    let i = 0x6F; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 9AFC BNE $9B47
    if n & 0xFF != 0 { return u9b47(m, left - 9, a, x, y, n | f & !NZ); }
    // 9AFE LDY $0618
    let t = m.w(0x618);
    y = t; n = t;
    // 9B01 INC $0618
    let i = 0x618; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9B04 LDA $9A55,Y
    let t = m.p(y + 0x01A55); left -= (y + 0x55 >> 8) as i32;
    a = t; n = t;
    // 9B07 BMI $9B25
    if n & N != 0 { return u9b25(m, left - 24, a, x, y, n | f & !NZ); }
    // 9B09 BNE $9B32
    if n & 0xFF != 0 { return u9b32(m, left - 26, a, x, y, n | f & !NZ); }
    // 9B0B LDA $0607
    let t = m.w(0x607);
    a = t; n = t;
    // 9B0E CMP #$40
    let t = 0x40;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9B10 BEQ $9AE7
    if n & 0xFF == 0 { return u9ae7(m, left - 35, a, x, y, n | c << 16 | f & V); }
    // 9B12 LDX #$90
    let t = 0x90;
    x = t; n = t;
    // 9B14 STX $4004
    left = m.chip_write(left - 38, 0x4004, x);
    return u9b17(m, left, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9b17(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9B17); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B17 LDX #$18
    let t = 0x18;
    x = t; n = t;
    // 9B19 STX $4007
    left = m.chip_write(left - 5, 0x4007, x);
    return u9b1c(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9b1c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9B1C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B1C LDX #$00
    let t = 0x00;
    x = t; n = t;
    // 9B1E STX $0607
    m.set_w(0x607, x);
    // 9B21 STX $4006
    left = m.chip_write(left - 9, 0x4006, x);
    return u9b24(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9b24(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9B24); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B24 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9B24) }; return to(m, left - 6, a, x, y, f, t);
}

/// Audio_DriveTune1@PrepNote
pub(super) fn u9b25(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x9B25); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B25 AND #$7F
    let t = 0x7F;
    a &= t; n = a;
    // 9B27 STA $6E
    m.set_w(0x6E, a);
    // 9B29 LDY $0618
    let t = m.w(0x618);
    y = t; n = t;
    // 9B2C INC $0618
    let i = 0x618; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9B2F LDA $9A55,Y
    let t = m.p(y + 0x01A55); left -= (y + 0x55 >> 8) as i32;
    a = t; n = t;
    return u9b32(m, left - 19, a, x, y, n | f & !NZ);
}

/// Audio_DriveTune1@PlayNote
pub(super) fn u9b32(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9B32); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B32 JSR $9C2B
    m.push(0x9B); m.push(0x34);
    return u9c2b(m, left - 6, a, x, y, f);
}

pub(super) fn u9b35(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9B35); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B35 LDA #$7F
    let t = 0x7F;
    a = t; n = t;
    // 9B37 STA $4005
    left = m.chip_write(left - 5, 0x4005, a);
    return u9b3a(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9b3a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9B3A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B3A LDA #$86
    let t = 0x86;
    a = t; n = t;
    // 9B3C STA $4004
    left = m.chip_write(left - 5, 0x4004, a);
    return u9b3f(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9b3f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x9B3F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B3F LDA $6E
    let t = m.w(0x6E);
    a = t; n = t;
    // 9B41 STA $6F
    m.set_w(0x6F, a);
    // 9B43 LDA #$1F
    let t = 0x1F;
    a = t; n = t;
    // 9B45 STA $6D
    m.set_w(0x6D, a);
    return u9b47(m, left - 11, a, x, y, n | f & !NZ);
}

/// Audio_DriveTune1@CheckVibrate
pub(super) fn u9b47(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x9B47); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B47 LDA $0607
    let t = m.w(0x607);
    a = t; n = t;
    // 9B4A AND #$90
    let t = 0x90;
    a &= t; n = a;
    // 9B4C BEQ $9B64
    if n & 0xFF == 0 { return u9b64(m, left - 9, a, x, y, n | f & !NZ); }
    // 9B4E LDY $6D
    let t = m.w(0x6D);
    y = t; n = t;
    // 9B50 BEQ $9B54
    if n & 0xFF == 0 { return u9b54(m, left - 14, a, x, y, n | f & !NZ); }
    // 9B52 DEC $6D
    let i = 0x6D; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return u9b54(m, left - 18, a, x, y, n | f & !NZ);
}

pub(super) fn u9b54(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x9B54); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B54 LDA $9B65,Y
    let t = m.p(y + 0x01B65); left -= (y + 0x65 >> 8) as i32;
    a = t; n = t;
    // 9B57 STA $4004
    left = m.chip_write(left - 7, 0x4004, a);
    return u9b5a(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9b5a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x9B5A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B5A LDA $6F
    let t = m.w(0x6F);
    a = t; n = t;
    // 9B5C LDX $6B
    let t = m.w(0x6B);
    x = t; n = t;
    // 9B5E JSR $9C54
    m.push(0x9B); m.push(0x60);
    return u9c54(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u9b61(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x9B61); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B61 STX $4006
    left = m.chip_write(left - 3, 0x4006, x);
    return u9b64(m, left, a, x, y, f);
}

/// Audio_DriveTune1@Exit
pub(super) fn u9b64(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9B64); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B64 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9B64) }; return to(m, left - 6, a, x, y, f, t);
}

/// Sample_Drive
pub(super) fn u9b85(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 44 { return out(m, left, a, x, y, f, 0x9B85); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9B85 LDA $0601
    let t = m.w(0x601);
    a = t; n = t;
    // 9B88 BMI $9BB3
    if n & N != 0 { return u9bb3(m, left - 7, a, x, y, n | f & !NZ); }
    // 9B8A BNE $9BAF
    if n & 0xFF != 0 { return u9baf(m, left - 9, a, x, y, n | f & !NZ); }
    // 9B8C LDA $0608
    let t = m.w(0x608);
    a = t; n = t;
    // 9B8F BEQ $9BA9
    if n & 0xFF == 0 { return u9ba9(m, left - 15, a, x, y, n | f & !NZ); }
    // 9B91 DEC $05F2
    let i = 0x5F2; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 9B94 BNE $9BAE
    if n & 0xFF != 0 { return u9bae(m, left - 23, a, x, y, n | f & !NZ); }
    // 9B96 LDA $0608
    let t = m.w(0x608);
    a = t; n = t;
    // 9B99 BMI $9BB3
    if n & N != 0 { return u9bb3(m, left - 29, a, x, y, n | f & !NZ); }
    // 9B9B AND #$70
    let t = 0x70;
    a &= t; n = a;
    // 9B9D BNE $9BAF
    if n & 0xFF != 0 { return u9baf(m, left - 33, a, x, y, n | f & !NZ); }
    // 9B9F LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9BA1 STA $0608
    m.set_w(0x608, a);
    // 9BA4 LDA #$0F
    let t = 0x0F;
    a = t; n = t;
    // 9BA6 STA $4015
    left = m.chip_write(left - 43, 0x4015, a);
    return u9ba9(m, left, a, x, y, n | f & !NZ);
}

/// Sample_Drive@CheckBgSample
pub(super) fn u9ba9(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x9BA9); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BA9 LDA $05F6
    let t = m.w(0x5F6);
    a = t; n = t;
    // 9BAC BNE $9BB7
    if n & 0xFF != 0 { return u9bb7(m, left - 7, a, x, y, n | f & !NZ); }
    return u9bae(m, left - 6, a, x, y, n | f & !NZ);
}

/// Sample_Drive@Exit
pub(super) fn u9bae(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9BAE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BAE RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9BAE) }; return to(m, left - 6, a, x, y, f, t);
}

/// Sample_Drive@ChangeSampleLow
pub(super) fn u9baf(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x9BAF); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BAF LDX #$00
    let t = 0x00;
    x = t; n = t;
    // 9BB1 BEQ $9BB7
    if n & 0xFF == 0 { return u9bb7(m, left - 5, a, x, y, n | f & !NZ); }
    return u9bb3(m, left - 4, a, x, y, n | f & !NZ);
}

/// Sample_Drive@ChangeSampleMid
pub(super) fn u9bb3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x9BB3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BB3 LDX #$7F
    let t = 0x7F;
    x = t; n = t;
    // 9BB5 AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    return u9bb7(m, left - 4, a, x, y, n | f & !NZ);
}

pub(super) fn u9bb7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x9BB7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BB7 STX $4011
    left = m.chip_write(left - 3, 0x4011, x);
    return u9bba(m, left, a, x, y, f);
}

pub(super) fn u9bba(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x9BBA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BBA STA $0608
    m.set_w(0x608, a);
    // 9BBD TAX
    x = a; n = x;
    // 9BBE AND #$F0
    let t = 0xF0;
    a &= t; n = a;
    // 9BC0 BEQ $9BC5
    if n & 0xFF == 0 { return u9bc5(m, left - 11, a, x, y, n | f & !NZ); }
    // 9BC2 STA $05F6
    m.set_w(0x5F6, a);
    return u9bc5(m, left - 14, a, x, y, n | f & !NZ);
}

pub(super) fn u9bc5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x9BC5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BC5 TXA
    a = x; n = a;
    // 9BC6 LDY #$00
    let t = 0x00;
    y = t; n = t;
    return u9bc8(m, left - 4, a, x, y, n | f & !NZ);
}

pub(super) fn u9bc8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x9BC8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BC8 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 9BC9 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9BCA BCC $9BC8
    if c == 0 { return u9bc8(m, left - 7, a, x, y, n | c << 16 | f & V); }
    // 9BCC LDA $9BFB,Y
    let t = m.p(y + 0x01BFB); left -= (y + 0xFB >> 8) as i32;
    a = t; n = t;
    // 9BCF STA $4010
    left = m.chip_write(left - 13, 0x4010, a);
    return u9bd2(m, left, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9bd2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x9BD2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BD2 LDA $9BED,Y
    let t = m.p(y + 0x01BED); left -= (y + 0xED >> 8) as i32;
    a = t; n = t;
    // 9BD5 STA $4012
    left = m.chip_write(left - 7, 0x4012, a);
    return u9bd8(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9bd8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x9BD8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BD8 LDA $9BF4,Y
    let t = m.p(y + 0x01BF4); left -= (y + 0xF4 >> 8) as i32;
    a = t; n = t;
    // 9BDB STA $4013
    left = m.chip_write(left - 7, 0x4013, a);
    return u9bde(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9bde(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x9BDE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BDE LDA #$A0
    let t = 0xA0;
    a = t; n = t;
    // 9BE0 STA $05F2
    m.set_w(0x5F2, a);
    // 9BE3 LDA #$0F
    let t = 0x0F;
    a = t; n = t;
    // 9BE5 STA $4015
    left = m.chip_write(left - 11, 0x4015, a);
    return u9be8(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9be8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9BE8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BE8 LDA #$1F
    let t = 0x1F;
    a = t; n = t;
    // 9BEA STA $4015
    left = m.chip_write(left - 5, 0x4015, a);
    return u9bed(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9bed(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9BED); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9BED RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9BED) }; return to(m, left - 6, a, x, y, f, t);
}

/// Audio_SetSq0DutyAndSweep
pub(super) fn u9c03(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x9C03); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C03 STY $4001
    left = m.chip_write(left - 3, 0x4001, y);
    return u9c06(m, left, a, x, y, f);
}

pub(super) fn u9c06(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x9C06); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C06 STX $4000
    left = m.chip_write(left - 3, 0x4000, x);
    return u9c09(m, left, a, x, y, f);
}

pub(super) fn u9c09(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9C09); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C09 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9C09) }; return to(m, left - 6, a, x, y, f, t);
}

/// Unused_EmitSquareNoteWithDutyAndSweep0
pub(super) fn u9c0a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9C0A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C0A JSR $9C03
    m.push(0x9C); m.push(0x0C);
    return u9c03(m, left - 6, a, x, y, f);
}

/// Audio_EmitSquareNote0
pub(super) fn u9c0d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x9C0D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C0D TAY
    y = a; n = y;
    // 9C0E LDA $9F01,Y
    let t = m.p(y + 0x01F01); left -= (y + 0x01 >> 8) as i32;
    a = t; n = t;
    // 9C11 BEQ $9C20
    if n & 0xFF == 0 { return u9c20(m, left - 9, a, x, y, n | f & !NZ); }
    // 9C13 STA $6A
    m.set_w(0x6A, a);
    // 9C15 STA $4002
    left = m.chip_write(left - 14, 0x4002, a);
    return u9c18(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9c18(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9C18); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C18 LDA $9F00,Y
    let t = m.p(y + 0x01F00);
    a = t; n = t;
    // 9C1B ORA #$08
    let t = 0x08;
    a |= t; n = a;
    // 9C1D STA $4003
    left = m.chip_write(left - 9, 0x4003, a);
    return u9c20(m, left, a, x, y, n | f & !NZ);
}

/// Audio_EmitNote_Return
pub(super) fn u9c20(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9C20); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C20 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9C20) }; return to(m, left - 6, a, x, y, f, t);
}

/// Audio_SetSq1DutyAndSweep
pub(super) fn u9c21(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x9C21); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C21 STX $4004
    left = m.chip_write(left - 3, 0x4004, x);
    return u9c24(m, left, a, x, y, f);
}

pub(super) fn u9c24(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x9C24); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C24 STY $4005
    left = m.chip_write(left - 3, 0x4005, y);
    return u9c27(m, left, a, x, y, f);
}

pub(super) fn u9c27(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9C27); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C27 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9C27) }; return to(m, left - 6, a, x, y, f, t);
}

/// Unused_EmitSquareNoteWithDutyAndSweep1
pub(super) fn u9c28(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9C28); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C28 JSR $9C21
    m.push(0x9C); m.push(0x2A);
    return u9c21(m, left - 6, a, x, y, f);
}

/// Audio_EmitSquareNote1
pub(super) fn u9c2b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x9C2B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C2B TAY
    y = a; n = y;
    // 9C2C LDA $9F01,Y
    let t = m.p(y + 0x01F01); left -= (y + 0x01 >> 8) as i32;
    a = t; n = t;
    // 9C2F BEQ $9C20
    if n & 0xFF == 0 { return u9c20(m, left - 9, a, x, y, n | f & !NZ); }
    // 9C31 STA $6B
    m.set_w(0x6B, a);
    // 9C33 STA $4006
    left = m.chip_write(left - 14, 0x4006, a);
    return u9c36(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9c36(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9C36); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C36 LDA $9F00,Y
    let t = m.p(y + 0x01F00);
    a = t; n = t;
    // 9C39 ORA #$08
    let t = 0x08;
    a |= t; n = a;
    // 9C3B STA $4007
    left = m.chip_write(left - 9, 0x4007, a);
    return u9c3e(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9c3e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9C3E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C3E RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9C3E) }; return to(m, left - 6, a, x, y, f, t);
}

/// Audio_EmitTriangleNote
pub(super) fn u9c3f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x9C3F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C3F TAY
    y = a; n = y;
    // 9C40 LDA $9F01,Y
    let t = m.p(y + 0x01F01); left -= (y + 0x01 >> 8) as i32;
    a = t; n = t;
    // 9C43 BEQ $9C20
    if n & 0xFF == 0 { return u9c20(m, left - 9, a, x, y, n | f & !NZ); }
    // 9C45 STA $05F0
    m.set_w(0x5F0, a);
    // 9C48 STA $400A
    left = m.chip_write(left - 15, 0x400A, a);
    return u9c4b(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9c4b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9C4B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C4B LDA $9F00,Y
    let t = m.p(y + 0x01F00);
    a = t; n = t;
    // 9C4E ORA #$08
    let t = 0x08;
    a |= t; n = a;
    // 9C50 STA $400B
    left = m.chip_write(left - 9, 0x400B, a);
    return u9c53(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9c53(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9C53); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C53 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9C53) }; return to(m, left - 6, a, x, y, f, t);
}

/// Audio_VibratePitch
pub(super) fn u9c54(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x9C54); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C54 CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9C56 BCC $9C67
    if c == 0 { return u9c67(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 9C58 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9C59 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9C5A LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9C5B BCS $9C62
    if c != 0 { return u9c62(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 9C5D TXA
    a = x; n = a;
    // 9C5E ADC #$01
    let t = 0x01;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9C60 BNE $9C66
    if n & 0xFF != 0 { return u9c66(m, left - 19, a, x, y, n | c << 16 | v); }
    return u9c62(m, left - 18, a, x, y, n | c << 16 | v);
}

/// Audio_VibratePitch@GoDown
pub(super) fn u9c62(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9C62); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C62 TXA
    a = x; n = a;
    // 9C63 CLC
    c = 0;
    // 9C64 ADC #$FF
    let t = 0xFF;
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    return u9c66(m, left - 6, a, x, y, n | c << 16 | v);
}

pub(super) fn u9c66(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x9C66); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C66 TAX
    x = a; n = x;
    return u9c67(m, left - 2, a, x, y, n | f & !NZ);
}

/// Audio_VibratePitch@Exit
pub(super) fn u9c67(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9C67); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C67 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9C67) }; return to(m, left - 6, a, x, y, f, t);
}

/// Song_Drive_KeepPlaying
pub(super) fn u9c68(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x9C68); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C68 JMP $9D2C
    return u9d2c(m, left - 3, a, x, y, f);
}

/// Song_Drive
pub(super) fn u9c6b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 18 { return out(m, left, a, x, y, f, 0x9C6B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C6B LDA $0600
    let t = m.w(0x600);
    a = t; n = t;
    // 9C6E BNE $9C76
    if n & 0xFF != 0 { return u9c76(m, left - 7, a, x, y, n | f & !NZ); }
    // 9C70 LDA $0609
    let t = m.w(0x609);
    a = t; n = t;
    // 9C73 BNE $9C68
    if n & 0xFF != 0 { return u9c68(m, left - 13, a, x, y, n | f & !NZ); }
    // 9C75 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 12, a, x, y, n | f & !NZ, 0x9C75) }; return to(m, left - 18, a, x, y, n | f & !NZ, t);
}

/// Song_Drive@ChangeSong
pub(super) fn u9c76(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x9C76); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C76 STA $0609
    m.set_w(0x609, a);
    // 9C79 BMI $9C93
    if n & N != 0 { return u9c93(m, left - 7, a, x, y, f); }
    // 9C7B CMP #$06
    let t = 0x06;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9C7D BNE $9C83
    if n & 0xFF != 0 { return u9c83(m, left - 11, a, x, y, n | c << 16 | f & V); }
    // 9C7F LDY #$24
    let t = 0x24;
    y = t; n = t;
    // 9C81 BNE $9CE5
    if n & 0xFF != 0 { return u9ce5(m, left - 15, a, x, y, n | c << 16 | f & V); }
    return u9c83(m, left - 14, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9c83(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x9C83); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C83 CMP #$01
    let t = 0x01;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9C85 BEQ $9C9B
    if n & 0xFF == 0 { return u9c9b(m, left - 5, a, x, y, n | c << 16 | f & V); }
    // 9C87 CMP #$40
    let t = 0x40;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9C89 BEQ $9C97
    if n & 0xFF == 0 { return u9c97(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 9C8B CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9C8D BNE $9C9F
    if n & 0xFF != 0 { return u9c9f(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 9C8F LDY #$11
    let t = 0x11;
    y = t; n = t;
    // 9C91 BNE $9C9D
    if n & 0xFF != 0 { return u9c9d(m, left - 17, a, x, y, n | c << 16 | f & V); }
    return u9c93(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Song_Drive@PlayFirstDemoPhrase
pub(super) fn u9c93(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x9C93); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C93 LDY #$19
    let t = 0x19;
    y = t; n = t;
    // 9C95 BNE $9C9D
    if n & 0xFF != 0 { return u9c9d(m, left - 5, a, x, y, n | f & !NZ); }
    return u9c97(m, left - 4, a, x, y, n | f & !NZ);
}

/// Song_Drive@PlayFirstUnderworldPhrase
pub(super) fn u9c97(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 5 { return out(m, left, a, x, y, f, 0x9C97); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C97 LDY #$0F
    let t = 0x0F;
    y = t; n = t;
    // 9C99 BNE $9C9D
    if n & 0xFF != 0 { return u9c9d(m, left - 5, a, x, y, n | f & !NZ); }
    return u9c9b(m, left - 4, a, x, y, n | f & !NZ);
}

/// Song_Drive@PlayFirstOverworldPhrase
pub(super) fn u9c9b(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x9C9B); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C9B LDY #$08
    let t = 0x08;
    y = t; n = t;
    return u9c9d(m, left - 2, a, x, y, n | f & !NZ);
}

/// Song_SetPrevPhraseIndex
pub(super) fn u9c9d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x9C9D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C9D STY $6C
    m.set_w(0x6C, y);
    return u9c9f(m, left - 3, a, x, y, f);
}

/// Song_PlayNextPhrase
pub(super) fn u9c9f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 33 { return out(m, left, a, x, y, f, 0x9C9F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9C9F TAX
    x = a; n = x;
    // 9CA0 BMI $9CD2
    if n & N != 0 { return u9cd2(m, left - 5, a, x, y, n | f & !NZ); }
    // 9CA2 CMP #$01
    let t = 0x01;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9CA4 BEQ $9CC6
    if n & 0xFF == 0 { return u9cc6(m, left - 9, a, x, y, n | c << 16 | f & V); }
    // 9CA6 CMP #$40
    let t = 0x40;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9CA8 BEQ $9CBA
    if n & 0xFF == 0 { return u9cba(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 9CAA CMP #$10
    let t = 0x10;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9CAC BNE $9CDE
    if n & 0xFF != 0 { return u9cde(m, left - 17, a, x, y, n | c << 16 | f & V); }
    // 9CAE INC $6C
    let i = 0x6C; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9CB0 LDY $6C
    let t = m.w(0x6C);
    y = t; n = t;
    // 9CB2 CPY #$1A
    let t = 0x1A;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 9CB4 BNE $9CE5
    if n & 0xFF != 0 { return u9ce5(m, left - 29, a, x, y, n | c << 16 | f & V); }
    // 9CB6 LDY #$14
    let t = 0x14;
    y = t; n = t;
    // 9CB8 BNE $9C9D
    if n & 0xFF != 0 { return u9c9d(m, left - 33, a, x, y, n | c << 16 | f & V); }
    return u9cba(m, left - 32, a, x, y, n | c << 16 | f & V);
}

/// Song_PlayNextPhrase@PlayNextUnderworldPhrase
pub(super) fn u9cba(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x9CBA); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9CBA INC $6C
    let i = 0x6C; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9CBC LDY $6C
    let t = m.w(0x6C);
    y = t; n = t;
    // 9CBE CPY #$12
    let t = 0x12;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 9CC0 BNE $9CE5
    if n & 0xFF != 0 { return u9ce5(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 9CC2 LDY #$0F
    let t = 0x0F;
    y = t; n = t;
    // 9CC4 BNE $9C9D
    if n & 0xFF != 0 { return u9c9d(m, left - 17, a, x, y, n | c << 16 | f & V); }
    return u9cc6(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Song_PlayNextPhrase@PlayNextOverworldPhrase
pub(super) fn u9cc6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x9CC6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9CC6 INC $6C
    let i = 0x6C; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9CC8 LDY $6C
    let t = m.w(0x6C);
    y = t; n = t;
    // 9CCA CPY #$10
    let t = 0x10;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 9CCC BNE $9CE5
    if n & 0xFF != 0 { return u9ce5(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 9CCE LDY #$09
    let t = 0x09;
    y = t; n = t;
    // 9CD0 BNE $9C9D
    if n & 0xFF != 0 { return u9c9d(m, left - 17, a, x, y, n | c << 16 | f & V); }
    return u9cd2(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Song_PlayNextPhrase@PlayNextDemoPhrase
pub(super) fn u9cd2(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x9CD2); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9CD2 INC $6C
    let i = 0x6C; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9CD4 LDY $6C
    let t = m.w(0x6C);
    y = t; n = t;
    // 9CD6 CPY #$24
    let t = 0x24;
    c = u32::from(y >= t); n = y.wrapping_sub(t) & 0xFF;
    // 9CD8 BNE $9CE5
    if n & 0xFF != 0 { return u9ce5(m, left - 13, a, x, y, n | c << 16 | f & V); }
    // 9CDA LDY #$19
    let t = 0x19;
    y = t; n = t;
    // 9CDC BNE $9C9D
    if n & 0xFF != 0 { return u9c9d(m, left - 17, a, x, y, n | c << 16 | f & V); }
    return u9cde(m, left - 16, a, x, y, n | c << 16 | f & V);
}

/// Song_PlayNextPhrase@PlaySinglePhraseSong
pub(super) fn u9cde(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x9CDE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9CDE TXA
    a = x; n = a;
    // 9CDF LDY #$00
    let t = 0x00;
    y = t; n = t;
    return u9ce1(m, left - 4, a, x, y, n | f & !NZ);
}

pub(super) fn u9ce1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 7 { return out(m, left, a, x, y, f, 0x9CE1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9CE1 INY
    y = y.wrapping_add(1) & 0xFF; n = y;
    // 9CE2 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9CE3 BCC $9CE1
    if c == 0 { return u9ce1(m, left - 7, a, x, y, n | c << 16 | f & V); }
    return u9ce5(m, left - 6, a, x, y, n | c << 16 | f & V);
}

/// Song_PrepPhrase
pub(super) fn u9ce5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 105 { return out(m, left, a, x, y, f, 0x9CE5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9CE5 LDA $8D5F,Y
    let t = m.p(y + 0x00D5F); left -= (y + 0x5F >> 8) as i32;
    a = t; n = t;
    // 9CE8 TAY
    y = a; n = y;
    // 9CE9 LDA $8D60,Y
    let t = m.p(y + 0x00D60); left -= (y + 0x60 >> 8) as i32;
    a = t; n = t;
    // 9CEC STA $05F4
    m.set_w(0x5F4, a);
    // 9CEF LDA $8D61,Y
    let t = m.p(y + 0x00D61); left -= (y + 0x61 >> 8) as i32;
    a = t; n = t;
    // 9CF2 STA $66
    m.set_w(0x66, a);
    // 9CF4 LDA $8D62,Y
    let t = m.p(y + 0x00D62); left -= (y + 0x62 >> 8) as i32;
    a = t; n = t;
    // 9CF7 STA $67
    m.set_w(0x67, a);
    // 9CF9 LDA $8D63,Y
    let t = m.p(y + 0x00D63); left -= (y + 0x63 >> 8) as i32;
    a = t; n = t;
    // 9CFC STA $060C
    m.set_w(0x60C, a);
    // 9CFF LDA $8D64,Y
    let t = m.p(y + 0x00D64); left -= (y + 0x64 >> 8) as i32;
    a = t; n = t;
    // 9D02 STA $060B
    m.set_w(0x60B, a);
    // 9D05 LDA $8D65,Y
    let t = m.p(y + 0x00D65); left -= (y + 0x65 >> 8) as i32;
    a = t; n = t;
    // 9D08 STA $060D
    m.set_w(0x60D, a);
    // 9D0B STA $05F5
    m.set_w(0x5F5, a);
    // 9D0E LDA $8D66,Y
    let t = m.p(y + 0x00D66); left -= (y + 0x66 >> 8) as i32;
    a = t; n = t;
    // 9D11 STA $0619
    m.set_w(0x619, a);
    // 9D14 LDA $8D67,Y
    let t = m.p(y + 0x00D67); left -= (y + 0x67 >> 8) as i32;
    a = t; n = t;
    // 9D17 STA $05F1
    m.set_w(0x5F1, a);
    // 9D1A LDA #$01
    let t = 0x01;
    a = t; n = t;
    // 9D1C STA $0611
    m.set_w(0x611, a);
    // 9D1F STA $0613
    m.set_w(0x613, a);
    // 9D22 STA $0616
    m.set_w(0x616, a);
    // 9D25 STA $0617
    m.set_w(0x617, a);
    // 9D28 LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9D29 STA $060A
    m.set_w(0x60A, a);
    return u9d2c(m, left - 96, a, x, y, n | c << 16 | f & V);
}

/// Song_PlayFrame
pub(super) fn u9d2c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 31 { return out(m, left, a, x, y, f, 0x9D2C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D2C DEC $0611
    let i = 0x611; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 9D2F BNE $9D83
    if n & 0xFF != 0 { return u9d83(m, left - 9, a, x, y, n | f & !NZ); }
    // 9D31 LDY $060A
    let t = m.w(0x60A);
    y = t; n = t;
    // 9D34 INC $060A
    let i = 0x60A; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9D37 LDA ($66),Y
    let p = m.pointer(0x66); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 18, a, x, y, n | f & !NZ, 0x9D37) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 9D39 BEQ $9D3F
    if n & 0xFF == 0 { return u9d3f(m, left - 26, a, x, y, n | f & !NZ); }
    // 9D3B BPL $9D65
    if n & N == 0 { return u9d65(m, left - 28, a, x, y, n | f & !NZ); }
    // 9D3D BNE $9D57
    if n & 0xFF != 0 { return u9d57(m, left - 30, a, x, y, n | f & !NZ); }
    return u9d3f(m, left - 29, a, x, y, n | f & !NZ);
}

/// Song_PlayFrame@SongEnded
pub(super) fn u9d3f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x9D3F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D3F LDA $0609
    let t = m.w(0x609);
    a = t; n = t;
    // 9D42 AND #$F1
    let t = 0xF1;
    a &= t; n = a;
    // 9D44 BNE $9D54
    if n & 0xFF != 0 { return u9d54(m, left - 9, a, x, y, n | f & !NZ); }
    return u9d46(m, left - 8, a, x, y, n | f & !NZ);
}

/// Song_Silence
pub(super) fn u9d46(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9D46); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D46 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9D48 STA $0609
    m.set_w(0x609, a);
    // 9D4B STA $4015
    left = m.chip_write(left - 9, 0x4015, a);
    return u9d4e(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9d4e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9D4E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D4E LDA #$0F
    let t = 0x0F;
    a = t; n = t;
    // 9D50 STA $4015
    left = m.chip_write(left - 5, 0x4015, a);
    return u9d53(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9d53(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9D53); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D53 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9D53) }; return to(m, left - 6, a, x, y, f, t);
}

/// Song_PlayAgain
pub(super) fn u9d54(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x9D54); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D54 JMP $9C9F
    return u9c9f(m, left - 3, a, x, y, f);
}

/// Song_PrepSq1Note
pub(super) fn u9d57(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9D57); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D57 JSR $9EE6
    m.push(0x9D); m.push(0x59);
    return u9ee6(m, left - 6, a, x, y, f);
}

pub(super) fn u9d5a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x9D5A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D5A STA $0610
    m.set_w(0x610, a);
    // 9D5D LDY $060A
    let t = m.w(0x60A);
    y = t; n = t;
    // 9D60 INC $060A
    let i = 0x60A; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9D63 LDA ($66),Y
    let p = m.pointer(0x66); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 14, a, x, y, n | f & !NZ, 0x9D63) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    return u9d65(m, left - 19, a, x, y, n | f & !NZ);
}

/// Song_PlaySq1Note
pub(super) fn u9d65(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x9D65); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D65 LDX $0607
    let t = m.w(0x607);
    x = t; n = t;
    // 9D68 BNE $9D7D
    if n & 0xFF != 0 { return u9d7d(m, left - 7, a, x, y, n | f & !NZ); }
    // 9D6A JSR $9C2B
    m.push(0x9D); m.push(0x6C);
    return u9c2b(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u9d6d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9D6D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D6D BEQ $9D72
    if n & 0xFF == 0 { return u9d72(m, left - 3, a, x, y, f); }
    // 9D6F JSR $9F72
    m.push(0x9D); m.push(0x71);
    return u9f72(m, left - 8, a, x, y, f);
}

pub(super) fn u9d72(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9D72); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D72 STA $0612
    m.set_w(0x612, a);
    // 9D75 JSR $9C21
    m.push(0x9D); m.push(0x77);
    return u9c21(m, left - 10, a, x, y, f);
}

pub(super) fn u9d78(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9D78); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D78 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9D7A STA $061B
    m.set_w(0x61B, a);
    return u9d7d(m, left - 6, a, x, y, n | f & !NZ);
}

/// Song_PlaySq1Note@SkipSq1
pub(super) fn u9d7d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9D7D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D7D LDA $0610
    let t = m.w(0x610);
    a = t; n = t;
    // 9D80 STA $0611
    m.set_w(0x611, a);
    return u9d83(m, left - 8, a, x, y, n | f & !NZ);
}

/// Song_ApplySq1Effects
pub(super) fn u9d83(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x9D83); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D83 LDY $0607
    let t = m.w(0x607);
    y = t; n = t;
    // 9D86 BNE $9DAE
    if n & 0xFF != 0 { return u9dae(m, left - 7, a, x, y, n | f & !NZ); }
    // 9D88 INC $061B
    let i = 0x61B; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9D8B LDY $0612
    let t = m.w(0x612);
    y = t; n = t;
    // 9D8E BEQ $9D93
    if n & 0xFF == 0 { return u9d93(m, left - 19, a, x, y, n | f & !NZ); }
    // 9D90 DEC $0612
    let i = 0x612; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return u9d93(m, left - 24, a, x, y, n | f & !NZ);
}

pub(super) fn u9d93(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9D93); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D93 JSR $9F7C
    m.push(0x9D); m.push(0x95);
    return u9f7c(m, left - 6, a, x, y, f);
}

pub(super) fn u9d96(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x9D96); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D96 STA $4004
    left = m.chip_write(left - 3, 0x4004, a);
    return u9d99(m, left, a, x, y, f);
}

pub(super) fn u9d99(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9D99); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D99 LDX #$7F
    let t = 0x7F;
    x = t; n = t;
    // 9D9B STX $4005
    left = m.chip_write(left - 5, 0x4005, x);
    return u9d9e(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9d9e(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x9D9E); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9D9E LDA $0609
    let t = m.w(0x609);
    a = t; n = t;
    // 9DA1 BPL $9DAE
    if n & N == 0 { return u9dae(m, left - 7, a, x, y, n | f & !NZ); }
    // 9DA3 LDA $061B
    let t = m.w(0x61B);
    a = t; n = t;
    // 9DA6 LDX $6B
    let t = m.w(0x6B);
    x = t; n = t;
    // 9DA8 JSR $9C54
    m.push(0x9D); m.push(0xAA);
    return u9c54(m, left - 19, a, x, y, n | f & !NZ);
}

pub(super) fn u9dab(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x9DAB); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9DAB STX $4006
    left = m.chip_write(left - 3, 0x4006, x);
    return u9dae(m, left, a, x, y, f);
}

/// Song_ApplySq1Effects@HandleSq0
pub(super) fn u9dae(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 38 { return out(m, left, a, x, y, f, 0x9DAE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9DAE LDY $060B
    let t = m.w(0x60B);
    y = t; n = t;
    // 9DB1 BEQ $9E19
    if n & 0xFF == 0 { return u9e19(m, left - 8, a, x, y, n | f & !NZ); }
    // 9DB3 DEC $0613
    let i = 0x613; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 9DB6 BNE $9DEE
    if n & 0xFF != 0 { return u9dee(m, left - 15, a, x, y, n | f & !NZ); }
    // 9DB8 LDY $060B
    let t = m.w(0x60B);
    y = t; n = t;
    // 9DBB INC $060B
    let i = 0x60B; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9DBE LDA ($66),Y
    let p = m.pointer(0x66); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 24, a, x, y, n | f & !NZ, 0x9DBE) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 9DC0 BPL $9DD0
    if n & N == 0 { return u9dd0(m, left - 32, a, x, y, n | f & !NZ); }
    // 9DC2 JSR $9EE6
    m.push(0x9D); m.push(0xC4);
    return u9ee6(m, left - 37, a, x, y, n | f & !NZ);
}

pub(super) fn u9dc5(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x9DC5); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9DC5 STA $060F
    m.set_w(0x60F, a);
    // 9DC8 LDY $060B
    let t = m.w(0x60B);
    y = t; n = t;
    // 9DCB INC $060B
    let i = 0x60B; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9DCE LDA ($66),Y
    let p = m.pointer(0x66); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 14, a, x, y, n | f & !NZ, 0x9DCE) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    return u9dd0(m, left - 19, a, x, y, n | f & !NZ);
}

/// Song_ApplySq1Effects@PlaySq0
pub(super) fn u9dd0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x9DD0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9DD0 LDX $0605
    let t = m.w(0x605);
    x = t; n = t;
    // 9DD3 BNE $9DE8
    if n & 0xFF != 0 { return u9de8(m, left - 7, a, x, y, n | f & !NZ); }
    // 9DD5 JSR $9C0D
    m.push(0x9D); m.push(0xD7);
    return u9c0d(m, left - 12, a, x, y, n | f & !NZ);
}

pub(super) fn u9dd8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9DD8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9DD8 BEQ $9DDD
    if n & 0xFF == 0 { return u9ddd(m, left - 3, a, x, y, f); }
    // 9DDA JSR $9F72
    m.push(0x9D); m.push(0xDC);
    return u9f72(m, left - 8, a, x, y, f);
}

pub(super) fn u9ddd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9DDD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9DDD STA $0614
    m.set_w(0x614, a);
    // 9DE0 JSR $9C03
    m.push(0x9D); m.push(0xE2);
    return u9c03(m, left - 10, a, x, y, f);
}

pub(super) fn u9de3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9DE3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9DE3 LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9DE5 STA $061C
    m.set_w(0x61C, a);
    return u9de8(m, left - 6, a, x, y, n | f & !NZ);
}

/// Song_ApplySq1Effects@SkipSq0
pub(super) fn u9de8(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9DE8); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9DE8 LDA $060F
    let t = m.w(0x60F);
    a = t; n = t;
    // 9DEB STA $0613
    m.set_w(0x613, a);
    return u9dee(m, left - 8, a, x, y, n | f & !NZ);
}

/// Song_ApplySq1Effects@ApplySq0Effects
pub(super) fn u9dee(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 24 { return out(m, left, a, x, y, f, 0x9DEE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9DEE LDX $0605
    let t = m.w(0x605);
    x = t; n = t;
    // 9DF1 BNE $9E19
    if n & 0xFF != 0 { return u9e19(m, left - 8, a, x, y, n | f & !NZ); }
    // 9DF3 INC $061C
    let i = 0x61C; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9DF6 LDY $0614
    let t = m.w(0x614);
    y = t; n = t;
    // 9DF9 BEQ $9DFE
    if n & 0xFF == 0 { return u9dfe(m, left - 19, a, x, y, n | f & !NZ); }
    // 9DFB DEC $0614
    let i = 0x614; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    return u9dfe(m, left - 24, a, x, y, n | f & !NZ);
}

pub(super) fn u9dfe(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9DFE); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9DFE JSR $9F7C
    m.push(0x9E); m.push(0x00);
    return u9f7c(m, left - 6, a, x, y, f);
}

pub(super) fn u9e01(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x9E01); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E01 STA $4000
    left = m.chip_write(left - 3, 0x4000, a);
    return u9e04(m, left, a, x, y, f);
}

pub(super) fn u9e04(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x9E04); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E04 LDA $0609
    let t = m.w(0x609);
    a = t; n = t;
    // 9E07 BPL $9E14
    if n & N == 0 { return u9e14(m, left - 7, a, x, y, n | f & !NZ); }
    // 9E09 LDA $061C
    let t = m.w(0x61C);
    a = t; n = t;
    // 9E0C LDX $6A
    let t = m.w(0x6A);
    x = t; n = t;
    // 9E0E JSR $9C54
    m.push(0x9E); m.push(0x10);
    return u9c54(m, left - 19, a, x, y, n | f & !NZ);
}

pub(super) fn u9e11(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x9E11); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E11 STX $4002
    left = m.chip_write(left - 3, 0x4002, x);
    return u9e14(m, left, a, x, y, f);
}

pub(super) fn u9e14(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9E14); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E14 LDA #$7F
    let t = 0x7F;
    a = t; n = t;
    // 9E16 STA $4001
    left = m.chip_write(left - 5, 0x4001, a);
    return u9e19(m, left, a, x, y, n | f & !NZ);
}

/// Song_ApplySq1Effects@HandleTrg
pub(super) fn u9e19(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x9E19); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E19 LDA $060C
    let t = m.w(0x60C);
    a = t; n = t;
    // 9E1C BNE $9E21
    if n & 0xFF != 0 { return u9e21(m, left - 7, a, x, y, n | f & !NZ); }
    // 9E1E JMP $9E95
    return u9e95(m, left - 9, a, x, y, n | f & !NZ);
}

pub(super) fn u9e21(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x9E21); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E21 DEC $0616
    let i = 0x616; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 9E24 BNE $9E78
    if n & 0xFF != 0 { return u9e78(m, left - 9, a, x, y, n | f & !NZ); }
    return u9e26(m, left - 8, a, x, y, n | f & !NZ);
}

/// Song_ApplySq1Effects@PrepNoteOrPassage
pub(super) fn u9e26(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 45 { return out(m, left, a, x, y, f, 0x9E26); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E26 LDY $060C
    let t = m.w(0x60C);
    y = t; n = t;
    // 9E29 INC $060C
    let i = 0x60C; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9E2C LDA ($66),Y
    let p = m.pointer(0x66); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 10, a, x, y, n | f & !NZ, 0x9E2C) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 9E2E BEQ $9E92
    if n & 0xFF == 0 { return u9e92(m, left - 18, a, x, y, n | f & !NZ); }
    // 9E30 BPL $9E6A
    if n & N == 0 { return u9e6a(m, left - 20, a, x, y, n | f & !NZ); }
    // 9E32 CMP #$F0
    let t = 0xF0;
    c = u32::from(a >= t); n = a.wrapping_sub(t) & 0xFF;
    // 9E34 BEQ $9E47
    if n & 0xFF == 0 { return u9e47(m, left - 24, a, x, y, n | c << 16 | f & V); }
    // 9E36 BCC $9E55
    if c == 0 { return u9e55(m, left - 26, a, x, y, n | c << 16 | f & V); }
    // 9E38 SEC
    c = 1;
    // 9E39 SBC #$F0
    let t = 0xF0;
    let t = t ^ 0xFF; let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9E3B STA $061E
    m.set_w(0x61E, a);
    // 9E3E LDA $060C
    let t = m.w(0x60C);
    a = t; n = t;
    // 9E41 STA $061F
    m.set_w(0x61F, a);
    // 9E44 JMP $9E26
    return u9e26(m, left - 44, a, x, y, n | c << 16 | v);
}

/// Song_ApplySq1Effects@EndOfPassage
pub(super) fn u9e47(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x9E47); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E47 DEC $061E
    let i = 0x61E; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 9E4A BEQ $9E52
    if n & 0xFF == 0 { return u9e52(m, left - 9, a, x, y, n | f & !NZ); }
    // 9E4C LDA $061F
    let t = m.w(0x61F);
    a = t; n = t;
    // 9E4F STA $060C
    m.set_w(0x60C, a);
    return u9e52(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn u9e52(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 3 { return out(m, left, a, x, y, f, 0x9E52); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E52 JMP $9E26
    return u9e26(m, left - 3, a, x, y, f);
}

/// Song_ApplySq1Effects@PrepNoteTrg
pub(super) fn u9e55(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9E55); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E55 JSR $9EE6
    m.push(0x9E); m.push(0x57);
    return u9ee6(m, left - 6, a, x, y, f);
}

pub(super) fn u9e58(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 10 { return out(m, left, a, x, y, f, 0x9E58); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E58 STA $0615
    m.set_w(0x615, a);
    // 9E5B LDA #$1F
    let t = 0x1F;
    a = t; n = t;
    // 9E5D STA $4008
    left = m.chip_write(left - 9, 0x4008, a);
    return u9e60(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9e60(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 19 { return out(m, left, a, x, y, f, 0x9E60); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E60 LDY $060C
    let t = m.w(0x60C);
    y = t; n = t;
    // 9E63 INC $060C
    let i = 0x60C; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9E66 LDA ($66),Y
    let p = m.pointer(0x66); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 10, a, x, y, n | f & !NZ, 0x9E66) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 9E68 BEQ $9E92
    if n & 0xFF == 0 { return u9e92(m, left - 18, a, x, y, n | f & !NZ); }
    return u9e6a(m, left - 17, a, x, y, n | f & !NZ);
}

/// Song_ApplySq1Effects@PlayNoteTrg
pub(super) fn u9e6a(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9E6A); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E6A JSR $9C3F
    m.push(0x9E); m.push(0x6C);
    return u9c3f(m, left - 6, a, x, y, f);
}

pub(super) fn u9e6d(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 14 { return out(m, left, a, x, y, f, 0x9E6D); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E6D LDA #$00
    let t = 0x00;
    a = t; n = t;
    // 9E6F STA $061D
    m.set_w(0x61D, a);
    // 9E72 LDX $0615
    let t = m.w(0x615);
    x = t; n = t;
    // 9E75 STX $0616
    m.set_w(0x616, x);
    return u9e78(m, left - 14, a, x, y, n | f & !NZ);
}

/// Song_ApplySq1Effects@ApplyTrgEffects
pub(super) fn u9e78(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 20 { return out(m, left, a, x, y, f, 0x9E78); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E78 INC $061D
    let i = 0x61D; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9E7B LDA $061D
    let t = m.w(0x61D);
    a = t; n = t;
    // 9E7E LDX $05F0
    let t = m.w(0x5F0);
    x = t; n = t;
    // 9E81 JSR $9C54
    m.push(0x9E); m.push(0x83);
    return u9c54(m, left - 20, a, x, y, n | f & !NZ);
}

pub(super) fn u9e84(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x9E84); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E84 STX $400A
    left = m.chip_write(left - 3, 0x400A, x);
    return u9e87(m, left, a, x, y, f);
}

pub(super) fn u9e87(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 11 { return out(m, left, a, x, y, f, 0x9E87); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E87 LDA $05F1
    let t = m.w(0x5F1);
    a = t; n = t;
    // 9E8A BPL $9E90
    if n & N == 0 { return u9e90(m, left - 7, a, x, y, n | f & !NZ); }
    // 9E8C LDA #$1F
    let t = 0x1F;
    a = t; n = t;
    // 9E8E BNE $9E92
    if n & 0xFF != 0 { return u9e92(m, left - 11, a, x, y, n | f & !NZ); }
    return u9e90(m, left - 10, a, x, y, n | f & !NZ);
}

pub(super) fn u9e90(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 2 { return out(m, left, a, x, y, f, 0x9E90); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E90 LDA #$FF
    let t = 0xFF;
    a = t; n = t;
    return u9e92(m, left - 2, a, x, y, n | f & !NZ);
}

/// Song_ApplySq1Effects@SetTrgLinear
pub(super) fn u9e92(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 4 { return out(m, left, a, x, y, f, 0x9E92); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E92 STA $4008
    left = m.chip_write(left - 3, 0x4008, a);
    return u9e95(m, left, a, x, y, f);
}

/// Song_ApplySq1Effects@HandleNoise
pub(super) fn u9e95(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 17 { return out(m, left, a, x, y, f, 0x9E95); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9E95 LDA $0609
    let t = m.w(0x609);
    a = t; n = t;
    // 9E98 AND #$91
    let t = 0x91;
    a &= t; n = a;
    // 9E9A BEQ $9ED3
    if n & 0xFF == 0 { return u9ed3(m, left - 9, a, x, y, n | f & !NZ); }
    // 9E9C DEC $0617
    let i = 0x617; let t = m.w(i); let t = t.wrapping_sub(1) & 0xFF; m.set_w(i, t); n = t;
    // 9E9F BNE $9ED3
    if n & 0xFF != 0 { return u9ed3(m, left - 17, a, x, y, n | f & !NZ); }
    return u9ea1(m, left - 16, a, x, y, n | f & !NZ);
}

pub(super) fn u9ea1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 29 { return out(m, left, a, x, y, f, 0x9EA1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9EA1 LDY $060D
    let t = m.w(0x60D);
    y = t; n = t;
    // 9EA4 INC $060D
    let i = 0x60D; let t = m.w(i); let t = t + 1 & 0xFF; m.set_w(i, t); n = t;
    // 9EA7 LDA ($66),Y
    let p = m.pointer(0x66); let Some(t) = m.read_at(p + y & 0xFFFF) else { return out(m, left - 10, a, x, y, n | f & !NZ, 0x9EA7) }; left -= ((p & 0xFF) + y >> 8) as i32;
    a = t; n = t;
    // 9EA9 BNE $9EB3
    if n & 0xFF != 0 { return u9eb3(m, left - 18, a, x, y, n | f & !NZ); }
    // 9EAB LDA $05F5
    let t = m.w(0x5F5);
    a = t; n = t;
    // 9EAE STA $060D
    m.set_w(0x60D, a);
    // 9EB1 BNE $9EA1
    if n & 0xFF != 0 { return u9ea1(m, left - 28, a, x, y, n | f & !NZ); }
    return u9eb3(m, left - 27, a, x, y, n | f & !NZ);
}

pub(super) fn u9eb3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9EB3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9EB3 JSR $9EE0
    m.push(0x9E); m.push(0xB5);
    return u9ee0(m, left - 6, a, x, y, f);
}

pub(super) fn u9eb6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 27 { return out(m, left, a, x, y, f, 0x9EB6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9EB6 STA $0617
    m.set_w(0x617, a);
    // 9EB9 TXA
    a = x; n = a;
    // 9EBA AND #$3E
    let t = 0x3E;
    a &= t; n = a;
    // 9EBC LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9EBD LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9EBE LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9EBF LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9EC0 TAY
    y = a; n = y;
    // 9EC1 LDA $9ED4,Y
    let t = m.p(y + 0x01ED4); left -= (y + 0xD4 >> 8) as i32;
    a = t; n = t;
    // 9EC4 STA $400C
    left = m.chip_write(left - 25, 0x400C, a);
    return u9ec7(m, left, a, x, y, n | c << 16 | f & V);
}

pub(super) fn u9ec7(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x9EC7); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9EC7 LDA $9ED8,Y
    let t = m.p(y + 0x01ED8); left -= (y + 0xD8 >> 8) as i32;
    a = t; n = t;
    // 9ECA STA $400E
    left = m.chip_write(left - 7, 0x400E, a);
    return u9ecd(m, left, a, x, y, n | f & !NZ);
}

pub(super) fn u9ecd(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 9 { return out(m, left, a, x, y, f, 0x9ECD); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9ECD LDA $9EDC,Y
    let t = m.p(y + 0x01EDC); left -= (y + 0xDC >> 8) as i32;
    a = t; n = t;
    // 9ED0 STA $400F
    left = m.chip_write(left - 7, 0x400F, a);
    return u9ed3(m, left, a, x, y, n | f & !NZ);
}

/// Song_ApplySq1Effects@Exit
pub(super) fn u9ed3(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 6 { return out(m, left, a, x, y, f, 0x9ED3); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9ED3 RTS
    let Some(t) = m.pull_return() else { return out(m, left, a, x, y, f, 0x9ED3) }; return to(m, left - 6, a, x, y, f, t);
}

/// Song_GetNoiseNoteLength
pub(super) fn u9ee0(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 12 { return out(m, left, a, x, y, f, 0x9EE0); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9EE0 TAX
    x = a; n = x;
    // 9EE1 ROR A
    let t = a; let k = c; c = t & 1; let t = t >> 1 | k << 7; a = t; n = t;
    // 9EE2 TXA
    a = x; n = a;
    // 9EE3 ROL A
    let t = a; let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; a = t; n = t;
    // 9EE4 ROL A
    let t = a; let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; a = t; n = t;
    // 9EE5 ROL A
    let t = a; let k = c; c = t >> 7; let t = (t << 1 | k) & 0xFF; a = t; n = t;
    return u9ee6(m, left - 12, a, x, y, n | c << 16 | f & V);
}

/// Song_GetNoteLength
pub(super) fn u9ee6(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 21 { return out(m, left, a, x, y, f, 0x9EE6); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9EE6 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // 9EE8 CLC
    c = 0;
    // 9EE9 ADC $05F4
    let t = m.w(0x5F4);
    let r = a + t + c; v = ((a ^ r) & (t ^ r) & 0x80) << 10; c = r >> 8; a = r & 0xFF; n = a;
    // 9EEC TAY
    y = a; n = y;
    // 9EED LDA $9FD1,Y
    let t = m.p(y + 0x01FD1); left -= (y + 0xD1 >> 8) as i32;
    a = t; n = t;
    // 9EF0 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 14, a, x, y, n | c << 16 | v, 0x9EF0) }; return to(m, left - 20, a, x, y, n | c << 16 | v, t);
}

/// Unused_GetSongNoteLengthWithAbsIndex
pub(super) fn u9ef1(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 15 { return out(m, left, a, x, y, f, 0x9EF1); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9EF1 AND #$07
    let t = 0x07;
    a &= t; n = a;
    // 9EF3 TAY
    y = a; n = y;
    // 9EF4 LDA $9FD1,Y
    let t = m.p(y + 0x01FD1); left -= (y + 0xD1 >> 8) as i32;
    a = t; n = t;
    // 9EF7 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 8, a, x, y, n | f & !NZ, 0x9EF7) }; return to(m, left - 14, a, x, y, n | f & !NZ, t);
}

/// Song_PrepareEnvelope
pub(super) fn u9f72(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x9F72); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F72 LDA $0619
    let t = m.w(0x619);
    a = t; n = t;
    // 9F75 LDA #$20
    let t = 0x20;
    a = t; n = t;
    // 9F77 LDX #$82
    let t = 0x82;
    x = t; n = t;
    // 9F79 LDY #$7F
    let t = 0x7F;
    y = t; n = t;
    // 9F7B RTS
    let Some(t) = m.pull_return() else { return out(m, left - 10, a, x, y, n | f & !NZ, 0x9F7B) }; return to(m, left - 16, a, x, y, n | f & !NZ, t);
}

/// Song_ShapeVolume
pub(super) fn u9f7c(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 16 { return out(m, left, a, x, y, f, 0x9F7C); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F7C LDA $0619
    let t = m.w(0x619);
    a = t; n = t;
    // 9F7F BPL $9F88
    if n & N == 0 { return u9f88(m, left - 7, a, x, y, n | f & !NZ); }
    // 9F81 LDA $9F92,Y
    let t = m.p(y + 0x01F92); left -= (y + 0x92 >> 8) as i32;
    a = t; n = t;
    // 9F84 AND #$0F
    let t = 0x0F;
    a &= t; n = a;
    // 9F86 BNE $9F8F
    if n & 0xFF != 0 { return u9f8f(m, left - 15, a, x, y, n | f & !NZ); }
    return u9f88(m, left - 14, a, x, y, n | f & !NZ);
}

pub(super) fn u9f88(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 13 { return out(m, left, a, x, y, f, 0x9F88); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F88 LDA $9F92,Y
    let t = m.p(y + 0x01F92); left -= (y + 0x92 >> 8) as i32;
    a = t; n = t;
    // 9F8B LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9F8C LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9F8D LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    // 9F8E LSR A
    let t = a; c = t & 1; let t = t >> 1; a = t; n = t;
    return u9f8f(m, left - 12, a, x, y, n | c << 16 | f & V);
}

/// Song_ShapeVolume@ReturnValue
pub(super) fn u9f8f(m: &mut Bus, mut left: i32, mut a: u32, mut x: u32, mut y: u32, f: u32) {
    if left < 8 { return out(m, left, a, x, y, f, 0x9F8F); }
    let (mut n, mut c, mut v) = (f & NZ, f >> 16 & 1, f & V);
    // 9F8F ORA #$90
    let t = 0x90;
    a |= t; n = a;
    // 9F91 RTS
    let Some(t) = m.pull_return() else { return out(m, left - 2, a, x, y, n | f & !NZ, 0x9F91) }; return to(m, left - 8, a, x, y, n | f & !NZ, t);
}
