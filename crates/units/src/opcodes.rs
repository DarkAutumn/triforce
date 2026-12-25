//! The 6502's official instructions, as the game uses them.

/// What an instruction does.
#[rustfmt::skip]
#[allow(clippy::upper_case_acronyms)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Instr {
    ADC, AND, ASL, BCC, BCS, BEQ, BIT, BMI, BNE, BPL, BRK, BVC, BVS, CLC,
    CLD, CLI, CLV, CMP, CPX, CPY, DEC, DEX, DEY, EOR, INC, INX, INY, JMP,
    JSR, LDA, LDX, LDY, LSR, NOP, ORA, PHA, PHP, PLA, PLP, ROL, ROR, RTI,
    RTS, SBC, SEC, SED, SEI, STA, STX, STY, TAX, TAY, TSX, TXA, TXS, TYA,
    /// Not an official instruction.
    Other,
}

/// How it finds its operand. `JSR`'s is [`Mode::Abs`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Imp,
    Acc,
    Imm,
    Rel,
    Zp,
    ZpX,
    ZpY,
    Abs,
    AbsX,
    AbsY,
    IndX,
    IndY,
    Ind,
}

/// Opcode, instruction, mode, and cycles without a page crossing on a read and without a branch taken.
#[rustfmt::skip]
const OFFICIAL: [(u8, Instr, Mode, u32); 151] = [
    (0x00, Instr::BRK, Mode::Imp, 7), (0x01, Instr::ORA, Mode::IndX, 6), (0x05, Instr::ORA, Mode::Zp, 3), (0x06, Instr::ASL, Mode::Zp, 5),
    (0x08, Instr::PHP, Mode::Imp, 3), (0x09, Instr::ORA, Mode::Imm, 2), (0x0A, Instr::ASL, Mode::Acc, 2), (0x0D, Instr::ORA, Mode::Abs, 4),
    (0x0E, Instr::ASL, Mode::Abs, 6), (0x10, Instr::BPL, Mode::Rel, 2), (0x11, Instr::ORA, Mode::IndY, 5), (0x15, Instr::ORA, Mode::ZpX, 4),
    (0x16, Instr::ASL, Mode::ZpX, 6), (0x18, Instr::CLC, Mode::Imp, 2), (0x19, Instr::ORA, Mode::AbsY, 4), (0x1D, Instr::ORA, Mode::AbsX, 4),
    (0x1E, Instr::ASL, Mode::AbsX, 7), (0x20, Instr::JSR, Mode::Abs, 6), (0x21, Instr::AND, Mode::IndX, 6), (0x24, Instr::BIT, Mode::Zp, 3),
    (0x25, Instr::AND, Mode::Zp, 3), (0x26, Instr::ROL, Mode::Zp, 5), (0x28, Instr::PLP, Mode::Imp, 4), (0x29, Instr::AND, Mode::Imm, 2),
    (0x2A, Instr::ROL, Mode::Acc, 2), (0x2C, Instr::BIT, Mode::Abs, 4), (0x2D, Instr::AND, Mode::Abs, 4), (0x2E, Instr::ROL, Mode::Abs, 6),
    (0x30, Instr::BMI, Mode::Rel, 2), (0x31, Instr::AND, Mode::IndY, 5), (0x35, Instr::AND, Mode::ZpX, 4), (0x36, Instr::ROL, Mode::ZpX, 6),
    (0x38, Instr::SEC, Mode::Imp, 2), (0x39, Instr::AND, Mode::AbsY, 4), (0x3D, Instr::AND, Mode::AbsX, 4), (0x3E, Instr::ROL, Mode::AbsX, 7),
    (0x40, Instr::RTI, Mode::Imp, 6), (0x41, Instr::EOR, Mode::IndX, 6), (0x45, Instr::EOR, Mode::Zp, 3), (0x46, Instr::LSR, Mode::Zp, 5),
    (0x48, Instr::PHA, Mode::Imp, 3), (0x49, Instr::EOR, Mode::Imm, 2), (0x4A, Instr::LSR, Mode::Acc, 2), (0x4C, Instr::JMP, Mode::Abs, 3),
    (0x4D, Instr::EOR, Mode::Abs, 4), (0x4E, Instr::LSR, Mode::Abs, 6), (0x50, Instr::BVC, Mode::Rel, 2), (0x51, Instr::EOR, Mode::IndY, 5),
    (0x55, Instr::EOR, Mode::ZpX, 4), (0x56, Instr::LSR, Mode::ZpX, 6), (0x58, Instr::CLI, Mode::Imp, 2), (0x59, Instr::EOR, Mode::AbsY, 4),
    (0x5D, Instr::EOR, Mode::AbsX, 4), (0x5E, Instr::LSR, Mode::AbsX, 7), (0x60, Instr::RTS, Mode::Imp, 6), (0x61, Instr::ADC, Mode::IndX, 6),
    (0x65, Instr::ADC, Mode::Zp, 3), (0x66, Instr::ROR, Mode::Zp, 5), (0x68, Instr::PLA, Mode::Imp, 4), (0x69, Instr::ADC, Mode::Imm, 2),
    (0x6A, Instr::ROR, Mode::Acc, 2), (0x6C, Instr::JMP, Mode::Ind, 5), (0x6D, Instr::ADC, Mode::Abs, 4), (0x6E, Instr::ROR, Mode::Abs, 6),
    (0x70, Instr::BVS, Mode::Rel, 2), (0x71, Instr::ADC, Mode::IndY, 5), (0x75, Instr::ADC, Mode::ZpX, 4), (0x76, Instr::ROR, Mode::ZpX, 6),
    (0x78, Instr::SEI, Mode::Imp, 2), (0x79, Instr::ADC, Mode::AbsY, 4), (0x7D, Instr::ADC, Mode::AbsX, 4), (0x7E, Instr::ROR, Mode::AbsX, 7),
    (0x81, Instr::STA, Mode::IndX, 6), (0x84, Instr::STY, Mode::Zp, 3), (0x85, Instr::STA, Mode::Zp, 3), (0x86, Instr::STX, Mode::Zp, 3),
    (0x88, Instr::DEY, Mode::Imp, 2), (0x8A, Instr::TXA, Mode::Imp, 2), (0x8C, Instr::STY, Mode::Abs, 4), (0x8D, Instr::STA, Mode::Abs, 4),
    (0x8E, Instr::STX, Mode::Abs, 4), (0x90, Instr::BCC, Mode::Rel, 2), (0x91, Instr::STA, Mode::IndY, 6), (0x94, Instr::STY, Mode::ZpX, 4),
    (0x95, Instr::STA, Mode::ZpX, 4), (0x96, Instr::STX, Mode::ZpY, 4), (0x98, Instr::TYA, Mode::Imp, 2), (0x99, Instr::STA, Mode::AbsY, 5),
    (0x9A, Instr::TXS, Mode::Imp, 2), (0x9D, Instr::STA, Mode::AbsX, 5), (0xA0, Instr::LDY, Mode::Imm, 2), (0xA1, Instr::LDA, Mode::IndX, 6),
    (0xA2, Instr::LDX, Mode::Imm, 2), (0xA4, Instr::LDY, Mode::Zp, 3), (0xA5, Instr::LDA, Mode::Zp, 3), (0xA6, Instr::LDX, Mode::Zp, 3),
    (0xA8, Instr::TAY, Mode::Imp, 2), (0xA9, Instr::LDA, Mode::Imm, 2), (0xAA, Instr::TAX, Mode::Imp, 2), (0xAC, Instr::LDY, Mode::Abs, 4),
    (0xAD, Instr::LDA, Mode::Abs, 4), (0xAE, Instr::LDX, Mode::Abs, 4), (0xB0, Instr::BCS, Mode::Rel, 2), (0xB1, Instr::LDA, Mode::IndY, 5),
    (0xB4, Instr::LDY, Mode::ZpX, 4), (0xB5, Instr::LDA, Mode::ZpX, 4), (0xB6, Instr::LDX, Mode::ZpY, 4), (0xB8, Instr::CLV, Mode::Imp, 2),
    (0xB9, Instr::LDA, Mode::AbsY, 4), (0xBA, Instr::TSX, Mode::Imp, 2), (0xBC, Instr::LDY, Mode::AbsX, 4), (0xBD, Instr::LDA, Mode::AbsX, 4),
    (0xBE, Instr::LDX, Mode::AbsY, 4), (0xC0, Instr::CPY, Mode::Imm, 2), (0xC1, Instr::CMP, Mode::IndX, 6), (0xC4, Instr::CPY, Mode::Zp, 3),
    (0xC5, Instr::CMP, Mode::Zp, 3), (0xC6, Instr::DEC, Mode::Zp, 5), (0xC8, Instr::INY, Mode::Imp, 2), (0xC9, Instr::CMP, Mode::Imm, 2),
    (0xCA, Instr::DEX, Mode::Imp, 2), (0xCC, Instr::CPY, Mode::Abs, 4), (0xCD, Instr::CMP, Mode::Abs, 4), (0xCE, Instr::DEC, Mode::Abs, 6),
    (0xD0, Instr::BNE, Mode::Rel, 2), (0xD1, Instr::CMP, Mode::IndY, 5), (0xD5, Instr::CMP, Mode::ZpX, 4), (0xD6, Instr::DEC, Mode::ZpX, 6),
    (0xD8, Instr::CLD, Mode::Imp, 2), (0xD9, Instr::CMP, Mode::AbsY, 4), (0xDD, Instr::CMP, Mode::AbsX, 4), (0xDE, Instr::DEC, Mode::AbsX, 7),
    (0xE0, Instr::CPX, Mode::Imm, 2), (0xE1, Instr::SBC, Mode::IndX, 6), (0xE4, Instr::CPX, Mode::Zp, 3), (0xE5, Instr::SBC, Mode::Zp, 3),
    (0xE6, Instr::INC, Mode::Zp, 5), (0xE8, Instr::INX, Mode::Imp, 2), (0xE9, Instr::SBC, Mode::Imm, 2), (0xEA, Instr::NOP, Mode::Imp, 2),
    (0xEC, Instr::CPX, Mode::Abs, 4), (0xED, Instr::SBC, Mode::Abs, 4), (0xEE, Instr::INC, Mode::Abs, 6), (0xF0, Instr::BEQ, Mode::Rel, 2),
    (0xF1, Instr::SBC, Mode::IndY, 5), (0xF5, Instr::SBC, Mode::ZpX, 4), (0xF6, Instr::INC, Mode::ZpX, 6), (0xF8, Instr::SED, Mode::Imp, 2),
    (0xF9, Instr::SBC, Mode::AbsY, 4), (0xFD, Instr::SBC, Mode::AbsX, 4), (0xFE, Instr::INC, Mode::AbsX, 7),
];

/// The instruction of an opcode, its mode and its cycles.
pub fn official(opcode: u8) -> Option<(Instr, Mode, u32)> {
    OFFICIAL.binary_search_by_key(&opcode, |o| o.0).ok().map(|i| (OFFICIAL[i].1, OFFICIAL[i].2, OFFICIAL[i].3))
}
