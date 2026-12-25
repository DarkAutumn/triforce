//! `cargo run --release -p units -- write|check|write-each`: writes zcore's units from the ROM (`units`), or says which
//! of the committed files differ from what it would write. `write-each` makes every instruction a unit of its own, for a
//! proof in a scratch checkout (`crates/zcore/tests/units.rs`); never committed.

use anyhow::{Context, Result, bail, ensure};
use std::path::Path;

fn main() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize()?;
    let rom = std::fs::read(paths::rom_path(&root).map_err(anyhow::Error::msg)?)?;
    let mut units = units::Units::read(&root, rom.get(16..).context("no iNES file")?)?;
    let verb = std::env::args().nth(1);
    if verb.as_deref() == Some("write-each") {
        units.each_instruction();
    }
    let files = units.files()?;
    let folder = units::folder(&root);
    match verb.as_deref() {
        Some("write" | "write-each") => {
            for (name, text) in &files {
                std::fs::write(folder.join(name), text)?;
            }
            println!("{} units, {} lines", units.list()?.len(), files.values().map(|t| t.lines().count()).sum::<usize>());
        }
        Some("check") => {
            let stale = units::stale(&folder, &files);
            ensure!(stale.is_empty(), "not what the ROM gives: {}", stale.join(", "));
        }
        _ => bail!("units write | check | write-each"),
    }
    Ok(())
}
