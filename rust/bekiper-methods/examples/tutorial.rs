use std::{fs, path::Path};

use bekiper_methods::{export::Outputs, recipe::Recipe};

#[cfg(not(test))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [recipe, pose, out] = args.as_slice() else {
        return Err("usage: tutorial RECIPE POSE FRESH_OUT".into());
    };
    let result = rerun(Path::new(recipe), Path::new(pose), Path::new(out))?;
    println!("Prepared {} samples", result.augmented.height());
    Ok(())
}

pub fn rerun(recipe: &Path, pose: &Path, out: &Path) -> bekiper_core::error::Result<Outputs> {
    let recipe = Recipe::from_toml(&fs::read_to_string(recipe)?)?;
    let result = bekiper_methods::run(&recipe, pose)?;
    result.write_to(out)?;
    Ok(result)
}
