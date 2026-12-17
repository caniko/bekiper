use std::path::PathBuf;

use bekiper_methods::recipe::Recipe;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    version,
    about = "Reproduce behavioural scoring from a resolved trial recipe"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Run {
        #[arg(long)]
        recipe: PathBuf,
        #[arg(long)]
        pose: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
}

fn main() -> bekiper_core::error::Result<()> {
    let Command::Run { recipe, pose, out } = Cli::parse().command;
    let recipe = Recipe::from_toml(&std::fs::read_to_string(recipe)?)?;
    bekiper_methods::run(&recipe, &pose)?.write_to(&out)
}
