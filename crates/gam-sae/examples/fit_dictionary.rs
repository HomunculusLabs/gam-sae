//! Fit a dictionary to stored activations and score it on held-out rows.
//!
//! ```text
//! fit_dictionary BLOCKS BLOCK_SIZE ACTIVE TRAIN.npy EVAL.npy
//! ```

use gam_sae::dictionary::{DictionaryConfig, fit};
use gam_sae::rows::{NpyShards, Rows};
use std::time::Instant;

fn main() -> Result<(), String> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [blocks, block_size, active, train, eval] = &arguments[..] else {
        return Err("usage: fit_dictionary BLOCKS BLOCK_SIZE ACTIVE TRAIN.npy EVAL.npy".to_string());
    };
    let number = |text: &str| text.parse::<usize>().map_err(|error| format!("{text}: {error}"));
    let config = DictionaryConfig::new(number(blocks)?, number(block_size)?, number(active)?);
    let train = NpyShards::open(&[train])?;
    let eval = NpyShards::open(&[eval])?;
    println!("train {} x {}, held out {}", train.len(), train.width(), eval.len());
    let start = Instant::now();
    let fitted = fit(&train, &config)?;
    let seconds = start.elapsed().as_secs_f64();
    println!(
        "{} passes in {seconds:.1} s, {:.2} s each",
        fitted.errors.len(),
        seconds / fitted.errors.len() as f64
    );
    println!("explained in training rows: {:.6}", fitted.explained_variance());
    println!(
        "explained in held-out rows: {:.6}",
        fitted.dictionary.explained_variance(&eval)?
    );
    Ok(())
}
