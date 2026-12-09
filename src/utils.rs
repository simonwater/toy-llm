use anyhow::{Result, bail};
use std::{
    fs::File,
    io::{self, BufRead},
    path::Path,
};

pub fn random(seed: &mut u64, lo: f64, hi: f64) -> f64 {
    if lo >= hi {
        return lo;
    }
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 32) as f64 / (u32::MAX as f64)) * (hi - lo) + lo
}

pub type FileBufLines = io::Lines<io::BufReader<File>>;
pub fn read_lines<P: AsRef<Path>>(path: P) -> io::Result<FileBufLines> {
    let file = File::open(path)?;
    Ok(io::BufReader::new(file).lines())
}

pub fn one_hot(inputs: &[usize], num_classes: usize) -> Result<Vec<Vec<f64>>> {
    if num_classes == 0 {
        bail!("argument `num_classes` can not be 0");
    }
    if inputs.is_empty() {
        bail!("inputs can not be empty");
    }
    let mut outs = vec![vec![0f64; num_classes]; inputs.len()];
    for (i, &x) in inputs.iter().enumerate() {
        if x >= num_classes {
            bail!("illegal input value: {}", x);
        }
        outs[i][x] = 1.0;
    }

    Ok(outs)
}
