use std::path::Path;

use anyhow::Result;

pub struct MLPModel {}

impl MLPModel {
    pub fn new() -> Self {
        Self {}
    }

    pub fn train<P: AsRef<Path>>(&mut self, path: P) -> Result<()> {
        Ok(())
    }

    pub fn predict(&self) -> Result<String> {
        Ok("".into())
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_read_data() {
        let mut model = MLPModel::new();
        model.train("names.txt").expect("model training error");
    }
}
