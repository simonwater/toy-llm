use anyhow::{Result, bail};

/// [1, 3, 3, 1]
/// [0, 3, 6, 7]
pub struct WeightPicker {
    bounds: Vec<i32>,
    total: i32,
}

impl WeightPicker {
    pub fn new(weights: Vec<i32>) -> Result<Self> {
        if weights.is_empty() {
            bail!("weights can not be empty")
        }
        let mut total = 0;
        let mut bounds = Vec::with_capacity(weights.len());
        for w in weights {
            total += w;
            bounds.push(total - 1);
        }
        Ok(Self { bounds, total })
    }

    pub fn pick_index(&self) -> usize {
        let target = rand::random_range(0..self.total); // [0..total - 1]
        let mut lo = 0;
        let mut hi = self.bounds.len() - 1;
        let mut ans = 0;
        while lo <= hi {
            let mid = lo + ((hi - lo) >> 1);
            let mid_val = self.bounds[mid];
            if mid_val >= target {
                ans = mid;
                if mid == 0 {
                    break;
                }
                hi = mid - 1;
            } else {
                lo = mid + 1;
            }
        }

        ans
    }
}
