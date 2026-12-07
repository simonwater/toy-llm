use anyhow::{Result, bail};

pub struct WeightPicker {
    bounds: Vec<usize>,
    total: usize,
}

impl WeightPicker {
    pub fn new(weights: &[usize]) -> Result<Self> {
        if weights.is_empty() {
            bail!("weights can not be empty")
        }
        let mut total = 0;
        let mut bounds = Vec::with_capacity(weights.len());
        for w in weights {
            total += w;
            bounds.push(total);
        }
        if total == 0 {
            bail!("total weight must be greater than 0");
        }
        Ok(Self { bounds, total })
    }

    pub fn pick_index(&self) -> usize {
        let target = rand::random_range(1..=self.total); // [1..total]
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picker_test() {
        let picker = WeightPicker::new(&[6, 3, 1]).expect("WeightPicker init error");
        let mut counter = vec![0usize; 3];
        for _ in 0..10000 {
            let idx = picker.pick_index();
            counter[idx] += 1;
        }
        // 0接近60%
        // 1接近30%
        // 2接近10%
        println!("{:?}", counter);
    }
}
