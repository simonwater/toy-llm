use crate::{WeightPicker, utils};
use anyhow::{Result, bail};
use std::{collections::HashMap, path::Path};

pub struct BigramModel {
    bi_freq_matrix: [[usize; 27]; 27],
    bi_prop_matrix: [[f64; 27]; 27],
}

impl BigramModel {
    pub fn new() -> Self {
        Self {
            bi_freq_matrix: [[0; 27]; 27],
            bi_prop_matrix: [[0f64; 27]; 27],
        }
    }

    pub fn train<P: AsRef<Path>>(&mut self, path: P) -> Result<()> {
        // 读取文件
        let lines = utils::read_lines(path)?;
        // 转换数据
        let bi_freq_map = self.get_bi_freq_map(lines)?;
        // 初始化频率矩阵
        self.init_bi_matrix(bi_freq_map)?;
        Ok(())
    }

    pub fn predict(&self, min_len: usize) -> Result<String> {
        let mut cur_idx = 0usize; // 索引0作为开头
        let mut name = String::with_capacity(8);
        loop {
            let nexts = &self.bi_freq_matrix[cur_idx];
            let picker = WeightPicker::new(nexts)?;
            cur_idx = picker.pick_index();
            if cur_idx == 0 {
                if name.len() < min_len {
                    // 生成名称长度不够直接继续生成
                    continue;
                }
                break;
            }
            let offset = (cur_idx - 1) as u8;
            name.push((b'a' + offset) as char);
        }

        Ok(name)
    }

    pub fn likelihood_loss<P: AsRef<Path>>(&mut self, path: P) -> Result<f64> {
        let lines = utils::read_lines(path)?;
        let mut log_likelihood = 0.0;
        let mut n = 0;
        for line in lines {
            let word = line?;
            let chs = Self::bi_chars(&word);
            for win in chs.windows(2) {
                let ix1 = ((win[0] as u8) - b'`') as usize;
                let ix2 = ((win[1] as u8) - b'`') as usize;
                let prop = self.bi_prop_matrix[ix1][ix2];
                let logporp = prop.ln();
                log_likelihood += logporp;
                n += 1;
            }
        }

        Ok(-log_likelihood / (n as f64))
    }

    fn init_bi_matrix(&mut self, bi_freq_map: HashMap<(char, char), usize>) -> Result<()> {
        let items: Vec<((char, char), usize)> = bi_freq_map.into_iter().collect();
        for ((s, e), cnt) in items {
            let s_i = ((s as u8) - b'`') as usize;
            let e_i = ((e as u8) - b'`') as usize;
            self.bi_freq_matrix[s_i][e_i] += cnt;
        }

        for (i, row) in self.bi_freq_matrix.iter().enumerate() {
            let total: f64 = row.iter().sum::<usize>() as f64;
            if total == 0.0 {
                bail!("The sum of the {i}th row is 0; normalization is not possible.")
            }

            for (j, val) in row.iter().enumerate() {
                self.bi_prop_matrix[i][j] = (*val as f64) / total;
            }
        }

        Ok(())
    }

    // 原始数据转为二元字符频率字典
    fn get_bi_freq_map(&self, lines: utils::FileBufLines) -> Result<HashMap<(char, char), usize>> {
        let mut freq_map = HashMap::with_capacity(16);
        for line in lines {
            let word = line?;
            let chs = Self::bi_chars(&word);

            for win in chs.windows(2) {
                *freq_map
                    .entry((win[0].to_owned(), win[1].to_owned()))
                    .or_insert(0) += 1usize;
            }
        }

        Ok(freq_map)
    }

    fn bi_chars(word: &str) -> Vec<char> {
        let mut chs = Vec::with_capacity(word.len() + 2);
        chs.push('`');
        for c in word.chars() {
            chs.push(c);
        }
        chs.push('`');
        chs
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_read_data() {
        let mut model = BigramModel::new();
        model.train("names.txt").expect("model training error");
        let loss = model
            .likelihood_loss("names.txt")
            .expect("likelihood loss handle error");

        println!("loss: {:?}", loss);
        let names_cnt = 20;
        let min_len = 4;
        for _ in 0..names_cnt {
            let name = model.predict(min_len).expect("predict data error");
            println!("{}", name);
        }
    }
}
