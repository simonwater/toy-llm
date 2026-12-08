use crate::{WeightPicker, utils};
use anyhow::Result;
use std::{collections::HashMap, path::Path};

pub struct Bigram {
    bi_matrix: [[usize; 27]; 27],
}

impl Bigram {
    pub fn new() -> Self {
        Self {
            bi_matrix: [[0; 27]; 27],
        }
    }

    pub fn train<P: AsRef<Path>>(&mut self, path: P) -> Result<()> {
        // 读取文件
        let lines = utils::read_lines(path)?;
        // 转换数据
        let bi_freq_map = self.get_bi_freq_map(lines)?;
        // 初始化频率矩阵
        self.init_freq_matrix(bi_freq_map);
        Ok(())
    }

    pub fn predict(&self, min_len: usize) -> Result<String> {
        let mut cur_idx = 0usize; // 索引0作为开头
        let mut name = String::with_capacity(8);
        loop {
            let nexts = &self.bi_matrix[cur_idx];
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

    fn init_freq_matrix(&mut self, bi_freq_map: HashMap<(String, String), usize>) {
        let items: Vec<((String, String), usize)> = bi_freq_map.into_iter().collect();
        for ((s, e), cnt) in items {
            let s_i = if s.as_str() == "<S>" {
                0
            } else {
                (s.as_bytes()[0] - b'a' + 1) as usize
            };

            let e_i = if e.as_str() == "<E>" {
                0
            } else {
                (e.as_bytes()[0] - b'a' + 1) as usize
            };
            self.bi_matrix[s_i][e_i] += cnt;
        }
    }

    fn get_bi_freq_map(
        &self,
        lines: utils::FileBufLines,
    ) -> Result<HashMap<(String, String), usize>> {
        let mut freq_map = HashMap::with_capacity(16);
        for line in lines {
            let word = line?;
            let chs = Self::bi_strs(&word);

            for win in chs.windows(2) {
                *freq_map
                    .entry((win[0].to_owned(), win[1].to_owned()))
                    .or_insert(0) += 1usize;
            }
        }

        Ok(freq_map)
    }

    fn bi_strs(word: &str) -> Vec<&str> {
        let mut chs = Vec::with_capacity(word.len() + 2);
        chs.push("<S>");
        for i in 0..word.len() {
            chs.push(&word[i..=i]);
        }
        chs.push("<E>");
        chs
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_read_data() {
        let mut model = Bigram::new();
        model.train("names.txt").expect("model training error");
        let names_cnt = 20;
        let min_len = 4;
        for _ in 0..names_cnt {
            let name = model.predict(min_len).expect("predict data error");
            println!("{}", name);
        }
    }
}
