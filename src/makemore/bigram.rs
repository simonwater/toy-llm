#[cfg(test)]
mod test {
    use crate::{makemore::weight_picker::WeightPicker, utils};
    use std::collections::HashMap;

    #[test]
    fn test_read_data() {
        let lines = utils::lines("names.txt").expect("open file error");
        let mut freq_map = HashMap::with_capacity(16);
        for line in lines {
            let word = line.expect("read word error");
            let chs = bi_strs(&word);

            for win in chs.windows(2) {
                *freq_map
                    .entry((win[0].to_owned(), win[1].to_owned()))
                    .or_insert(0) += 1usize;
            }
        }

        let items: Vec<((String, String), usize)> = freq_map.into_iter().collect();
        //items.sort_by(|a, b| b.1.cmp(&a.1));

        // 频率矩阵
        let mut freq_matrix: Vec<Vec<usize>> = vec![vec![0; 27]; 27];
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
            freq_matrix[s_i][e_i] += cnt;
        }

        let names_cnt = 20;
        let min_len = 4;
        for _ in 0..names_cnt {
            let mut cur_idx = 0usize; // 索引0作为开头
            let mut name = String::with_capacity(8);
            loop {
                let nexts = &freq_matrix[cur_idx];
                let picker = WeightPicker::new(nexts).expect("weight picker error");
                cur_idx = picker.pick_index();
                if cur_idx == 0 {
                    if name.len() < min_len {
                        // 生成名称长度不够直接继续
                        continue;
                    }

                    println!("{}", name);
                    break;
                }
                let offset = (cur_idx - 1) as u8;
                name.push((b'a' + offset) as char);
            }
        }
    }

    pub fn bi_strs(word: &str) -> Vec<&str> {
        let mut chs = Vec::with_capacity(word.len() + 2);
        chs.push("<S>");
        for i in 0..word.len() {
            chs.push(&word[i..=i]);
        }
        chs.push("<E>");
        chs
    }
}
