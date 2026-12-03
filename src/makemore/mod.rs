mod weight_picker;

use std::{
    fs::File,
    io::{self, BufRead},
    path::Path,
};

pub fn lines<P: AsRef<Path>>(path: P) -> io::Result<io::Lines<io::BufReader<File>>> {
    let file = File::open(path)?;
    Ok(io::BufReader::new(file).lines())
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

#[cfg(test)]
mod test {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn test_read_data() {
        let lines = lines("names.txt").expect("open file error");
        let mut freq_map = HashMap::with_capacity(16);
        for line in lines {
            let word = line.expect("read word error");
            let chs = bi_strs(&word);

            for win in chs.windows(2) {
                *freq_map
                    .entry((win[0].to_owned(), win[1].to_owned()))
                    .or_insert(0) += 1;
            }
        }

        let mut items: Vec<((String, String), i32)> = freq_map.into_iter().collect();
        items.sort_by(|a, b| b.1.cmp(&a.1));
        for e in items.iter().take(20) {
            println!("{:?}", e);
        }
    }
}
