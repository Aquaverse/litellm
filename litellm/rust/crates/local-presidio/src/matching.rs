//! Request-local literal replay and standard keyword matches in source character offsets.
use crate::aliases::latin;
use aho_corasick::{AhoCorasick, AhoCorasickKind, BuildError};
use std::collections::BTreeMap;

type Span = (usize, usize);

/// Boundary checks apply to the two ends of a literal independently.
struct Boundary {
    left: bool,
    right: bool,
    short: bool,
}

/// A single ordered pattern set, shared by the fields of one policy or alias map.
pub struct TextIndex {
    matcher: AhoCorasick,
    rules: Vec<Boundary>,
}

impl TextIndex {
    pub fn new(keys: &[String]) -> Result<Self, BuildError> {
        let matcher = AhoCorasick::builder()
            .kind(Some(AhoCorasickKind::ContiguousNFA))
            .build(keys)?;
        let rules = keys
            .iter()
            .map(|key| Boundary {
                left: key.chars().next().is_some_and(latin),
                right: key.chars().next_back().is_some_and(latin),
                short: key.len() <= 3 && key.bytes().all(|b| b.is_ascii_alphanumeric()),
            })
            .collect();
        Ok(Self { matcher, rules })
    }

    pub fn literals(&self, text: &str) -> Vec<Span> {
        // A longer alternative can fail its boundary while a shorter one remains valid.
        let mut longest = BTreeMap::<usize, usize>::new();
        for hit in self.matcher.find_overlapping_iter(text) {
            let rule = &self.rules[hit.pattern().as_usize()];
            let (start, end) = (hit.start(), hit.end());
            if start == end
                || (rule.left && text[..start].chars().next_back().is_some_and(latin))
                || (rule.right && text[end..].chars().next().is_some_and(latin))
            {
                continue;
            }
            let best = longest.entry(start).or_default();
            *best = (*best).max(end);
        }
        let mut result = Vec::with_capacity(longest.len());
        let (mut cursor, mut chars) = (0, 0);
        for (start, end) in longest {
            if start < cursor {
                continue;
            }
            let left = chars + text[cursor..start].chars().count();
            chars = left + text[start..end].chars().count();
            result.push((left, chars));
            cursor = end;
        }
        result
    }

    /// Other Unicode clusters require the full NFKC and case folding path.
    pub fn keywords(&self, text: &str) -> Option<Vec<Vec<Span>>> {
        let mut normalized = String::with_capacity(text.len());
        let mut offsets = Vec::with_capacity(text.len());
        for (i, c) in text.chars().enumerate() {
            let value = match c {
                ' ' | '\t' | '\u{200b}' | '\u{feff}' => continue,
                '！'..='～' => char::from_u32(c as u32 - 0xfee0)?,
                '!'..='~' | '\r' | '\n' | '、' | '。' | '\u{4e00}'..='\u{9fff}' => c,
                _ => return None,
            };
            normalized.push(value.to_ascii_lowercase());
            offsets.resize(normalized.len(), i);
        }
        let bytes = normalized.as_bytes();
        let boundary = |pos: usize| {
            pos == 0
                || pos == bytes.len()
                || offsets[pos - 1] + 1 < offsets[pos]
                || !bytes[pos - 1].is_ascii_alphanumeric()
                || !bytes[pos].is_ascii_alphanumeric()
        };
        let mut result = vec![Vec::new(); self.rules.len()];
        // Avoid materializing an unbounded cross product of overlapping keys in Python.
        const MAX_BATCH_HITS: usize = 65_536;
        for (i, hit) in self.matcher.find_overlapping_iter(&normalized).enumerate() {
            if i >= MAX_BATCH_HITS {
                return None;
            }
            let k = hit.pattern().as_usize();
            let (start, end) = (hit.start(), hit.end());
            if start != end && (!self.rules[k].short || (boundary(start) && boundary(end))) {
                result[k].push((offsets[start], offsets[end - 1] + 1));
            }
        }
        Some(result)
    }
}

#[cfg(test)]
mod tests {
    use super::TextIndex;
    use rstest::rstest;

    #[rstest]
    fn replay_uses_the_longest_valid_alternative() {
        let index =
            TextIndex::new(&["abc".into(), "abc-de".into(), "de".into(), "李".into()]).unwrap();
        assert_eq!(
            index.literals("😀abc-de abc-def 李李 éabc"),
            vec![(1, 7), (8, 11), (16, 17), (17, 18)]
        );
    }

    #[rstest]
    fn keywords_keep_gaps_overlaps_and_rule_order() {
        let index = TextIndex::new(&["项目项目".into(), "abc".into(), "项目".into()]).unwrap();
        assert_eq!(
            index.keywords("Xabc Ａb\tＣ 项目项目项目"),
            Some(vec![
                vec![(10, 14), (12, 16)],
                vec![(5, 9)],
                vec![(10, 12), (12, 14), (14, 16)]
            ])
        );
    }

    #[rstest]
    fn excessive_overlaps_fall_back_without_partial_results() {
        let index = TextIndex::new(&["aaaa".into(), "aaaaa".into()]).unwrap();
        assert!(index.keywords(&"a".repeat(40_000)).is_none());
    }

    #[rstest]
    #[case::combining("e\u{301}")]
    #[case::expansion("ß")]
    fn unsupported_clusters_require_full_normalization(#[case] text: &str) {
        assert!(
            TextIndex::new(&["ss".into()])
                .unwrap()
                .keywords(text)
                .is_none()
        );
    }
}
