//! Immutable request indexes. Candidate IDs follow rule order, independent of text order.
use aho_corasick::AhoCorasick;
use regex::{Regex, RegexSet};
use std::collections::HashSet;

/// Necessary conditions for each group of address expressions.
pub struct AddressIndex(RegexSet);

impl AddressIndex {
    pub fn new(patterns: Vec<String>) -> Result<Self, regex::Error> {
        RegexSet::new(patterns).map(Self)
    }

    pub fn matches(&self, text: &str) -> Vec<usize> {
        if text.contains(['İ', 'ı']) {
            return (0..self.0.len()).collect();
        }
        self.0.matches(text).iter().collect()
    }
}

/// Literal alternatives are ORed within each rule. Unindexed rules always run.
struct Credentials {
    matcher: AhoCorasick,
    owners: Vec<usize>,
    defaults: Vec<bool>,
}

impl Credentials {
    fn new(groups: Vec<Vec<String>>) -> Result<Self, aho_corasick::BuildError> {
        let defaults = groups.iter().map(Vec::is_empty).collect();
        let mut owners = Vec::new();
        let mut words = Vec::new();
        for (id, group) in groups.into_iter().enumerate() {
            for word in group {
                owners.push(id);
                words.push(word);
            }
        }
        let matcher = AhoCorasick::builder()
            .ascii_case_insensitive(true)
            .build(words)?;
        Ok(Self {
            matcher,
            owners,
            defaults,
        })
    }

    fn matches(&self, text: &str) -> Vec<usize> {
        // CPython IGNORECASE also accepts these non-ASCII variants of ASCII letters.
        if text.contains(['İ', 'ı', 'ſ', 'K']) {
            return (0..self.defaults.len()).collect();
        }
        let mut selected = self.defaults.clone();
        for hit in self.matcher.find_overlapping_iter(text) {
            selected[self.owners[hit.pattern().as_usize()]] = true;
        }
        selected
            .into_iter()
            .enumerate()
            .filter_map(|(id, hit)| hit.then_some(id))
            .collect()
    }
}

/// Compiled once per rule set. No request text or detection results are cached.
pub struct Scanner {
    de: HashSet<String>,
    en: HashSet<String>,
    words: Regex,
    document: Regex,
    credentials: Credentials,
}

impl Scanner {
    pub fn new(
        de: Vec<String>,
        en: Vec<String>,
        document: &str,
        groups: Vec<Vec<String>>,
    ) -> Result<Self, String> {
        // Python word boundaries include numbers and exclude combining marks.
        let pattern = format!(
            r"(?:^|[^\p{{L}}\p{{N}}_])(?:(?i:{document})(?:$|[^\p{{L}}\p{{N}}_])|(?:Herrn|Herr|Frau)[ \t]+[A-ZÄÖÜ])"
        );
        Ok(Self {
            de: de.into_iter().collect(),
            en: en.into_iter().collect(),
            words: Regex::new(r"[\p{L}\p{N}_]+").map_err(|e| e.to_string())?,
            document: Regex::new(&pattern).map_err(|e| e.to_string())?,
            credentials: Credentials::new(groups).map_err(|e| e.to_string())?,
        })
    }

    pub fn language(&self, text: &str) -> (&'static str, bool) {
        let zh = text.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c));
        if text.contains(['ä', 'ö', 'ü', 'ß', 'Ä', 'Ö', 'Ü']) {
            return (if zh { "zh" } else { "de" }, true);
        }
        let normalized;
        let text = if text.contains(['İ', 'ı', 'ſ', 'K', 'ẞ']) {
            normalized = text
                .replace(['İ', 'ı'], "i")
                .replace('ſ', "s")
                .replace('K', "k")
                .replace('ẞ', "ß");
            &normalized
        } else {
            text
        };
        let document = self.document.is_match(text);
        if document && zh {
            return ("zh", true);
        }
        let mut de = 0;
        let mut en = 0;
        let lower = text.to_ascii_lowercase();
        for word in self.words.find_iter(&lower) {
            de += usize::from(self.de.contains(word.as_str()));
            en += usize::from(self.en.contains(word.as_str()));
        }
        let german = de >= 3 && de > en;
        let lang = if zh {
            "zh"
        } else if german {
            "de"
        } else {
            "en"
        };
        (lang, document || german)
    }

    pub fn credentials(&self, text: &str) -> Vec<usize> {
        self.credentials.matches(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    #[rstest]
    #[case::shared_and_overlapping("TOKEN", vec![0, 1, 2, 3])]
    #[case::unindexed("plain", vec![1])]
    #[case::unicode_case("toKen", vec![0, 1, 2, 3])]
    fn candidate_order(#[case] text: &str, #[case] expected: Vec<usize>) {
        let rules = Credentials::new(vec![
            vec!["ken".into()],
            vec![],
            vec!["token".into()],
            vec!["ken".into()],
        ])
        .unwrap();
        assert_eq!(rules.matches(text), expected);
    }

    #[rstest]
    #[case::mixed("中文 der der der", ("zh", true))]
    #[case::tie("der der der the the the", ("en", false))]
    #[case::combining("der der der\u{301}", ("de", true))]
    #[case::numeric("der der der²", ("en", false))]
    #[case::title("Herr A", ("en", true))]
    #[case::document("Steuer-ID", ("en", true))]
    fn language(#[case] text: &str, #[case] expected: (&str, bool)) {
        let scanner =
            Scanner::new(vec!["der".into()], vec!["the".into()], "steuer-id", vec![]).unwrap();
        assert_eq!(scanner.language(text), expected);
    }
}
