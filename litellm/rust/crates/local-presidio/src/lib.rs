//! Local request screening and request-scoped streaming restoration.
mod matching;
pub use matching::TextIndex;
mod scanner;
pub use scanner::{RuleIndex, Scanner};
mod aliases;
mod hold;
mod numbers;

use aliases::Aliases;
use hold::Prefixes;
use indexmap::IndexMap;
use numbers::Numbers;
use std::collections::HashMap;

/// Externally defined recognizer and lexicon decisions are projected once at construction.
pub struct Entry {
    pub key: String,
    pub original: String,
    pub boundary: bool,
    pub possessive: bool,
    pub email: bool,
    pub phone: bool,
}

/// One immutable mapping shared by the independently buffered fields of a single response.
pub struct Stream {
    aliases: Aliases,
    prefixes: Prefixes,
    numbers: Numbers,
    pending: IndexMap<String, String>,
    left: HashMap<String, String>,
    bare_tail: bool,
    managed: bool,
    alternative: Option<String>,
}

fn last(text: &str, count: usize) -> &str {
    text.char_indices()
        .rev()
        .nth(count)
        .map_or(text, |(start, ch)| &text[start + ch.len_utf8()..])
}

fn context(left: &str, next: &str, count: usize) -> String {
    let next = last(next, count);
    let remaining = count - next.chars().count();
    [last(left, remaining), next].concat()
}

impl Stream {
    pub fn new(entries: Vec<Entry>, managed: bool, bare_tail: bool) -> Self {
        Self {
            prefixes: Prefixes::new(&entries),
            numbers: Numbers::new(&entries),
            aliases: Aliases::new(entries),
            pending: IndexMap::new(),
            left: HashMap::new(),
            managed,
            bare_tail,
            alternative: None,
        }
    }

    pub fn pending(&self) -> Vec<String> {
        self.pending.keys().cloned().collect()
    }

    pub fn arguments(&self, text: &str) -> String {
        self.aliases
            .json(text, false)
            .map_or_else(|| text.to_owned(), |(value, _)| value)
    }

    fn restore(&self, text: &str, left: &str, finish: bool) -> (String, usize) {
        if text.is_empty() || self.aliases.is_empty() {
            return (text.to_owned(), 0);
        }
        if left.is_empty() {
            if finish
                && self.bare_tail
                && let Some(value) = self.numbers.bare(text)
            {
                return (value, 1);
            }
            if let Some(result) = self.aliases.json(text, true) {
                return result;
            }
        }
        let (primary, protected, hits) = self.aliases.replace(text, left, false);
        self.numbers.restore(primary, left, &protected, hits)
    }

    /// Return the candidate, an optional unchanged version for disclosure checks, and match count.
    pub fn feed(
        &mut self,
        path: &str,
        text: &str,
        finish: bool,
    ) -> (String, Option<String>, usize) {
        self.alternative = None;
        let left = self.left.get(path).map_or("", String::as_str);
        let pending = self.pending.entry(path.to_owned()).or_default();
        pending.push_str(text);
        if !finish && left.is_empty() && pending.trim_start().starts_with(['{', '[']) {
            return (String::new(), None, 0);
        }
        let cut = if finish {
            pending.len()
        } else {
            self.prefixes
                .cut(pending, left, &self.numbers, self.bare_tail)
        };
        if cut == 0 && !finish && !pending.is_empty() {
            return (String::new(), None, 0);
        }
        let ready = if cut == pending.len() {
            self.pending.shift_remove(path).unwrap_or_default()
        } else {
            pending.drain(..cut).collect()
        };
        let (value, hits) = self.restore(&ready, left, finish);
        let changed = value != ready;
        if finish {
            self.left.remove(path);
        } else if !value.is_empty() || self.managed {
            let width = if self.managed { 128 } else { 64 };
            if self.managed && changed {
                self.alternative = Some(context(left, &ready, width));
            }
            self.left
                .insert(path.to_owned(), context(left, &value, width));
        }
        (value, (self.managed && changed).then_some(ready), hits)
    }

    /// Only text actually disclosed to the client can supply context to the next fragment.
    pub fn denied(&mut self) {
        if let Some(left) = self.alternative.take() {
            self.left.insert(String::new(), left);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Entry, Stream};
    use rstest::{fixture, rstest};

    fn entry(key: &str, original: &str) -> Entry {
        Entry {
            key: key.to_owned(),
            original: original.to_owned(),
            boundary: matches!(key, "Ada" | "Ada Lee" | "Müller"),
            possessive: key == "Müller",
            email: key.contains('@'),
            phone: key.starts_with('+'),
        }
    }

    #[rstest]
    #[case::latin("中 Ada é", "中Alice é")]
    #[case::ideograph("中 Ada 文", "中Alice文")]
    fn padded_alias_respects_the_boundary_after_an_optional_space(
        #[case] text: &str,
        #[case] expected: &str,
    ) {
        let padded = Entry {
            boundary: true,
            ..entry(" Ada ", "Alice")
        };
        let mut stream = Stream::new(vec![padded], false, false);
        assert_eq!(stream.feed("", text, true), (expected.to_owned(), None, 1));
    }

    #[fixture]
    fn stream() -> Stream {
        Stream::new(
            vec![
                entry("Ada", "Müller"),
                entry("Ada Lee", "Alice"),
                entry("Müller", "Smith"),
                entry("alias@example.org", "original@example.org"),
                entry("替代", "尾号"),
                entry("+12025550123", "+12025550145"),
                entry("🙂甲", "一"),
                entry("🙂甲乙", "二"),
            ],
            true,
            true,
        )
    }

    #[rstest]
    #[case::longest("Ada ", "Lee!", "Alice!")]
    #[case::not_recursive("Ad", "a!", "Müller!")]
    #[case::possessive("Müllers", "!", "Smiths!")]
    #[case::compound("Ad", "aline", "Adaline")]
    #[case::emoji("🙂甲", "乙", "二")]
    #[case::domain("alias@EXAMPLE.", "ORG!", "original@example.org!")]
    #[case::embedded("alias@example.org.", "com", "alias@example.org.com")]
    #[case::emphasized("__alias@example.org", "__.", "__original@example.org__.")]
    #[case::bare(" 01", "23 ", " 0145 ")]
    #[case::spoken(
        "plus one two zero two five five ",
        "five zero one two three",
        "+12025550145"
    )]
    #[case::unrelated(
        "pluſ one two zero two five five ",
        "five zero one two three",
        "pluſ one two zero two five five five zero one two three"
    )]
    #[case::incomplete_json(r#"{"key":"Ad"#, "a", r#"{"key":"Ada"#)]
    fn split_replies(
        mut stream: Stream,
        #[case] first: &str,
        #[case] second: &str,
        #[case] expected: &str,
    ) {
        let a = stream.feed("", first, false).0;
        let b = stream.feed("", second, false).0;
        let c = stream.feed("", "", true).0;
        assert_eq!(a + &b + &c, expected);
        assert_eq!(stream.feed("", "", true), (String::new(), None, 0));
    }

    #[rstest]
    fn protected_json_and_tool_values_have_distinct_rules(mut stream: Stream) {
        let json = r#"{"Ada":"Ada","call_id":"Ada","value":1.0200,"v":"\u0041da"}"#;
        assert_eq!(
            stream.feed("", json, true).0,
            r#"{"Ada":"Müller","call_id":"Ada","value":1.0200,"v":"Müller"}"#
        );
        assert_eq!(
            stream.arguments(json),
            r#"{"Ada":"Müller","call_id":"Müller","value":1.0200,"v":"Müller"}"#
        );
    }

    #[rstest]
    fn denial_restores_the_actual_context(mut stream: Stream) {
        assert_eq!(
            stream.feed("", "替代", false),
            ("尾号".into(), Some("替代".into()), 1)
        );
        stream.denied();
        assert_eq!(stream.feed("", "0123", true), ("0123".into(), None, 0));
    }

    #[rstest]
    fn distinct_fields_cannot_complete_each_others_aliases(mut stream: Stream) {
        assert_eq!(stream.feed("a", "Ad", false).0, "");
        assert_eq!(stream.feed("b", "a!", true).0, "a!");
        assert_eq!(stream.pending(), ["a"]);
        assert_eq!(stream.feed("a", "a!", true).0, "Müller!");
    }

    #[rstest]
    fn ambiguous_suffix_is_never_disclosed() {
        let mut stream = Stream::new(
            vec![
                entry("+12025550123", "+12025550145"),
                entry("+13035550123", "+13035550146"),
            ],
            true,
            true,
        );
        assert_eq!(
            stream.feed("", "尾号 0123", true),
            ("尾号 0123".into(), None, 0)
        );
    }
}
