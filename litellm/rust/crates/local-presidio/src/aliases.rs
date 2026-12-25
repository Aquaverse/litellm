//! Ordered, non-recursive literal substitution and lossless edits to complete JSON values.
use crate::{Entry, last};
use regex::Regex;
use std::{borrow::Cow, cmp::Reverse, collections::HashMap, ops::Range, sync::LazyLock};

pub fn lower_domain(value: &str) -> Cow<'_, str> {
    if let Some((local, domain)) = value.rsplit_once('@')
        && domain.is_ascii()
        && domain.bytes().any(|c| c.is_ascii_uppercase())
    {
        return Cow::Owned(format!("{local}@{}", domain.to_ascii_lowercase()));
    }
    Cow::Borrowed(value)
}

pub fn latin(c: char) -> bool {
    matches!(c,'A'..='Z'|'a'..='z'|'À'..='Ö'|'Ø'..='ö'|'ø'..='ÿ'|'0'..='9'|'_')
}

fn lower(c: char) -> bool {
    matches!(c,'a'..='z'|'à'..='ö'|'ø'..='ÿ'|'0'..='9'|'_')
}

fn padded(c: char) -> bool {
    !c.is_ascii() && !c.is_whitespace()
}

fn embedded(before: &str, after: &str, left: &str, email: bool) -> bool {
    let prev = before
        .chars()
        .next_back()
        .or_else(|| left.chars().next_back());
    let mut rest = after.chars();
    let next = rest.next();
    prev.is_some_and(latin)
        || next.is_some_and(latin)
        || (email
            && (prev.is_some_and(|c| ".+-%@".contains(c))
                || next.is_some_and(|c| "+-%@".contains(c))
                || (next == Some('.') && rest.next().is_some_and(latin))))
}

fn emphasized(before: &str, after: &str, left: &str) -> bool {
    let mut prev = last(before, 3)
        .chars()
        .rev()
        .chain(last(left, 3).chars().rev());
    if prev.next() != Some('_') {
        return false;
    }
    let first = prev.next();
    let (opening, delim) = if first == Some('_') {
        ("__", prev.next())
    } else {
        ("_", first)
    };
    if delim.is_some_and(|c| !c.is_whitespace() && !"([{\"'“‘「【〈《，、：。:;,".contains(c))
    {
        return false;
    }
    let Some(rest) = after.strip_prefix(opening) else {
        return false;
    };
    let mut chars = rest.chars();
    chars.next().is_none_or(|c| {
        c.is_whitespace()
            || ")]}\"'”’」】〉》，、：。？！:;,!?".contains(c)
            || (c == '.' && chars.next().is_none_or(char::is_whitespace))
    })
}

impl Entry {
    fn match_len(&self, before: &str, text: &str) -> Option<usize> {
        let core = self.key.trim();
        let pad = usize::from(
            self.key.starts_with(' ')
                && text.starts_with(' ')
                && before.chars().next_back().is_some_and(padded),
        );
        let body = text.get(pad..pad + core.len())?;
        if body != core
            && !(self.email
                && body.eq_ignore_ascii_case(core)
                && body.split_once('@')?.0 == core.split_once('@')?.0)
        {
            return None;
        }
        if self.boundary && pad == 0 && before.chars().next_back().is_some_and(lower) {
            return None;
        }
        let end = pad + core.len();
        let mut rest = text[end..].chars();
        let next = rest.next();
        if self.key.ends_with(' ')
            && next == Some(' ')
            && rest
                .next()
                .is_some_and(|c| padded(c) && !(self.boundary && lower(c)))
        {
            return Some(end + 1);
        }
        if self.boundary
            && next.is_some_and(lower)
            && !(self.possessive && next == Some('s') && !rest.next().is_some_and(lower))
        {
            return None;
        }
        Some(end)
    }
}

/// Group candidates by their initial character, preserving longest-first and tie order.
pub struct Aliases(HashMap<char, Vec<Entry>>);

impl Aliases {
    pub fn new(mut entries: Vec<Entry>) -> Self {
        let mut counts = HashMap::new();
        for e in &entries {
            if e.key.contains('@') {
                *counts
                    .entry(lower_domain(e.key.trim()).into_owned())
                    .or_insert(0usize) += 1;
            }
        }
        entries.sort_by(|a, b| a.key.cmp(&b.key));
        entries.sort_by_cached_key(|e| Reverse(e.key.trim().chars().count()));
        let mut groups = HashMap::<char, Vec<Entry>>::new();
        for mut entry in entries {
            let core = entry.key.trim();
            if let Some(first) = core.chars().next() {
                entry.email &= counts.get(lower_domain(core).as_ref()) == Some(&1);
                groups.entry(first).or_default().push(entry);
            }
        }
        Self(groups)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn replace(
        &self,
        text: &str,
        left: &str,
        json: bool,
    ) -> (String, Vec<Range<usize>>, usize) {
        let mut result = String::new();
        let mut protected = Vec::new();
        let mut cursor = 0;
        let mut skip = 0;
        for (start, ch) in text.char_indices() {
            if start < skip {
                continue;
            }
            let before = &text[..start];
            let rest = &text[start..];
            let Some(initial) = (if ch == ' ' {
                rest.chars().nth(1)
            } else {
                Some(ch)
            }) else {
                break;
            };
            let Some(group) = self.0.get(&initial) else {
                continue;
            };
            for entry in group {
                let Some(len) = entry.match_len(before, rest) else {
                    continue;
                };
                skip = start + len;
                let after = &text[skip..];
                let email = entry.key.contains('@');
                if (json || email)
                    && embedded(before, after, left, email)
                    && (json || !emphasized(before, after, left))
                {
                    break;
                }
                result.push_str(&text[cursor..start]);
                let begin = result.len();
                result.push_str(&entry.original);
                protected.push(begin..result.len());
                cursor = skip;
                break;
            }
        }
        result.push_str(&text[cursor..]);
        let hits = protected.len();
        (result, protected, hits)
    }

    pub fn json(&self, text: &str, protect_ids: bool) -> Option<(String, usize)> {
        static STRING: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r#""(?:[^"\\]|\\.)*""#).unwrap());
        static FIELD: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r#"(?i)"(?:[a-z0-9_]*_)?(?:id|index|page|page_number)"\s*:\s*\z"#).unwrap()
        });
        static INCOMPLETE: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r#"^\s*(?:\{\s*"|\[\s*[{"\[])"#).unwrap());
        if !text.trim_start().starts_with(['{', '[']) {
            return None;
        }
        if serde_json::from_str::<serde_json::Value>(text).is_err() {
            return INCOMPLETE.is_match(text).then(|| (text.to_owned(), 0));
        }
        let mut out = String::new();
        let mut cursor = 0;
        let mut hits = 0;
        for token in STRING.find_iter(text) {
            if text[token.end()..].trim_start().starts_with(':')
                || (protect_ids && FIELD.is_match(last(&text[..token.start()], 159)))
            {
                continue;
            }
            let Ok(value) = serde_json::from_str::<String>(token.as_str()) else {
                continue;
            };
            let (edited, _, count) = self.replace(&value, "", true);
            if value != edited {
                out.push_str(&text[cursor..token.start()]);
                out.push_str(&serde_json::to_string(&edited).expect("string serialization"));
                cursor = token.end();
            }
            hits += count;
        }
        out.push_str(&text[cursor..]);
        Some((out, hits))
    }
}
