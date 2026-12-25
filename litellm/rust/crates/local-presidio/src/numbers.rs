//! Unambiguous identifier tails and English spoken phone numbers.
use crate::{Entry, context, last};
use regex::Regex;
use std::{
    collections::{HashMap, HashSet},
    ops::Range,
    sync::LazyLock,
};

static NUMERIC: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:\+?[0-9][0-9 \t./()\-*]{5,}[0-9Xx]|[A-Z]{2}\d{2}[0-9A-Z ]{10,}\d{4})\z")
        .unwrap()
});
static EXCLUDED: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:\d{1,4}[./-]\d{1,2}[./-]\d{1,4}|\d{1,3}(?:\.\d{1,3}){3})\z").unwrap()
});
static TAIL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\d{3}[\dXx]\z").unwrap());
static CUE: LazyLock<Regex> = LazyLock::new(|| {
    let open = r#"[ \t*_'"“‘「『（(\[【#`]*"#;
    let close = r#"[*_'"”’」』）)\]】`]*"#;
    let gap = r"(?:[ \t]*(?:为|是|指|(?i:is|of)))?(?:[ \t]*[:：=])?";
    let coord = r"[ \t]*(?:更新为|改为|改成|变为|换成|替换为|调整为|或|和|及|与|/|、|,|，|->|→|(?i:to|or|and))";
    let cue = r"(?:尾号|尾数|(?:后|末|最后)[ \t]*(?:四|4)[ \t]*位|(?i:(?:ending|ends)[ \t]+(?:in|with)|last[ \t]+(?:4|four)[ \t]+digits?|tail(?:[ \t]+digits?)?|endet[ \t]+auf|endung|letzten?[ \t]+(?:4|vier)[ \t]+ziffern))";
    Regex::new(&format!(
        r"{cue}{gap}{open}(?:\d{{3}}[\dXx]{close}{coord}{gap}{open})?\z"
    ))
    .unwrap()
});

fn compact(value: &str) -> String {
    value
        .chars()
        .filter(|c| !" \t./()-*".contains(*c))
        .collect()
}

fn tail(value: &str) -> Option<String> {
    if !NUMERIC.is_match(value) {
        return None;
    }
    let digits = compact(value);
    let suffix = last(&digits, 4);
    (digits.chars().count() >= 7 && TAIL.is_match(suffix)).then(|| suffix.to_owned())
}

fn unique(values: &mut HashMap<String, String>, key: String, value: &str) {
    values
        .entry(key)
        .and_modify(|existing| {
            if existing != value {
                existing.clear()
            }
        })
        .or_insert_with(|| value.to_owned());
}

fn word(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}
fn spoken_pattern(prefix: bool) -> fancy_regex::Regex {
    let gap = r"[ \t,，–—-]{1,4}";
    let step =
        format!(r"{gap}(?:zero|one|two|three|four|five|six|seven|eight|nine|oh)(?![a-z0-9_])");
    let body = if prefix {
        format!(r"(?:p|pl|plu|plus(?:{step}){{0,15}}(?:{gap}[a-z0-9_]{{0,5}})?)\z")
    } else {
        format!(r"plus(?:{step}){{8,15}}(?!{step}|{gap}[0-9])")
    };
    fancy_regex::Regex::new(&format!(r"(?<![a-z0-9_]){body}")).unwrap()
}
static SPOKEN: LazyLock<fancy_regex::Regex> = LazyLock::new(|| spoken_pattern(false));
static PREFIX: LazyLock<fancy_regex::Regex> = LazyLock::new(|| spoken_pattern(true));

fn phone_key(text: &str) -> Option<String> {
    let mut key = String::from("+");
    for name in text[4..]
        .split(|c: char| !c.is_ascii_alphabetic())
        .filter(|s| !s.is_empty())
    {
        key.push(match name {
            "oh" | "zero" => '0',
            "one" => '1',
            "two" => '2',
            "three" => '3',
            "four" => '4',
            "five" => '5',
            "six" => '6',
            "seven" => '7',
            "eight" => '8',
            "nine" => '9',
            _ => return None,
        });
    }
    Some(key)
}

/// Conflicting suffixes and phone spellings never authorize a replacement.
pub struct Numbers {
    tails: HashMap<String, String>,
    prefixes: HashSet<String>,
    phones: HashMap<String, String>,
    plus: bool,
}

impl Numbers {
    pub fn new(entries: &[Entry]) -> Self {
        let mut tails = HashMap::new();
        let mut phones = HashMap::new();
        let mut plus = false;
        for entry in entries {
            let key = entry.key.trim();
            if let Some(fake) = tail(key)
                && !EXCLUDED.is_match(key)
                && let Some(original) = tail(entry.original.trim())
                && fake != original
            {
                unique(&mut tails, fake, &original);
            }
            if entry.key.starts_with('+') {
                plus = true;
                if entry.phone && !entry.key.contains('*') {
                    let number = compact(&entry.key);
                    if (9..=16).contains(&number.len())
                        && !number.starts_with("+0")
                        && number[1..].bytes().all(|b| b.is_ascii_digit())
                    {
                        unique(&mut phones, number, &entry.original);
                    }
                }
            }
        }
        for entry in entries {
            tails.remove(&entry.key);
        }
        tails.retain(|_, v| !v.is_empty());
        phones.retain(|_, v| !v.is_empty());
        let prefixes = tails
            .keys()
            .flat_map(|key| {
                key.char_indices()
                    .map(|(i, c)| key[..i + c.len_utf8()].to_owned())
            })
            .collect();
        Self {
            tails,
            prefixes,
            phones,
            plus,
        }
    }

    pub fn bare(&self, text: &str) -> Option<String> {
        let digits = text.trim();
        if digits.len() != 4 || !digits.bytes().all(|c| c.is_ascii_digit()) {
            return None;
        }
        self.tails
            .get(digits)
            .map(|original| text.replace(digits, original))
    }

    pub fn cut(&self, text: &str, left: &str) -> usize {
        let mut cut = text.len();
        if !self.tails.is_empty() {
            for (start, _) in text.char_indices().rev().take(4) {
                if self.prefixes.contains(&text[start..])
                    && !text[..start]
                        .chars()
                        .next_back()
                        .or_else(|| left.chars().next_back())
                        .is_some_and(|c| c.is_ascii_alphanumeric())
                    && CUE.is_match(&context(left, &text[..start], 64))
                {
                    cut = start;
                }
            }
        }
        if self.plus
            && text
                .as_bytes()
                .iter()
                .any(|c| c.eq_ignore_ascii_case(&b'p'))
        {
            let window = last(text, 149).to_ascii_lowercase();
            let suffix = last(&window, 148);
            if let Ok(Some(found)) = PREFIX.find_from_pos(&window, window.len() - suffix.len()) {
                cut = cut.min(text.len() - window.len() + found.start());
            }
        }
        cut
    }

    pub fn restore(
        &self,
        mut value: String,
        left: &str,
        protected: &[Range<usize>],
        mut hits: usize,
    ) -> (String, usize) {
        let blocked = |start, end| protected.iter().any(|p| start < p.end && end > p.start);
        let mut shifts = Vec::new();
        if !self.tails.is_empty() {
            let mut out = String::new();
            let mut cursor = 0;
            for (start, c) in value.char_indices() {
                if start < cursor
                    || !c.is_numeric()
                    || value[..start]
                        .chars()
                        .next_back()
                        .is_some_and(|c| c.is_ascii_alphanumeric())
                {
                    continue;
                }
                let mut chars = value[start..].chars();
                if chars.nth(3).is_none() {
                    break;
                }
                let end = value.len() - chars.as_str().len();
                if !chars.next().is_some_and(|c| c.is_ascii_alphanumeric())
                    && let Some(repl) = self.tails.get(&value[start..end])
                    && !blocked(start, end)
                    && CUE.is_match(&context(left, &value[..start], 64))
                {
                    out.push_str(&value[cursor..start]);
                    out.push_str(repl);
                    if repl.len() != end - start {
                        shifts.push((out.len(), end));
                    }
                    hits += 1;
                    cursor = end;
                }
            }
            if cursor > 0 {
                out.push_str(&value[cursor..]);
                value = out;
            }
        }
        if self.phones.is_empty() || value.len() < 28 {
            return (value, hits);
        }
        let mut out = String::new();
        let mut cursor = 0;
        let folded = value.to_ascii_lowercase();
        for found in SPOKEN.find_iter(&folded).flatten() {
            let (new, old) = shifts
                .iter()
                .rev()
                .find(|(after, _)| *after <= found.start())
                .copied()
                .unwrap_or_default();
            if (found.start() == 0 && left.chars().next_back().is_some_and(word))
                || blocked(found.start() - new + old, found.end() - new + old)
            {
                continue;
            }
            if let Some(key) = phone_key(found.as_str())
                && let Some(phone) = self.phones.get(&key)
            {
                out.push_str(&value[cursor..found.start()]);
                out.push_str(phone);
                hits += 1;
                cursor = found.end();
            }
        }
        if cursor == 0 {
            return (value, hits);
        }
        out.push_str(&value[cursor..]);
        (out, hits)
    }
}
