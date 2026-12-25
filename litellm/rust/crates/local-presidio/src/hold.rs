//! Hold only the suffix that can still change when another fragment arrives.
use crate::{
    Entry,
    aliases::{latin, lower_domain},
    numbers::Numbers,
};
use std::collections::HashMap;

#[derive(Default)]
struct Node {
    next: HashMap<char, usize>,
    complete: bool,
    boundary: bool,
    possessive: bool,
}

/// Normalized alias trie with separate evidence for adjacent words and email punctuation.
pub struct Prefixes {
    nodes: Vec<Node>,
    depth: usize,
    words: HashMap<char, Vec<String>>,
    emails: Vec<String>,
}

impl Prefixes {
    pub fn new(entries: &[Entry]) -> Self {
        let mut index = Self {
            nodes: vec![Node::default()],
            depth: 0,
            words: HashMap::new(),
            emails: Vec::new(),
        };
        for entry in entries {
            let core = lower_domain(entry.key.trim());
            if entry.boundary
                && let Some(c) = core.chars().next_back()
            {
                index.words.entry(c).or_default().push(core.to_string());
            }
            if entry.key.contains('@') {
                index.emails.push(lower_domain(&entry.key).into_owned());
            }
            let mut pos = 0;
            index.depth = index.depth.max(core.chars().count());
            for ch in core.chars() {
                pos = if let Some(&child) = index.nodes[pos].next.get(&ch) {
                    child
                } else {
                    let child = index.nodes.len();
                    index.nodes.push(Node::default());
                    index.nodes[pos].next.insert(ch, child);
                    child
                };
            }
            index.nodes[pos].complete = true;
            index.nodes[pos].boundary |= entry.boundary || core.contains('@');
            index.nodes[pos].possessive |= entry.possessive;
        }
        index
    }

    fn expand(&self, text: &str, mut cut: usize, left: bool) -> usize {
        let before = &text[..cut];
        if let Some(word) = before
            .chars()
            .next_back()
            .and_then(|c| self.words.get(&c))
            .and_then(|words| words.iter().find(|w| before.ends_with(w.as_str())))
        {
            cut -= word.len();
        } else if !left {
            return cut;
        }
        if let Some(c) = text[..cut].chars().next_back().filter(|&c| latin(c)) {
            cut -= c.len_utf8();
        }
        cut
    }

    fn alias_cut(&self, text: &str) -> usize {
        let end = text.len();
        let (mut partial, mut complete, mut boundary) = (end, end, end);
        let normalized = lower_domain(text);
        let mut email = false;
        for (start, ch) in text.char_indices().rev().take(self.depth + 1) {
            email |= ch == '@';
            let suffix = if email {
                &normalized[start..]
            } else {
                &text[start..]
            };
            let mut pos = 0;
            for (i, c) in suffix.char_indices() {
                let node = &self.nodes[pos];
                let terminal = i + c.len_utf8() == suffix.len();
                if terminal && c == 's' && node.possessive {
                    boundary = start;
                }
                let Some(&next) = node.next.get(&c) else {
                    break;
                };
                pos = next;
                if terminal {
                    let matched = &self.nodes[pos];
                    if !matched.next.is_empty() {
                        partial = start;
                    }
                    if matched.complete {
                        complete = start;
                    }
                    if matched.boundary {
                        boundary = start;
                    }
                }
            }
        }
        if boundary < end {
            let split = self.expand(text, boundary, true);
            return if partial < end {
                split.min(self.expand(text, partial, true))
            } else {
                split
            };
        }
        if complete < partial {
            return end;
        }
        if partial < end {
            return self.expand(text, partial, true);
        }
        if let Some(c) = text.chars().next_back().filter(|&c| latin(c)) {
            return self.expand(text, end - c.len_utf8(), false);
        }
        end
    }

    pub fn cut(&self, text: &str, left: &str, numbers: &Numbers, bare: bool) -> usize {
        if bare
            && left.is_empty()
            && text.chars().count() <= 32
            && text.trim().len() <= 4
            && text.trim().bytes().all(|c| c.is_ascii_digit())
        {
            return 0;
        }
        let end = self.alias_cut(text).min(numbers.cut(text, left));
        if end == 0 || !text.contains('@') {
            return end;
        }
        let before = &text[..end];
        let punct = before.strip_suffix('.').unwrap_or(before);
        let one = punct.strip_suffix('_').unwrap_or(punct);
        let domain = lower_domain(one.strip_suffix('_').unwrap_or(one));
        self.emails
            .iter()
            .filter(|key| domain.ends_with(key.as_str()))
            .map(|key| domain.len() - key.len())
            .min()
            .unwrap_or(end)
    }
}
