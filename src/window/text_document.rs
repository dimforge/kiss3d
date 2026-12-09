//! The text a system keyboard believes it is editing, kept so it can be
//! answered: iOS asks for the text around the caret, the composition's range
//! and the caret's offset, in UTF-16 units, and corrects a word by replacing
//! its range.
//!
//! The field's own text lives in the app, not here. What is here is what was
//! typed since the keyboard came up: enough for the system to compose, to
//! correct the word just typed and to capitalise a sentence, and each change
//! is also reported as the [`Typed`] that makes the field follow it.

use crate::event::{ImeEvent, Typed};

/// The keyboard's text, its caret, and what is being composed.
#[derive(Debug, Default)]
pub(crate) struct TextDocument {
    text: Vec<u16>,
    /// Where the caret is; never inside the composition but at its end.
    caret: usize,
    /// The range being composed, which the field shows as a preedit.
    marked: Option<(usize, usize)>,
}

impl TextDocument {
    /// The length in UTF-16 units.
    pub(crate) fn len(&self) -> usize {
        self.text.len()
    }

    pub(crate) fn caret(&self) -> usize {
        self.caret
    }

    pub(crate) fn marked(&self) -> Option<(usize, usize)> {
        self.marked
    }

    /// The text of `start..end`, clamped to the document.
    pub(crate) fn slice(&self, start: usize, end: usize) -> String {
        let end = end.min(self.text.len());
        let start = start.min(end);
        String::from_utf16_lossy(&self.text[start..end])
    }

    /// Start over empty: the field's caret moved, or another field took the
    /// keyboard.
    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }

    /// Text typed at the caret, or settling the composition. A line break
    /// is Return.
    pub(crate) fn insert(&mut self, text: &str) -> Vec<Typed> {
        let mut typed = Vec::new();
        if text == "\n" || text == "\r" {
            typed.extend(self.unmark());
            typed.push(Typed::Enter);
            return typed;
        }
        if let Some((start, end)) = self.marked.take() {
            self.splice(start, end, text);
            typed.push(Typed::Ime(ImeEvent::Commit(text.to_string())));
        } else {
            let at = self.caret;
            self.splice(at, at, text);
            typed.push(Typed::Text(text.to_string()));
        }
        typed
    }

    /// The character before the caret deleted, or the field's own before
    /// what this document holds.
    pub(crate) fn delete_backward(&mut self) -> Vec<Typed> {
        if let Some((start, end)) = self.marked {
            // A keyboard shortens a composition by marking it anew; one
            // that deletes instead drops the last of it.
            let cut = start.max(end - self.unit_before(end));
            self.splice(cut, end, "");
            let text = self.slice(start, cut);
            self.marked = (cut > start).then_some((start, cut));
            return vec![preedit(text, None)];
        }
        let at = self.caret;
        let cut = at - self.unit_before(at);
        self.splice(cut, at, "");
        vec![Typed::Backspace]
    }

    /// What is being composed, replacing the last composition or put at the
    /// caret; `selected` is a range of `text` in UTF-16 units.
    pub(crate) fn set_marked(&mut self, text: &str, selected: (usize, usize)) -> Vec<Typed> {
        let (start, end) = self.marked.unwrap_or((self.caret, self.caret));
        self.splice(start, end, text);
        let len = self.caret - start;
        self.marked = (len > 0).then_some((start, start + len));
        let units: Vec<u16> = text.encode_utf16().collect();
        let byte = |unit: usize| String::from_utf16_lossy(&units[..unit.min(units.len())]).len();
        let cursor = Some((byte(selected.0), byte(selected.0 + selected.1)));
        vec![preedit(text.to_string(), cursor)]
    }

    /// The composition settled as it stands.
    pub(crate) fn unmark(&mut self) -> Vec<Typed> {
        match self.marked.take() {
            Some((start, end)) => vec![Typed::Ime(ImeEvent::Commit(self.slice(start, end)))],
            None => Vec::new(),
        }
    }

    /// `start..end` replaced by `text`, as a correction replaces the word
    /// just typed. Only a range that ends at the caret can be followed: the
    /// field is told to delete back over it and type the new text.
    pub(crate) fn replace(&mut self, start: usize, end: usize, text: &str) -> Vec<Typed> {
        let covers_marked = self
            .marked
            .is_some_and(|(marked_start, marked_end)| start <= marked_start && end >= marked_end);
        if covers_marked {
            self.marked = Some((start, end));
            return self.insert(text);
        }
        if end != self.caret || start > end {
            return Vec::new();
        }
        let gone = self.slice(start, end).chars().count();
        self.splice(start, end, "");
        let mut typed = vec![Typed::Backspace; gone];
        if !text.is_empty() {
            typed.extend(self.insert(text));
        }
        typed
    }

    fn splice(&mut self, start: usize, end: usize, text: &str) {
        let units: Vec<u16> = text.encode_utf16().collect();
        let added = units.len();
        self.text.splice(start..end, units);
        self.caret = start + added;
    }

    /// How many units the character before `at` takes: two for half of a
    /// surrogate pair, none at the start.
    fn unit_before(&self, at: usize) -> usize {
        match at {
            0 => 0,
            1 => 1,
            _ if (0xDC00..0xE000).contains(&self.text[at - 1])
                && (0xD800..0xDC00).contains(&self.text[at - 2]) =>
            {
                2
            }
            _ => 1,
        }
    }
}

fn preedit(text: String, cursor: Option<(usize, usize)>) -> Typed {
    Typed::Ime(ImeEvent::Preedit { text, cursor })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn commit(text: &str) -> Typed {
        Typed::Ime(ImeEvent::Commit(text.into()))
    }

    #[test]
    fn typing_is_text_and_return_is_enter() {
        let mut doc = TextDocument::default();
        assert_eq!(doc.insert("hi"), vec![Typed::Text("hi".into())]);
        assert_eq!(doc.insert("\n"), vec![Typed::Enter]);
        assert_eq!(doc.slice(0, doc.len()), "hi");
        assert_eq!(doc.delete_backward(), vec![Typed::Backspace]);
        assert_eq!(doc.slice(0, doc.len()), "h");
        doc.clear();
        // Past what it holds, a delete is still the field's.
        assert_eq!(doc.delete_backward(), vec![Typed::Backspace]);
    }

    #[test]
    fn a_composition_is_a_preedit_until_it_settles() {
        let mut doc = TextDocument::default();
        assert_eq!(
            doc.set_marked("か", (1, 0)),
            vec![preedit("か".into(), Some((3, 3)))]
        );
        assert_eq!(
            doc.set_marked("かん", (2, 0)),
            vec![preedit("かん".into(), Some((6, 6)))]
        );
        assert_eq!(doc.marked(), Some((0, 2)));
        assert_eq!(doc.insert("漢"), vec![commit("漢")]);
        assert_eq!(doc.marked(), None);
        assert_eq!(doc.caret(), 1);
        doc.set_marked("じ", (1, 0));
        assert_eq!(doc.unmark(), vec![commit("じ")]);
        assert_eq!(doc.slice(0, doc.len()), "漢じ");
        // Return while composing settles it first.
        doc.set_marked("a", (1, 0));
        assert_eq!(doc.insert("\n"), vec![commit("a"), Typed::Enter]);
    }

    #[test]
    fn a_correction_deletes_the_word_and_types_its_replacement() {
        let mut doc = TextDocument::default();
        doc.insert("cta");
        assert_eq!(
            doc.replace(0, 3, "cat"),
            vec![
                Typed::Backspace,
                Typed::Backspace,
                Typed::Backspace,
                Typed::Text("cat".into())
            ]
        );
        assert_eq!(doc.slice(0, doc.len()), "cat");
        // Away from the caret it cannot be followed, and is left alone.
        assert_eq!(doc.replace(0, 1, "T"), Vec::new());
    }

    #[test]
    fn a_pair_of_surrogates_deletes_as_one() {
        let mut doc = TextDocument::default();
        doc.insert("a🙂");
        assert_eq!(doc.len(), 3);
        assert_eq!(doc.delete_backward(), vec![Typed::Backspace]);
        assert_eq!(doc.slice(0, doc.len()), "a");
    }
}
