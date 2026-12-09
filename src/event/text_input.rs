//! What a field being typed into asks of the on-screen keyboard, and the
//! text a platform's own input reports back.
//!
//! The kinds are HTML's: `type`, `inputmode` and `autocomplete` folded into
//! one [`InputKind`], and `enterkeyhint` as [`EnterKey`]. Each platform reads
//! them as its own keyboard type, return key and autofill hint.

use super::ImeEvent;

/// What a field holds, and so the keyboard it raises and what the system
/// may fill in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum InputKind {
    /// Any text, with the system's corrections.
    #[default]
    Text,
    /// An email address, filled in as the account's name.
    Email,
    /// Digits, a sign and a point.
    Number,
    /// A telephone number.
    Phone,
    /// A web address.
    Url,
    /// An account's password, filled in from the keychain.
    Password,
    /// A password being chosen, which the system may offer to make.
    NewPassword,
    /// A one-time code, which the system may fill in from a message.
    Code,
}

impl InputKind {
    /// Typed out of sight: no corrections, no suggestions, no recording.
    pub fn secret(self) -> bool {
        matches!(self, Self::Password | Self::NewPassword)
    }

    /// Words no dictionary knows: no corrections and no capitals.
    pub fn literal(self) -> bool {
        !matches!(self, Self::Text)
    }
}

/// The label on the keyboard's Return key. Whatever it says, it presses
/// Enter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum EnterKey {
    /// The system's own: Return, or a line break where Return breaks lines.
    #[default]
    Enter,
    Done,
    Go,
    Next,
    Search,
    Send,
}

/// The keyboard a field being typed into asks for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextInput {
    pub kind: InputKind,
    pub enter: EnterKey,
    /// Return breaks the line rather than ending it.
    pub multiline: bool,
}

/// Text a platform's own input reported, fed into the window beside its
/// events by [`Window::push_typed`](crate::window::Window::push_typed): how a
/// host with its own text view (Android's) types into the window's fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Typed {
    /// Settled text, typed as a hardware keyboard types it.
    Text(String),
    /// What an input method composes, or settles.
    Ime(ImeEvent),
    /// The character before the caret deleted.
    Backspace,
    /// The character after the caret deleted.
    Delete,
    /// Return: a single line submits, a text area breaks the line.
    Enter,
}
