//! Window event handling.

pub use self::event_manager::{Event, EventManager, Events};
pub use self::ime::ImeEvent;
pub use self::text_input::{EnterKey, InputKind, TextInput, Typed};
pub use self::window_event::{Action, Key, Modifiers, MouseButton, TouchAction, WindowEvent};

mod event_manager;
mod ime;
mod text_input;
mod window_event;
