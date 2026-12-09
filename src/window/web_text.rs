//! The on-screen keyboard in a phone's browser: a hidden input, focused
//! while a field is typed into.
//!
//! A browser raises its keyboard only for a focused text control, and the
//! canvas is not one. So a hidden `<input>` (a `<textarea>` for a text area)
//! takes focus while typing, wearing the field's hints as `type`,
//! `inputmode`, `autocomplete` and `enterkeyhint`, and what is typed into it
//! is queued as [`Typed`]: settled text and deletes from `beforeinput`, a
//! composition from the composition events. It holds a single space and
//! nothing else, so a delete always has something to report.
//!
//! Only where the pointer is coarse: a desktop browser's keys already reach
//! the page, and its hardware keyboard needs no summoning.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;

use super::wgpu_canvas::push_typed;
use crate::event::{EnterKey, ImeEvent, InputKind, TextInput, Typed};

/// What the hidden control holds between keystrokes: a delete always has
/// something to delete.
const RESTING: &str = " ";

/// One hidden control, kept for the page's life with its listeners.
struct Hidden {
    element: web_sys::HtmlElement,
    multiline: bool,
    _listeners: Vec<JsValue>,
}

thread_local! {
    static HIDDEN: RefCell<Vec<Hidden>> = const { RefCell::new(Vec::new()) };
    /// The one focused for typing, its index in `HIDDEN`.
    static FOCUSED: Cell<Option<usize>> = const { Cell::new(None) };
    /// Where the caret is, in CSS pixels of the page.
    static CARET: Cell<(f64, f64, f64)> = const { Cell::new((0.0, 0.0, 16.0)) };
}

/// Whether this page's pointer is a finger, where a keyboard must be raised.
fn coarse() -> bool {
    thread_local! {
        static COARSE: bool = web_sys::window()
            .and_then(|page| page.match_media("(pointer: coarse)").ok().flatten())
            .is_some_and(|query| query.matches());
    }
    COARSE.with(|coarse| *coarse)
}

/// Whether `target` is the hidden control: its keys come as `beforeinput`.
pub(crate) fn owns(target: Option<web_sys::EventTarget>) -> bool {
    let Some(target) = target else {
        return false;
    };
    HIDDEN.with(|hidden| {
        hidden
            .borrow()
            .iter()
            .any(|h| JsValue::from(&h.element) == JsValue::from(&target))
    })
}

/// Focus a hidden control with `input`'s hints, or let go of it.
pub(crate) fn set_text_input(input: Option<TextInput>) {
    if !coarse() {
        return;
    }
    let Some(input) = input else {
        if let Some(index) = FOCUSED.take() {
            HIDDEN.with(|hidden| {
                if let Some(h) = hidden.borrow().get(index) {
                    let _ = h.element.blur();
                }
            });
        }
        return;
    };
    let Some(index) = control(input.multiline) else {
        return;
    };
    HIDDEN.with(|hidden| {
        let hidden = hidden.borrow();
        let element = &hidden[index].element;
        dress(element, input);
        let document = web_sys::window().and_then(|page| page.document());
        let focused = document
            .and_then(|document| document.active_element())
            .is_some_and(|active| JsValue::from(&active) == JsValue::from(element));
        if !focused {
            place(element);
            let _ = element.focus();
        }
    });
    FOCUSED.set(Some(index));
}

/// Where the caret is, in physical pixels of the canvas: the control sits
/// there, so the page does not scroll to some other place to show it.
pub(crate) fn set_caret(window: &winit::window::Window, x: f64, y: f64, _width: f64, height: f64) {
    use winit::platform::web::WindowExtWebSys;
    let scale = window.scale_factor();
    let (left, top) = window.canvas().map_or((0.0, 0.0), |canvas| {
        let rect = canvas.get_bounding_client_rect();
        (rect.left(), rect.top())
    });
    CARET.set((left + x / scale, top + y / scale, height / scale));
    if let Some(index) = FOCUSED.get() {
        HIDDEN.with(|hidden| {
            if let Some(h) = hidden.borrow().get(index) {
                place(&h.element);
            }
        });
    }
}

fn place(element: &web_sys::HtmlElement) {
    let (x, y, height) = CARET.get();
    let style = element.style();
    let _ = style.set_property("left", &format!("{x}px"));
    let _ = style.set_property("top", &format!("{y}px"));
    let _ = style.set_property("height", &format!("{}px", height.max(1.0)));
}

/// The hints a browser reads for `input`.
fn dress(element: &web_sys::HtmlElement, input: TextInput) {
    let (kind, mode, complete) = match input.kind {
        InputKind::Text => ("text", "text", "off"),
        InputKind::Email => ("email", "email", "username"),
        InputKind::Number => ("text", "decimal", "off"),
        InputKind::Phone => ("tel", "tel", "tel"),
        InputKind::Url => ("url", "url", "url"),
        InputKind::Password => ("password", "text", "current-password"),
        InputKind::NewPassword => ("password", "text", "new-password"),
        InputKind::Code => ("text", "numeric", "one-time-code"),
    };
    let enter = match input.enter {
        EnterKey::Enter => "enter",
        EnterKey::Done => "done",
        EnterKey::Go => "go",
        EnterKey::Next => "next",
        EnterKey::Search => "search",
        EnterKey::Send => "send",
    };
    let literal = input.kind.literal();
    let mut attributes = vec![
        ("inputmode", mode),
        ("autocomplete", complete),
        ("enterkeyhint", enter),
        ("autocapitalize", if literal { "off" } else { "sentences" }),
        ("autocorrect", if literal { "off" } else { "on" }),
        ("spellcheck", if literal { "false" } else { "true" }),
    ];
    if !input.multiline {
        attributes.push(("type", kind));
    }
    for (name, value) in attributes {
        let _ = element.set_attribute(name, value);
    }
}

/// The hidden control for one line or several, made the first time.
fn control(multiline: bool) -> Option<usize> {
    if let Some(index) = HIDDEN.with(|hidden| {
        hidden
            .borrow()
            .iter()
            .position(|h| h.multiline == multiline)
    }) {
        return Some(index);
    }
    let document = web_sys::window()?.document()?;
    let tag = if multiline { "textarea" } else { "input" };
    let element: web_sys::HtmlElement = document.create_element(tag).ok()?.dyn_into().ok()?;
    let style = element.style();
    for (name, value) in [
        ("position", "fixed"),
        ("width", "1px"),
        ("opacity", "0"),
        ("padding", "0"),
        ("border", "0"),
        ("margin", "0"),
        ("outline", "none"),
        ("resize", "none"),
        ("background", "transparent"),
        ("color", "transparent"),
        ("caret-color", "transparent"),
        ("pointer-events", "none"),
        // Under 16px, iOS Safari zooms the page in on focus.
        ("font-size", "16px"),
    ] {
        let _ = style.set_property(name, value);
    }
    let _ = element.set_attribute("aria-hidden", "true");
    let _ = element.set_attribute("tabindex", "-1");
    rest(&element);
    let listeners = listen(&element);
    document.body()?.append_child(&element).ok()?;
    HIDDEN.with(|hidden| {
        let mut hidden = hidden.borrow_mut();
        hidden.push(Hidden {
            element,
            multiline,
            _listeners: listeners,
        });
        Some(hidden.len() - 1)
    })
}

/// Back to holding one space, the caret after it.
fn rest(element: &web_sys::HtmlElement) {
    let _ = js_sys::Reflect::set(element, &"value".into(), &RESTING.into());
    let end = JsValue::from(RESTING.len() as u32);
    let select = js_sys::Reflect::get(element, &"setSelectionRange".into())
        .ok()
        .and_then(|f| f.dyn_into::<js_sys::Function>().ok());
    if let Some(select) = select {
        let _ = select.call2(element, &end, &end);
    }
}

fn listen(element: &web_sys::HtmlElement) -> Vec<JsValue> {
    let composing = Rc::new(Cell::new(false));
    let mut listeners = Vec::new();
    let mut on = |name: &str, handler: Box<dyn FnMut(web_sys::Event)>| {
        let closure = Closure::<dyn FnMut(web_sys::Event)>::new(handler);
        let _ = element.add_event_listener_with_callback(name, closure.as_ref().unchecked_ref());
        listeners.push(closure.into_js_value());
    };
    {
        let composing = composing.clone();
        on(
            "beforeinput",
            Box::new(move |event| {
                if composing.get() {
                    return;
                }
                let kind = js_string(&event, "inputType");
                let typed = match kind.as_str() {
                    "insertText" => Some(Typed::Text(js_string(&event, "data"))),
                    "deleteContentBackward" | "deleteWordBackward" | "deleteSoftLineBackward" => {
                        Some(Typed::Backspace)
                    }
                    "deleteContentForward" | "deleteWordForward" | "deleteSoftLineForward" => {
                        Some(Typed::Delete)
                    }
                    // Return arrives as its key; pasting goes through the
                    // page's own clipboard path, as on a desktop.
                    "insertLineBreak" | "insertParagraph" | "insertFromPaste"
                    | "insertFromDrop" => None,
                    _ => return,
                };
                event.prevent_default();
                if let Some(typed) = typed {
                    push_typed(typed);
                }
            }),
        );
    }
    {
        let composing = composing.clone();
        on(
            "compositionstart",
            Box::new(move |_| {
                composing.set(true);
            }),
        );
    }
    on(
        "compositionupdate",
        Box::new(move |event| {
            let text = js_string(&event, "data");
            let end = text.len();
            push_typed(Typed::Ime(ImeEvent::Preedit {
                text,
                cursor: Some((end, end)),
            }));
        }),
    );
    {
        let composing = composing.clone();
        let element = element.clone();
        on(
            "compositionend",
            Box::new(move |event| {
                composing.set(false);
                push_typed(Typed::Ime(ImeEvent::Commit(js_string(&event, "data"))));
                rest(&element);
            }),
        );
    }
    {
        let element = element.clone();
        on(
            "input",
            Box::new(move |_| {
                if !composing.get() {
                    rest(&element);
                }
            }),
        );
    }
    listeners
}

/// A string field of a DOM event, empty where it has none.
fn js_string(event: &web_sys::Event, name: &str) -> String {
    js_sys::Reflect::get(event, &name.into())
        .ok()
        .and_then(|value| value.as_string())
        .unwrap_or_default()
}
