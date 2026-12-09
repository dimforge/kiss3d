//! The system keyboard on iOS: a zero-sized view adopting `UITextInput`.
//!
//! winit has no IME support on iOS, so the keyboard is summoned the way UIKit
//! intends: only a first responder that adopts `UIKeyInput` gets one. Adopting
//! the whole of `UITextInput` rather than `UIKeyInput` alone is what lets the
//! system compose (Chinese, Japanese, Korean), correct the word just typed
//! and fill in an account, and its traits pick the keyboard a field asks for.
//! What the keyboard edits is a [`TextDocument`]; each change it makes is
//! queued as [`Typed`], which the canvas feeds to the window as typing.
//!
//! The view must not be `hidden`, since a hidden view is refused first
//! responder status, but at zero size it draws nothing.

use std::cell::{Cell, RefCell};

use objc2::rc::{Retained, Weak};
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::{
    define_class, msg_send, ClassType, DefinedClass, MainThreadMarker, MainThreadOnly, Message,
};
use objc2_core_foundation::{CGPoint, CGRect};
use objc2_foundation::{
    NSArray, NSAttributedStringKey, NSComparisonResult, NSDictionary, NSInteger, NSObject,
    NSObjectProtocol, NSRange, NSString,
};
use objc2_ui_kit::{
    NSWritingDirection, UIKeyInput, UIKeyboardType, UIResponder, UIReturnKeyType,
    UITextAutocapitalizationType, UITextAutocorrectionType, UITextContentType,
    UITextContentTypeNewPassword, UITextContentTypeOneTimeCode, UITextContentTypePassword,
    UITextContentTypeTelephoneNumber, UITextContentTypeURL, UITextContentTypeUsername, UITextInput,
    UITextInputDelegate, UITextInputStringTokenizer, UITextInputTokenizer, UITextInputTraits,
    UITextLayoutDirection, UITextPosition, UITextRange, UITextSelectionRect, UITextSmartQuotesType,
    UITextSpellCheckingType, UITextStorageDirection, UIView,
};

use super::text_document::TextDocument;
use crate::event::{EnterKey, InputKind, TextInput, Typed};

/// What the view holds between the keyboard's calls.
#[derive(Default)]
pub(crate) struct TextViewState {
    document: RefCell<TextDocument>,
    input: Cell<TextInput>,
    /// The caret, in the view's points: where the candidate bar opens.
    caret: Cell<CGRect>,
    /// The system's ear for changes it did not make; UIKit holds this view,
    /// so it is held weakly back.
    delegate: RefCell<Option<Weak<ProtocolObject<dyn UITextInputDelegate>>>>,
    tokenizer: RefCell<Option<Retained<UITextInputStringTokenizer>>>,
}

define_class!(
    #[unsafe(super(UIView, UIResponder, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "Kiss3dTextView"]
    #[ivars = TextViewState]
    pub(crate) struct TextView;

    /// UIResponder override: without it the keyboard can never appear.
    impl TextView {
        #[unsafe(method(canBecomeFirstResponder))]
        fn can_become_first_responder(&self) -> bool {
            true
        }
    }

    unsafe impl NSObjectProtocol for TextView {}

    unsafe impl UITextInputTraits for TextView {
        #[unsafe(method(keyboardType))]
        fn keyboard_type(&self) -> UIKeyboardType {
            match self.input().kind {
                InputKind::Text | InputKind::Password | InputKind::NewPassword => {
                    UIKeyboardType::Default
                }
                InputKind::Email => UIKeyboardType::EmailAddress,
                InputKind::Number => UIKeyboardType::NumbersAndPunctuation,
                InputKind::Phone => UIKeyboardType::PhonePad,
                InputKind::Url => UIKeyboardType::URL,
                InputKind::Code => UIKeyboardType::NumberPad,
            }
        }

        #[unsafe(method(returnKeyType))]
        fn return_key_type(&self) -> UIReturnKeyType {
            match self.input().enter {
                EnterKey::Enter => UIReturnKeyType::Default,
                EnterKey::Done => UIReturnKeyType::Done,
                EnterKey::Go => UIReturnKeyType::Go,
                EnterKey::Next => UIReturnKeyType::Next,
                EnterKey::Search => UIReturnKeyType::Search,
                EnterKey::Send => UIReturnKeyType::Send,
            }
        }

        #[unsafe(method(autocapitalizationType))]
        fn autocapitalization_type(&self) -> UITextAutocapitalizationType {
            if self.input().kind.literal() {
                UITextAutocapitalizationType::None
            } else {
                UITextAutocapitalizationType::Sentences
            }
        }

        #[unsafe(method(autocorrectionType))]
        fn autocorrection_type(&self) -> UITextAutocorrectionType {
            if self.input().kind.literal() {
                UITextAutocorrectionType::No
            } else {
                UITextAutocorrectionType::Default
            }
        }

        #[unsafe(method(spellCheckingType))]
        fn spell_checking_type(&self) -> UITextSpellCheckingType {
            if self.input().kind.literal() {
                UITextSpellCheckingType::No
            } else {
                UITextSpellCheckingType::Default
            }
        }

        #[unsafe(method(smartQuotesType))]
        fn smart_quotes_type(&self) -> UITextSmartQuotesType {
            if self.input().kind.literal() {
                UITextSmartQuotesType::No
            } else {
                UITextSmartQuotesType::Default
            }
        }

        #[unsafe(method(isSecureTextEntry))]
        fn is_secure_text_entry(&self) -> bool {
            self.input().kind.secret()
        }

        /// What the system may fill in. An email is the account's name, so
        /// the keychain offers its saved sign-ins there.
        #[unsafe(method_id(textContentType))]
        fn text_content_type(&self) -> Option<Retained<UITextContentType>> {
            let kind: Option<&UITextContentType> = unsafe {
                match self.input().kind {
                    InputKind::Text | InputKind::Number => None,
                    InputKind::Email => Some(UITextContentTypeUsername),
                    InputKind::Phone => Some(UITextContentTypeTelephoneNumber),
                    InputKind::Url => Some(UITextContentTypeURL),
                    InputKind::Password => Some(UITextContentTypePassword),
                    InputKind::NewPassword => Some(UITextContentTypeNewPassword),
                    InputKind::Code => Some(UITextContentTypeOneTimeCode),
                }
            };
            kind.map(Message::retain)
        }
    }

    unsafe impl UIKeyInput for TextView {
        /// Always: a delete past what the keyboard typed is still the field's.
        #[unsafe(method(hasText))]
        fn has_text(&self) -> bool {
            true
        }

        #[unsafe(method(insertText:))]
        fn insert_text(&self, text: &NSString) {
            let typed = self.document().insert(&text.to_string());
            queue(typed);
        }

        #[unsafe(method(deleteBackward))]
        fn delete_backward(&self) {
            let typed = self.document().delete_backward();
            queue(typed);
        }
    }

    unsafe impl UITextInput for TextView {
        #[unsafe(method_id(textInRange:))]
        fn text_in_range(&self, range: &UITextRange) -> Option<Retained<NSString>> {
            let (start, end) = span(range);
            Some(NSString::from_str(&self.document().slice(start, end)))
        }

        #[unsafe(method(replaceRange:withText:))]
        fn replace_range(&self, range: &UITextRange, text: &NSString) {
            let (start, end) = span(range);
            let typed = self.document().replace(start, end, &text.to_string());
            queue(typed);
        }

        #[unsafe(method_id(selectedTextRange))]
        fn selected_text_range(&self) -> Option<Retained<UITextRange>> {
            let caret = self.document().caret();
            Some(TextRange::between(self.mtm(), caret, caret))
        }

        /// The caret stays where the field has it: a selection the keyboard
        /// makes is not the field's.
        #[unsafe(method(setSelectedTextRange:))]
        fn set_selected_text_range(&self, _range: Option<&UITextRange>) {}

        #[unsafe(method_id(markedTextRange))]
        fn marked_text_range(&self) -> Option<Retained<UITextRange>> {
            let marked = self.document().marked();
            marked.map(|(start, end)| TextRange::between(self.mtm(), start, end))
        }

        #[unsafe(method_id(markedTextStyle))]
        fn marked_text_style(
            &self,
        ) -> Option<Retained<NSDictionary<NSAttributedStringKey, AnyObject>>> {
            None
        }

        /// The field draws its own composition.
        #[unsafe(method(setMarkedTextStyle:))]
        fn set_marked_text_style(
            &self,
            _style: Option<&NSDictionary<NSAttributedStringKey, AnyObject>>,
        ) {
        }

        #[unsafe(method(setMarkedText:selectedRange:))]
        fn set_marked_text(&self, text: Option<&NSString>, selected: NSRange) {
            let text = text.map(NSString::to_string).unwrap_or_default();
            let typed = self
                .document()
                .set_marked(&text, (selected.location, selected.length));
            queue(typed);
        }

        #[unsafe(method(unmarkText))]
        fn unmark_text(&self) {
            let typed = self.document().unmark();
            queue(typed);
        }

        #[unsafe(method_id(beginningOfDocument))]
        fn beginning_of_document(&self) -> Retained<UITextPosition> {
            TextPosition::at(self.mtm(), 0)
        }

        #[unsafe(method_id(endOfDocument))]
        fn end_of_document(&self) -> Retained<UITextPosition> {
            TextPosition::at(self.mtm(), self.document().len())
        }

        #[unsafe(method_id(textRangeFromPosition:toPosition:))]
        fn text_range(
            &self,
            from: &UITextPosition,
            to: &UITextPosition,
        ) -> Option<Retained<UITextRange>> {
            let (a, b) = (offset(from), offset(to));
            Some(TextRange::between(self.mtm(), a.min(b), a.max(b)))
        }

        #[unsafe(method_id(positionFromPosition:offset:))]
        fn position_from(
            &self,
            position: &UITextPosition,
            by: NSInteger,
        ) -> Option<Retained<UITextPosition>> {
            self.moved(offset(position), by)
        }

        /// Left and right step through the text; up and down leave it, as
        /// the field's lines are its own.
        #[unsafe(method_id(positionFromPosition:inDirection:offset:))]
        fn position_in_direction(
            &self,
            position: &UITextPosition,
            direction: UITextLayoutDirection,
            by: NSInteger,
        ) -> Option<Retained<UITextPosition>> {
            match direction {
                UITextLayoutDirection::Left => self.moved(offset(position), -by),
                UITextLayoutDirection::Right => self.moved(offset(position), by),
                _ => None,
            }
        }

        #[unsafe(method(comparePosition:toPosition:))]
        fn compare(&self, position: &UITextPosition, other: &UITextPosition) -> NSComparisonResult {
            match offset(position).cmp(&offset(other)) {
                std::cmp::Ordering::Less => NSComparisonResult::Ascending,
                std::cmp::Ordering::Equal => NSComparisonResult::Same,
                std::cmp::Ordering::Greater => NSComparisonResult::Descending,
            }
        }

        #[unsafe(method(offsetFromPosition:toPosition:))]
        fn offset_between(&self, from: &UITextPosition, to: &UITextPosition) -> NSInteger {
            offset(to) as NSInteger - offset(from) as NSInteger
        }

        #[unsafe(method_id(inputDelegate))]
        fn input_delegate(&self) -> Option<Retained<ProtocolObject<dyn UITextInputDelegate>>> {
            self.delegate()
        }

        #[unsafe(method(setInputDelegate:))]
        fn set_input_delegate(&self, delegate: Option<&ProtocolObject<dyn UITextInputDelegate>>) {
            *self.ivars().delegate.borrow_mut() = delegate.map(Weak::new);
        }

        #[unsafe(method_id(tokenizer))]
        fn tokenizer(&self) -> Retained<ProtocolObject<dyn UITextInputTokenizer>> {
            let mut held = self.ivars().tokenizer.borrow_mut();
            let tokenizer = held.get_or_insert_with(|| unsafe {
                UITextInputStringTokenizer::initWithTextInput(
                    UITextInputStringTokenizer::alloc(self.mtm()),
                    self,
                )
            });
            ProtocolObject::from_retained(tokenizer.clone())
        }

        #[unsafe(method_id(positionWithinRange:farthestInDirection:))]
        fn farthest(
            &self,
            range: &UITextRange,
            direction: UITextLayoutDirection,
        ) -> Option<Retained<UITextPosition>> {
            let (start, end) = span(range);
            let at = match direction {
                UITextLayoutDirection::Left | UITextLayoutDirection::Up => start,
                _ => end,
            };
            Some(TextPosition::at(self.mtm(), at))
        }

        #[unsafe(method_id(characterRangeByExtendingPosition:inDirection:))]
        fn extending(
            &self,
            position: &UITextPosition,
            direction: UITextLayoutDirection,
        ) -> Option<Retained<UITextRange>> {
            let at = offset(position);
            let len = self.document().len();
            let (start, end) = match direction {
                UITextLayoutDirection::Left | UITextLayoutDirection::Up => {
                    (at.saturating_sub(1), at)
                }
                _ => (at, (at + 1).min(len)),
            };
            Some(TextRange::between(self.mtm(), start, end))
        }

        #[unsafe(method(baseWritingDirectionForPosition:inDirection:))]
        fn base_writing_direction(
            &self,
            _position: &UITextPosition,
            _direction: UITextStorageDirection,
        ) -> NSWritingDirection {
            NSWritingDirection::Natural
        }

        #[unsafe(method(setBaseWritingDirection:forRange:))]
        fn set_base_writing_direction(&self, _direction: NSWritingDirection, _range: &UITextRange) {
        }

        #[unsafe(method(firstRectForRange:))]
        fn first_rect(&self, _range: &UITextRange) -> CGRect {
            self.ivars().caret.get()
        }

        #[unsafe(method(caretRectForPosition:))]
        fn caret_rect(&self, _position: &UITextPosition) -> CGRect {
            self.ivars().caret.get()
        }

        #[unsafe(method_id(selectionRectsForRange:))]
        fn selection_rects(&self, _range: &UITextRange) -> Retained<NSArray<UITextSelectionRect>> {
            NSArray::new()
        }

        #[unsafe(method_id(closestPositionToPoint:))]
        fn closest(&self, _point: CGPoint) -> Option<Retained<UITextPosition>> {
            Some(TextPosition::at(self.mtm(), self.document().caret()))
        }

        #[unsafe(method_id(closestPositionToPoint:withinRange:))]
        fn closest_within(
            &self,
            _point: CGPoint,
            range: &UITextRange,
        ) -> Option<Retained<UITextPosition>> {
            let (start, end) = span(range);
            Some(TextPosition::at(
                self.mtm(),
                self.document().caret().clamp(start, end),
            ))
        }

        #[unsafe(method_id(characterRangeAtPoint:))]
        fn character_range_at(&self, _point: CGPoint) -> Option<Retained<UITextRange>> {
            let caret = self.document().caret();
            Some(TextRange::between(self.mtm(), caret, caret))
        }
    }
);

impl TextView {
    pub(crate) fn new(mtm: MainThreadMarker) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(TextViewState::default());
        unsafe { msg_send![super(this), init] }
    }

    fn delegate(&self) -> Option<Retained<ProtocolObject<dyn UITextInputDelegate>>> {
        self.ivars().delegate.borrow().as_ref().and_then(Weak::load)
    }

    fn input(&self) -> TextInput {
        self.ivars().input.get()
    }

    fn document(&self) -> std::cell::RefMut<'_, TextDocument> {
        self.ivars().document.borrow_mut()
    }

    fn moved(&self, from: usize, by: NSInteger) -> Option<Retained<UITextPosition>> {
        let to = from.checked_add_signed(by)?;
        (to <= self.document().len()).then(|| TextPosition::at(self.mtm(), to))
    }

    /// Raise the keyboard `input` asks for. Each ask starts the keyboard's
    /// text over, since the field's caret may have moved: the system is told,
    /// so a composition or a suggestion of the old text is dropped.
    pub(crate) fn ask(&self, input: TextInput) {
        let changed = self.ivars().input.replace(input) != input;
        let delegate = self.delegate();
        let me = ProtocolObject::<dyn UITextInput>::from_ref(self);
        if let Some(delegate) = &delegate {
            delegate.selectionWillChange(Some(me));
            delegate.textWillChange(Some(me));
        }
        self.document().clear();
        if let Some(delegate) = &delegate {
            delegate.textDidChange(Some(me));
            delegate.selectionDidChange(Some(me));
        }
        if !self.isFirstResponder() {
            self.becomeFirstResponder();
        } else if changed {
            // The traits are read as the keyboard comes up; a field of
            // another kind taking it over has them read again.
            self.reloadInputViews();
        }
    }

    /// Put the keyboard away.
    pub(crate) fn dismiss(&self) {
        self.document().clear();
        self.resignFirstResponder();
        // UIKit hands first responder back to winit's view, which takes a
        // keyboard of its own; that one goes down too.
        if let Some(parent) = self.superview().filter(|parent| parent.isFirstResponder()) {
            parent.resignFirstResponder();
        }
    }

    pub(crate) fn set_caret(&self, caret: CGRect) {
        self.ivars().caret.set(caret);
    }
}

fn queue(typed: Vec<Typed>) {
    for typed in typed {
        super::wgpu_canvas::push_typed(typed);
    }
}

/// A place in the keyboard's text, in UTF-16 units.
pub(crate) struct PositionState(usize);

define_class!(
    #[unsafe(super(UITextPosition, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "Kiss3dTextPosition"]
    #[ivars = PositionState]
    pub(crate) struct TextPosition;

    unsafe impl NSObjectProtocol for TextPosition {}
);

impl TextPosition {
    fn at(mtm: MainThreadMarker, at: usize) -> Retained<UITextPosition> {
        let this = Self::alloc(mtm).set_ivars(PositionState(at));
        let this: Retained<Self> = unsafe { msg_send![super(this), init] };
        this.into_super()
    }
}

/// A stretch of the keyboard's text, start to end in UTF-16 units.
pub(crate) struct RangeState(usize, usize);

define_class!(
    #[unsafe(super(UITextRange, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "Kiss3dTextRange"]
    #[ivars = RangeState]
    pub(crate) struct TextRange;

    unsafe impl NSObjectProtocol for TextRange {}

    impl TextRange {
        #[unsafe(method(isEmpty))]
        fn is_empty(&self) -> bool {
            self.ivars().0 == self.ivars().1
        }

        #[unsafe(method_id(start))]
        fn start(&self) -> Retained<UITextPosition> {
            TextPosition::at(self.mtm(), self.ivars().0)
        }

        #[unsafe(method_id(end))]
        fn end(&self) -> Retained<UITextPosition> {
            TextPosition::at(self.mtm(), self.ivars().1)
        }
    }
);

impl TextRange {
    fn between(mtm: MainThreadMarker, start: usize, end: usize) -> Retained<UITextRange> {
        let this = Self::alloc(mtm).set_ivars(RangeState(start, end));
        let this: Retained<Self> = unsafe { msg_send![super(this), init] };
        this.into_super()
    }
}

/// Where `position` sits: every position the keyboard hands back is one this
/// view made, and anything else reads as the start.
fn offset(position: &UITextPosition) -> usize {
    if position.isKindOfClass(TextPosition::class()) {
        // Checked just above to be one of ours.
        let ours = unsafe { &*std::ptr::from_ref(position).cast::<TextPosition>() };
        ours.ivars().0
    } else {
        0
    }
}

/// The start and end of `range`, as [`offset`] reads them.
fn span(range: &UITextRange) -> (usize, usize) {
    let (start, end) = (offset(&range.start()), offset(&range.end()));
    (start.min(end), start.max(end))
}
