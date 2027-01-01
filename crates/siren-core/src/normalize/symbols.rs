//! Conditional and unconditional symbol expansion steps.

use super::spans::Doc;
use super::text_util::{
    Context, PUNCTUATION, before_value, contains_char, is_space, join_non_empty, keys_at,
};

const SYMBOL_KEYS: &[&str] = &[
    "+/-", "&", "+", "=", "@", "%", "\u{00B0}", "#", "\u{00B2}", "\u{00B3}", "\u{03C0}",
    "\u{00D7}", "\u{00B1}", "\u{00BD}", "\u{00A7}", "$", "\u{20AC}", "\u{00A3}", "\u{00A5}",
    "\u{20A9}", "<", ">", "\u{2264}", "\u{2265}", "~", "\u{2248}",
];

fn read_symbol(key: &str, ctx: &Context<'_>, conditional: bool) -> Option<&'static str> {
    match key {
        "<" => (conditional && before_value(ctx)).then_some("less than"),
        ">" => (conditional && before_value(ctx)).then_some("greater than"),
        "\u{2264}" => (conditional && before_value(ctx)).then_some("less than or equal to"),
        "\u{2265}" => (conditional && before_value(ctx)).then_some("greater than or equal to"),
        "~" | "\u{2248}" => (conditional && before_value(ctx)).then_some("approximately"),
        "&" if !conditional => Some("and"),
        "+" if !conditional => Some("plus"),
        "=" if !conditional => Some("equals"),
        "@" if !conditional => Some("at"),
        "%" if !conditional => Some("percent"),
        "\u{00B0}" if !conditional => Some("degrees"),
        "#" if !conditional => Some("hash"),
        "\u{00B2}" if !conditional => Some("squared"),
        "\u{00B3}" if !conditional => Some("cubed"),
        "\u{03C0}" if !conditional => Some("pi"),
        "\u{00D7}" if !conditional => Some("times"),
        "\u{00B1}" if !conditional => Some("plus or minus"),
        "\u{00BD}" if !conditional => Some("one half"),
        "\u{00A7}" if !conditional => Some("section"),
        "$" if !conditional => Some("dollar"),
        "\u{20AC}" if !conditional => Some("euro"),
        "\u{00A3}" if !conditional => Some("pound"),
        "\u{00A5}" if !conditional => Some("yen"),
        "\u{20A9}" if !conditional => Some("won"),
        "+/-" if !conditional => Some("plus or minus"),
        _ => None,
    }
}

/// Applies either the conditional (`<`, `>`, `≤`, `≥`, `~`, `≈` before values)
/// or unconditional symbol pass.
pub(crate) fn apply_symbols(doc: &mut Doc, conditional: bool) {
    let text = doc.chars().to_vec();
    let mut start = 0usize;
    while start < text.len() {
        let mut sym = start;
        while matches!(text.get(sym), Some(&c) if is_space(c)) {
            sym += 1;
        }
        let mut words: Vec<String> = Vec::new();
        let mut end = sym;
        loop {
            let found = keys_at(&text, end, SYMBOL_KEYS);
            let Some(&(key, key_len)) = found.first() else {
                break;
            };
            let ctx = Context::new(&text, end, end + key_len);
            let Some(reading) = read_symbol(key, &ctx, conditional) else {
                break;
            };
            if !reading.is_empty() {
                words.push(reading.to_string());
            }
            end += key_len;
        }
        if end == sym {
            start = if sym > start { sym } else { start + 1 };
            continue;
        }
        while matches!(text.get(end), Some(&c) if is_space(c)) {
            end += 1;
        }
        let left = start > 0 && matches!(text.get(start - 1), Some(&c) if !is_space(c));
        let replacement = if words.is_empty() {
            if left && end < text.len() {
                " ".to_string()
            } else {
                String::new()
            }
        } else {
            let right = matches!(text.get(end), Some(&c) if !contains_char(PUNCTUATION, c));
            let mut s = String::new();
            if left {
                s.push(' ');
            }
            s.push_str(&join_non_empty(&words, " "));
            if right {
                s.push(' ');
            }
            s
        };
        doc.replace(start, end, &replacement);
        start = end;
    }
    doc.commit();
}
