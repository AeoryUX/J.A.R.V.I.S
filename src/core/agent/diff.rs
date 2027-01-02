use super::workspace::FILE_LIMIT;

#[derive(Debug)]
pub struct Edit {
    pub path: String,
    pub original: String,
    pub replacement: String,
    pub preview: String,
}

impl Edit {
    pub fn prepare(path: String, original: String, old: &str, new: &str) -> Result<Self, String> {
        if old.is_empty() || old == new || new.contains('\0') {
            return Err("Expected a nonempty, changed text selection.".into());
        }
        let start = original
            .find(old)
            .ok_or("Original selection not found. Read the file again.")?;
        if original[start + old.chars().next().unwrap().len_utf8()..].contains(old) {
            return Err("Selection is ambiguous. Include more context.".into());
        }
        let replacement = original.replacen(old, new, 1);
        if replacement.len() > FILE_LIMIT {
            return Err("Edited file exceeds 256 KB.".into());
        }
        let before = original[..start].rfind('\n').map_or(0, |i| i + 1);
        let end = start + old.len();
        let tail = if old.ends_with('\n') && (new.ends_with('\n') || new.is_empty()) {
            0
        } else {
            original[end..]
                .find('\n')
                .map_or(original.len() - end, |n| n + 1)
        };
        let first = 1 + original[..before].bytes().filter(|b| *b == b'\n').count();
        let removed = &original[before..end + tail];
        let added = &replacement[before..start + new.len() + tail];
        if removed.len() + added.len() > 48 * 1024
            || removed.lines().count() + added.lines().count() > 500
        {
            return Err("Preview too large. Propose a smaller change.".into());
        }
        let mut preview = format!("@@ line {first} @@\n");
        for (prefix, block) in [('-', removed), ('+', added)] {
            for line in block.split_inclusive('\n') {
                preview.push(prefix);
                preview.push(' ');
                for ch in line.trim_end_matches('\n').chars() {
                    match ch {
                        '"' | '\'' => preview.push(ch),
                        _ => preview.extend(ch.escape_debug()),
                    }
                }
                if !line.ends_with('\n') {
                    preview.push_str("  [no newline]");
                }
                preview.push('\n');
            }
        }
        Ok(Self {
            path,
            original,
            replacement,
            preview,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preview_uses_complete_lines_and_preserves_crlf() {
        let e = Edit::prepare("a".into(), "one\r\nabc\r\n".into(), "b", "B").unwrap();
        assert_eq!(e.replacement, "one\r\naBc\r\n");
        assert_eq!(e.preview, "@@ line 2 @@\n- abc\\r\n+ aBc\\r\n");
    }
    #[test]
    fn deletion_preview_does_not_include_unchanged_neighbor() {
        let edit = Edit::prepare("a".into(), "one\ntwo\n".into(), "one\n", "").unwrap();
        assert_eq!(edit.preview, "@@ line 1 @@\n- one\n");
        assert_eq!(edit.replacement, "two\n");
    }
    #[test]
    fn ambiguous_and_absent_edits_fail() {
        for old in ["", "z", "aa"] {
            assert!(Edit::prepare("x".into(), "aaa".into(), old, "b").is_err());
        }
    }
}
