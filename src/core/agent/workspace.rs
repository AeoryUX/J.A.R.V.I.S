use super::diff::Edit;
use std::fs::{self, File};
use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::{Duration, Instant};

pub const FILE_LIMIT: usize = 256 * 1024;
type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Debug)]
pub struct ProjectRoot {
    path: PathBuf,
    // Prevent renames of the root and its ancestors for the session.
    pins: Arc<Vec<File>>,
}

fn safe_name(name: &str) -> bool {
    let lower = name.to_lowercase();
    let stem = lower.split('.').next().unwrap_or("").trim_end();
    !name.is_empty()
        && !name.ends_with([' ', '.'])
        && !name.contains(['/', '\\', ':', '*', '?', '"', '<', '>', '|', '~'])
        && !name
            .chars()
            .any(|c| c.is_control() || matches!(c,'\u{202a}'..='\u{202e}'|'\u{2066}'..='\u{2069}'))
        && !matches!(
            lower.as_str(),
            ".git"
                | "target"
                | "node_modules"
                | ".ssh"
                | ".aws"
                | ".npmrc"
                | ".netrc"
                | "id_rsa"
                | "id_ed25519"
        )
        && !lower.starts_with(".env")
        && !lower.ends_with(".key")
        && !lower.ends_with(".pem")
        && !matches!(stem, "con" | "aux" | "nul" | "prn" | "conin$" | "conout$")
        && !(stem.len() >= 4
            && (stem.starts_with("com") || stem.starts_with("lpt"))
            && stem.chars().count() == 4)
}

pub(super) fn parts(path: &str) -> Result<Vec<&str>> {
    if path == "." {
        return Ok(Vec::new());
    }
    let names: Vec<_> = path.split(['/', '\\']).collect();
    if path.len() > 2048 || names.len() > 32 || !names.iter().all(|n| safe_name(n)) {
        return Err("Unsafe or excluded project path.".into());
    }
    Ok(names)
}

#[cfg(windows)]
fn pin(path: &Path, directory: bool, write: bool) -> Result<File> {
    use std::ffi::c_void;
    use std::os::windows::{
        fs::{MetadataExt, OpenOptionsExt},
        io::AsRawHandle,
    };
    // FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS.
    // Omit FILE_SHARE_DELETE, and exclude competing file writers.
    let file = fs::OpenOptions::new()
        .read(true)
        .write(write)
        .share_mode(if directory { 3 } else { 1 })
        .custom_flags(0x00200000 | 0x02000000)
        .open(path)
        .map_err(|e| e.to_string())?;
    let m = file.metadata().map_err(|e| e.to_string())?;
    if m.file_attributes() & 0x400 != 0 || (if directory { !m.is_dir() } else { !m.is_file() }) {
        return Err("Reparse points and unexpected file types are blocked.".into());
    }
    if !directory {
        // BY_HANDLE_FILE_INFORMATION consists of thirteen 32-bit fields,
        // including three FILETIMEs. nNumberOfLinks is field eleven.
        #[link(name = "kernel32")]
        extern "system" {
            fn GetFileInformationByHandle(handle: *mut c_void, info: *mut [u32; 13]) -> i32;
        }
        let mut info = [0u32; 13];
        // SAFETY: live file handle and aligned, writable 52-byte output buffer.
        if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0
            || info[10] != 1
        {
            return Err("Cannot establish a single file link.".into());
        }
    }
    Ok(file)
}

#[cfg(not(windows))]
fn pin(_: &Path, _: bool, _: bool) -> Result<File> {
    Err("Project tools require Windows handle containment.".into())
}

#[cfg(windows)]
fn resolved_name(file: &File) -> Result<PathBuf> {
    use std::ffi::{c_void, OsString};
    use std::os::windows::{ffi::OsStringExt, io::AsRawHandle};
    #[link(name = "kernel32")]
    extern "system" {
        fn GetFinalPathNameByHandleW(
            handle: *mut c_void,
            buf: *mut u16,
            size: u32,
            flags: u32,
        ) -> u32;
    }
    let mut buf = vec![0u16; 32768];
    // SAFETY: a live handle and a writable buffer sized in UTF-16 code units.
    // Resolve the actual open object, never a second lookup of the submitted name.
    let len = unsafe {
        GetFinalPathNameByHandleW(file.as_raw_handle(), buf.as_mut_ptr(), buf.len() as u32, 0)
    } as usize;
    if len == 0 || len >= buf.len() {
        return Err("Cannot resolve project handle.".into());
    }
    Ok(PathBuf::from(OsString::from_wide(&buf[..len])))
}

#[cfg(not(windows))]
fn resolved_name(_: &File) -> Result<PathBuf> {
    Err("Project tools require Windows handle containment.".into())
}

// Enumerate the verified directory handle itself. A path-based read_dir
// would perform a second, independent lookup after the containment check.
#[cfg(windows)]
fn entries(dir: &File, remaining: usize, cancel: &AtomicBool) -> Result<Vec<(String, bool)>> {
    use std::{ffi::c_void, os::windows::io::AsRawHandle};
    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileInformationByHandleEx(
            handle: *mut c_void,
            class: i32,
            buf: *mut c_void,
            size: u32,
        ) -> i32;
    }
    #[repr(align(8))]
    struct Buffer([u8; 16384]);
    let mut data = Buffer([0; 16384]);
    let mut result = Vec::new();
    let mut class = 15; // FileFullDirectoryRestartInfo, then FileFullDirectoryInfo
    while result.len() < remaining {
        if cancel.load(Ordering::Acquire) {
            return Err("Cancelled.".into());
        }
        // SAFETY: valid directory handle and aligned, writable bounded buffer.
        if unsafe {
            GetFileInformationByHandleEx(
                dir.as_raw_handle(),
                class,
                data.0.as_mut_ptr().cast(),
                data.0.len() as u32,
            )
        } == 0
        {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(18) {
                break;
            } // ERROR_NO_MORE_FILES
            return Err(err.to_string());
        }
        class = 14;
        let mut record = &data.0[..];
        loop {
            // FILE_FULL_DIR_INFO: fixed header followed by a UTF-16 filename.
            if record.len() < 68 {
                return Err("Invalid directory record.".into());
            }
            let word = |i: usize| u32::from_le_bytes(record[i..i + 4].try_into().unwrap()) as usize;
            let (next, attrs, len) = (word(0), word(56), word(60));
            let bytes = record.get(68..68 + len).ok_or("Invalid directory entry.")?;
            let name: Vec<_> = bytes
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect();
            if attrs & 0x400 == 0 && len % 2 == 0 {
                if let Ok(name) = String::from_utf16(&name) {
                    if name != "." && name != ".." {
                        result.push((name, attrs & 0x10 != 0));
                    }
                }
            }
            if next == 0 || result.len() >= remaining {
                break;
            }
            record = record.get(next..).ok_or("Invalid directory offset.")?;
        }
    }
    Ok(result)
}

#[cfg(not(windows))]
fn entries(_: &File, _: usize, _: &AtomicBool) -> Result<Vec<(String, bool)>> {
    Err("Project tools require Windows handle containment.".into())
}

impl ProjectRoot {
    pub fn open(path: &Path) -> Result<Self> {
        use std::path::{Component, Prefix};
        let mut iter = path.components();
        let Some(Component::Prefix(prefix)) = iter.next() else {
            return Err("Choose an absolute local project folder.".into());
        };
        if !matches!(prefix.kind(), Prefix::Disk(_)) || iter.next() != Some(Component::RootDir) {
            return Err("Only local drive paths are supported.".into());
        }
        let mut full = PathBuf::from(prefix.as_os_str());
        full.push("\\");
        let mut pins = Vec::new();
        for component in iter {
            let Component::Normal(name) = component else {
                return Err("Unexpected path component.".into());
            };
            if !safe_name(name.to_str().ok_or("Invalid folder name.")?) {
                return Err("Excluded project folder.".into());
            }
            full.push(name);
            pins.push(pin(&full, true, false)?);
        }
        if pins.is_empty() {
            return Err("Select a project below the drive root.".into());
        }
        let path = resolved_name(pins.last().ok_or("Missing project folder.")?)?;
        if !matches!(path.components().next(),Some(Component::Prefix(p)) if matches!(p.kind(),Prefix::VerbatimDisk(_) | Prefix::Disk(_)))
        {
            return Err("Unsupported project location.".into());
        }
        Ok(Self {
            path,
            pins: Arc::new(pins),
        })
    }

    // Open each component without following links and keep all ancestors pinned
    // until the operation has finished. Never reopen a checked file by name.
    fn access(&self, path: &str, dir: bool, write: bool) -> Result<(PathBuf, Vec<File>)> {
        let names = parts(path)?;
        if names.is_empty() && !dir {
            return Err("Expected a file.".into());
        }
        let mut full = self.path.clone();
        let mut pins = Vec::new();
        for (i, name) in names.iter().enumerate() {
            full.push(name);
            let last = i + 1 == names.len();
            let handle = pin(&full, dir || !last, write && last)?;
            let resolved = resolved_name(&handle)?;
            if !resolved.starts_with(&self.path)
                || resolved.parent() != full.parent()
                || !resolved
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(safe_name)
            {
                return Err("Path leaves project.".into());
            }
            full = resolved;
            pins.push(handle);
        }
        Ok((full, pins))
    }

    fn text(file: &mut File) -> Result<String> {
        if file.metadata().map_err(|e| e.to_string())?.len() > FILE_LIMIT as u64 {
            return Err("File exceeds 256 KB.".into());
        }
        let mut data = String::new();
        file.take(FILE_LIMIT as u64 + 1)
            .read_to_string(&mut data)
            .map_err(|_| "Expected UTF-8 text.")?;
        if data.len() > FILE_LIMIT || data.contains('\0') {
            return Err("Binary or oversized file.".into());
        }
        Ok(data)
    }

    pub fn read(&self, path: &str) -> Result<String> {
        let (_, mut pins) = self.access(path, false, false)?;
        Self::text(pins.last_mut().ok_or("Expected a file.")?)
    }

    pub fn apply(&self, edit: &Edit, cancel: &AtomicBool) -> Result<()> {
        let (_, mut pins) = self.access(&edit.path, false, true)?;
        let file = pins.last_mut().ok_or("Expected a file.")?;
        if Self::text(file)? != edit.original {
            return Err("File changed. Review a fresh proposal.".into());
        }
        if cancel.load(Ordering::Acquire) {
            return Err("Cancelled.".into());
        }
        // Use the same exclusive writer for validation and commit. Roll back
        // an I/O failure without introducing a path-based rename race.
        let mut replace = |text: &str| -> std::io::Result<()> {
            file.rewind()?;
            file.write_all(text.as_bytes())?;
            file.set_len(text.len() as u64)?;
            file.sync_all()
        };
        if let Err(err) = replace(&edit.replacement) {
            replace(&edit.original).map_err(|_| {
                format!("Write failed ({err}) and rollback failed. Inspect the file.")
            })?;
            return Err(format!("Write failed, original restored: {err}"));
        }
        Ok(())
    }

    pub fn scan(
        &self,
        path: &str,
        query: Option<&str>,
        cancel: &AtomicBool,
        emit: &mut dyn FnMut(&str),
    ) -> Result<()> {
        if query.is_some_and(|q| q.is_empty() || q.len() > 1024) {
            return Err("Expected a 1–1024 byte literal.".into());
        }
        let start = Instant::now();
        let mut todo = vec![(path.to_owned(), 0)];
        let mut visited = 0;
        let mut hits = 0;
        let mut bytes = 0;
        let mut truncated = false;
        let limit = if query.is_some() { 100 } else { 250 };
        while let Some((dir, depth)) = todo.pop() {
            let (_, pins) = match self.access(&dir, true, false) {
                Ok(x) => x,
                Err(_) if depth > 0 => continue,
                Err(e) => return Err(e),
            };
            let handle = pins
                .last()
                .or_else(|| self.pins.last())
                .ok_or("Missing root.")?;
            for (name, directory) in entries(handle, 5001 - visited, cancel)? {
                if cancel.load(Ordering::Acquire) {
                    return Err("Cancelled.".into());
                }
                visited += 1;
                if visited > 5000
                    || bytes > 32 * 1024 * 1024
                    || hits >= limit
                    || start.elapsed() > Duration::from_secs(15)
                {
                    emit("[Scan limit reached]\n");
                    return Ok(());
                }
                if !safe_name(&name) {
                    continue;
                }
                let child = if dir == "." {
                    name
                } else {
                    format!("{dir}/{name}")
                };
                if directory {
                    if depth < 12 {
                        todo.push((child, depth + 1));
                    } else {
                        truncated = true;
                    }
                } else {
                    let Ok(text) = self.read(&child) else {
                        continue;
                    };
                    bytes += text.len();
                    if let Some(q) = query {
                        for (i, line) in text
                            .lines()
                            .enumerate()
                            .filter(|(_, line)| line.contains(q))
                        {
                            emit(&format!(
                                "{}:{}: {}\n",
                                child,
                                i + 1,
                                line.chars().take(400).collect::<String>()
                            ));
                            hits += 1;
                            if hits >= limit {
                                emit("[Match limit reached]\n");
                                return Ok(());
                            }
                        }
                    } else {
                        emit(&format!("{child}\n"));
                        hits += 1;
                    }
                }
            }
        }
        if truncated {
            emit("[Depth limit reached]\n");
        }
        if hits == 0 {
            emit("No results.\n");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_traversal_aliases_and_ignored_components() {
        for p in [
            "../x",
            "src/../x",
            "/x",
            r"C:\x",
            r"\\server\share",
            r"\\?\C:\x",
            "a:b",
            "a//x",
            "a/CON.txt",
            "foo./x",
            ".GIT/config",
            "a/tArGeT/x",
            "node_modules/x",
            ".env.local",
            "GIT~1/x",
            "",
        ] {
            assert!(parts(p).is_err(), "{p}");
        }
        assert!(parts("src/ui/desktop.rs").is_ok());
    }
    #[cfg(windows)]
    #[test]
    fn scan_and_approved_write_stay_scoped() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("jarvis-agent-{}-{nonce}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let file = dir.join("ok.rs");
        fs::write(&file, "hello").unwrap();
        fs::write(dir.join("binary"), [0]).unwrap();
        fs::write(dir.join("large"), vec![b'x'; FILE_LIMIT + 1]).unwrap();
        let root = ProjectRoot::open(&dir).unwrap();
        let cancel = AtomicBool::new(false);
        let mut result = String::new();
        root.scan(".", None, &cancel, &mut |s| result.push_str(s))
            .unwrap();
        assert_eq!(result, "ok.rs\n");
        result.clear();
        root.scan(".", Some("ell"), &cancel, &mut |s| result.push_str(s))
            .unwrap();
        assert_eq!(result, "ok.rs:1: hello\n");
        let edit = Edit::prepare("ok.rs".into(), "hello".into(), "hello", "world").unwrap();
        assert!(root.apply(&edit, &AtomicBool::new(true)).is_err());
        assert_eq!(root.read("ok.rs").unwrap(), "hello");
        root.apply(&edit, &cancel).unwrap();
        assert!(root.apply(&edit, &cancel).is_err());
        assert_eq!(root.read("ok.rs").unwrap(), "world");
        fs::hard_link(&file, dir.join("alias")).unwrap();
        assert!(root.read("alias").is_err());
        drop(root);
        fs::remove_dir_all(dir).unwrap();
    }
}
