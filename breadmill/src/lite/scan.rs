use super::db;
use anyhow::{ensure, Context, Result};
use breadsearch_shared::Config;
use ignore::WalkBuilder;
use notify::{EventKind, RecursiveMode, Watcher};
use rusqlite::{Connection, OptionalExtension};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs,
    io::{Read, Write},
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering::Relaxed},
        mpsc, Arc,
    },
    time::{Duration, Instant},
};
const CAP: usize = 4 << 20;

pub fn extract_child() -> Result<()> {
    let path = std::env::args_os().nth(2).context("missing input")?;
    let limit = libc::rlimit {
        rlim_cur: 256 << 20,
        rlim_max: 256 << 20,
    };
    // SAFETY: the private extractor owns the process and the limit is initialized.
    ensure!(unsafe { libc::setrlimit(libc::RLIMIT_AS, &limit) } == 0);
    let text = crate::extract::extract(Path::new(&path)).map_err(anyhow::Error::msg)?;
    std::io::stdout().write_all(&text.as_bytes()[..text.len().min(CAP + 1)])?;
    Ok(())
}
fn extract(path: &Path) -> Result<String> {
    let mut bytes = Vec::new();
    if matches!(
        path.extension()
            .unwrap_or_default()
            .to_ascii_lowercase()
            .to_str(),
        Some("md" | "txt" | "org")
    ) {
        fs::File::open(path)?
            .take((CAP + 1) as u64)
            .read_to_end(&mut bytes)?;
    } else {
        let mut child = Command::new(std::env::current_exe()?)
            .arg("__extract")
            .arg(path)
            .stdout(Stdio::piped())
            .spawn()?;
        let mut pipe = child.stdout.take().unwrap();
        let output = std::thread::spawn(move || {
            let mut b = Vec::new();
            pipe.read_to_end(&mut b).map(|_| b)
        });
        let start = Instant::now();
        while child.try_wait()?.is_none() {
            if start.elapsed() > Duration::from_secs(10) {
                let _ = child.kill();
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        ensure!(child.wait()?.success(), "extractor failed");
        bytes = output.join().unwrap()?;
    }
    if bytes.len() > CAP {
        eprintln!("breadmill: truncated extracted text at 4 MiB");
        bytes.truncate(CAP);
    }
    Ok(String::from_utf8_lossy(&bytes).replace('\0', " "))
}
fn expand(s: &str) -> PathBuf {
    if let Some(rel) = s.strip_prefix("~/") {
        breadsearch_shared::home_dir().join(rel)
    } else {
        PathBuf::from(s)
    }
}
fn stamp(m: &fs::Metadata) -> String {
    format!(
        "{}:{}:{}:{}:{}",
        m.ino(),
        m.len(),
        m.mtime(),
        m.mtime_nsec(),
        m.ctime_nsec()
    )
}
struct Scan {
    db: Connection,
    config: Config,
    roots: Vec<PathBuf>,
    exclude: Vec<PathBuf>,
}
impl Scan {
    fn enabled(&self) -> bool {
        self.config.power.enabled
            && (self.config.power.run_on_battery || crate::power::on_ac_power())
    }
    fn visit(&self, root: &Path, path: &Path, force: bool) -> Result<()> {
        let Some(key) = path.to_str() else {
            return Ok(());
        };
        let idx = &self.config.index;
        if self.exclude.iter().any(|p| path.starts_with(p))
            || !idx.extensions.iter().any(|ext| {
                path.extension()
                    .is_some_and(|x| x.eq_ignore_ascii_case(ext.as_str()))
            })
        {
            return Ok(());
        }
        let m = fs::symlink_metadata(path)?;
        if !m.is_file() || m.len() as f64 > idx.max_file_mb * 1048576. {
            self.db.execute("DELETE FROM docs WHERE path=?", [key])?;
            return Ok(());
        }
        let current = stamp(&m);
        self.db
            .execute("INSERT OR IGNORE INTO seen VALUES(?)", [key])?;
        let old: Option<String> = self
            .db
            .query_row(
                "SELECT stamp FROM docs WHERE path=? AND root=?",
                [key, root.to_str().unwrap()],
                |r| r.get(0),
            )
            .optional()?;
        if !force && old.as_ref() == Some(&current) {
            return Ok(());
        }
        // An unreadable file has no docs row, so its stamp is kept apart. The table is
        // temporary: a restart, and with it a newer extractor, tries the file again.
        if !force
            && self.db.query_row(
                "SELECT EXISTS(SELECT 1 FROM failed WHERE path=? AND stamp=?)",
                [key, &current],
                |r| r.get(0),
            )?
        {
            return Ok(());
        }
        let text = match extract(path) {
            Ok(s) => s,
            Err(e) => {
                self.db.execute("DELETE FROM docs WHERE path=?", [key])?;
                self.db
                    .execute("INSERT OR REPLACE INTO failed VALUES(?,?)", [key, &current])?;
                eprintln!("breadmill: cannot read {key}: {e}");
                return Ok(());
            }
        };
        ensure!(
            stamp(&fs::symlink_metadata(path)?) == current,
            "file changed during extraction"
        );
        let hash = hex::encode(Sha256::digest(text.as_bytes()));
        db::put(
            &self.db,
            root.to_str().unwrap(),
            key,
            path.file_name().unwrap().to_str().unwrap(),
            &text,
            &current,
            &hash,
        )
    }
    fn reconcile(&self, force: bool) -> Result<()> {
        self.db.execute_batch(
            "CREATE TEMP TABLE IF NOT EXISTS seen(path TEXT PRIMARY KEY);DELETE FROM seen;",
        )?;
        for root in &self.roots {
            if !root.is_dir() {
                continue;
            }
            let mut complete = true;
            let mut power_check = Instant::now();
            for entry in WalkBuilder::new(root)
                .hidden(false)
                .filter_entry({
                    let skip = self.exclude.clone();
                    move |e| !skip.iter().any(|p| e.path().starts_with(p))
                })
                .build()
            {
                if !self.config.power.enabled {
                    return Ok(());
                }
                if power_check.elapsed() >= Duration::from_secs(2) {
                    if !self.enabled() {
                        return Ok(());
                    }
                    power_check = Instant::now();
                }
                match entry {
                    Ok(e) if e.file_type().is_some_and(|t| t.is_file()) => {
                        if let Err(err) = self.visit(root, e.path(), force) {
                            eprintln!("breadmill: skipped file: {err}");
                            complete = false
                        }
                    }
                    Ok(_) => {}
                    Err(_) => complete = false,
                }
            }
            if complete && root.is_dir() {
                self.db.execute(
                    "DELETE FROM docs WHERE root=? AND path NOT IN (SELECT path FROM seen)",
                    [root.to_str().unwrap()],
                )?;
            }
        }
        Ok(())
    }
    fn changed(&self, path: &Path) -> Result<bool> {
        let Some(root) = self.roots.iter().find(|r| path.starts_with(r)) else {
            return Ok(false);
        };
        if !root.is_dir() {
            return Ok(false);
        }
        if matches!(
            path.file_name().and_then(|s| s.to_str()),
            Some(".ignore" | ".gitignore")
        ) {
            return Ok(true);
        }
        if self.exclude.iter().any(|p| path.starts_with(p)) {
            return Ok(false);
        }
        if !path.try_exists()? {
            let Some(key) = path.to_str() else {
                return Ok(false);
            };
            self.db.execute(
                "DELETE FROM docs WHERE path=?1 OR (path>=?1||'/' AND path<?1||'0')",
                [key],
            )?;
            return Ok(false);
        }
        if path.is_dir() {
            return Ok(true);
        }
        // Reuse the walker's parent ignore stack, including nested ignore files.

        if !path.canonicalize()?.starts_with(root.canonicalize()?) {
            return Ok(true);
        }
        let target = path.to_owned();
        if WalkBuilder::new(root)
            .hidden(false)
            .filter_entry(move |entry| target.starts_with(entry.path()))
            .build()
            .flatten()
            .any(|e| e.path() == path)
        {
            self.visit(root, path, true)?;
        }
        Ok(false)
    }
}

pub fn run(config: Config, reindex: Arc<AtomicBool>) -> Result<()> {
    let db = db::open()?;
    let roots: Vec<_> = config.index.roots.iter().map(|r| expand(r)).collect();
    db.execute_batch("CREATE TEMP TABLE roots(path TEXT PRIMARY KEY); CREATE TEMP TABLE seen(path TEXT PRIMARY KEY); CREATE TEMP TABLE failed(path TEXT PRIMARY KEY, stamp TEXT NOT NULL);")?;
    for root in &roots {
        db.execute(
            "INSERT OR IGNORE INTO roots VALUES(?)",
            [root.to_str().context("invalid root")?],
        )?;
    }
    db.execute(
        "DELETE FROM docs WHERE root NOT IN (SELECT path FROM roots)",
        [],
    )?;
    let scan = Scan {
        db,
        roots,
        exclude: config.index.excludes.iter().map(|s| expand(s)).collect(),
        config,
    };
    let (tx, rx) = mpsc::sync_channel(1024);
    let dirty = Arc::new(AtomicBool::new(true));
    let signal = dirty.clone();
    let mut watcher =
        notify::recommended_watcher(move |event: notify::Result<notify::Event>| match event {
            Ok(e) if !e.need_rescan() => {
                if !matches!(e.kind, EventKind::Access(_)) {
                    for path in e.paths {
                        if tx.try_send(path).is_err() {
                            signal.store(true, Relaxed);
                            break;
                        }
                    }
                }
            }
            _ => signal.store(true, Relaxed),
        })?;
    let mut watched = HashSet::new();
    let mut last = Instant::now();
    loop {
        if !scan.enabled() {
            dirty.store(true, Relaxed);
            std::thread::sleep(Duration::from_secs(2));
            continue;
        }
        let force = reindex.swap(false, Relaxed);
        if dirty.swap(false, Relaxed) || force || last.elapsed() > Duration::from_secs(300) {
            for root in &scan.roots {
                if !root.is_dir() {
                    watched.remove(root);
                } else if !watched.contains(root)
                    && watcher.watch(root, RecursiveMode::Recursive).is_ok()
                {
                    watched.insert(root.clone());
                }
            }
            scan.reconcile(force)?;
            last = Instant::now();
        }
        if let Ok(first) = rx.recv_timeout(Duration::from_millis(500)) {
            std::thread::sleep(Duration::from_millis(250));
            let mut paths = HashSet::from([first]);
            paths.extend(rx.try_iter().take(1023));
            for p in paths {
                if !scan.enabled() || !matches!(scan.changed(&p), Ok(false)) {
                    dirty.store(true, Relaxed);
                    break;
                }
            }
        }
    }
}
