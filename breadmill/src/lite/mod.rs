mod db;
#[cfg(feature = "semantic")]
pub mod encoder;
pub mod scan;
mod worker;
use anyhow::{ensure, Result};
use breadsearch_shared::{Config, Request, SearchConfig};
use rusqlite::Connection;
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    os::unix::{
        fs::{FileTypeExt, PermissionsExt},
        net::{UnixListener, UnixStream},
    },
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
        Arc,
    },
    time::{Duration, Instant},
};
use worker::Worker;
struct Server {
    config: SearchConfig,
    worker: Option<Worker>,
    count: AtomicU64,
    force: Arc<AtomicBool>,
}
impl Server {
    fn dispatch(&self, db: &Connection, req: Request) -> Result<Value> {
        match req {
            Request::Query { query, limit } => {
                let _ = self
                    .count
                    .try_update(Relaxed, Relaxed, |n| Some(n.saturating_add(1)));
                let q = query.trim();
                ensure!(!q.is_empty(), "empty query");
                let k = limit.min(self.config.limit).clamp(1, 1000);
                let candidates = (5 * k).min(100).max(k);
                let deadline = Instant::now() + Duration::from_millis(200);
                let rx = self.worker.as_ref().and_then(|w| w.query(q, deadline));
                let tx = db.unchecked_transaction()?;
                let until = Instant::now() + Duration::from_millis(40);
                db.progress_handler(2000, Some(move || Instant::now() >= until))?;
                let lexical = db::lexical(&tx, q, candidates, true);
                db.progress_handler(0, None::<fn() -> bool>)?;
                // Keep exact names and the first literal matches when scoring the
                // entire posting list would exhaust the interactive budget.
                let unranked = lexical.as_ref().is_err_and(|e| {
                    e.downcast_ref::<rusqlite::Error>()
                        .and_then(|e| e.sqlite_error_code())
                        == Some(rusqlite::ErrorCode::OperationInterrupted)
                });
                let lexical = if unranked {
                    db::lexical(&tx, q, candidates, false)?
                } else {
                    lexical?
                };
                let dense = rx
                    .and_then(|rx| {
                        rx.recv_timeout(deadline.saturating_duration_since(Instant::now()))
                            .ok()
                    })
                    .and_then(|v| db::dense(&tx, &v, candidates, deadline).ok());
                let hybrid = dense.is_some();
                let partial = hybrid
                    && tx.query_row(
                        "SELECT EXISTS(SELECT 1 FROM docs WHERE ready=0)",
                        [],
                        |r| r.get::<_, bool>(0),
                    )?;
                let hits = db::fuse(
                    &tx,
                    [lexical, dense.unwrap_or_default()],
                    k,
                    self.config.snippet_len,
                )?;
                Ok(json!({
                    "type":"hits", "hits":hits,
                    "mode": if hybrid {"hybrid"} else {"lexical"},
                    "score_kind":"rrf",
                    "degraded_reason": if unranked {Some("lexical ranking deadline")} else if partial {Some("semantic backfill pending")} else {
                        (self.worker.is_some() && !hybrid).then_some("semantic unavailable or deadline reached")
                    }
                }))
            }
            Request::Status => {
                let (indexed, pending): (i64, i64) = db.query_row(
                    "SELECT (SELECT count(*) FROM docs),(SELECT count(*) FROM docs WHERE ready=0)",
                    [],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )?;
                let s = self.worker.as_ref().map(Worker::status).unwrap_or_default();
                Ok(json!({
                    "type":"status_info", "indexed":indexed,
                    "pending": if self.worker.is_some(){pending}else{0},
                    "lexical_ready":true,
                    "mode":if self.worker.is_some(){"hybrid"}else{"lexical"},
                    "semantic_coverage": (indexed-pending) as f64/indexed.max(1) as f64,
                    "model_ready":s.ready, "model_error":s.error, "model_bytes":s.bytes,
                    "in_flight":usize::from(s.busy), "loading":s.loading,
                    "queries_served":self.count.load(Relaxed), "version":env!("CARGO_PKG_VERSION")
                }))
            }
            cmd => {
                match cmd {
                    Request::Reindex => self.force.store(true, Relaxed),
                    Request::LoadModel | Request::UnloadModel => {
                        let worker = self
                            .worker
                            .as_ref()
                            .ok_or_else(|| anyhow::anyhow!("semantic search disabled"))?;
                        if matches!(cmd, Request::UnloadModel) {
                            worker.unload()?
                        } else {
                            worker.load()?
                        }
                    }
                    _ => unreachable!(),
                };
                Ok(json!({"type":"ok"}))
            }
        }
    }
    fn handle(&self, db: &Connection, mut stream: UnixStream) -> Result<()> {
        let timeout = Some(Duration::from_secs(2));
        stream.set_read_timeout(timeout)?;
        stream.set_write_timeout(timeout)?;
        let mut line = String::new();
        BufReader::new(&stream).take(65536).read_line(&mut line)?;
        let response = serde_json::from_str(&line)
            .map_err(anyhow::Error::from)
            .and_then(|req| self.dispatch(db, req))
            .unwrap_or_else(|e| json!({"type":"error","message":e.to_string()}));
        writeln!(stream, "{response}")?;
        Ok(())
    }
}
pub fn serve(config: Config, force: bool) -> Result<()> {
    ensure!(
        matches!(
            config.search.engine.as_str(),
            "legacy" | "lexical" | "hybrid"
        ),
        "unknown search engine"
    );
    let dir = breadsearch_shared::state_dir();
    fs::create_dir_all(&dir)?;
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700))?;
    let lock = fs::File::create(dir.join("lite.lock"))?;
    lock.try_lock()?;
    let path = breadsearch_shared::socket_path();
    if let Err(e) = UnixStream::connect(&path) {
        if e.kind() == std::io::ErrorKind::ConnectionRefused
            && fs::symlink_metadata(&path)?.file_type().is_socket()
        {
            fs::remove_file(&path)?;
        }
    }
    let listener = UnixListener::bind(&path)?;
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
    db::init(&db::open()?)?;
    let force = Arc::new(AtomicBool::new(force));
    let server = Arc::new(Server {
        config: config.search.clone(),
        worker: (cfg!(feature = "semantic") && config.search.engine != "lexical")
            .then(|| Worker::new(config.search.idle_seconds, config.power.clone())),
        count: AtomicU64::new(0),
        force: force.clone(),
    });
    std::thread::spawn(move || loop {
        if let Err(e) = scan::run(config.clone(), force.clone()) {
            eprintln!("breadmill: indexer: {e}");
            std::thread::sleep(Duration::from_secs(5));
        }
    });
    std::thread::scope(|scope| -> Result<()> {
        for _ in 0..4 {
            let server = server.clone();
            let db = db::open()?;
            let socket = listener.try_clone()?;
            scope.spawn(move || {
                for stream in socket.incoming().flatten() {
                    let _ = server.handle(&db, stream);
                }
            });
        }
        Ok(())
    })
}
