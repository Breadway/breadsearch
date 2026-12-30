use super::db;
use anyhow::{ensure, Result};
use breadsearch_shared::PowerConfig;
use std::{
    io::{BufRead, BufReader, Write},
    os::unix::net::UnixStream,
    process::Child,
    sync::{mpsc, Arc, Mutex},
    time::{Duration, Instant},
};

#[derive(Default, Clone)]
pub struct Status {
    pub ready: bool,
    pub busy: bool,
    pub loading: bool,
    pub bytes: Option<u64>,
    pub error: Option<String>,
}
struct Process {
    child: Child,
    pipe: BufReader<UnixStream>,
}
impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Process {
    #[cfg(feature = "semantic")]
    fn start() -> Result<Self> {
        use std::os::unix::process::CommandExt;
        let parent = std::process::id();
        let (host, child) = UnixStream::pair()?;
        host.set_read_timeout(Some(Duration::from_secs(30)))?;
        host.set_write_timeout(Some(Duration::from_secs(2)))?;
        let mut cmd = std::process::Command::new(std::env::current_exe()?);
        // SAFETY: only async-signal-safe Linux syscalls run before exec. Check
        // for parent death in the interval between fork and prctl as well.
        unsafe {
            cmd.pre_exec(move || {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0
                    || libc::getppid() as u32 != parent
                {
                    return Err(std::io::Error::from_raw_os_error(libc::ESRCH));
                }
                Ok(())
            });
        }
        let child = cmd
            .arg("__bge")
            .env("TOKENIZERS_PARALLELISM", "false")
            .stdin(std::os::fd::OwnedFd::from(child.try_clone()?))
            .stdout(std::os::fd::OwnedFd::from(child))
            .spawn()?;
        let mut worker = Self {
            child,
            pipe: BufReader::new(host),
        };
        ensure!(worker.receive::<bool>()?, "BGE unavailable");
        Ok(worker)
    }
    fn receive<T: serde::de::DeserializeOwned>(&mut self) -> Result<T> {
        let mut buf = String::new();
        ensure!(
            self.pipe.read_line(&mut buf)? > 0,
            "BGE worker exited; check model checksums and ONNX Runtime"
        );
        Ok(serde_json::from_str(&buf)?)
    }
    fn send<T: serde::de::DeserializeOwned>(&mut self, q: Option<&str>) -> Result<T> {
        writeln!(self.pipe.get_mut(), "{}", serde_json::to_string(&q)?)?;
        self.receive()
    }
}

enum Request {
    Load,
    Unload(mpsc::Sender<()>),
    Query(String, Instant, mpsc::Sender<Vec<f32>>),
}
pub struct Worker {
    state: Arc<Mutex<Status>>,
    tx: mpsc::SyncSender<Request>,
}
impl Worker {
    pub fn new(idle: u64, power: PowerConfig) -> Self {
        let (tx, rx) = mpsc::sync_channel(8);
        let state = Arc::new(Mutex::new(Status::default()));
        let shared = state.clone();
        std::thread::spawn(move || {
            if let Err(e) = supervise(rx, &shared, idle, power) {
                *shared.lock().unwrap() = Status {
                    error: Some(e.to_string()),
                    ..Status::default()
                };
            }
        });
        Self { tx, state }
    }
    pub fn status(&self) -> Status {
        self.state.lock().unwrap().clone()
    }
    pub fn load(&self) -> Result<()> {
        self.tx
            .try_send(Request::Load)
            .map_err(|_| anyhow::anyhow!("worker busy"))
    }
    pub fn unload(&self) -> Result<()> {
        let s = self.status();
        ensure!(!s.busy && !s.loading, "worker busy");
        let (tx, rx) = mpsc::channel();
        self.tx
            .try_send(Request::Unload(tx))
            .map_err(|_| anyhow::anyhow!("worker busy"))?;
        rx.recv_timeout(Duration::from_secs(1))?;
        Ok(())
    }
    pub fn query(&self, q: &str, deadline: Instant) -> Option<mpsc::Receiver<Vec<f32>>> {
        let (tx, rx) = mpsc::channel();
        let ready = self.status().ready;
        self.tx
            .try_send(Request::Query(q.into(), deadline, tx))
            .ok()?;
        ready.then_some(rx)
    }
}
fn supervise(
    rx: mpsc::Receiver<Request>,
    state: &Mutex<Status>,
    idle: u64,
    power: PowerConfig,
) -> Result<()> {
    let db = db::open()?;
    let mut child: Option<Process> = None;
    let mut last = Instant::now();
    let mut paused = false;
    let mut retry = last;
    let mut more = false;
    loop {
        let req = match rx.recv_timeout(if more {
            Duration::ZERO
        } else {
            Duration::from_millis(500)
        }) {
            Ok(r) => Some(r),
            Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
            Err(_) => None,
        };
        if let Some(Request::Unload(reply)) = req {
            paused = true;
            more = false;
            child = None;
            state.lock().unwrap().ready = false;
            let _ = reply.send(());
            continue;
        }
        if req.is_some() {
            paused = false;
            last = Instant::now();
        }
        let auto = req.is_none()
            && !paused
            && power.enabled
            && (power.run_on_battery || crate::power::on_ac_power())
            && (more
                || db.query_row("SELECT EXISTS(SELECT 1 FROM docs WHERE ready=0)", [], |r| {
                    r.get::<_, bool>(0)
                })?);
        if req.is_none() && !auto {
            more = false;
            if let Some(proc) = child.as_mut() {
                if proc.child.try_wait()?.is_some()
                    || (idle > 0 && last.elapsed() >= Duration::from_secs(idle))
                {
                    child = None;
                    state.lock().unwrap().ready = false;
                }
            }
            continue;
        }
        if child.is_none() {
            more = false;
            if Instant::now() < retry && !matches!(req, Some(Request::Load)) {
                continue;
            }
            state.lock().unwrap().loading = true;
            let result = start();
            let mut s = state.lock().unwrap();
            s.loading = false;
            match result {
                Ok((p, bytes)) => {
                    child = Some(p);
                    s.bytes = Some(bytes);
                    s.ready = true;
                    s.error = None;
                    last = Instant::now()
                }
                Err(e) => {
                    s.error = Some(e.to_string());
                    retry = Instant::now() + Duration::from_secs(10);
                }
            }
            continue;
        }
        let proc = child.as_mut().unwrap();
        state.lock().unwrap().busy = true;
        let result = match req {
            Some(Request::Query(text, deadline, reply)) if Instant::now() < deadline => {
                proc.send(Some(&text)).map(|v| {
                    let _ = reply.send(v);
                })
            }
            None => proc.send(None).map(|progress| {
                more = progress;
                if progress {
                    last = Instant::now();
                }
            }),
            _ => Ok(()),
        };
        let mut s = state.lock().unwrap();
        s.busy = false;
        if let Err(e) = result {
            child = None;
            more = false;
            s.ready = false;
            s.error = Some(e.to_string());
            retry = Instant::now() + Duration::from_secs(10);
        }
    }
}
#[cfg(feature = "semantic")]
fn start() -> Result<(Process, u64)> {
    let dir = super::encoder::dir();
    ensure!(
        dir.join("tokenizer.json").is_file() && dir.join("onnx/model_int8.onnx").is_file(),
        "run breadmill fetch-bge"
    );
    let bytes = dir.join("onnx/model_int8.onnx").metadata()?.len();
    Ok((Process::start()?, bytes))
}
#[cfg(not(feature = "semantic"))]
fn start() -> Result<(Process, u64)> {
    anyhow::bail!("semantic support disabled")
}
