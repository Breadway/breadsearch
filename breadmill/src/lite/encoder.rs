//! Runs only in a child. Each step embeds at most one passage so a foreground
//! query never sits behind the rest of a large document.
use super::db::{self, DIM};
use anyhow::{ensure, Context, Result};
use ort::{session::Session, value::Tensor};
use rusqlite::{params, Connection, OptionalExtension};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, Read, Write},
    path::PathBuf,
};
use tokenizers::{Encoding, Tokenizer};

const REV: &str = "ea104dacec62c0de699686887e3f920caeb4f3e3";
const FILES: [(&str, &str, u64); 2] = [
    (
        "onnx/model_int8.onnx",
        "bf64d05457cb391fa88d045faf5927a15ea36d96228ddf23ea970087afdc1197",
        33760831,
    ),
    (
        "tokenizer.json",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        711396,
    ),
];
pub fn dir() -> PathBuf {
    breadsearch_shared::cache_dir()
        .join("bge-small-en-v1.5")
        .join(REV)
}
fn verify(bytes: &[u8], sha: &str) -> Result<()> {
    ensure!(
        hex::encode(Sha256::digest(bytes)) == sha,
        "invalid BGE checksum"
    );
    Ok(())
}
pub fn fetch() -> Result<()> {
    for (name, sha, size) in FILES {
        let path = dir().join(name);
        fs::create_dir_all(path.parent().unwrap())?;
        if path.exists() && verify(&fs::read(&path)?, sha).is_ok() {
            continue;
        }
        let url = format!("https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/{REV}/{name}");
        let mut data = Vec::new();
        ureq::get(&url)
            .timeout(std::time::Duration::from_secs(300))
            .call()?
            .into_reader()
            .take(size + 1)
            .read_to_end(&mut data)?;
        verify(&data, sha)?;
        let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
        let mut file = fs::File::create_new(&tmp)?;
        file.write_all(&data)?;
        file.sync_all()?;
        fs::rename(tmp, path)?;
    }
    Ok(())
}
struct Encoder {
    session: Session,
    tokenizer: Tokenizer,
}
impl Encoder {
    fn load() -> Result<Self> {
        crate::runtime::ensure_ort_runtime().map_err(anyhow::Error::msg)?;
        for (name, sha, _) in FILES {
            verify(&fs::read(dir().join(name))?, sha)?;
        }
        let session = Session::builder()?
            .with_intra_threads(2)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(dir().join(FILES[0].0))?;
        let tokenizer = Tokenizer::from_file(dir().join(FILES[1].0)).map_err(anyhow::Error::msg)?;
        Ok(Self { session, tokenizer })
    }
    fn encode(&self, s: &str) -> Result<Encoding> {
        self.tokenizer.encode(s, false).map_err(anyhow::Error::msg)
    }
    fn embed(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(tokens.len() <= 510);
        let mut ids = vec![101_i64]; // pinned BERT tokenizer: CLS, content, SEP
        ids.extend(tokens.iter().copied().map(i64::from));
        ids.push(102);
        let n = ids.len();
        let tensor = |x: Vec<i64>| Tensor::from_array(([1, n], x));
        let inputs = ort::inputs!["input_ids"=>tensor(ids)?,"attention_mask"=>tensor(vec![1;n])?,"token_type_ids"=>tensor(vec![0;n])?];
        let out = self.session.run(inputs)?;
        let (shape, data) = out
            .get("last_hidden_state")
            .context("missing BGE hidden states")?
            .try_extract_tensor::<f32>()?;
        ensure!(
            shape.len() == 3 && shape[0] == 1 && shape[1] == n as i64 && shape[2] == DIM as i64
        );
        let cls = &data[..DIM];
        let norm = cls.iter().map(|v| v * v).sum::<f32>().sqrt();
        ensure!(norm.is_finite() && norm > 0.);
        Ok(cls.iter().map(|v| v / norm).collect())
    }
}
struct Job {
    id: i64,
    rev: i64,
    encoding: Encoding,
    pos: usize,
}
fn step(db: &Connection, model: &mut Encoder, job: &mut Option<Job>) -> Result<bool> {
    if job.is_none() {
        let row = db
            .query_row(
                "SELECT id,rev,body FROM docs WHERE ready=0 ORDER BY id LIMIT 1",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get::<_, String>(2)?)),
            )
            .optional()?;
        let Some((id, rev, text)) = row else {
            return Ok(false);
        };
        *job = Some(Job {
            id,
            rev,
            encoding: model.encode(&text)?,
            pos: 0,
        });
    }
    let Job {
        id,
        rev,
        encoding,
        pos,
    } = job.as_mut().unwrap();
    let (id, rev) = (*id, *rev);
    let end = (*pos + 448).min(encoding.len());
    let mut blob = Vec::new();
    if end > 0 {
        for v in model.embed(&encoding.get_ids()[*pos..end])? {
            blob.extend(v.to_le_bytes())
        }
    }
    let tx = db.unchecked_transaction()?;
    if tx.execute(
        "UPDATE docs SET ready=? WHERE id=? AND rev=? AND ready=0",
        params![end == encoding.len(), id, rev],
    )? == 0
    {
        *job = None;
        return Ok(true);
    }
    if *pos == 0 {
        tx.execute("DELETE FROM passages WHERE doc=?", [id])?;
    }
    if end > 0 {
        let offsets = encoding.get_offsets();
        tx.execute(
            "INSERT INTO passages VALUES(?,?,?,?)",
            params![id, offsets[*pos].0 as i64, offsets[end - 1].1 as i64, blob],
        )?;
    }
    tx.commit()?;
    if end == encoding.len() {
        *job = None
    } else {
        *pos = end - 64
    }
    Ok(true)
}
pub fn run() -> Result<()> {
    // The parent can exit during load or inference. A closed socket is normal.
    match serve() {
        Err(e)
            if e.downcast_ref::<std::io::Error>().is_some_and(|e| {
                matches!(
                    e.kind(),
                    std::io::ErrorKind::BrokenPipe | std::io::ErrorKind::ConnectionReset
                )
            }) =>
        {
            Ok(())
        }
        result => result,
    }
}

fn serve() -> Result<()> {
    let db = db::open()?;
    let mut model = Encoder::load()?;
    let mut job = None;
    let mut out = std::io::stdout().lock();
    writeln!(out, "true")?;
    out.flush()?;
    for line in std::io::stdin().lock().lines() {
        let req: Option<String> = serde_json::from_str(&line?)?;
        if let Some(q) = req {
            let tokens = model.encode(&format!(
                "Represent this sentence for searching relevant passages: {q}"
            ))?;
            let vector = model.embed(&tokens.get_ids()[..tokens.len().min(510)])?;
            writeln!(out, "{}", serde_json::to_string(&vector)?)?;
        } else {
            writeln!(out, "{}", step(&db, &mut model, &mut job)?)?;
        }
        out.flush()?;
    }
    Ok(())
}
