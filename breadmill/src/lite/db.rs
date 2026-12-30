use anyhow::Result;
use breadsearch_shared::Hit;
use rusqlite::{params, Connection};
use std::{collections::HashMap, time::Instant};

pub const DIM: usize = 384;
// A new schema, tokenizer, checkpoint, prefix, pooling or window policy gets a new file.
pub fn open() -> Result<Connection> {
    let db = Connection::open(
        breadsearch_shared::state_dir().join("fts2-bge-ea104dac-i8-cls384-v1-448-64.sqlite"),
    )?;
    db.busy_timeout(std::time::Duration::from_secs(2))?;
    db.execute_batch("PRAGMA foreign_keys=ON; PRAGMA cache_size=-8192; PRAGMA temp_store=FILE;")?;
    Ok(db)
}

pub fn init(db: &Connection) -> Result<()> {
    db.execute_batch("PRAGMA page_size=16384; PRAGMA journal_mode=WAL;
 BEGIN IMMEDIATE;
 CREATE TABLE IF NOT EXISTS docs(
 id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT UNIQUE NOT NULL, root TEXT NOT NULL,
 title TEXT NOT NULL, body TEXT NOT NULL, stamp TEXT NOT NULL, hash TEXT NOT NULL,
 rev INTEGER NOT NULL DEFAULT 1, ready INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS names ON docs(title COLLATE NOCASE);
 CREATE INDEX IF NOT EXISTS pending ON docs(id) WHERE ready=0;
 CREATE VIRTUAL TABLE IF NOT EXISTS ft USING fts5(title,path,body,content='docs',content_rowid='id');
 CREATE TRIGGER IF NOT EXISTS add_doc AFTER INSERT ON docs BEGIN
 INSERT INTO ft(rowid,title,path,body) VALUES(new.id,new.title,new.path,new.body); END;
 CREATE TRIGGER IF NOT EXISTS drop_doc AFTER DELETE ON docs BEGIN
 INSERT INTO ft(ft,rowid,title,path,body) VALUES('delete',old.id,old.title,old.path,old.body); END;
 CREATE TRIGGER IF NOT EXISTS edit_doc AFTER UPDATE OF body,title,path ON docs BEGIN
 INSERT INTO ft(ft,rowid,title,path,body) VALUES('delete',old.id,old.title,old.path,old.body);
 INSERT INTO ft(rowid,title,path,body) VALUES(new.id,new.title,new.path,new.body);
 DELETE FROM passages WHERE doc=new.id; END;
 CREATE TABLE IF NOT EXISTS passages(doc INTEGER REFERENCES docs ON DELETE CASCADE,
 start INTEGER NOT NULL, end INTEGER NOT NULL, vector BLOB NOT NULL CHECK(length(vector)=1536),
 PRIMARY KEY(doc,start)) WITHOUT ROWID;
 COMMIT;")?;
    Ok(())
}

pub fn put(
    db: &Connection,
    root: &str,
    path: &str,
    title: &str,
    body: &str,
    stamp: &str,
    hash: &str,
) -> Result<()> {
    let tx = db.unchecked_transaction()?;
    if tx.execute(
        "UPDATE docs SET stamp=?1,root=?2 WHERE path=?3 AND hash=?4",
        params![stamp, root, path, hash],
    )? == 0
    {
        tx.execute(
            "INSERT INTO docs(root,path,title,body,stamp,hash) VALUES(?,?,?,?,?,?)
 ON CONFLICT(path) DO UPDATE SET root=excluded.root,title=excluded.title,body=excluded.body,
 stamp=excluded.stamp,hash=excluded.hash,rev=rev+1,ready=0",
            params![root, path, title, body, stamp, hash],
        )?;
    }
    tx.commit()?;
    Ok(())
}

pub struct Candidate {
    pub id: i64,
    pub excerpt: String,
}

pub fn lexical(db: &Connection, q: &str, k: usize, ranked: bool) -> Result<Vec<Candidate>> {
    let mut hits = Vec::new();
    let mut exact=db.prepare("SELECT id,substr(body,1,256) FROM docs WHERE path=?1 OR title=?1 COLLATE NOCASE ORDER BY path LIMIT ?2")?;
    let read = |r: &rusqlite::Row<'_>| {
        Ok(Candidate {
            id: r.get(0)?,
            excerpt: r.get(1)?,
        })
    };
    for row in exact.query_map(params![q, k as i64], read)? {
        hits.push(row?);
    }
    let terms = q
        .split_whitespace()
        .filter(|s| s.chars().any(char::is_alphanumeric))
        .take(16)
        .map(|s| format!("\"{}\"", s.replace('"', "\"\"")))
        .collect::<Vec<_>>()
        .join(" OR ");
    if !terms.is_empty() && hits.len() < k {
        let order = if ranked {
            "ORDER BY bm25(ft,6,2,1),rowid"
        } else {
            ""
        };
        let mut stmt=db.prepare(&format!("SELECT rowid,substr(snippet(ft,2,'','','...',32),1,2048) FROM ft WHERE ft MATCH ?1 {order} LIMIT ?2"))?;
        for row in stmt.query_map(params![terms, k as i64], read)? {
            let hit = row?;
            if !hits.iter().any(|h| h.id == hit.id) {
                hits.push(hit);
                if hits.len() == k {
                    break;
                }
            }
        }
    }
    Ok(hits)
}

pub fn dense(db: &Connection, query: &[f32], k: usize, until: Instant) -> Result<Vec<Candidate>> {
    anyhow::ensure!(query.len() == DIM);
    let mut stmt=db.prepare("SELECT doc,start,end,vector FROM passages WHERE doc NOT IN (SELECT id FROM docs WHERE ready=0) ORDER BY doc")?;
    let mut rows = stmt.query([])?;
    let mut top: Vec<(f32, i64, i64, i64)> = Vec::new();
    let mut best: Option<(f32, i64, i64, i64)> = None;
    let mut offer = |hit: (f32, i64, i64, i64)| {
        let pos = top.partition_point(|v| v.0 >= hit.0);
        if pos < k {
            top.insert(pos, hit);
            top.truncate(k)
        }
    };
    while let Some(row) = rows.next()? {
        anyhow::ensure!(Instant::now() < until, "dense deadline");
        let id: i64 = row.get(0)?;
        let bytes = row.get_ref(3)?.as_blob()?;
        // Independent accumulators allow vectorization without changing storage precision.
        let mut lanes = [0f32; 8];
        for (block, q) in bytes
            .as_chunks::<32>()
            .0
            .iter()
            .zip(query.as_chunks::<8>().0)
        {
            for i in 0..8 {
                lanes[i] += f32::from_le_bytes(block[i * 4..i * 4 + 4].try_into().unwrap()) * q[i];
            }
        }
        let score = lanes.iter().sum::<f32>();
        if let Some((_, prev, ..)) = best {
            if prev != id {
                offer(best.take().unwrap());
            }
        }
        if best.is_none_or(|(s, ..)| score > s) {
            best = Some((score, id, row.get(1)?, row.get(2)?));
        }
    }
    if let Some(hit) = best {
        offer(hit)
    }
    top.into_iter()
        .map(|(_, id, start, end)| {
            let data: Vec<u8> = db.query_row(
                "SELECT substr(cast(body as blob),?2,?3) FROM docs WHERE id=?1",
                params![id, start + 1, (end - start).min(8192)],
                |r| r.get(0),
            )?;
            Ok(Candidate {
                id,
                excerpt: String::from_utf8_lossy(&data).into_owned(),
            })
        })
        .collect()
}

pub fn fuse(db: &Connection, lists: [Vec<Candidate>; 2], k: usize, len: usize) -> Result<Vec<Hit>> {
    let mut scores = HashMap::new();
    for list in lists {
        for (rank, c) in list.into_iter().enumerate() {
            let entry = scores.entry(c.id).or_insert((0f32, c.excerpt));
            entry.0 += 1. / (61 + rank) as f32;
        }
    }
    let mut hits = Vec::new();
    let mut stmt = db.prepare("SELECT title,path FROM docs WHERE id=?")?;
    for (id, (score, text)) in scores {
        hits.push(stmt.query_row([id], |r| {
            Ok(Hit {
                title: r.get(0)?,
                path: r.get(1)?,
                score,
                snippet: text.chars().take(len).collect(),
            })
        })?);
    }
    hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.path.cmp(&b.path)));
    hits.truncate(k);
    Ok(hits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn multiple_passages_collapse_and_revisions_invalidate_together() -> Result<()> {
        let db = Connection::open_in_memory()?;
        db.execute_batch("PRAGMA foreign_keys=ON;")?;
        init(&db)?;
        put(&db, "/", "/a.txt", "a.txt", "租金 notice", "1", "a")?;
        put(&db, "/", "/b.txt", "b.txt", "ending lease", "1", "b")?;
        let mut v = vec![0f32; DIM];
        v[0] = 1.;
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        db.execute(
            "INSERT INTO passages VALUES(1,0,6,zeroblob(1536)),(1,7,13,?1)",
            [bytes],
        )?;
        let search = || dense(&db, &v, 10, Instant::now() + Duration::from_secs(1));
        assert!(search()?.is_empty(), "partial document leaked");
        db.execute("UPDATE docs SET ready=1 WHERE id=1", [])?;
        put(&db, "/", "/a.txt", "a.txt", "租金 notice", "2", "a")?;
        let results = search()?;
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].excerpt, "notice");
        let combined = fuse(&db, [lexical(&db, "lease", 10, true)?, results], 10, 100)?;
        assert_eq!(combined.len(), 2, "dense-only candidate missing");
        put(&db, "/", "/a.txt", "a.txt", "new body", "3", "c")?;
        assert!(search()?.is_empty());
        assert!(lexical(&db, "notice", 10, true)?.is_empty());
        assert_eq!(
            db.execute("UPDATE docs SET ready=1 WHERE id=1 AND rev=1", [])?,
            0
        );
        assert_eq!(
            db.query_row("SELECT count(*) FROM passages", [], |r| r.get::<_, i64>(0))?,
            0
        );
        db.execute("DELETE FROM docs", [])?;
        db.execute("INSERT INTO ft(ft,rank) VALUES('integrity-check',1)", [])?;
        Ok(())
    }
}
