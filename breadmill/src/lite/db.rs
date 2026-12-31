use anyhow::Result;
use breadsearch_shared::Hit;
use rusqlite::{params, Connection};
use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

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

/// Keyword matches as document ids, best first.
pub struct Lexical {
    /// Files whose name or path is the whole query.
    pub exact: Vec<i64>,
    /// False when the exact-name lookup ran out of time: `exact` may then miss files.
    pub exact_complete: bool,
    pub matches: Vec<i64>,
    /// False when ranking ran out of time: `matches` is then in index order.
    pub ranked: bool,
}

fn terms(q: &str) -> impl Iterator<Item = &str> {
    q.split_whitespace()
        .filter(|s| s.chars().any(char::is_alphanumeric))
        .take(16)
}

/// Collect ids until the query ends or `until` passes. Returns whether it finished.
fn ids_within(
    db: &Connection,
    sql: &str,
    args: impl rusqlite::Params,
    until: Instant,
    out: &mut Vec<i64>,
) -> Result<bool> {
    db.progress_handler(2000, Some(move || Instant::now() >= until))?;
    let result = (|| -> rusqlite::Result<()> {
        for id in db.prepare(sql)?.query_map(args, |r| r.get(0))? {
            out.push(id?);
        }
        Ok(())
    })();
    db.progress_handler(0, None::<fn() -> bool>)?;
    match result {
        Ok(()) => Ok(true),
        Err(e) if e.sqlite_error_code() == Some(rusqlite::ErrorCode::OperationInterrupted) => {
            Ok(false)
        }
        Err(e) => Err(e.into()),
    }
}

/// Fresh allowance for the unranked fallback after ranking runs out of time. Fallback only
/// scans FTS matches in index order until the candidate limit, measured under 1 ms on a
/// 6.8 MB corpus; 10 ms leaves headroom for debug builds and slower disks.
const FALLBACK_BUDGET: Duration = Duration::from_millis(10);

pub fn lexical(db: &Connection, q: &str, k: usize, budget: Duration) -> Result<Lexical> {
    lexical_with(db, q, k, budget / 4, budget, FALLBACK_BUDGET)
}

/// The exact-name and ranked passes share `budget`; exact name lookup is capped at
/// `exact_budget`, a quarter of it by default, so it cannot starve ranking. A ranked timeout
/// starts a fresh `fallback_budget` for the unranked fallback. Total worst case is
/// `budget + fallback_budget` (50 ms by default), plus SQLite progress-handler granularity.
fn lexical_with(
    db: &Connection,
    q: &str,
    k: usize,
    exact_budget: Duration,
    budget: Duration,
    fallback_budget: Duration,
) -> Result<Lexical> {
    let start = Instant::now();
    let until = start + budget;
    let exact_until = start + exact_budget;
    let mut exact = Vec::new();
    let exact_complete = ids_within(
        db,
        "SELECT id,path FROM (SELECT id,path FROM docs WHERE path=?1
         UNION SELECT id,path FROM docs WHERE title=?1 COLLATE NOCASE
         ORDER BY path LIMIT ?2) ORDER BY path",
        params![q, k as i64],
        exact_until,
        &mut exact,
    )?;
    let query = terms(q)
        .map(|s| format!("\"{}\"", s.replace('"', "\"\"")))
        .collect::<Vec<_>>()
        .join(" OR ");
    let mut matches = Vec::new();
    let mut ranked = true;
    if !query.is_empty() {
        let args = params![query, k as i64];
        ranked = ids_within(
            db,
            "SELECT rowid FROM ft WHERE ft MATCH ?1 ORDER BY bm25(ft,6,2,1),rowid LIMIT ?2",
            args,
            until,
            &mut matches,
        )?;
        if !ranked {
            matches.clear();
            let fallback_until = Instant::now() + fallback_budget;
            ids_within(
                db,
                "SELECT rowid FROM ft WHERE ft MATCH ?1 LIMIT ?2",
                args,
                fallback_until,
                &mut matches,
            )?;
        }
    }
    matches.retain(|id| !exact.contains(id));
    Ok(Lexical {
        exact,
        exact_complete,
        matches,
        ranked,
    })
}

/// A document's best passage, as byte offsets into its body.
pub struct Passage {
    pub id: i64,
    pub start: i64,
    pub end: i64,
}

pub fn dense(db: &Connection, query: &[f32], k: usize, until: Instant) -> Result<Vec<Passage>> {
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
    Ok(top
        .into_iter()
        .map(|(_, id, start, end)| Passage { id, start, end })
        .collect())
}

/// Merge both lists by reciprocal rank. Text is read only for the hits returned: a preview of
/// one large file can cost more than ranking the whole index.
pub fn fuse(
    db: &Connection,
    q: &str,
    lexical: Lexical,
    dense: &[Passage],
    k: usize,
    len: usize,
) -> Result<Vec<Hit>> {
    let mut keyword = lexical.exact;
    // Index order says nothing about relevance, so it must not outvote semantic ranks.
    if lexical.ranked || dense.is_empty() {
        keyword.extend(lexical.matches);
    }
    let mut scores: HashMap<i64, f32> = HashMap::new();
    let semantic: Vec<i64> = dense.iter().map(|p| p.id).collect();
    for list in [&keyword, &semantic] {
        for (rank, id) in list.iter().enumerate() {
            *scores.entry(*id).or_default() += 1. / (61 + rank) as f32;
        }
    }
    let mut stmt = db.prepare("SELECT title,path FROM docs WHERE id=?")?;
    let mut hits = Vec::new();
    for (id, score) in scores {
        let (title, path) = stmt.query_row([id], |r| Ok((r.get(0)?, r.get(1)?)))?;
        let snippet = String::new();
        hits.push((
            id,
            Hit {
                title,
                path,
                score,
                snippet,
            },
        ));
    }
    hits.sort_by(|(_, a), (_, b)| b.score.total_cmp(&a.score).then(a.path.cmp(&b.path)));
    hits.truncate(k);
    let mut stmt = db.prepare("SELECT body FROM docs WHERE id=?")?;
    hits.into_iter()
        .map(|(id, mut hit)| {
            let body: String = stmt.query_row([id], |r| r.get(0))?;
            let passage = dense.iter().find(|p| p.id == id);
            let matched = keyword
                .contains(&id)
                .then(|| match_start(&body, q, len))
                .flatten();
            let (start, end, contextual) = match (matched, passage) {
                (Some(at), Some(p)) => (at, (p.end as usize).max(at), true),
                (Some(at), None) => (at, body.len(), true),
                (None, Some(p)) => (p.start as usize, p.end as usize, false),
                (None, None) => (0, body.len(), false),
            };
            hit.snippet = if contextual {
                excerpt(&body, start, end, len)
            } else {
                exact_excerpt(&body, start, end, len)
            };
            Ok(hit)
        })
        .collect()
}

/// Where to start a preview of about `len` bytes that covers the most different query words.
fn match_start(body: &str, q: &str, len: usize) -> Option<usize> {
    // ASCII case folding keeps every byte offset valid for the original text.
    let text = body.to_ascii_lowercase();
    let words: Vec<String> = terms(q)
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
        .map(str::to_ascii_lowercase)
        .collect();
    let mut found: Vec<(usize, usize)> = Vec::new();
    for (n, word) in words.iter().enumerate() {
        found.extend(
            text.match_indices(word.as_str())
                .filter(|(at, _)| {
                    let before = text[..*at].chars().next_back();
                    let after = text[at + word.len()..].chars().next();
                    ![before, after]
                        .into_iter()
                        .flatten()
                        .any(char::is_alphanumeric)
                })
                .take(2000)
                .map(|(at, _)| (at, n)),
        );
    }
    found.sort_unstable();
    let mut counts = [0usize; 16];
    let (mut left, mut distinct, mut best) = (0, 0, (0, 0));
    for &(at, word) in &found {
        counts[word] += 1;
        distinct += usize::from(counts[word] == 1);
        while at - found[left].0 > len {
            let old = found[left].1;
            counts[old] -= 1;
            distinct -= usize::from(counts[old] == 0);
            left += 1;
        }
        if distinct > best.0 {
            best = (distinct, found[left].0);
        }
    }
    (best.0 > 0).then_some(best.1)
}

/// `len` characters of `body` from `start` to `end`, used for semantic passages with no query word.
fn exact_excerpt(body: &str, start: usize, end: usize, len: usize) -> String {
    let start = body.floor_char_boundary(start.min(body.len()));
    let end = body.floor_char_boundary(end.max(start).min(body.len()));
    body[start..end].trim_start().chars().take(len).collect()
}

/// `len` characters of `body`, from the start of a word shortly before `start`.
fn excerpt(body: &str, start: usize, end: usize, len: usize) -> String {
    let from = body.floor_char_boundary(start.min(body.len()).saturating_sub(len / 8));
    let start = body.floor_char_boundary(start);
    let begin = if from == 0 {
        0
    } else {
        body[from..start]
            .find(char::is_whitespace)
            .map_or(start, |i| from + i)
    };
    let end = body.floor_char_boundary(end.max(begin));
    body[begin..end].trim_start().chars().take(len).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    const BUDGET: Duration = Duration::from_secs(5);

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
        assert_eq!((results[0].start, results[0].end), (7, 13));
        let combined = fuse(
            &db,
            "lease",
            lexical(&db, "lease", 10, BUDGET)?,
            &results,
            10,
            100,
        )?;
        assert_eq!(combined.len(), 2, "dense-only candidate missing");
        assert!(combined.iter().any(|h| h.snippet == "notice"));
        put(&db, "/", "/a.txt", "a.txt", "new body", "3", "c")?;
        assert!(search()?.is_empty());
        assert!(lexical(&db, "notice", 10, BUDGET)?.matches.is_empty());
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

    #[test]
    fn unranked_matches_do_not_outvote_semantic_ranks() -> Result<()> {
        let db = Connection::open_in_memory()?;
        init(&db)?;
        put(&db, "/", "/a.txt", "a.txt", "the what when", "1", "a")?;
        put(&db, "/", "/b.txt", "b.txt", "climate change", "1", "b")?;
        put(&db, "/", "/the", "the", "named", "1", "c")?;
        let cut_short = |exact: Vec<i64>| Lexical {
            exact,
            exact_complete: true,
            matches: vec![1],
            ranked: false,
        };
        let passage = [Passage {
            id: 2,
            start: 0,
            end: 14,
        }];
        let names = |hits: Vec<Hit>| hits.into_iter().map(|h| h.title).collect::<Vec<_>>();
        assert_eq!(
            names(fuse(&db, "the", cut_short(vec![]), &passage, 5, 50)?),
            ["b.txt"]
        );
        assert_eq!(
            names(fuse(&db, "the", cut_short(vec![]), &[], 5, 50)?),
            ["a.txt"]
        );
        assert!(
            names(fuse(&db, "the", cut_short(vec![3]), &passage, 5, 50)?)
                .contains(&"the".to_string())
        );
        // No time at all still returns without an error.
        lexical(&db, "the", 5, Duration::ZERO)?;
        Ok(())
    }

    fn large_corpus() -> Result<Connection> {
        let db = Connection::open_in_memory()?;
        init(&db)?;
        let common: Vec<String> = (0..16).map(|i| format!("common{i:02}")).collect();
        let rare: Vec<String> = (0..16).map(|i| format!("rareword{i:02}")).collect();
        let filler = "the of and to in a is that for it as was with be by on not he this are or from at which but have an they you were her she there would their we him been has when who will more no if out so said what up its about into than them can only other new some could time these two may then do first any my now such like our over man me even most made after also did many before must through back years where much your way well down should because each just those people how too little state good very make world still own see men work long get here between both life being under never day same another know while last might us great old year off come since against go came right used take three ";
        let tx = db.unchecked_transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO docs(path,root,title,body,stamp,hash,ready) \
                 VALUES(?1,'/',?2,?3,'1',?4,1)",
            )?;
            for i in 0..1266 {
                let mut body = String::new();
                for term in &common {
                    body.push_str(term);
                    body.push(' ');
                }
                for (j, term) in rare.iter().enumerate() {
                    if (i + j * 7) % 17 == 0 {
                        body.push_str(term);
                        body.push(' ');
                    }
                }
                while body.len() < 5400 {
                    body.push_str(filler);
                }
                body.truncate(5400);
                stmt.execute(params![
                    format!("/doc{i:04}.txt"),
                    format!("doc{i:04}.txt"),
                    body,
                    format!("hash{i}")
                ])?;
            }
        }
        tx.commit()?;
        Ok(db)
    }

    #[test]
    fn timed_out_ranking_keeps_bounded_fallback_results() -> Result<()> {
        let db = large_corpus()?;
        let common = (0..16)
            .map(|i| format!("common{i:02}"))
            .collect::<Vec<_>>()
            .join(" ");
        let rare = (0..16)
            .map(|i| format!("rareword{i:02}"))
            .collect::<Vec<_>>()
            .join(" ");
        // A zero ranking budget interrupts the ranked pass deterministically; the
        // generous fallback allowance keeps the test independent of machine speed.
        let fallback = Duration::from_secs(5);
        for (name, query) in [("common16", common), ("rare16", rare)] {
            let found = lexical_with(&db, &query, 50, Duration::ZERO, Duration::ZERO, fallback)?;
            assert!(!found.ranked, "{name}: ranked pass did not time out");
            assert_eq!(
                found.matches.len(),
                50,
                "{name}: fallback must fill candidate limit"
            );
            let hits = fuse(&db, &query, found, &[], 10, 80)?;
            assert_eq!(hits.len(), 10, "{name}: fuse must return k hits");
        }
        Ok(())
    }

    #[test]
    fn cut_short_exact_names_are_reported() -> Result<()> {
        let db = large_corpus()?;
        db.execute("UPDATE docs SET title='README'", [])?;
        let long = Duration::from_secs(5);
        let found = lexical_with(&db, "README", 50, Duration::ZERO, long, long)?;
        assert!(!found.exact_complete);
        assert!(found.ranked);
        let found = lexical_with(&db, "README", 50, long, long, long)?;
        assert!(found.exact_complete);
        assert_eq!(found.exact.len(), 50);
        Ok(())
    }

    #[test]
    fn previews_cover_the_query_words() {
        let body = format!(
            "weight. {} hold more weight, Ω here. {}",
            "x ".repeat(400),
            "y ".repeat(400)
        );
        let at = match_start(&body, "hold \"MORE\" weight?", 60).unwrap();
        assert!(body[at..].starts_with("hold more weight"));
        let text = excerpt(&body, at, body.len(), 60);
        assert!(text.contains("hold more weight, Ω") && text.chars().count() <= 60);
        assert_eq!(match_start("weighty", "weight", 60), None);
        assert_eq!(
            excerpt("ΩΩΩΩ", 3, 99, 8),
            "ΩΩΩΩ".chars().skip(1).collect::<String>()
        );
    }
}
