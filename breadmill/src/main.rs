use breadsearch_shared::{Request, Response};
#[cfg(feature = "legacy")]
mod chunk;
#[cfg(feature = "legacy")]
mod embed;
mod extract;
#[cfg(feature = "legacy")]
mod indexer;
#[cfg(feature = "legacy")]
mod legacy;
mod lite;
#[cfg(feature = "legacy")]
mod model;
mod power;
#[cfg(feature = "semantic")]
mod runtime;
#[cfg(feature = "legacy")]
mod serve;
#[cfg(feature = "legacy")]
mod store;
#[cfg(feature = "legacy")]
mod sync_ext;
fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let command = args.first().map(String::as_str);
    #[cfg(feature = "semantic")]
    if command == Some("__bge") {
        return lite::encoder::run();
    }
    if command == Some("__extract") {
        return lite::scan::extract_child();
    }
    let config = breadsearch_shared::Config::load();
    #[cfg(feature = "legacy")]
    if config.search.engine == "legacy" && command != Some("fetch-bge") {
        legacy::main();
        return Ok(());
    }
    match command {
        Some("--version" | "-V" | "version") => println!("breadmill {}", env!("CARGO_PKG_VERSION")),
        Some("status") => cli_status(),
        Some("query") if args.len() > 1 => cli_query(&args[1..].join(" ")),
        Some("--fetch-model" | "fetch-model" | "fetch-bge") => {
            #[cfg(feature = "semantic")]
            lite::encoder::fetch()?;
            #[cfg(not(feature = "semantic"))]
            anyhow::bail!("build with --features semantic to fetch BGE");
        }
        None | Some("serve" | "--serve" | "reindex" | "--reindex") => {
            lite::serve(config, matches!(command, Some("reindex" | "--reindex")))?
        }
        _ => anyhow::bail!(
            "usage: breadmill [serve|reindex|fetch-model|query <text>|status|--version]"
        ),
    }
    Ok(())
}
// ---- CLI helpers ------------------------------------------------------------

fn cli_query(query: &str) {
    let req = Request::Query {
        query: query.to_string(),
        limit: 10,
    };
    match breadsearch_shared::send_request(&req) {
        Ok(Response::Hits { hits }) => {
            if hits.is_empty() {
                println!("no results");
            }
            for (i, h) in hits.iter().enumerate() {
                println!(
                    "{:2}. {} ({:.3})\n    {}\n    {}\n",
                    i + 1,
                    h.title,
                    h.score,
                    h.path,
                    h.snippet.lines().next().unwrap_or(""),
                );
            }
        }
        Ok(Response::Error { message }) => eprintln!("error: {}", message),
        Ok(_) => eprintln!("unexpected response"),
        Err(e) => eprintln!("could not reach breadmill: {}", e),
    }
}

fn cli_status() {
    match breadsearch_shared::send_request(&Request::Status) {
        Ok(Response::StatusInfo(s)) => {
            println!("indexed:     {}", s.indexed);
            println!("pending:     {}", s.pending);
            println!("model ready: {}", s.model_ready);
            if let Some(error) = s.model_error {
                println!("model error: {error}");
            }
        }
        Ok(_) => eprintln!("unexpected response"),
        Err(e) => eprintln!("could not reach breadmill: {}", e),
    }
}
