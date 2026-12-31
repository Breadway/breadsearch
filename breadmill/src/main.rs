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
    if wants_legacy(&config.search.engine, &args) {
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
/// The accelerator flags belong to the legacy engine, so passing one selects it. Commands that
/// only talk to the running daemon do not depend on the engine, and query text may look like a flag.
#[cfg(feature = "legacy")]
fn wants_legacy(engine: &str, args: &[String]) -> bool {
    let shared = ["query", "status", "version", "--version", "-V", "fetch-bge"];
    if args.first().is_some_and(|a| shared.contains(&a.as_str())) {
        return false;
    }
    let accelerated = args
        .iter()
        .any(|a| ["--npu", "--rocm", "--cuda", "--openvino"].contains(&a.as_str()));
    engine == "legacy" || accelerated
}

#[cfg(all(test, feature = "legacy"))]
mod tests {
    use super::wants_legacy;

    #[test]
    fn hybrid_is_the_default_and_flags_select_legacy() {
        let engine = breadsearch_shared::Config::default().search.engine;
        let args = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(!wants_legacy(&engine, &args(&[])));
        assert!(!wants_legacy(&engine, &args(&["fetch-model"])));
        assert!(wants_legacy(&engine, &args(&["--rocm"])));
        assert!(wants_legacy(&engine, &args(&["serve", "--npu"])));
        assert!(wants_legacy("legacy", &args(&["fetch-model"])));
        assert!(!wants_legacy("legacy", &args(&["fetch-bge"])));
        for engine in ["hybrid", "legacy"] {
            assert!(!wants_legacy(engine, &args(&["query", "--rocm"])));
            assert!(!wants_legacy(
                engine,
                &args(&["query", "install", "--cuda", "driver"])
            ));
            assert!(!wants_legacy(engine, &args(&["status"])));
        }
    }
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
