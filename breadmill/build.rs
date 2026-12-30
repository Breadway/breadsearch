#[cfg(not(feature = "semantic"))]
fn main() {}
#[cfg(feature = "semantic")]
fn main() {
    bundle::run()
}
#[cfg(feature = "semantic")]
mod bundle {
    include!("bundle.rs");
}
