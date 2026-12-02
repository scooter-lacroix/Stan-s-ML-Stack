#[path = "build_support/attestation.rs"]
mod attestation;

fn main() -> std::io::Result<()> {
    attestation::generate()
}
