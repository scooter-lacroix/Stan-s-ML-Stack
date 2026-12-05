#[path = "build_support/attestation.rs"]
mod attestation;

#[path = "build_support/eval_provenance.rs"]
mod eval_provenance;

fn main() -> std::io::Result<()> {
    attestation::generate()?;
    eval_provenance::generate()
}
