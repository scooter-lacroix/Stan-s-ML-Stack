use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    env, fs,
    io::{self, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

const OPT_IN: &str = "RUSTY_AMD_NR_INTERNAL_DIR";
const HEADER: &str =
    "rusty-amd-nr-internal\t0.3.4.2-port.1\tf1fbfac5846987aae5adbf41a980aea82006a11d";
const EXE: &str = "rusty-amd-nr-stage.exe";
const NOTICE: &str = "AMDNR_NOTICE.txt";
const NOTICE_DIGEST: &str = "39498858245d939339f0774c6495ba1cca09e7c0d5437e9b36b64da56146c311";
const CREDIT: &str = "AMDNR by 3zwr1 - https://github.com/3zwr1/AMD-NR---OptiScaler";
const SECTION_5: &str = "5. What this notice does NOT cover\n----------------------------------\n";
const SECTION_6: &str = "\n\n6. Source code\n--------------\n";
const NORMAL_BUILD: &str =
    "const ASSETS: &[Asset] = &[];\nconst AMD_NR_RENDERER_CREDITS: Option<&'static str> = None;\n";
const TOP: &[&str] = &[NOTICE, "COPYING", "README.md", "provenance.json", EXE];
const SOURCE: &[&str] = &[
    "components/amd-nr/AMDNR_NOTICE.txt",
    "components/amd-nr/CMakeLists.txt",
    "components/amd-nr/COPYING",
    "components/amd-nr/README.md",
    "components/amd-nr/provenance.json",
    "components/amd-nr/src/direct3d.cpp",
    "components/amd-nr/src/main.cpp",
    "components/amd-nr/src/pfm.cpp",
    "components/amd-nr/src/pfm.hpp",
    "components/amd-nr/src/residual.cpp",
    "components/amd-nr/src/residual.hpp",
    "components/amd-nr/src/residual-hlsl.hpp",
    "components/amd-nr/src/stage.cpp",
    "components/amd-nr/src/stage.hpp",
    "components/amd-nr/src/temporal-file.cpp",
    "components/amd-nr/src/temporal-file.hpp",
    "components/amd-nr/src/temporal-hlsl.hpp",
    "components/amd-nr/src/temporal.cpp",
    "components/amd-nr/src/temporal.hpp",
    "packaging/amd-nr-windows.ps1",
    "packaging/qa/amd-nr-stage-ci.ps1",
    "packaging/qa/amd-nr-stage.test.py",
    "packaging/qa/amd-nr-temporal.test.py",
];

pub fn generate() -> io::Result<()> {
    println!("cargo:rerun-if-env-changed={OPT_IN}");
    let out = env::var_os("OUT_DIR")
        .map(PathBuf::from)
        .ok_or_else(|| invalid("missing OUT_DIR"))?;
    let source = match env::var_os(OPT_IN) {
        None => NORMAL_BUILD.into(),
        Some(root) => read_attestation(Path::new(&root))?,
    };
    fs::write(out.join("amd_nr_internal_assets.rs"), source)
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn read_attestation(root: &Path) -> io::Result<String> {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows")
        || env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("x86_64")
        || env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("msvc")
        || env::var("HOST").as_deref() != Ok("x86_64-pc-windows-msvc")
    {
        return Err(invalid(
            "AMDNR internal resources require a native Windows x64 MSVC build",
        ));
    }
    let desktop = PathBuf::from(
        env::var_os("CARGO_MANIFEST_DIR").ok_or_else(|| invalid("missing manifest directory"))?,
    )
    .parent()
    .ok_or_else(|| invalid("missing desktop source root"))?
    .to_path_buf();
    let staging = desktop.join("target/amd-nr-internal");
    let expected = staging.join("payload");
    if !root.is_absolute() || root.canonicalize()? != expected.canonicalize()? {
        return Err(invalid(
            "AMDNR resource is not in the private owner-held staging path",
        ));
    }

    let lock_file = staging.join("payload.lock");
    println!("cargo:rerun-if-changed={}", lock_file.display());
    let meta = fs::symlink_metadata(&lock_file)?;
    if !meta.is_file() || redirected(&meta) {
        return Err(invalid(
            "private resource attestation is not an ordinary file",
        ));
    }
    let mut lock = String::new();
    fs::File::open(&lock_file)?
        .take(32 * 1024 + 1)
        .read_to_string(&mut lock)?;
    if lock.len() > 32 * 1024 {
        return Err(invalid("resource attestation is too large"));
    }
    let mut lines = lock.lines();
    if lines.next() != Some(HEADER) {
        return Err(invalid(
            "resource attestation revision does not match this desktop",
        ));
    }
    let mut expected_paths = BTreeMap::new();
    for name in TOP {
        let counterpart = (*name != EXE).then(|| desktop.join("components/amd-nr").join(name));
        expected_paths.insert((*name).to_string(), counterpart);
    }
    for path in SOURCE {
        expected_paths.insert(format!("source/desktop/{path}"), Some(desktop.join(path)));
    }
    let mut generated = String::from("const ASSETS: &[Asset] = &[\n");
    let mut credits = None;
    let observed = collect_paths(root, root)?;
    if observed.len() != expected_paths.len()
        || !observed
            .iter()
            .all(|path| expected_paths.contains_key(path))
    {
        return Err(invalid(
            "private resource payload contains a missing or unapproved file",
        ));
    }
    for line in lines {
        let parts: Vec<_> = line.split('\t').collect();
        let [name, bytes, digest] = parts[..] else {
            return Err(invalid("resource attestation contains malformed record"));
        };
        let counterpart = expected_paths
            .remove(name)
            .ok_or_else(|| invalid("unexpected or duplicated resource attestation name"))?;
        let bytes: u64 = bytes
            .parse()
            .map_err(|_| invalid("invalid resource size"))?;
        let digest = parse_digest(digest)?;
        let resource = root.join(name);
        let content = match size_hash(&resource, bytes)? {
            Some(content) if content == digest => content,
            _ => return Err(invalid("staged private resource bytes changed after QA")),
        };
        if name == EXE {
            validate_pe(&resource)?;
        }
        if name == NOTICE {
            credits = Some(read_notice(&resource, bytes, content)?);
        }
        if let Some(source) = counterpart {
            println!("cargo:rerun-if-changed={}", source.display());
            if size_hash(&source, bytes)? != Some(content) {
                return Err(invalid(
                    "private resource corresponding source does not match this build",
                ));
            }
        }
        println!("cargo:rerun-if-changed={}", resource.display());
        generated.push_str(&format!(
            "    Asset {{ relative: {name:?}, bytes: {bytes}, digest: {digest:?} }},\n"
        ));
    }
    if !expected_paths.is_empty() {
        return Err(invalid("resource attestation is incomplete"));
    }
    generated.push_str("];\n");
    let credits = credits.ok_or_else(|| invalid("private AMDNR renderer credits are missing"))?;
    generated.push_str(&format!(
        "const AMD_NR_RENDERER_CREDITS: Option<&'static str> = Some({credits:?});\n"
    ));
    Ok(generated)
}

fn read_notice(path: &Path, length: u64, expected: [u8; 32]) -> io::Result<String> {
    if length > 32 * 1024 {
        return Err(invalid("private AMDNR notice is too large"));
    }
    let mut bytes = Vec::new();
    fs::File::open(path)?
        .take(length + 1)
        .read_to_end(&mut bytes)?;
    let observed: [u8; 32] = Sha256::digest(&bytes).into();
    if bytes.len() as u64 != length || observed != expected {
        return Err(invalid("private AMDNR notice changed during attestation"));
    }
    renderer_credits(&bytes)
}

fn renderer_credits(bytes: &[u8]) -> io::Result<String> {
    // Windows checkouts can differ only in the byte representation of a
    // newline. Pin the complete upstream LF notice, not a mutable summary.
    let canonical = std::str::from_utf8(bytes)
        .map_err(|_| invalid("private AMDNR notice is not UTF-8"))?
        .replace("\r\n", "\n");
    let canonical_hash: [u8; 32] = Sha256::digest(canonical.as_bytes()).into();
    if canonical_hash != parse_digest(NOTICE_DIGEST)? {
        return Err(invalid(
            "private AMDNR notice does not match pinned upstream attribution",
        ));
    }
    if canonical
        .lines()
        .filter(|line| line.trim() == CREDIT)
        .count()
        != 1
    {
        return Err(invalid(
            "private AMDNR notice lacks its exact original author credit",
        ));
    }
    let (_, section) = canonical
        .split_once(&format!("\n\n{SECTION_5}"))
        .ok_or_else(|| invalid("private AMDNR notice lacks its section 5 heading"))?;
    let (body, _) = section
        .split_once(SECTION_6)
        .ok_or_else(|| invalid("private AMDNR notice lacks the exact end of section 5"))?;
    Ok(format!(
        "{CREDIT}\n\nOriginal upstream credits, reproduced from the pinned AMDNR notice. This is a modified standalone port, not the original AMDNR release.\n\n{SECTION_5}{body}\n\nTemporal residual common-scalar fit: hhkbble (as credited in the original shader).\n\nNo proprietary code or model weights are included, and no proprietary or trademark rights are granted by this port. The accompanying open-source license and notice still apply."
    ))
}

fn validate_pe(path: &Path) -> io::Result<()> {
    let mut file = fs::File::open(path)?;
    let mut dos = [0u8; 64];
    file.read_exact(&mut dos)?;
    let offset = u32::from_le_bytes(dos[60..64].try_into().expect("four bytes"));
    if dos[..2] != *b"MZ" || !(64..=1024 * 1024).contains(&offset) {
        return Err(invalid(
            "private payload is not a native Windows PE executable",
        ));
    }
    file.seek(SeekFrom::Start(offset.into()))?;
    let mut pe = [0u8; 26];
    file.read_exact(&mut pe)?;
    let characteristics = u16::from_le_bytes([pe[22], pe[23]]);
    if pe[..4] != *b"PE\0\0"
        || pe[4..6] != [0x64, 0x86]
        || pe[24..26] != [0x0b, 0x02]
        || characteristics & 0x2002 != 0x0002
    {
        return Err(invalid(
            "private payload has the wrong native x64 Windows image type",
        ));
    }
    Ok(())
}

fn size_hash(path: &Path, length: u64) -> io::Result<Option<[u8; 32]>> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.is_file() || redirected(&meta) || length == 0 || meta.len() != length {
        return Ok(None);
    }
    let mut input = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 32 * 1024];
    let mut counted = 0u64;
    loop {
        let size = input.read(&mut buffer)?;
        if size == 0 {
            break;
        }
        counted += size as u64;
        if counted > length {
            return Ok(None);
        }
        hasher.update(&buffer[..size]);
    }
    Ok((counted == length).then(|| hasher.finalize().into()))
}

fn parse_digest(value: &str) -> io::Result<[u8; 32]> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(invalid("invalid resource digest"));
    }
    let mut out = [0u8; 32];
    for (index, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16)
            .map_err(|_| invalid("invalid resource digest"))?;
    }
    Ok(out)
}

fn redirected(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        meta.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    {
        meta.is_symlink()
    }
}

fn collect_paths(root: &Path, start: &Path) -> io::Result<Vec<String>> {
    let mut pending = vec![start.to_path_buf()];
    let mut paths = Vec::new();
    let mut count = 0usize;
    while let Some(dir) = pending.pop() {
        if redirected(&fs::symlink_metadata(&dir)?) {
            return Err(invalid("private resource directory cannot be redirected"));
        }
        for child in fs::read_dir(&dir)? {
            count += 1;
            if count > 128 {
                return Err(invalid("unexpected private staging tree size"));
            }
            let child = child?;
            let path = child.path();
            let meta = fs::symlink_metadata(&path)?;
            if redirected(&meta) {
                return Err(invalid("private resource cannot be redirected"));
            }
            if meta.is_dir() {
                pending.push(path);
            } else if meta.is_file() {
                let name = path
                    .strip_prefix(root)
                    .ok()
                    .and_then(Path::to_str)
                    .ok_or_else(|| invalid("unexpected resource path encoding"))?;
                paths.push(name.replace('\\', "/"));
            } else {
                return Err(invalid("unexpected resource file type"));
            }
        }
    }
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;
    const UPSTREAM: &str = include_str!("../../components/amd-nr/AMDNR_NOTICE.txt");

    #[test]
    fn credits_reproduce_the_entire_exact_section_without_the_next_section() {
        let canonical = UPSTREAM.replace("\r\n", "\n");
        let start = canonical
            .find("5. What this notice does NOT cover\n")
            .unwrap();
        let end = canonical.find("\n\n6. Source code\n").unwrap();
        let original = &canonical[start..end];
        let credits = renderer_credits(UPSTREAM.as_bytes()).unwrap();
        assert!(credits.starts_with(CREDIT));
        assert!(credits.contains(original));
        assert_eq!(credits.matches(original).count(), 1);
        assert!(!credits.contains("6. Source code"));
        assert!(credits.contains("modified standalone port"));
        assert!(credits.contains("hhkbble"));
        assert!(credits.contains("No proprietary code or model weights"));
        assert_eq!(
            renderer_credits(canonical.replace('\n', "\r\n").as_bytes()).unwrap(),
            credits
        );
    }

    #[test]
    fn corrupted_or_truncated_attribution_and_unscoped_build_text_are_rejected() {
        assert!(renderer_credits(UPSTREAM.replace("Nukem9", "Other").as_bytes()).is_err());
        assert!(renderer_credits(&UPSTREAM.as_bytes()[..UPSTREAM.len() - 48]).is_err());
        assert!(NORMAL_BUILD.contains("AMD_NR_RENDERER_CREDITS: Option<&'static str> = None"));
        assert!(!NORMAL_BUILD.contains("3zwr1"));
    }
}
