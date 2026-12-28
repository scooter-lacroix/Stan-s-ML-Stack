use super::wire::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, io::Read, time::Duration};
use ureq::{
    http::{header, Response, Uri},
    Agent, Body,
};

const ORIGIN: &str = "https://huggingface.co";
const PAGE: usize = 30;
const MAX_TREE: usize = 2_000;
const MAX_VARIANTS: usize = 128;
const MAX_BYTES: u64 = 512 * 1024 * 1024 * 1024;
const MAX_SHARDS: usize = 64;
const META_LIMIT: u64 = 3 * 1024 * 1024;

pub(crate) fn lower_hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(text, "{byte:02x}").expect("writing to String");
    }
    text
}
pub(crate) fn digest(bytes: &[u8]) -> String {
    lower_hex(&Sha256::digest(bytes))
}

fn safe_atom(name: &str, max: usize) -> bool {
    let reserved = name
        .split('.')
        .next()
        .unwrap_or_default()
        .to_ascii_uppercase();
    !name.is_empty()
        && name.len() <= max
        && !name.starts_with('.')
        && !name.ends_with('.')
        && !name.contains("..")
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'-' | b'_'))
        && !matches!(
            reserved.as_str(),
            "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
        )
        && !(reserved.len() == 4
            && (reserved.starts_with("COM") || reserved.starts_with("LPT"))
            && reserved.as_bytes()[3].is_ascii_digit())
}
pub(crate) fn repo_ok(name: &str) -> bool {
    name.split_once('/')
        .is_some_and(|(author, repo)| safe_atom(author, 96) && safe_atom(repo, 96))
}
pub(crate) fn artifact_ok(name: &str) -> bool {
    name.len() <= 240
        && name.split('/').count() <= 5
        && name.split('/').all(|s| safe_atom(s, 128))
        && name.ends_with(".gguf")
}
fn filename(path: &str) -> &str {
    path.rsplit('/').next().expect("nonempty iterator")
}
pub(crate) fn artifact_leaf(path: &str) -> &str {
    filename(path)
}

pub(crate) fn publisher(repo: &str) -> Publisher {
    match repo.split('/').next() {
        Some("unsloth") => Publisher::Unsloth,
        Some("bartowski") => Publisher::Bartowski,
        _ => Publisher::Other,
    }
}

pub(crate) fn downloadable_license(value: &str) -> bool {
    matches!(
        value,
        "apache-2.0" | "mit" | "bsd-2-clause" | "bsd-3-clause" | "cc0-1.0"
    )
}

fn encoded(s: &str) -> String {
    use std::fmt::Write;
    let mut result = String::new();
    for ch in s.bytes() {
        if ch.is_ascii_alphanumeric() || matches!(ch, b'-' | b'_' | b'.' | b'~') {
            result.push(char::from(ch));
        } else {
            write!(result, "%{ch:02X}").expect("writing to String");
        }
    }
    result
}

#[derive(Clone)]
pub(crate) struct Hub {
    meta: Agent,
    data: Agent,
}
impl Hub {
    pub(crate) fn new() -> Self {
        fn agent(global: Duration) -> Agent {
            Agent::new_with_config(Hub::agent_config(
                global,
                #[cfg(all(test, target_os = "linux"))]
                None,
            ))
        }
        Self {
            meta: agent(Duration::from_secs(15)),
            data: agent(Duration::from_secs(1200)),
        }
    }

    fn agent_config(
        global: Duration,
        #[cfg(all(test, target_os = "linux"))] fixture_root: Option<
            ureq::tls::Certificate<'static>,
        >,
    ) -> ureq::config::Config {
        let builder = Agent::config_builder()
            .https_only(true)
            .proxy(None)
            .max_redirects(0)
            .http_status_as_error(false)
            .timeout_connect(Some(Duration::from_secs(6)))
            .timeout_recv_response(Some(Duration::from_secs(6)))
            .timeout_recv_body(Some(Duration::from_secs(25)))
            .timeout_global(Some(global));
        #[cfg(all(test, target_os = "linux"))]
        let builder = match fixture_root {
            Some(root) => builder.tls_config(
                ureq::tls::TlsConfig::builder()
                    .root_certs(ureq::tls::RootCerts::new_with_certs(&[root]))
                    .build(),
            ),
            None => builder,
        };
        builder.build()
    }

    #[cfg(all(test, target_os = "linux"))]
    pub(super) fn fixture(
        resolver: impl ureq::unversioned::resolver::Resolver + Clone,
        fixture_root: Option<ureq::tls::Certificate<'static>>,
    ) -> Self {
        use ureq::unversioned::transport::DefaultConnector;
        let agent = |duration, resolver| {
            Agent::with_parts(
                Self::agent_config(duration, fixture_root.clone()),
                DefaultConnector::default(),
                resolver,
            )
        };
        Self {
            meta: agent(Duration::from_secs(15), resolver.clone()),
            data: agent(Duration::from_secs(1200), resolver),
        }
    }

    fn json<T: serde::de::DeserializeOwned>(&self, suffix: &str) -> Result<(T, bool)> {
        let response = self
            .meta
            .get(format!("{ORIGIN}{suffix}"))
            .header(header::ACCEPT_ENCODING, "identity")
            .call()
            .map_err(|_| transport())?;
        let response = require_ok(response)?;
        let more = response.headers().contains_key(header::LINK);
        let mut content = Vec::new();
        response
            .into_body()
            .into_reader()
            .take(META_LIMIT + 1)
            .read_to_end(&mut content)
            .map_err(|_| transport())?;
        if content.len() as u64 > META_LIMIT {
            return Err(err(
                "metadataTooLarge",
                "Hugging Face metadata exceeded the application’s bounded response size.",
            ));
        }
        let content = serde_json::from_slice(&content).map_err(|_| {
            err(
                "metadata",
                "Hugging Face did not provide usable public model metadata.",
            )
        })?;
        Ok((content, more))
    }
    pub(crate) fn search(&self, request: SearchRequest) -> Result<SearchResults> {
        let query = request.query.trim();
        if query.len() > 96 || query.chars().any(char::is_control) {
            return Err(err(
                "query",
                "Search text must be at most 96 bytes with no control characters.",
            ));
        }
        let author = request
            .publisher
            .author()
            .map(|a| format!("&author={a}"))
            .unwrap_or_default();
        let suffix = format!(
            "/api/models?search={}&limit={PAGE}&full=true{author}",
            encoded(query)
        );
        let (rows, more): (Vec<Info>, bool) = self.json(&suffix)?;
        let truncated = more || rows.len() >= PAGE;
        let items = rows
            .into_iter()
            .take(PAGE)
            .filter_map(|row| {
                let repo = row.id.as_deref()?;
                if !repo_ok(repo)
                    || request
                        .publisher
                        .author()
                        .is_some_and(|name| repo.split('/').next() != Some(name))
                {
                    return None;
                }
                Some(Listing {
                    repo: repo.to_owned(),
                    publisher: publisher(repo),
                    downloads: row.downloads,
                    likes: row.likes,
                    format: row.format(),
                    license: row.license(),
                    access: row.access(),
                })
            })
            .collect();
        Ok(SearchResults { items, truncated })
    }
    pub(crate) fn inspect(&self, repo: &str) -> Result<ModelDetails> {
        if !repo_ok(repo) {
            return Err(err(
                "repo",
                "Enter a Hugging Face model repository as publisher/model.",
            ));
        }
        let (row, _): (Info, bool) = self.json(&format!("/api/models/{repo}"))?;
        let revision = row
            .sha
            .as_ref()
            .filter(|s| hex(s, 40))
            .ok_or_else(|| {
                err(
                    "revision",
                    "Hugging Face did not attest an exact immutable repository revision.",
                )
            })?
            .clone();
        if row.id.as_deref() != Some(repo) {
            return Err(err(
                "repo",
                "The returned model did not have the exact requested repository identity.",
            ));
        }
        let format = row.format();
        let license = row.license();
        let access = row.access();
        let base_model = row
            .card_data
            .as_ref()
            .and_then(|card| {
                let value = card.get("base_model")?;
                value.as_str().or_else(|| {
                    let candidates = value.as_array()?;
                    if candidates.len() == 1 {
                        candidates[0].as_str()
                    } else {
                        None
                    }
                })
            })
            .filter(|name| repo_ok(name))
            .map(str::to_owned);
        let mut truncated = false;
        let mut variants = Vec::new();
        if format == Format::Gguf && access == Access::Public {
            let (tree, more): (Vec<TreeFile>, bool) = self.json(&format!(
                "/api/models/{repo}/tree/{revision}?recursive=true"
            ))?;
            let state = VariantContext {
                repo,
                revision: &revision,
                license: license.as_deref(),
                row: &row,
            };
            (variants, truncated) = variant_page(tree, more, &state);
        }
        Ok(ModelDetails {
            repo: repo.into(),
            revision,
            publisher: publisher(repo),
            license,
            access,
            format,
            base_model,
            variants,
            truncated,
        })
    }
    pub(crate) fn fetch(
        &self,
        model: &OwnedModel,
        file: &ModelFile,
        first: u64,
        last: u64,
        etag: Option<&str>,
    ) -> Result<Response<Body>> {
        let path = format!("/{}/resolve/{}/{}", model.repo, model.revision, file.name);
        let mut uri = format!("{ORIGIN}{path}");
        for _ in 0..=3 {
            let mut request = self
                .data
                .get(&uri)
                .header(header::ACCEPT_ENCODING, "identity")
                .header(header::RANGE, format!("bytes={first}-{last}"));
            if let Some(etag) = etag {
                request = request.header(header::IF_RANGE, etag);
            }
            let response = request.call().map_err(|_| transport())?;
            if matches!(response.status().as_u16(), 301 | 302 | 303 | 307 | 308) {
                if checked_header(&response, "x-linked-size")?
                    .is_some_and(|v| v.parse::<u64>() != Ok(file.bytes))
                    || checked_header(&response, "x-linked-etag")?
                        .is_some_and(|v| v.trim_matches('"') != file.sha256)
                {
                    return Err(err(
                        "identity",
                        "The Hub redirect’s file facts differ from the reviewed identity.",
                    ));
                }
                let next = header_text(&response, "location").ok_or_else(redirect)?;
                uri = checked_redirect(next, &path).ok_or_else(redirect)?;
                continue;
            }
            return match response.status().as_u16() {
                200 | 206 => Ok(response),
                401 | 403 => Err(err(
                    "access",
                    "This file is no longer publicly downloadable without authentication.",
                )),
                429 => Err(err(
                    "rateLimit",
                    "Hugging Face is rate limiting requests. Please try again later.",
                )),
                _ => Err(transport()),
            };
        }
        Err(redirect())
    }
}

pub(crate) fn transport() -> ModelError {
    err(
        "network",
        "The public Hugging Face request did not complete.",
    )
}
fn redirect() -> ModelError {
    err(
        "redirect",
        "Hugging Face requested an unrecognized download location; no data was accepted.",
    )
}
fn require_ok(response: Response<Body>) -> Result<Response<Body>> {
    match response.status().as_u16() {
        200 => Ok(response),
        401 | 403 | 404 => Err(err(
            "access",
            "The requested public Hugging Face model or revision is unavailable.",
        )),
        429 => Err(err(
            "rateLimit",
            "Hugging Face is rate limiting requests. Please try again later.",
        )),
        301 | 302 | 303 | 307 | 308 => Err(redirect()),
        _ => Err(transport()),
    }
}
pub(crate) fn header_text<'a>(response: &'a Response<Body>, name: &str) -> Option<&'a str> {
    let mut values = response.headers().get_all(name).iter();
    let value = values.next()?.to_str().ok()?;
    if values.next().is_none() {
        Some(value)
    } else {
        None
    }
}
pub(crate) fn checked_header<'a>(
    response: &'a Response<Body>,
    name: &str,
) -> Result<Option<&'a str>> {
    match (
        response.headers().contains_key(name),
        header_text(response, name),
    ) {
        (true, None) => Err(err(
            "transport",
            "The download server returned an ambiguous or invalid response header.",
        )),
        (_, value) => Ok(value),
    }
}
fn checked_redirect(raw: &str, checked_hub_path: &str) -> Option<String> {
    if raw.len() > 8_192 || raw.contains(['\\', '#']) || raw.bytes().any(|b| b.is_ascii_control()) {
        return None;
    }
    let normalized = if raw.starts_with('/') && !raw.starts_with("//") {
        format!("{ORIGIN}{raw}")
    } else {
        raw.to_owned()
    };
    let uri: Uri = normalized.parse().ok()?;
    if uri.scheme_str() != Some("https") {
        return None;
    }
    let authority = uri.authority()?.as_str();
    let path = uri.path();
    if authority == "huggingface.co" {
        return (path == checked_hub_path && uri.query().is_none()).then_some(normalized);
    }
    let segments: Vec<_> = path.strip_prefix('/')?.split('/').collect();
    let bridge = matches!(
        authority,
        "cas-bridge.xethub.hf.co"
            | "cas-bridge.xethub-eu.hf.co"
            | "us.aws.cdn.hf.co"
            | "us.gcp.cdn.hf.co"
    );
    let edge = matches!(authority, "cdn-lfs-us-1.hf.co" | "cdn-lfs-eu-1.hf.co");
    let permitted = matches!(segments.as_slice(),[prefix,repo,object] if
        (bridge && matches!(*prefix,"xet-bridge-us"|"xet-bridge-eu") || edge && *prefix=="repos")
            && hex(repo,24) && hex(object,64));
    (permitted && uri.query().is_some_and(|q| !q.is_empty())).then_some(normalized)
}

#[derive(Deserialize)]
struct Info {
    id: Option<String>,
    sha: Option<String>,
    private: Option<bool>,
    gated: Option<serde_json::Value>,
    disabled: Option<bool>,
    #[serde(default)]
    downloads: u64,
    #[serde(default)]
    likes: u64,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(rename = "cardData")]
    card_data: Option<serde_json::Value>,
    gguf: Option<Gguf>,
}
#[derive(Deserialize)]
struct Gguf {
    architecture: Option<String>,
    context_length: Option<u32>,
    total: Option<u64>,
}
fn text(value: &serde_json::Value) -> Option<&str> {
    value.as_str()
}
impl Info {
    fn access(&self) -> Access {
        if self.private != Some(false) || self.disabled == Some(true) {
            return Access::Unverified;
        }
        match &self.gated {
            Some(serde_json::Value::Bool(false)) => Access::Public,
            Some(serde_json::Value::Bool(true)) => Access::Gated,
            Some(serde_json::Value::String(s)) if s == "auto" || s == "manual" => Access::Gated,
            _ => Access::Unverified,
        }
    }
    fn format(&self) -> Format {
        if self.tags.iter().any(|s| s == "gguf") || self.gguf.is_some() {
            Format::Gguf
        } else if self.tags.iter().any(|s| s == "safetensors") {
            Format::Safetensors
        } else {
            Format::Unknown
        }
    }
    fn license(&self) -> Option<String> {
        let license = self
            .card_data
            .as_ref()
            .and_then(|c| text(c.get("license")?))
            .or_else(|| self.tags.iter().find_map(|s| s.strip_prefix("license:")))?;
        safe_atom(license, 64).then(|| license.to_ascii_lowercase())
    }
}

#[derive(Deserialize)]
struct TreeFile {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    size: Option<u64>,
    lfs: Option<Lfs>,
}
#[derive(Deserialize)]
struct Lfs {
    oid: String,
    size: u64,
}

struct VariantContext<'a> {
    repo: &'a str,
    revision: &'a str,
    license: Option<&'a str>,
    row: &'a Info,
}
fn split_shard(path: &str) -> Option<(&str, usize, usize)> {
    let stem = path.strip_suffix(".gguf")?;
    let (before, total) = stem.rsplit_once("-of-")?;
    let (group, part) = before.rsplit_once('-')?;
    if part.len() != 5
        || total.len() != 5
        || !part
            .bytes()
            .chain(total.bytes())
            .all(|b| b.is_ascii_digit())
    {
        return None;
    }
    Some((group, part.parse().ok()?, total.parse().ok()?))
}
fn quantization(label: &str) -> Option<String> {
    let upper = label.to_ascii_uppercase();
    [
        "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_0", "Q4_1", "Q4_K_S", "Q4_K_M", "Q5_0", "Q5_1",
        "Q5_K_S", "Q5_K_M", "Q6_K", "Q8_0", "BF16", "F16", "F32",
    ]
    .into_iter()
    .find(|q| upper.ends_with(q) && upper.as_bytes().get(upper.len() - q.len()).is_some())
    .map(str::to_owned)
}
/// Human-readable source provenance for an already admitted local manifest.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct ModelVariantProvenance {
    repository: String,
    revision: String,
    entry_file: String,
    file_count: u8,
    filename_quantization: Option<String>,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn exact_filename_quantization(entry_file: &str, file_count: u8) -> Option<String> {
    let label = split_shard(entry_file)
        .filter(|(_, part, total)| *part == 1 && *total == usize::from(file_count))
        .map(|(group, _, _)| group)
        .unwrap_or_else(|| entry_file.strip_suffix(".gguf").unwrap_or(entry_file));
    let quant = quantization(label)?;
    // The existing Hub hint accepts any suffix. This stored label needs
    // a separate token; do not interpret Foo-NOTQ4_K_M as Q4_K_M.
    let prefix = label.get(..label.len() - quant.len())?;
    (prefix.is_empty()
        || prefix
            .as_bytes()
            .last()
            .is_some_and(|c| matches!(c, b'-' | b'_' | b'.')))
    .then_some(quant)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl ModelVariantProvenance {
    pub(crate) fn from_owned(model: &OwnedModel) -> Option<Self> {
        // Never use cached quantization/label fields: the manifest hash
        // attests its repository, revision and ordered file identities.
        let entry_file = artifact_leaf(&model.variant.files.first()?.name);
        let file_count = u8::try_from(model.variant.files.len()).ok()?;
        let record = Self {
            repository: model.repo.clone(),
            revision: model.revision.clone(),
            entry_file: entry_file.to_owned(),
            file_count,
            filename_quantization: exact_filename_quantization(entry_file, file_count),
        };
        record.valid().then_some(record)
    }

    pub(crate) fn valid(&self) -> bool {
        repo_ok(&self.repository)
            && hex(&self.revision, 40)
            && !self.entry_file.contains('/')
            && artifact_ok(&self.entry_file)
            && (1..=64).contains(&self.file_count)
            && self.filename_quantization
                == exact_filename_quantization(&self.entry_file, self.file_count)
    }
}

fn variant_page(
    tree: Vec<TreeFile>,
    more: bool,
    ctx: &VariantContext<'_>,
) -> (Vec<ModelVariant>, bool) {
    let partial_tree = more || tree.len() > MAX_TREE;
    let mut groups: BTreeMap<String, Vec<(usize, usize, ModelFile)>> = BTreeMap::new();
    for file in tree.into_iter().take(MAX_TREE) {
        if file.kind != "file"
            || !artifact_ok(&file.path)
            || file.path.to_ascii_lowercase().contains("mmproj")
        {
            continue;
        }
        let (group, index, total) = split_shard(&file.path)
            .map(|(a, b, c)| (a.to_owned(), b, c))
            .unwrap_or_else(|| (file.path.clone(), 1, 1));
        let bytes = file.size.unwrap_or_default();
        let sha256 = file
            .lfs
            .filter(|l| l.size == bytes && hex(&l.oid, 64))
            .map(|l| l.oid)
            .unwrap_or_default();
        groups.entry(group).or_default().push((
            index,
            total,
            ModelFile {
                name: file.path,
                bytes,
                sha256,
            },
        ));
    }
    let truncated = partial_tree || groups.len() > MAX_VARIANTS;
    let variants = groups.into_iter().take(MAX_VARIANTS).map(|(key,mut entries)| {
        entries.sort_by_key(|row|row.0);
        let ordered=entries.len()<=MAX_SHARDS && entries.iter().enumerate().all(|(i,(part,total,_))|*part==i+1 && *total==entries.len());
        let files=entries.into_iter().map(|(_,_,file)|file).collect::<Vec<_>>();
        let bytes=files.iter().try_fold(0u64,|n,f|n.checked_add(f.bytes)).unwrap_or(u64::MAX);
        let metadata=ctx.row.gguf.as_ref();
        let architecture=metadata.and_then(|g|g.architecture.as_ref()).filter(|a|safe_atom(a,36)).cloned();
        let context_length=metadata.and_then(|g|g.context_length).filter(|&c|c>0 && c<=4_000_000);
        let parameters=metadata.and_then(|g|g.total).filter(|&c|c>0);
        let label=filename(key.strip_suffix(".gguf").unwrap_or(&key)).to_owned();
        let reason=if !ordered {Some("The publisher’s shard set is incomplete or ambiguous.")}
            else if bytes==0 || bytes>MAX_BYTES || files.iter().any(|f|f.bytes<24 || !hex(&f.sha256,64)) {Some("An exact supported byte count and SHA-256 are not available for every file.")}
            else if !ctx.license.is_some_and(downloadable_license) {Some("The declared license is not in the managed-download policy. Review the Hub card and base-model terms.")}
            else if architecture.as_deref()!=Some("llama") {Some("This build only manages GGUFs with an attested llama architecture; other formats are browse-only.")}
            else if ctx.row.tags.iter().any(|tag|matches!(tag.as_str(),"image-text-to-text"|"vision"|"audio-text-to-text")) {Some("This version does not manage models requiring a multimodal projector or other companion files.")}
            else {None};
        let id=variant_id(ctx.repo,ctx.revision,ctx.license,&architecture,&files);
        ModelVariant {id,quantization:quantization(&label),label,format:Format::Gguf,bytes,files,
            downloadable:reason.is_none(),reason:reason.map(str::to_owned),architecture,context_length,parameters}
    }).collect();
    (variants, truncated)
}
pub(crate) fn variant_id(
    repo: &str,
    revision: &str,
    license: Option<&str>,
    arch: &Option<String>,
    files: &[ModelFile],
) -> VariantId {
    let key = serde_json::to_vec(&(1u32, repo, revision, license, arch, files))
        .expect("serializable model ID tuple");
    VariantId::from_digest(&digest(&key))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn owned_provenance_uses_bound_filename_instead_of_cached_quant_or_path() {
        let model: OwnedModel = serde_json::from_value(serde_json::json!({
            "handle": format!("gguf-{}", "b".repeat(64)),
            "repo": "example/Model",
            "revision": "c".repeat(40),
            "license": "apache-2.0",
            "integrity": "notChecked",
            "storageScope": "appUserData",
            "variant": {
                "id": format!("variant-{}", "b".repeat(64)),
                "label": "cached label must not be used",
                "format": "gguf",
                "bytes": 48,
                "downloadable": true,
                "quantization": "Q8_0",
                "files": [
                    {"name": "variant-folder/Model-Q4_K_M-00001-of-00002.gguf", "bytes":24, "sha256":"a".repeat(64)},
                    {"name": "variant-folder/Model-Q4_K_M-00002-of-00002.gguf", "bytes":24, "sha256":"d".repeat(64)}
                ],
            },
        })).unwrap();
        let proof = ModelVariantProvenance::from_owned(&model).unwrap();
        assert_eq!(proof.entry_file, "Model-Q4_K_M-00001-of-00002.gguf");
        assert_eq!(proof.file_count, 2);
        assert_eq!(proof.filename_quantization.as_deref(), Some("Q4_K_M"));
        let wire = serde_json::to_string(&proof).unwrap();
        for forbidden in [
            "variant-folder",
            "cached label",
            "Q8_0",
            "license",
            "appUserData",
        ] {
            assert!(!wire.contains(forbidden));
        }
        for file in [
            "Some-NOTQ4_K_M.gguf",
            "Other.gguf",
            "Model-Q4_K_M-00001-of-00003.gguf",
        ] {
            assert_eq!(exact_filename_quantization(file, 2), None);
        }
        assert!(proof.valid());
    }

    #[test]
    fn endpoint_allowlist_and_names() {
        let path = "/unsloth/model/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/safe.gguf";
        assert!(checked_redirect(path, path).is_some());
        let s = format!(
            "/xet-bridge-us/{}/{}?X-Amz-Signature=test",
            "a".repeat(24),
            "b".repeat(64)
        );
        assert!(checked_redirect(&format!("https://us.aws.cdn.hf.co{s}"), path).is_some());
        for origin in [
            "http://us.aws.cdn.hf.co",
            "https://us.aws.cdn.hf.co.example.org",
            "https://us.aws.cdn.hf.co:444",
            "https://user@us.aws.cdn.hf.co",
        ] {
            assert!(checked_redirect(&format!("{origin}{s}"), path).is_none());
        }
        assert!(checked_redirect("https://huggingface.co/settings/tokens", path).is_none());
        for path in [
            "../a.gguf",
            "AUX.gguf",
            "x/COM1/a.gguf",
            "x//a.gguf",
            "d\\a.gguf",
            "foo.gguf:bar",
            "x/%2e%2e/a.gguf",
        ] {
            assert!(!artifact_ok(path));
        }
    }
    #[test]
    fn card_pins_real_lfs_entries_and_rejects_incomplete_splits() {
        let info:Info=serde_json::from_str(r#"{"private":false,"gated":false,"tags":["gguf","license:apache-2.0"],"gguf":{"architecture":"llama"}}"#).unwrap();
        let c = VariantContext {
            repo: "unsloth/model",
            revision: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            license: Some("apache-2.0"),
            row: &info,
        };
        let file = |path: &str| TreeFile {
            kind: "file".into(),
            path: path.into(),
            size: Some(10000),
            lfs: Some(Lfs {
                oid: "a".repeat(64),
                size: 10000,
            }),
        };
        let (valid, truncated) = variant_page(
            vec![
                file("Q4_K_M-00002-of-00002.gguf"),
                file("Q4_K_M-00001-of-00002.gguf"),
            ],
            false,
            &c,
        );
        assert!(!truncated);
        assert!(valid[0].downloadable);
        assert_eq!(valid[0].quantization.as_deref(), Some("Q4_K_M"));
        assert!(valid[0].files[0].name.contains("00001"));
        let (incomplete, _) = variant_page(vec![file("Q4_K_M-00002-of-00002.gguf")], false, &c);
        assert!(!incomplete[0].downloadable);
    }
    #[test]
    fn linked_tree_and_each_local_bound_are_reported_as_partial() {
        let info: Info =
            serde_json::from_str(r#"{"tags":["gguf"],"gguf":{"architecture":"llama"}}"#).unwrap();
        let ctx = VariantContext {
            repo: "unsloth/model",
            revision: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            license: Some("apache-2.0"),
            row: &info,
        };
        let file = |path: String| TreeFile {
            kind: "file".into(),
            path,
            size: Some(1024),
            lfs: Some(Lfs {
                oid: "a".repeat(64),
                size: 1024,
            }),
        };
        let variants = |count| {
            (0..count)
                .rev()
                .map(|index| file(format!("variants/model-{index:03}.gguf")))
                .collect()
        };
        let (linked, partial) = variant_page(variants(1), true, &ctx);
        assert!(partial);
        assert_eq!(linked.len(), 1);

        let (complete, partial) = variant_page(variants(MAX_VARIANTS), false, &ctx);
        assert!(!partial);
        assert_eq!(complete.len(), MAX_VARIANTS);
        let (capped, partial) = variant_page(variants(MAX_VARIANTS + 1), false, &ctx);
        assert!(partial);
        assert!(capped
            .iter()
            .map(|v| &v.id)
            .eq(complete.iter().map(|v| &v.id)));

        let mut tree: Vec<_> = (0..MAX_TREE - 1)
            .map(|_| file("README.md".into()))
            .collect();
        tree.push(file("visible.gguf".into()));
        tree.push(file("not-fetched.gguf".into()));
        let (capped_tree, partial) = variant_page(tree, false, &ctx);
        assert!(partial);
        assert_eq!(capped_tree.len(), 1);
        assert_eq!(capped_tree[0].label, "visible");
    }
}
