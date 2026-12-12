use super::{
    hub::{artifact_leaf, checked_header, transport, Hub},
    storage::*,
    wire::*,
};
use std::{
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

const WINDOW: u64 = 32 * 1024 * 1024;
pub(crate) fn canceled() -> ModelError {
    err("cancelled","The model download was stopped. A provable private partial can be resumed after a new review.")
}
fn is_canceled(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Acquire) {
        Err(canceled())
    } else {
        Ok(())
    }
}
fn response_err() -> ModelError {
    err(
        "rangeNotVerified",
        "The server did not prove the expected exact byte range and continued file identity.",
    )
}

struct RangeRequest<'a> {
    first: u64,
    last: u64,
    total: u64,
    etag: Option<&'a str>,
}
#[derive(Debug, PartialEq, Eq)]
struct Transfer {
    first: u64,
    count: u64,
    tag: Option<String>,
}
fn assess_response(
    req: &RangeRequest<'_>,
    status: u16,
    encoding: Option<&str>,
    range: Option<&str>,
    len: Option<&str>,
    tag: Option<&str>,
) -> Result<Transfer> {
    if encoding.is_some_and(|e| e != "identity") {
        return Err(response_err());
    }
    let (first, count) = match status {
        206 => {
            let expected = format!("bytes {}-{}/{}", req.first, req.last, req.total);
            if range != Some(expected.as_str())
                || req.etag.is_some_and(|required| tag != Some(required))
            {
                return Err(response_err());
            }
            (req.first, req.last - req.first + 1)
        }
        // A server may legally ignore range/If-Range. Restart only if the
        // entire reviewed object fits our bounded response window.
        200 if range.is_none() && req.total <= WINDOW => (0, req.total),
        _ => return Err(response_err()),
    };
    if len.is_some_and(|n| n.parse::<u64>() != Ok(count)) {
        return Err(response_err());
    }
    let tag = tag.filter(|value| strong_etag(value)).map(str::to_owned);
    if first + count < req.total && tag.is_none() {
        return Err(response_err());
    }
    Ok(Transfer { first, count, tag })
}

type Progress<'a> = dyn Fn(DownloadProgress) -> bool + 'a;
struct Activity<'a> {
    plan: &'a DownloadPlan,
    cancel: &'a AtomicBool,
    notify: &'a Progress<'a>,
    prior: u64,
    resumed: u64,
    last: Instant,
}
impl Activity<'_> {
    fn emit(&mut self, stage: DownloadStage, here: u64, force: bool) -> Result<()> {
        is_canceled(self.cancel)?;
        if !force && self.last.elapsed() < Duration::from_millis(160) {
            return Ok(());
        }
        self.last = Instant::now();
        let accepted = (self.notify)(DownloadProgress {
            review_id: self.plan.review_id.clone(),
            stage,
            bytes: self.prior + here,
            total_bytes: self.plan.variant.bytes,
            resumed_bytes: self.resumed,
        });
        if !accepted {
            self.cancel.store(true, Ordering::Release);
            return Err(canceled());
        }
        Ok(())
    }
}

pub(crate) trait ArtifactSource {
    fn fetch(
        &self,
        model: &OwnedModel,
        file: &ModelFile,
        first: u64,
        last: u64,
        tag: Option<&str>,
    ) -> Result<ureq::http::Response<ureq::Body>>;
}
impl ArtifactSource for Hub {
    fn fetch(
        &self,
        model: &OwnedModel,
        file: &ModelFile,
        first: u64,
        last: u64,
        tag: Option<&str>,
    ) -> Result<ureq::http::Response<ureq::Body>> {
        Hub::fetch(self, model, file, first, last, tag)
    }
}
fn fetch_part(
    hub: &impl ArtifactSource,
    model: &OwnedModel,
    planned: &ModelFile,
    stage: &Path,
    index: usize,
    activity: &mut Activity<'_>,
) -> Result<()> {
    let destination = stage.join(artifact_leaf(&planned.name));
    let part = stage.join(part_name(index));
    if plain_size(&destination)?.is_some() {
        verify_file(
            regular_open(&destination, false, false)?,
            planned,
            index,
            model.variant.files.len(),
            || activity.cancel.load(Ordering::Acquire),
        )?;
        activity.resumed += planned.bytes;
        activity.emit(DownloadStage::Verifying, planned.bytes, true)?;
        return Ok(());
    }
    let mut offset = plain_size(&part)?.unwrap_or_default();
    let mut etag = read_resume(stage, index)?;
    if offset > planned.bytes || (offset < planned.bytes && etag.is_none()) {
        remove_owned_file(&part)?;
        write_resume(stage, index, None)?;
        offset = 0;
    }
    if offset == planned.bytes {
        activity.resumed += offset;
    }
    let mut first_reply = true;
    while offset < planned.bytes {
        is_canceled(activity.cancel)?;
        let last = (offset + WINDOW - 1).min(planned.bytes - 1);
        let validator = etag.as_deref().filter(|_| offset > 0);
        let response = hub.fetch(model, planned, offset, last, validator)?;
        is_canceled(activity.cancel)?;
        let transfer = assess_response(
            &RangeRequest {
                first: offset,
                last,
                total: planned.bytes,
                etag: validator,
            },
            response.status().as_u16(),
            checked_header(&response, "content-encoding")?,
            checked_header(&response, "content-range")?,
            checked_header(&response, "content-length")?,
            checked_header(&response, "etag")?,
        )?;
        if first_reply {
            activity.resumed += transfer.first;
            first_reply = false;
        }
        let mut writer = regular_open(&part, true, true)?;
        if transfer.first == 0 {
            // Truncate and sync before replacing the tag, so old bytes can
            // never be presented as a prefix of the new validator after a crash.
            writer.set_len(0).map_err(|_| storage_err())?;
            writer.sync_data().map_err(|_| storage_err())?;
            write_resume(stage, index, transfer.tag.as_deref())?;
        } else if writer.metadata().map_err(|_| storage_err())?.len() != transfer.first {
            return Err(storage_err());
        }
        writer
            .seek(SeekFrom::Start(transfer.first))
            .map_err(|_| storage_err())?;
        offset = transfer.first;
        let mut reader = response.into_body().into_reader();
        let mut buffer = vec![0u8; 128 * 1024];
        let mut remaining = transfer.count;
        activity.emit(DownloadStage::Downloading, offset, true)?;
        while remaining > 0 {
            is_canceled(activity.cancel)?;
            let cap = remaining.min(buffer.len() as u64) as usize;
            let count = reader.read(&mut buffer[..cap]).map_err(|_| transport())?;
            if count == 0 {
                return Err(transport());
            }
            writer
                .write_all(&buffer[..count])
                .map_err(|_| storage_err())?;
            offset += count as u64;
            remaining -= count as u64;
            activity.emit(DownloadStage::Downloading, offset, false)?;
        }
        is_canceled(activity.cancel)?;
        if reader.read(&mut buffer[..1]).map_err(|_| transport())? != 0 {
            writer.set_len(transfer.first).map_err(|_| storage_err())?;
            return Err(response_err());
        }
        writer.sync_data().map_err(|_| storage_err())?;
        etag = transfer.tag;
    }
    activity.emit(DownloadStage::Verifying, planned.bytes, true)?;
    let check = verify_file(
        regular_open(&part, false, false)?,
        planned,
        index,
        model.variant.files.len(),
        || activity.cancel.load(Ordering::Acquire),
    );
    if let Err(e) = check {
        if matches!(e.code, "integrity" | "format") {
            remove_owned_file(&part)?;
            write_resume(stage, index, None)?;
        }
        return Err(e);
    }
    drop(check);
    no_replace(&part, &destination)?;
    write_resume(stage, index, None)?;
    Ok(())
}

pub(crate) fn execute(
    store: &Storage,
    hub: &impl ArtifactSource,
    plan: DownloadPlan,
    cancel: &AtomicBool,
    notify: &Progress<'_>,
) -> Result<OwnedModel> {
    is_canceled(cancel)?;
    let _lease = store.lease()?;
    let model = OwnedModel {
        handle: plan.variant.id.handle(),
        repo: plan.repo.clone(),
        revision: plan.revision.clone(),
        license: plan.license.clone(),
        variant: plan.variant.clone(),
        integrity: Integrity::Verified,
        storage_scope: StorageScope::current(),
    };
    let (free, need, _, already) = store.prepare(&model)?;
    if free < need {
        return Err(err("diskSpace","The managed location does not have enough available disk space for this exact download."));
    }
    let mut activity = Activity {
        plan: &plan,
        cancel,
        notify,
        prior: 0,
        resumed: 0,
        last: Instant::now(),
    };
    if already {
        // Another instance can publish these exact files after the review.
        // No bytes were transferred by this job, but reuse still needs a
        // fresh integrity check that observes its actual cancellation flag.
        activity.emit(DownloadStage::Verifying, 0, true)?;
        return store
            .resolve_cancelable(&model.handle, || cancel.load(Ordering::Acquire))
            .map(|verified| verified.receipt().clone())
            .map_err(|error| {
                if error.code == "verifyCancelled" {
                    canceled()
                } else {
                    error
                }
            });
    }
    let stage = store.stage(&model.handle);
    owned_dir(&stage)?;
    for (index, file) in model.variant.files.iter().enumerate() {
        fetch_part(hub, &model, file, &stage, index, &mut activity)?;
        activity.prior += file.bytes;
    }
    is_canceled(cancel)?;
    store.publish(&stage, &model)?;
    // Publication is already committed. A closed listener cannot undo it.
    let _ = activity.emit(DownloadStage::Complete, 0, true);
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_range_and_identity_are_required() {
        let req = RangeRequest {
            first: 8,
            last: 12,
            total: 19,
            etag: Some("\"keep\""),
        };
        let ok =
            |range, len, tag| assess_response(&req, 206, None, Some(range), Some(len), Some(tag));
        assert_eq!(ok("bytes 8-12/19", "5", "\"keep\"").unwrap().first, 8);
        for (range, len, tag) in [
            ("bytes 7-12/19", "5", "\"keep\""),
            ("bytes 8-12/20", "5", "\"keep\""),
            ("bytes 8-12/19", "6", "\"keep\""),
            ("bytes 8-12/19", "5", "\"changed\""),
            ("bytes 8-12/19", "5", "W/\"keep\""),
        ] {
            assert!(ok(range, len, tag).is_err());
        }
        assert_eq!(
            assess_response(&req, 200, None, None, Some("19"), Some("\"changed\""))
                .unwrap()
                .first,
            0
        );
        assert!(assess_response(&req, 200, Some("gzip"), None, Some("19"), None).is_err());
    }
}
