//! Startup retry uses the same process-attested transport as chat and tuning.
use super::{ReadyConnection, ServiceError};
use crate::inference_http::{HttpError, OwnedTransport, ReadyProbe};
use std::time::Duration;
use tokio::time::{self, Instant};

pub(super) async fn wait(
    connection: ReadyConnection,
    deadline: Instant,
) -> Result<Option<u32>, ServiceError> {
    let grant = connection.owned_http_grant()?;
    let mut stop = connection.invalidated();
    let mut retry = Duration::from_millis(120);
    let readiness = async {
        loop {
            let attempt = (Instant::now() + Duration::from_secs(2)).min(deadline);
            match OwnedTransport::check_ready(&grant, &mut stop, attempt).await {
                Ok(ReadyProbe::Ready(observed)) => return Ok(observed),
                Ok(ReadyProbe::Pending) | Err(HttpError::Unavailable | HttpError::Timeout) => {}
                Err(HttpError::Stopped | HttpError::Canceled) => {
                    return Err(ServiceError::Canceled(
                        "The owned inference process stopped during startup.".into(),
                    ))
                }
                Err(error) => return Err(ServiceError::Failed(error.detail().into())),
            }
            time::sleep(retry).await;
            retry = (retry * 2).min(Duration::from_secs(1));
        }
    };
    time::timeout_at(deadline, readiness).await.map_err(|_| {
        ServiceError::Failed(
            "The inference server did not finish model loading and private API verification within three minutes.".into()
        )
    })?
}
