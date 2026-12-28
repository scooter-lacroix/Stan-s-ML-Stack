//! One-time initial window fitting. Coordinates, sizes and the minimum supplied
//! here are all physical pixels on the same monitor. No resize observer or loop.
#[derive(Debug, PartialEq, Eq)]
pub struct Axis {
    pub client: u32,
    pub minimum: u32,
    pub position: Option<i32>,
}

/// Fit the decorated outer window in one dimension, without guessing the size
/// of a taskbar, title bar, resize border, or shadow. A compositor that does
/// not expose a global position can still use the fitted client and minimum.
pub fn fit_axis(
    work_start: i32,
    work_size: u32,
    position: Option<i32>,
    outer: u32,
    inner: u32,
    minimum: u32,
) -> Option<Axis> {
    if inner == 0 || outer < inner {
        return None;
    }
    let decoration = outer - inner;
    let available = work_size.checked_sub(decoration).filter(|&size| size > 0)?;
    let minimum = minimum.min(available);
    let client = inner.clamp(minimum, available);
    let slack = available - client;
    // Virtual desktops can have negative origins, including a taskbar above
    // the primary. Summing unsigned sizes directly into i32 can overflow.
    let start = i64::from(work_start);
    let last_start = start + i64::from(slack);
    let position = position.map(|pos| i64::from(pos).clamp(start, last_start) as i32);
    Some(Axis {
        client,
        minimum,
        position,
    })
}

#[cfg(test)]
mod tests {
    use super::{fit_axis, Axis};

    #[test]
    fn fits_reported_windows_runner_including_its_measured_frame() {
        assert_eq!(
            fit_axis(0, 1024, Some(0), 1044, 1028, 600),
            Some(Axis {
                client: 1008,
                minimum: 600,
                position: Some(0)
            })
        );
        assert_eq!(
            fit_axis(0, 720, Some(0), 788, 749, 480),
            Some(Axis {
                client: 681,
                minimum: 480,
                position: Some(0)
            })
        );
    }

    #[test]
    fn preserves_a_normal_already_centered_window() {
        assert_eq!(
            fit_axis(0, 1920, Some(362), 1196, 1180, 600),
            Some(Axis {
                client: 1180,
                minimum: 600,
                position: Some(362)
            })
        );
    }

    #[test]
    fn uses_negative_monitor_origin_and_taskbar_offset() {
        assert_eq!(
            fit_axis(-1920, 1920, Some(-410), 1200, 1180, 750),
            Some(Axis {
                client: 1180,
                minimum: 750,
                position: Some(-1200)
            })
        );
        assert_eq!(
            fit_axis(73, 720, Some(0), 650, 601, 600),
            Some(Axis {
                client: 601,
                minimum: 600,
                position: Some(73)
            })
        );
    }

    #[test]
    fn adapts_an_oversized_fractional_dpi_minimum_without_needing_global_position() {
        // 600 logical pixels at scale 1.25 => 750px minimum, not 600px.
        assert_eq!(
            fit_axis(-640, 640, None, 800, 780, 750),
            Some(Axis {
                client: 620,
                minimum: 620,
                position: None
            })
        );
    }

    #[test]
    fn avoids_bogus_unrealized_sizes_and_impossible_frames() {
        assert!(fit_axis(0, 1024, None, 0, 0, 500).is_none());
        assert!(fit_axis(0, 1024, None, 10, 12, 500).is_none());
        assert!(fit_axis(0, 39, None, 788, 749, 480).is_none());
    }

    #[test]
    fn wide_virtual_coordinates_do_not_wrap() {
        let axis = fit_axis(i32::MAX - 4, u32::MAX, Some(i32::MAX - 1), 400, 400, 1).unwrap();
        assert_eq!(axis.position, Some(i32::MAX - 1));
    }
}
