use rusty_stack_desktop_engine::window_bounds::fit_axis;
use tauri::{LogicalSize, Manager, PhysicalPosition, PhysicalSize, WebviewWindow};

/// Fit the actual decorated Win32 frame *before* first show, once only.
/// Both outer and client metrics are available on the created, hidden HWND.
pub fn fit(window: &WebviewWindow) -> tauri::Result<()> {
    let monitor = match window.current_monitor()? {
        Some(monitor) => Some(monitor),
        None => window.primary_monitor()?,
    };
    let Some(monitor) = monitor else {
        return Ok(());
    };
    let area = monitor.work_area();
    let inner = window.inner_size()?;
    let outer = window.outer_size()?;
    // A failed position query should not prevent fitting the client area.
    let position = window.outer_position().ok();
    let config = window
        .config()
        .app
        .windows
        .iter()
        .find(|win| win.label == window.label());
    let minimum = LogicalSize::new(
        config.and_then(|win| win.min_width).unwrap_or(0.0),
        config.and_then(|win| win.min_height).unwrap_or(0.0),
    )
    .to_physical::<u32>(monitor.scale_factor());
    let Some(x) = fit_axis(
        area.position.x,
        area.size.width,
        position.map(|p| p.x),
        outer.width,
        inner.width,
        minimum.width,
    ) else {
        return Ok(());
    };
    let Some(y) = fit_axis(
        area.position.y,
        area.size.height,
        position.map(|p| p.y),
        outer.height,
        inner.height,
        minimum.height,
    ) else {
        return Ok(());
    };
    let fitted_min = PhysicalSize::new(x.minimum, y.minimum);
    if fitted_min != minimum {
        window.set_min_size(Some(fitted_min))?;
    }
    let client = PhysicalSize::new(x.client, y.client);
    if client != inner {
        window.set_size(client)?;
    }
    if let (Some(current), Some(left), Some(top)) = (position, x.position, y.position) {
        let fitted = PhysicalPosition::new(left, top);
        if fitted != current {
            window.set_position(fitted)?;
        }
    }
    Ok(())
}
