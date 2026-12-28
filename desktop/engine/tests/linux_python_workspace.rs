//! Opt-in positive qualification through the unchanged public system-Python
//! policy. A private home never consults or changes the current user's defaults.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
use rusty_stack_desktop_engine::linux_python_workspace as workspace;
use std::{cell::RefCell, fs};
#[test]
fn public_fresh_review_does_not_prepare_or_select_a_destination() {
    let home = tempfile::tempdir().unwrap();
    let reviewed = workspace::review_target(home.path(), &|| false).unwrap();
    let observed = reviewed.facts();
    assert_eq!(observed.destination, "~/.mlstack/envs/desktop-workspace");
    assert!(matches!(
        observed.state,
        workspace::ReviewState::CanPrepare
            | workspace::ReviewState::PythonUnavailable
            | workspace::ReviewState::DestinationUnavailable
            | workspace::ReviewState::Unverified
    ));
    assert_eq!(
        observed.python_version.is_some(),
        observed.state == workspace::ReviewState::CanPrepare
    );
    println!(
        "Public fresh review: {:?}; did not prepare an environment.",
        observed.state
    );
    assert_eq!(fs::read_dir(home.path()).unwrap().count(), 0);
}

#[test]
#[ignore = "requires supported trusted native system CPython and its offline venv/pip seed"]
fn public_review_prepare_and_reopen() {
    let home = tempfile::tempdir().unwrap();
    let workspace = home.path().join(".mlstack/envs/desktop-workspace");
    let neighbor = home.path().join(".mlstack/envs/existing");
    fs::create_dir_all(&neighbor).unwrap();
    fs::write(neighbor.join("sentinel"), b"unchanged").unwrap();
    let reviewed = workspace::review_target(home.path(), &|| false).unwrap();
    assert_eq!(
        reviewed.facts().state,
        workspace::ReviewState::CanPrepare,
        "Host preflight did not admit local preparation; do not claim a positive."
    );
    assert!(!workspace.exists());
    let phases = RefCell::new(Vec::new());
    let result = workspace::prepare_reviewed(home.path(), reviewed, &|| false, &|p| {
        phases.borrow_mut().push(p)
    })
    .unwrap();
    assert_eq!(result, workspace::Outcome::Prepared);
    assert_eq!(
        phases.into_inner(),
        [
            workspace::Progress::CreatingEnvironment,
            workspace::Progress::SeedingPip,
            workspace::Progress::Verifying,
            workspace::Progress::Publishing
        ]
    );
    assert!(workspace.join("bin/python").is_file());
    let again = workspace::review_target(home.path(), &|| false).unwrap();
    assert_eq!(
        again.facts().state,
        workspace::ReviewState::PreviouslyPrepared
    );
    assert_eq!(fs::read(neighbor.join("sentinel")).unwrap(), b"unchanged");
    assert!(!home.path().join(".mlstack/global").exists());
    assert!(!home.path().join(".mlstack_env").exists());
}
