use super::*;
use std::os::fd::AsRawFd;

#[tokio::test]
async fn rejected_pidfd_registration_reaps_the_exact_child_before_reporting() {
    let mut runner = Command::new("/bin/sleep");
    runner.arg("30");
    let mut unrelated = Command::new("/bin/sleep")
        .arg("30")
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut witness = None;
    let failure = Group::spawn_with_observer(&mut runner, None, |pid| {
        let handle = pidfd(pid).expect("owned child has stable kernel identity");
        assert!(retainable_child(pid));
        witness = Some(handle);
        // Fault-inject only the platform registration result, after obtaining
        // a genuine owned pidfd. Production termination/reap is untouched.
        Err(io::Error::from_raw_os_error(libc::EIO))
    })
    .await
    .err()
    .expect("an unobserved worker must not be admitted");
    assert!(!failure.cleanup_uncertain);
    assert!(failure.error.to_string().contains("stopped and reaped"));

    let mut info = MaybeUninit::<libc::siginfo_t>::zeroed();
    let handle = witness.unwrap();
    // SAFETY: valid pidfd and writable output, without consuming any child.
    let got = unsafe {
        libc::waitid(
            libc::P_PIDFD,
            handle.as_raw_fd() as libc::id_t,
            info.as_mut_ptr(),
            libc::WEXITED | libc::WNOWAIT | libc::WNOHANG,
        )
    };
    assert_eq!(got, -1, "the verified leader must not still be waitable");
    assert_eq!(
        io::Error::last_os_error().raw_os_error(),
        Some(libc::ECHILD)
    );
    assert!(unrelated.try_wait().unwrap().is_none());
    unrelated.kill().await.unwrap();
}

#[test]
fn process_local_or_missing_identity_is_not_a_retained_child_group() {
    let current = i32::try_from(std::process::id()).unwrap();
    assert!(!retainable_child(current));
    assert!(!retainable_child(0));
    // pgid=0 is the post-signal sentinel, not this app's process group.
    assert_eq!(
        signal_group(0, libc::SIGKILL).unwrap_err().raw_os_error(),
        Some(libc::EINVAL)
    );
}
