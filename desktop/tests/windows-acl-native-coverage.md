# Desktop ACL tests

`cargo test --locked -p rusty-stack-desktop-engine` includes the
`windows_acl_policies` Cargo integration target. On Linux it imports the
actual portable descriptor parser and both production policies. The seven
tests are not a Windows ACL emulator or a second implementation.

On Windows the normal engine invocation runs the public offline library,
real store leases, downloads and NTFS ACL checks in unique, fresh direct
children of the runner's actual Local AppData. Fresh directories get the
TokenUser owner and a protected, inheritable owner-only DACL in the native
create call, not in a later permission rewrite. Pre-existing entries are
checked, never repaired in place. The fresh path is inspected through a live
non-reparse directory handle. Tests verify lazy/no-write listing, explicit
ownership and permissions at each written level, cross-process exclusion,
wrong-type app and owned roots, and fixture-only cleanup. The separate
read-only classification test prints only bounded policy categories for an
ordinary TEMP directory and fresh Local AppData child, not paths or identities.

The hosted runner is elevated. Passing that runner will not by itself qualify
a standard-user desktop, and the model store does not request elevation.

The same Windows engine invocation runs the existing real
`owner_only_stage_keeps_name_until_cleanup_and_publishes_same_open_file` and
`publishes_same_open_folder_never_replacing_an_occupied_folder` unit tests.
Those exercise the application's exact staging policy and handle-bound
publication in owned temporary fixtures, rather than simulating inherited
ACLs. Cross-linking these tests does not show that they ran on Windows.
