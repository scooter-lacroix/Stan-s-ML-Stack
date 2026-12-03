# Desktop ACL tests

`cargo test --locked -p rusty-stack-desktop-engine` includes the
`windows_acl_policies` Cargo integration target. On Linux it imports the
actual portable descriptor parser and both production policies. The six
tests are not a Windows ACL emulator or a second implementation.

On Windows the integration target runs the public offline model library
against a unique freshly created app-data fixture under the runner's native
LocalAppData. It verifies lazy startup, reading actual inherited ACLs on the
app, store and owned roots, refusal of a non-directory owned root, and
fixture-only cleanup. The runner's actual token and inherited rights are
used with no ACL modifications or privileges requested. This is not a
claim that a hosted runner used a standard (non-elevated) user token.
An incompatible native profile fails the test instead of silently skipping it.

The same Windows engine invocation runs the existing real
`owner_only_stage_keeps_name_until_cleanup_and_publishes_same_open_file` and
`publishes_same_open_folder_never_replacing_an_occupied_folder` unit tests.
Those exercise the application's exact staging policy and handle-bound
publication in owned temporary fixtures, rather than simulating inherited
ACLs. Cross-linking these tests does not show that they ran on Windows.
