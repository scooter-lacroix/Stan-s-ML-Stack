# Windows model directory ACL qualification

The private store validates the ACL returned for the same opened, non-reparse
directory handle. It does not edit ACLs on existing directories. A new app-owned directory is created atomically with the current account as owner and a protected inheritable owner-only DACL. The bounded self-relative
descriptor reader is shared with the graphics staging gate. The graphics gate
still requires a protected DACL and its exact single inherited-rights allow
entry; that is not the Models policy.

Models accepts ordinary user-profile inherited file rights when the owner is
the current user and all allow ACEs grant only to that exact user, Local System,
or Built-in Administrators. It rejects other allow trustees, including Users,
Everyone and Creator Owner (even an otherwise limited read grant). A
well-formed ordinary deny can only reduce rights; its order cannot excuse any
untrusted allow. Unknown types, flags and access bits, truncated descriptors,
unrecognized SID shapes, and absent/null DACLs fail closed. This does not
calculate effective privileges; each actual OS open still needs to succeed.
Current token SID address and native returned extent are checked before using
the selected SID bytes; the native creation path passes a pointer only to its
own aligned independent SID copy. Existing model single-hardlink checks remain.

Portable byte fixtures check the two independent policies, actual returned
token length, invalid fields and record boundaries. An offline Windows-target
build checks the Rust/SDK boundary, not installed runtime behavior. Stock
Windows installed qualification should exercise a fresh ordinary per-user
LocalAppData model store and verify the graphics staging path separately.
Managed Windows profiles that grant additional accounts are rejected rather
than assumed private; the application does not attempt to change their ACLs.
