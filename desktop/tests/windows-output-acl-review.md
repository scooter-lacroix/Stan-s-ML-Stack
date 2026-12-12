# Windows output staging: owner-only access and CodeQL review

On head `dcc7cb9`, [GitHub check 143654791410](https://github.com/scooter-lacroix/Stan-s-ML-Stack/runs/143654791410) reported three **Access of invalid pointer** findings in the output-directory ACL check and three **Secure attribute is not set to true** cookie findings in vendored Wry. None of those files existed on the PR base `cb29f70`. This is source review, not a GitHub dismissal.

## Owner-only output staging

The output checker now bounds the successful API response to its actual returned length before parsing it. Microsoft's [GetKernelObjectSecurity contract](https://learn.microsoft.com/en-us/windows/win32/api/securitybaseapi/nf-securitybaseapi-getkernelobjectsecurity) returns a self-relative descriptor. Owner SID, DACL, ACE, and SID subauthority lengths and offsets are checked as byte slices; the checker never dereferences an ACE or ACL pointer. The current token's user SID must also lie entirely inside its owned aligned buffer. It still requires the expected user, a protected DACL and its exact single full-access, inheritable allow ACE. It does not relax the existing nonoverwriting file publication policy, grant other principals access, or change machine policy.

Portable parser fixtures cover valid field order and slack, every truncated prefix, invalid offsets, overlapping fields and departures from the exact owner/ACE policy. Strict Windows cross-compilation and link checks do **not** demonstrate real installed NTFS behavior or a hosted CodeQL result at this revision.

## Third-party cookie observations

The three Wry functions import an existing platform cookie from Soup, WebView2 or WKWebView into a Rust representation, including the platform's observed Secure flag. They neither issue an authentication cookie nor turn off its transport restrictions. Each of these files is byte-identical to the [published Wry 0.58.2 archive](https://crates.io/crates/wry/0.58.2) (crate SHA-256 `a9fadb3ce0a4ec6f7acddf364af8bbf14f5a1e532e5d5eed3b8141cdd3b3a774`). The desktop exposes only local typed commands; none read or set browser cookies. The renderer’s CSP limits connections to native IPC and disallows embedded frames. The native capability itself is local-main-window-only; a CSP connection rule alone would not be a top-level navigation restriction.

Do not relabel observed insecure cookies as secure in the adapter: that would falsify runtime metadata. No query, vendor flag, warning or check was suppressed. A maintainer can assess the three annotations independently; exact-head hosted check status is separate from this explanation.
