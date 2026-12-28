"""Optional installed Marketplace qualification; ordinary host results are immutable inputs."""
import json
import os
from pathlib import Path
import signal
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def marketplace_confinement(host, window, process, confinement, app, web, info):
    policy = confinement.OwnedPolicyEvidence()
    earlier = None

    def stable_renderer():
        nonlocal earlier
        window.assert_target()
        try:
            facts = confinement.observe("appimage", process, app, web, None, policy)
        except (confinement.Unverified, FileNotFoundError, ProcessLookupError):
            earlier = None
            return None
        owner, renderers = facts["owner"], facts["renderers"]
        host.require(owner["pid"] == int(window.owner.name) and owner["startTicks"] == window.ticks
                and bool(renderers), "market-renderer-owner-mismatch")
        window.assert_target()
        same = earlier == facts
        earlier = facts
        return len(renderers) if same else None

    count = host.wait_for(stable_renderer, "market-exact-renderer-confinement-unproved", timeout=10)
    info["rendererConfinement"] = {"status": "verified", "rendererCount": count}


def marketplace_body(host, window, workspace, stage, env, info, checkpoint, prove_renderer,
                     cancelled, qualify_models, market_operate):
    from marketplace_installed import SearchAdmission, verified_models

    host.require(not cancelled(), "market-qualification-canceled")
    checkpoint("market-fresh-deterministic-models")
    local = qualify_models(window, workspace, stage, "appimage", env, checkpoint, host.require, host.wait_for)
    host.require(verified_models(local), "market-fresh-model-preflight-unverified")
    info["localModelPreflight"] = local
    # No native search before the real model probe, current UI route, consent
    # and this exact live renderer all independently passed.
    admission = SearchAdmission(cancelled, prove_renderer, host.require)

    def wait_while_current(probe, reason, timeout=15):
        def checked():
            host.require(not cancelled(), "market-qualification-canceled")
            return probe()
        return host.wait_for(checked, reason, timeout)

    market_operate(window, workspace, env, info, checkpoint, host.require, wait_while_current, admission)
    host.require(admission.started and info.get("metadataSearchSubmitted") is True
            and info.get("modelStoreUntouched") is True and info.get("managedModelPartFilesAbsent") is True and info["stage"] == "market-ui-evidence-complete",
            "market-live-evidence-incomplete")


def inspect_marketplace(host, options, workspace, binding):
    from marketplace_installed import CONTRACT_VERSION, operate as market_operate, ubuntu_26
    from models_installed import operate as qualify_models
    from native_session_supervisor import private_app

    info = {"status": "unverified", "contractVersion": CONTRACT_VERSION,
            "metadataSearchSubmitted": False}
    glib_error = ()
    process = None
    canceled = False

    def cancel(_signal, _frame):
        nonlocal canceled
        canceled = True

    def checkpoint(stage):
        info["stage"] = stage
        host.require(not canceled, "market-qualification-canceled")

    previous = signal.signal(signal.SIGTERM, cancel)
    try:
        checkpoint("market-ordinary-host")
        with Path("/etc/os-release").open(encoding="utf-8") as release:
            contents = release.read(4097)
        host.require(os.geteuid() != 0 and len(contents) <= 4096 and ubuntu_26(contents),
                "market-requires-ordinary-ubuntu-26")
        host.require_private_display(workspace)
        confinement = host.exact_package_support()
        host.require(not any(key in os.environ for key in confinement.SANDBOX_OVERRIDES),
                "market-ordinary-renderer-policy-required")
        checkpoint("market-package-and-capability-bind")
        try:
            def identity():
                item = options.bundle.stat()
                return item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns, item.st_ctime_ns

            exact_archive = identity()
            host.require(confinement.checked_archive(options.bundle) == binding, "market-archive-binding-mismatch")
        except (confinement.Unverified, OSError):
            raise host.Unverified("market-artifact-checksum") from None
        stage = workspace / "package"
        host.require(stage.is_dir() and all(os.environ.get(key) == value and Path(value).is_dir()
                for key, value in host.fixture_environment(stage).items()), "market-private-fixture-mismatch")
        app_directory = stage / "application"
        app_directory.mkdir(mode=0o700)
        try:
            command, env, app, web, commits = confinement.host_launch("appimage", options.bundle, app_directory)
        except confinement.Unverified:
            raise host.Unverified("market-exact-package-unverified") from None
        host.require(commits is None and app != web and identity() == exact_archive,
                "market-exact-package-unverified")
        env.update(host.fixture_environment(stage))
        atspi, glib_error = host.private_atspi(checkpoint)
        info.update(packageSource=options.package_source, artifactSha256=binding,
                    workspace="separate-private-x11-dbus-appimage")
        checkpoint("market-owned-app-launch")
        with private_app(command, env) as process:
            window = host.NativeWindow(atspi, confinement, process, app, checkpoint,
                                  package="appimage", commits=None, evidence=info)

            def prove_renderer():
                checkpoint("market-same-app-renderer-confinement")
                marketplace_confinement(host, window, process, confinement, app, web, info)

            marketplace_body(host, window, workspace, stage, env, info, checkpoint, prove_renderer,
                             lambda: canceled, qualify_models, market_operate)
        checkpoint("market-owned-app-leader-reap")
        host.require(host.app_leader_reaped(process), "market-owned-app-leader-reap-unproved")
        info.update(status="verified", stage="complete")
    except host.Unverified as error:
        info.update(reason=str(error))
    except Exception as error:
        info.update(reason=host.exception_reason(error, glib_error))
    finally:
        if process is not None:
            info["ownedApplicationLeaderReaped"] = host.app_leader_reaped(process)
        if canceled:
            info.update(status="unverified", reason="market-qualification-canceled")
        signal.signal(signal.SIGTERM, previous)
    return info


def amend_report(host, output, original, report):
    # Only the outer launcher can amend its own already committed receipt.
    # Write a sibling then replace; optional interruption cannot truncate it.
    staged = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="ascii", dir=output.parent,
                                         prefix=".rusty-qa-", delete=False) as stream:
            staged = Path(stream.name)
            json.dump(report, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        current = output.lstat()
        host.require((current.st_dev, current.st_ino) == original, "private-host-report-replaced")
        os.replace(staged, output)
        directory = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def owner_marketplace_claim(host, options, env):
    from marketplace_installed import claim_once, owner_event

    event_path = Path(env.get("GITHUB_EVENT_PATH", ""))
    host.require(event_path.is_absolute() and event_path.is_file(), "market-owner-opt-in-missing")
    with event_path.open("rb") as stream:
        raw = stream.read(2 * 1024 * 1024 + 1)
    host.require(len(raw) <= 2 * 1024 * 1024, "market-owner-event-bound")
    try:
        event = json.loads(raw)
    except (ValueError, UnicodeError):
        raise host.Unverified("market-owner-event-invalid") from None
    host.require(owner_event(env, event, options.package_source), "market-owner-opt-in-missing")
    source = host.run(["/usr/bin/git", "-C", HERE.parents[2], "rev-parse", "HEAD"])
    host.require(source == options.package_source, "market-source-checkout-mismatch")
    claim_once(env, host.require)


def marketplace_supplement(host, options, host_report, scope_closed, claim, run_market):
    from marketplace_installed import ARCHIVE_DIGEST, CONTRACT_VERSION, bind_source, selected_source, verified_models

    base = {"status": "notRun", "contractVersion": CONTRACT_VERSION, "metadataSearchSubmitted": False}
    if not selected_source(options.qualify_marketplace_at, options.package_source, options.package, options.mode):
        return {**base, "reason": "market-exact-appimage-opt-in-required"}
    if not scope_closed or host_report.get("ownedApplicationClosed") is not True:
        return {**base, "reason": "market-prior-isolation-cleanup-unproved"}
    if not verified_models(host_report.get("modelLibrary")):
        return {**base, "reason": "market-deterministic-model-preflight-incomplete"}
    digest = host_report.get("artifactSha256")
    if (not isinstance(digest, str) or not ARCHIVE_DIGEST.fullmatch(digest)
            or (host_report.get("package"), host_report.get("mode"), host_report.get("packageSource")) !=
            ("appimage", "same-sha", options.package_source)):
        return {**base, "reason": "market-prior-package-binding-unproved"}
    try:
        claim()
    except host.Unverified as error:
        return {**base, "reason": str(error)}
    except Exception as error:
        return {**base, "reason": host.exception_reason(error)}
    try:
        return run_market(bind_source(options, digest))
    except host.Unverified as error:
        return {**base, "status": "unverified", "reason": str(error)}
    except Exception as error:
        return {**base, "status": "unverified", "reason": host.exception_reason(error)}


def isolated_marketplace(host, options, binding):
    with tempfile.TemporaryDirectory(prefix="rusty-installed-marketplace-") as temp:
        workspace = Path(temp)
        output = workspace / "marketplace.json"
        code, closed = host.native_child(options, workspace, output, binding=binding)
        host.require(output.is_file(), "market-private-supervisor-no-receipt")
        info = host.child_receipt(output, 32768)
    from marketplace_installed import REVISION, VARIANTS, displayed_size, verified_models

    application_closed = host.attest_application_closed(info, closed)
    if not closed:
        info.update(status="unverified", reason="market-private-display-cleanup-unproved")
    elif info.get("status") == "verified":
        renderer = info.get("rendererConfinement")
        pinned = [{"filename": name, "sha256": digest, "displayedSize": displayed_size(size)}
                  for name, size, digest in VARIANTS]
        valid = (code == 0 and info.get("stage") == "complete"
                 and info.get("packageSource") == binding["source"]
                 and info.get("artifactSha256") == binding["artifactSha256"]
                 and application_closed
                 and info.get("metadataSearchSubmitted") is True and info.get("modelStoreUntouched") is True
                 and info.get("managedModelPartFilesAbsent") is True
                 and info.get("exactPublicListing") is True and info.get("pinnedRevision") == REVISION
                 and info.get("observedLicense") == "apache-2.0" and info.get("pinnedBrowseOnlyVariants") == pinned
                 and info.get("testRequestedReviewOrPayload") is False and info.get("testRequestedRuntime") is False
                 and verified_models(info.get("localModelPreflight"))
                 and isinstance(renderer, dict) and renderer.get("status") == "verified"
                 and type(renderer.get("rendererCount")) is int and 1 <= renderer["rendererCount"] <= 16)
        if not valid:
            info.update(status="unverified", reason="market-private-evidence-binding-unproved")
    else:
        info["status"] = "notRun" if info.get("status") == "notRun" else "unverified"
    return info


def pending_receipt():
    from marketplace_installed import CONTRACT_VERSION

    return {"status": "notRun", "contractVersion": CONTRACT_VERSION, "reason": "market-supplement-not-completed"}


def child(host, options, workspace, stream):
    from marketplace_installed import CONTRACT_VERSION, read_binding

    try:
        binding = read_binding(stream, options, host.require)
        info = inspect_marketplace(host, options, workspace, binding)
    except host.Unverified as error:
        info = {"status": "notRun", "contractVersion": CONTRACT_VERSION,
                "metadataSearchSubmitted": False, "reason": str(error)}
    host.write_report(options.output, info)
    return 0 if info["status"] == "verified" else 1


def publish(host, options, report, closed, identity):
    supplement = marketplace_supplement(
        host, options, report, closed, lambda: owner_marketplace_claim(host, options, os.environ),
        lambda binding: isolated_marketplace(host, options, binding),
    )
    try:
        amend_report(host, options.output, identity, {**report, "externalMarketplace": supplement})
    except (OSError, host.Unverified):
        # The original deterministic evidence is already durable. Optional
        # publication IO cannot change the independent host exit code.
        print("Optional Marketplace receipt commit could not be proved.", file=sys.stderr)
