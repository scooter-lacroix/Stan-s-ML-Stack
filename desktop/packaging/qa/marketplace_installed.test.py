"""Local read contracts only: no installed app, egress or renderer fixture."""
from contextlib import contextmanager, redirect_stderr
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import marketplace_qualification as market_qa
from marketplace_installed import (
    CAPACITY_SUFFIX, CAPACITY_UNKNOWN, QUERY, REVISION, VARIANTS, SearchAdmission, bind_source, capacity_receipt, claim_once,
    displayed_size,
    listed_size_matches, no_model_store, owner_event, private_model_parent, read_binding, selected_source, submit_search,
    ubuntu_26,
)


def require(fact, code):
    if not fact:
        raise RuntimeError(code)
    return fact


class QualificationContract(unittest.TestCase):
    def test_exact_opt_in_is_appimage_only_and_same_source(self):
        sha = "b" * 40
        self.assertTrue(selected_source(sha, sha, "appimage", "same-sha"))
        for bad in (
            (sha, sha, "flatpak", "same-sha"), (sha, sha, "appimage", "combined"),
            ("a" * 40, sha, "appimage", "same-sha"), ("partial", "partial", "appimage", "same-sha"),
        ):
            self.assertFalse(selected_source(*bad))

    def test_only_the_named_ubuntu_release_is_eligible(self):
        self.assertTrue(ubuntu_26('NAME="Ubuntu"\nID=ubuntu\nVERSION_ID="26.04"\n'))
        self.assertFalse(ubuntu_26('ID=ubuntu\nVERSION_ID="24.04"\n'))
        self.assertFalse(ubuntu_26('ID=debian\nVERSION_ID="26.04"\n'))
        self.assertFalse(ubuntu_26('ID=ubuntu\nID=debian\nVERSION_ID="26.04"\n'))

    def test_capacity_is_observed_or_unknown_without_a_gpu_claim(self):
        for prefix, expected in (
            (CAPACITY_UNKNOWN, {"basis": "unavailable", "displayedAmount": None, "unit": None}),
            ("Estimated available host RAM was 9.25 GiB. Cgroup headroom was not included.",
             {"basis": "hostAvailable", "displayedAmount": "9.25", "unit": "GiB"}),
            ("The lower of estimated available host RAM and visible cgroup headroom was 0 B.",
             {"basis": "systemAndProcessLimit", "displayedAmount": "0", "unit": "B"}),
        ):
            self.assertEqual(capacity_receipt(prefix + CAPACITY_SUFFIX), expected)
            self.assertIsNone(capacity_receipt(prefix))
        self.assertIsNone(capacity_receipt("GPU passed." + CAPACITY_SUFFIX))
        self.assertIsNone(capacity_receipt("The smaller of free system RAM and the remaining process allowance was 0 B."
                                           + CAPACITY_SUFFIX))
        self.assertIsNone(capacity_receipt("Estimated available host RAM was -9 GiB. Cgroup headroom was not included."
                                           + CAPACITY_SUFFIX))

    def test_browse_only_row_means_listed_file_size_not_ram_or_download(self):
        q4 = 397_808_192
        self.assertTrue(listed_size_matches("379.4 MiB total listed file size", q4))
        self.assertTrue(listed_size_matches("379.4 MiB (397,808,192 bytes) total listed file size", q4))
        for wrong in (
            "379.4 MiB download",
            "379.4 MiB total listed file size · 967 MiB estimated RAM",
            "379.4 MiB (397,808,193 bytes) total listed file size",
            "379.5 MiB total listed file size",
            "Full listed file size unavailable",
        ):
            self.assertFalse(listed_size_matches(wrong, q4))

    def test_watch_rejects_a_transient_model_root_and_not_unrelated_app_state(self):
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            root = parent / "models-v1"
            receipt = {}
            with self.assertRaisesRegex(ValueError, "^expected external failure$"):
                with no_model_store(parent, require, receipt):
                    (parent / "ordinary-layout-state").touch()
                    raise ValueError("expected external failure")
            self.assertEqual(receipt, {"modelStoreUntouched": True, "managedModelPartFilesAbsent": True})
            unsafe = {}
            with self.assertRaisesRegex(RuntimeError, "^market-model-store-written$"):
                with no_model_store(parent, require, unsafe):
                    root.mkdir()
                    root.rmdir()
            self.assertEqual(unsafe, {})
            self.assertFalse(root.exists())
            root.mkdir()
            with self.assertRaisesRegex(RuntimeError, "^market-model-store-already-exists$"):
                with no_model_store(parent, require):
                    pass


def local_models(**changes):
    return {"schema": 1, "status": "verified", "menu": "owned-native-input",
            "storageScope": "private-native-linux-xdg-data", "expectedStoreReadRefused": True,
            "recoveredEmptyCount": 0, "storeCreatedOnRead": False, "marketplace": "form-present-no-search-submitted",
            "modelDownload": False, "selectedWslTested": False, "inference": False, **changes}


class MarketplaceOrchestration(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location(
            "host_operations", Path(__file__).with_name("host-installed-operations.py")
        )
        self.host = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = self.host
        self.addCleanup(sys.modules.pop, spec.name, None)
        spec.loader.exec_module(self.host)
        self.source = "a" * 40
        self.artifact = "b" * 64
        self.options = SimpleNamespace(package="appimage", mode="same-sha", package_source=self.source,
                                       companion_source=self.source, qualify_marketplace_at=self.source)
        self.red_host = {**self.host.receipt(self.options), "stage": "named-review-2",
                         "reason": "expected-owned-control", "ownedApplicationClosed": True, "ownedApplicationLeaderReaped": True,
                         "artifactSha256": self.artifact, "modelLibrary": local_models()}

    def body(self, info, validate, market, *, renderer=lambda: None, canceled=lambda: False):
        market_qa.marketplace_body(
            self.host, None, None, None, {}, info, lambda stage: info.update(stage=stage),
            renderer, canceled, validate, market,
        )

    def test_named_red_allows_an_isolated_qualified_market_but_stays_red(self):
        order = []

        def run_market(binding):
            self.assertEqual(binding, bind_source(self.options, self.artifact))
            info = {}

            def validate(*_args):
                order.append("fresh-model")
                return local_models()

            def renderer():
                order.append("owned-sandbox")

            def market(_win, _work, _env, receipt, _checkpoint, _require, _wait, admit):
                order.append("route-and-no-consent")
                admit()
                order.append("only-search")
                receipt.update(stage="market-ui-evidence-complete", metadataSearchSubmitted=True,
                               modelStoreUntouched=True, managedModelPartFilesAbsent=True)

            self.body(info, validate, market, renderer=renderer)
            return {**info, "status": "verified"}

        market = market_qa.marketplace_supplement(
            self.host, self.options, self.red_host, True, lambda: order.append("claimed-once"), run_market,
        )
        self.assertEqual(order, ["claimed-once", "fresh-model", "route-and-no-consent", "owned-sandbox", "only-search"])
        self.assertEqual(market["status"], "verified")
        self.assertEqual(self.red_host["status"], "unverified")
        self.assertEqual(self.red_host["stage"], "named-review-2")

    def test_real_outer_main_deletes_named_scope_before_opening_fresh_optional_scope(self):
        prior = []
        order = []

        def fake_child(options, workspace, output, *, binding=None):
            if binding is None:
                prior.append(workspace)
                marker = workspace / "host-only-marker"
                marker.touch()
                output.write_text(json.dumps(self.red_host))
                order.append("named-red")
                return 1, True
            during = json.loads(report.read_text())
            self.assertEqual((during["status"], during["stage"]), ("unverified", "named-review-2"))
            self.assertEqual(during["externalMarketplace"]["status"], "notRun")
            self.assertEqual(len(prior), 1)
            self.assertFalse(prior[0].exists())
            self.assertNotEqual(prior[0], workspace)
            self.assertEqual(binding, bind_source(options, self.artifact))
            self.assertFalse((workspace / "host-only-marker").exists())
            order.append("independent-market")
            output.write_text(json.dumps({"status": "unverified", "reason": "market-external-search-unavailable",
                                         "metadataSearchSubmitted": True}))
            return 1, True

        with tempfile.TemporaryDirectory() as root:
            work = Path(root)
            bundle, cli, report = (work / name for name in ("fixture.AppImage", "fixture-cli", "receipt.json"))
            bundle.touch()
            cli.touch()
            argv = ["host-installed-operations.py", "appimage", str(bundle), str(cli), "2" * 64, str(report),
                    "--package-source", self.source, "--qualify-marketplace-at", self.source, "--qualify-models"]
            with (patch.object(sys, "argv", argv), patch.object(self.host.os, "geteuid", return_value=1001),
                  patch.object(self.host, "native_child", fake_child),
                  patch.object(market_qa, "owner_marketplace_claim", side_effect=lambda *_args: order.append("approved"))):
                self.assertEqual(self.host.main(), 1)
            value = json.loads(report.read_text())
        self.assertEqual(order, ["named-red", "approved", "independent-market"])
        self.assertEqual((value["status"], value["stage"]), ("unverified", "named-review-2"))
        self.assertTrue(value["externalMarketplace"]["metadataSearchSubmitted"])
        self.assertEqual(value["externalMarketplace"]["reason"], "market-external-search-unavailable")

    def test_supplement_cancel_does_not_erase_the_durable_host_report(self):
        with tempfile.TemporaryDirectory() as root:
            work = Path(root)
            bundle, cli, report = (work / name for name in ("fixture.AppImage", "fixture-cli", "receipt.json"))
            bundle.touch()
            cli.touch()
            argv = ["host-installed-operations.py", "appimage", str(bundle), str(cli), "2" * 64, str(report),
                    "--package-source", self.source, "--qualify-marketplace-at", self.source, "--qualify-models"]

            def host_only(_options, _workspace, output):
                output.write_text(json.dumps(self.red_host))
                return 1, True

            with (patch.object(sys, "argv", argv), patch.object(self.host.os, "geteuid", return_value=1001),
                  patch.object(self.host, "native_child", host_only),
                  patch.object(market_qa, "owner_marketplace_claim"),
                  patch.object(market_qa, "isolated_marketplace", side_effect=KeyboardInterrupt)):
                with self.assertRaises(KeyboardInterrupt):
                    self.host.main()
            kept = json.loads(report.read_text())
        self.assertEqual((kept["status"], kept["stage"]), ("unverified", "named-review-2"))
        self.assertEqual(kept["externalMarketplace"]["reason"], "market-supplement-not-completed")

    def test_optional_receipt_commit_failure_never_changes_deterministic_exit(self):
        with tempfile.TemporaryDirectory() as root:
            work = Path(root)
            bundle, cli, report = (work / name for name in ("fixture.AppImage", "fixture-cli", "receipt.json"))
            bundle.touch()
            cli.touch()
            argv = ["host-installed-operations.py", "appimage", str(bundle), str(cli), "2" * 64, str(report),
                    "--package-source", self.source, "--qualify-marketplace-at", self.source, "--qualify-models"]

            def host_only(_options, _workspace, output):
                output.write_text(json.dumps(self.red_host | {"status": "verified", "stage": "complete", "reason": None}))
                return 0, True

            with (patch.object(sys, "argv", argv), patch.object(self.host.os, "geteuid", return_value=1001),
                  patch.object(self.host, "native_child", host_only), patch.object(market_qa, "owner_marketplace_claim"),
                  patch.object(market_qa, "isolated_marketplace", return_value={"status": "unverified"}),
                  patch.object(market_qa, "amend_report", side_effect=OSError("private detail")),
                  redirect_stderr(io.StringIO()) as notes):
                self.assertEqual(self.host.main(), 0)
            value = json.loads(report.read_text())
        self.assertEqual(value["status"], "verified")
        self.assertEqual(value["externalMarketplace"]["status"], "notRun")
        self.assertEqual(notes.getvalue(), "Optional Marketplace receipt commit could not be proved.\n")

    def test_real_native_window_constructor_reached_by_fresh_market_boot(self):
        clazz = self.host.NativeWindow
        process = Mock()
        process.poll.return_value = None

        @contextmanager
        def private_app(_command, _env):
            try:
                yield process
            finally:
                process.returncode = -15

        with tempfile.TemporaryDirectory() as root:
            workspace = Path(root)
            env = self.host.session_environment(self.options, workspace, market=True)
            self.options.bundle = workspace / "fixture.AppImage"
            self.options.bundle.touch()
            fake = SimpleNamespace(Unverified=RuntimeError, SANDBOX_OVERRIDES=(),
                checked_archive=lambda _bundle: self.artifact,
                host_launch=lambda *_args: ([], {}, (1, 11), (1, 12), None),
                generation=lambda _owner: "1", bounded=lambda _path: "", fields=lambda _data: {"NSpid": "123"})
            with (patch.dict(self.host.os.environ, env, clear=True),
                  patch("marketplace_installed.ubuntu_26", return_value=True),
                  patch("native_session_supervisor.private_app", private_app),
                  patch.object(self.host, "require_private_display"),
                  patch.object(self.host, "exact_package_support", return_value=fake),
                  patch.object(self.host, "private_atspi", return_value=(object(), ())),
                  patch.object(clazz, "find_owned_process", return_value=Path("/proc/123")),
                  patch.object(clazz, "find_window", return_value="321"),
                  patch.object(clazz, "assert_window_owner"), patch.object(clazz, "x"),
                  patch.object(clazz, "geometry", return_value=(16, 16, 1600, 1000)),
                  patch.object(clazz, "focused", return_value=True),
                  patch.object(clazz, "find_application", return_value=object()),
                  patch("models_installed.operate", side_effect=self.host.Unverified("test-stop-before-real-model")) as model):
                info = market_qa.inspect_marketplace(self.host, self.options, workspace, self.artifact)
        model.assert_called_once()
        real_window = model.call_args.args[0]
        self.assertIs(type(real_window), clazz)
        self.assertIsNone(real_window.commits)
        self.assertEqual(real_window.package, "appimage")
        self.assertEqual(info["reason"], "test-stop-before-real-model")
        self.assertFalse(info["metadataSearchSubmitted"])
        self.assertTrue(info["ownedApplicationLeaderReaped"])
        self.assertNotIn("ownedApplicationClosed", info)

    def test_only_parent_may_attest_closure_and_no_truthy_leader_substitute(self):
        for leader, closed, expected in ((True, True, True), (True, False, False), (1, True, False),
                                         (False, True, False), (None, True, False)):
            with self.subTest(leader=leader, closed=closed):
                raw = {"ownedApplicationLeaderReaped": leader, "ownedApplicationClosed": True}
                self.assertIs(self.host.attest_application_closed(raw, closed), expected)
                self.assertEqual(raw.get("ownedApplicationClosed") is True, expected)

    def test_market_cancel_during_native_scroll_does_not_issue_x_input(self):
        window = self.host.NativeWindow.__new__(self.host.NativeWindow)
        window.assert_target = Mock()
        window.geometry = Mock(return_value=(0, 0, 800, 600))
        window.x = Mock()
        window.atspi = SimpleNamespace(Role=Mock(), StateType=Mock(), ScrollType=Mock(), CoordType=Mock())
        search = Mock()
        component = search.get_component_iface.return_value
        component.get_extents.return_value = SimpleNamespace(x=10, y=10, width=30, height=30)
        canceled = False

        def scroll(_mode):
            nonlocal canceled
            canceled = True

        component.scroll_to.side_effect = scroll
        attest, report, checkpoint = Mock(), {}, Mock()
        admission = SearchAdmission(lambda: canceled, attest, require)
        with self.assertRaisesRegex(RuntimeError, "^market-qualification-canceled$"):
            submit_search(window, search, Mock(), Mock(), report, checkpoint, require, admission)
        component.scroll_to.assert_called_once()
        window.x.assert_not_called()
        attest.assert_not_called()
        checkpoint.assert_not_called()
        self.assertFalse(admission.started)
        self.assertNotIn("metadataSearchAttempted", report)
        self.assertNotIn("metadataSearchSubmitted", report)

    def test_final_market_click_requires_current_query_and_target_after_confinement(self):
        window = self.host.NativeWindow.__new__(self.host.NativeWindow)
        window.assert_target = Mock()
        window.geometry = Mock(return_value=(0, 0, 800, 600))
        window.x = Mock()
        window.atspi = SimpleNamespace(Role=Mock(), StateType=Mock(), ScrollType=Mock(),
                                        CoordType=Mock(), Text=Mock())
        search, field, heading = Mock(), Mock(), Mock()
        component = search.get_component_iface.return_value
        component.get_extents.return_value = SimpleNamespace(x=10, y=10, width=30, height=30)
        field.get_text_iface.return_value.get_character_count.return_value = len(QUERY)
        window.atspi.Text.get_text.return_value = QUERY
        current = {"Find models": search, "Search models": field, "Model marketplace": heading}
        window.find_control = Mock(side_effect=lambda name, _roles: current[name])
        window.owned_nodes = Mock(return_value=(heading, search, field))

        def changed():
            current["Find models"] = Mock()  # same name is no substitute for this exact live target

        declined = SearchAdmission(lambda: False, changed, require)
        with self.assertRaisesRegex(RuntimeError, "^market-reviewed-query-no-longer-current$"):
            submit_search(window, search, field, heading, {}, Mock(), require, declined)
        window.x.assert_not_called()
        self.assertFalse(declined.started)

        current["Find models"] = search
        accepted = SearchAdmission(lambda: False, Mock(), require)
        evidence = {}
        submit_search(window, search, field, heading, evidence, Mock(), require, accepted)
        window.x.assert_called_once_with("mousemove", "25", "25", "click", "1")
        self.assertEqual(evidence, {"metadataSearchAttempted": True, "metadataSearchSubmitted": True})

    def test_parent_refuses_missing_model_wrong_source_flatpak_and_lingering_fixture(self):
        for changes, closed, mode, expected in (
            ({"modelLibrary": local_models(status="unverified")}, True, "appimage", "market-deterministic-model-preflight-incomplete"),
            ({"modelLibrary": None}, True, "appimage", "market-deterministic-model-preflight-incomplete"),
            ({"modelLibrary": local_models(recoveredEmptyCount=False)}, True, "appimage", "market-deterministic-model-preflight-incomplete"),
            ({"packageSource": "c" * 40}, True, "appimage", "market-prior-package-binding-unproved"),
            ({}, True, "flatpak", "market-exact-appimage-opt-in-required"),
            ({"ownedApplicationClosed": False}, True, "appimage", "market-prior-isolation-cleanup-unproved"),
            ({}, False, "appimage", "market-prior-isolation-cleanup-unproved"),
        ):
            with self.subTest(changes=changes, closed=closed, mode=mode):
                options = SimpleNamespace(**{**vars(self.options), "package": mode})
                with patch.object(market_qa, "isolated_marketplace") as dispatch, patch.object(market_qa, "owner_marketplace_claim") as claim:
                    observed = market_qa.marketplace_supplement(self.host, options, self.red_host | changes, closed, claim, dispatch)
                self.assertEqual(observed["status"], "notRun")
                self.assertEqual(observed["reason"], expected)
                self.assertIs(observed["metadataSearchSubmitted"], False)
                claim.assert_not_called()
                dispatch.assert_not_called()

    def test_fresh_local_model_or_renderer_failure_cannot_trigger_search(self):
        def dispatch(*args):
            args[-1]()
            accepted.append("egress")
        accepted = []
        for local, expected, renderer_ok in ((local_models(storeCreatedOnRead=True), "market-fresh-model-preflight-unverified", True),
                (local_models(), "market-exact-renderer-confinement-unproved", False)):
            with self.subTest(expected=expected):
                def renderer():
                    self.host.require(renderer_ok, "market-exact-renderer-confinement-unproved")

                with self.assertRaisesRegex(self.host.Unverified, f"^{expected}$"):
                    self.body({}, lambda *_args: local, dispatch, renderer=renderer)
        self.assertEqual(accepted, [])

    def test_connector_failure_stays_unverified_without_a_second_call(self):
        observed = []
        def failed(binding):
            self.assertEqual(binding["source"], self.source)
            observed.append("one-connector-attempt")
            raise self.host.Unverified("market-external-search-unavailable")
        report = market_qa.marketplace_supplement(self.host, self.options, self.red_host, True, lambda: None, failed)
        self.assertEqual(observed, ["one-connector-attempt"])
        self.assertEqual(report["status"], "unverified")
        self.assertEqual(report["reason"], "market-external-search-unavailable")
        self.assertEqual(self.red_host["status"], "unverified")

    def test_exact_source_capability_binding_rejects_forged_overlong_or_partial(self):
        value = bind_source(self.options, self.artifact)
        self.assertEqual(read_binding(io.BytesIO(json.dumps(value).encode()), self.options, require), self.artifact)
        for wrong in (value | {"schema": True}, value | {"source": "c" * 40}, value | {"purpose": "download"},
                      value | {"artifactSha256": "b" * 63}, value | {"extra": None}, {}):
            with self.assertRaisesRegex(RuntimeError, "^market-parent-binding-invalid$"):
                read_binding(io.BytesIO(json.dumps(wrong).encode()), self.options, require)
        for raw in (b"", b"{", b"x" * 513):
            with self.assertRaisesRegex(RuntimeError, "^market-parent-binding-invalid$"):
                read_binding(io.BytesIO(raw), self.options, require)

    def test_owner_event_requires_live_exact_same_repo_owner_attempt_and_markers(self):
        head = "c" * 40
        env = {"GITHUB_ACTIONS": "true", "GITHUB_EVENT_NAME": "pull_request", "GITHUB_RUN_ATTEMPT": "1",
               "GITHUB_SHA": self.source, "GITHUB_REPOSITORY_OWNER": "owner", "GITHUB_REPOSITORY": "owner/repo",
               "GITHUB_ACTOR": "owner", "GITHUB_TRIGGERING_ACTOR": "owner"}
        body = (f"Qualify installed host operations at {head}.\r\n"
                f"Qualify public Marketplace metadata without weights at {head}.\r\n\r\nReview details.")
        repo = {"full_name": "owner/repo", "owner": {"login": "owner"}}
        pull = {"head": {"sha": head, "repo": repo}, "base": {"repo": repo}, "user": {"login": "owner"}, "body": body}
        event = {"action": "synchronize", "pull_request": pull, "sender": {"login": "owner"}, "repository": repo}
        self.assertTrue(owner_event(env, event, self.source))
        self.assertFalse(owner_event(env, event, head))
        for change in ({"GITHUB_RUN_ATTEMPT": "2"}, {"GITHUB_ACTOR": "other"}, {"GITHUB_TRIGGERING_ACTOR": "other"}):
            self.assertFalse(owner_event(env | change, event, self.source))
        for change in ({"action": "opened"}, {"sender": {"login": "other"}}, {"repository": {"full_name": "other/repo"}}):
            self.assertFalse(owner_event(env, event | change, self.source))
        for modified in (pull | {"user": {"login": "other"}}, pull | {"body": body.replace(head, "d" * 40)},
                         pull | {"head": pull["head"] | {"repo": {"full_name": "fork/repo"}}},
                         pull | {"body": "> " + body.replace("\r\n", "\r\n> ")},
                         pull | {"body": "    " + body.replace("\r\n", "\r\n    ")},
                         pull | {"body": "```txt\n" + body + "\n```"},
                         pull | {"body": "~~~\n" + body + "\n~~~"},
                         pull | {"body": "<!--\n" + body + "\n-->"},
                         pull | {"body": body + "\n\n    " + body.splitlines()[1]},
                         pull | {"body": "Title\n\n" + body},
                         pull | {"body": body.replace("\r\n\r\n", "\r\n")},
                         pull | {"body": "\n".join([body.splitlines()[1], body.splitlines()[0], "", "Review details."])}):
            self.assertFalse(owner_event(env, event | {"pull_request": modified}, self.source))

    def test_claim_cannot_repeat_with_new_output_or_existing_redirect(self):
        with tempfile.TemporaryDirectory() as root:
            env = {"RUNNER_TEMP": root, "GITHUB_RUN_ID": "123"}
            claim_once(env, require)
            with self.assertRaisesRegex(RuntimeError, "^market-owner-opt-in-already-consumed$"):
                claim_once(env, require)
            marker = Path(root) / "rusty-marketplace-claim-456"
            marker.symlink_to(Path(root) / "outside")
            with self.assertRaisesRegex(RuntimeError, "^market-owner-opt-in-already-consumed$"):
                claim_once(env | {"GITHUB_RUN_ID": "456"}, require)
            self.assertFalse((Path(root) / "outside").exists())

    def test_cancel_before_or_during_confinement_admits_no_search_and_no_replay(self):
        attempted = []
        for stop_during in (False, True):
            canceled = not stop_during

            def renderer():
                nonlocal canceled
                canceled = True

            guard = SearchAdmission(lambda: canceled, renderer, require)
            with self.assertRaisesRegex(RuntimeError, "^market-qualification-canceled$"):
                guard()
                attempted.append("egress")
            self.assertFalse(guard.started)
        guard = SearchAdmission(lambda: False, lambda: None, require)
        guard()
        with self.assertRaisesRegex(RuntimeError, "^market-search-already-admitted$"):
            guard()
        self.assertEqual(attempted, [])

    def test_optional_market_scope_contains_no_companion_wrapper_or_host_data(self):
        with tempfile.TemporaryDirectory() as root:
            work = Path(root)
            env = self.host.session_environment(self.options, work, market=True)
            self.assertEqual(set(env) & {"HTTP_PROXY", "HF_TOKEN", "GITHUB_TOKEN", "DISPLAY", "DBUS_SESSION_BUS_ADDRESS"}, set())
            self.assertEqual(Path(env["XDG_DATA_HOME"]), work / "data")
            self.assertEqual(list(Path(env["HOME"]).iterdir()), [])
            self.assertEqual(list(Path(env["CARGO_HOME"]).iterdir()), [])

    def test_exact_appimage_launch_data_scope_not_the_supervisors_home(self):
        # Exercise the actual package launcher to catch its fresh XDG rebind.
        # Only the external extract subprocess is replaced, and writes fake
        # zero-byte executables; none is run and no package/network is needed.
        confinement = self.host.exact_package_support()
        with tempfile.TemporaryDirectory() as root:
            workspace = Path(root)
            home = workspace / "package/application"
            home.mkdir(parents=True)
            outer = workspace / "data"
            outer.mkdir()

            def extract(_args, *, cwd, **_kwargs):
                appdir = cwd / "squashfs-root"
                for name in ("usr/bin/" + confinement.APP_EXE, "webkit-processes/" + confinement.WEB_EXE, "AppRun"):
                    file = appdir / name
                    file.parent.mkdir(parents=True, exist_ok=True)
                    file.touch()

            with patch.object(confinement.subprocess, "run", extract):
                _, env, _, _, _ = confinement.host_launch("appimage", workspace / "fixture.AppImage", home)
            self.assertEqual(private_model_parent(workspace, env, require), home / "data" / self.host.APP_ID)
            with self.assertRaisesRegex(RuntimeError, "^market-private-xdg-scope$"):
                private_model_parent(workspace, {"XDG_DATA_HOME": str(outer)}, require)
            self.assertEqual(list(outer.iterdir()), [])

    def test_verified_child_projection_is_bound_to_exact_artifact_and_pin(self):
        value = {"status": "verified", "stage": "complete", "packageSource": self.source,
                 "artifactSha256": self.artifact, "ownedApplicationLeaderReaped": True,
                 "metadataSearchSubmitted": True, "modelStoreUntouched": True, "managedModelPartFilesAbsent": True,
                 "testRequestedReviewOrPayload": False, "testRequestedRuntime": False,
                 "localModelPreflight": local_models(), "rendererConfinement": {"status": "verified", "rendererCount": 1},
                 "exactPublicListing": True, "pinnedRevision": REVISION, "observedLicense": "apache-2.0",
                 "pinnedBrowseOnlyVariants": [{"filename": name, "sha256": digest, "displayedSize": displayed_size(size)}
                                              for name, size, digest in VARIANTS]}

        for changes, code, closed, expected in (
            ({}, 0, True, "verified"),
            ({"artifactSha256": "d" * 64}, 0, True, "unverified"),
            ({"pinnedRevision": "f" * 40}, 0, True, "unverified"),
            ({"rendererConfinement": {"status": "verified", "rendererCount": True}}, 0, True, "unverified"),
            ({"managedModelPartFilesAbsent": False}, 0, True, "unverified"),
            ({"ownedApplicationLeaderReaped": False, "ownedApplicationClosed": True}, 0, True, "unverified"),
            ({}, 1, True, "unverified"),
            ({}, 0, False, "unverified"),
        ):
            with self.subTest(changes=changes, code=code, closed=closed):
                def fake_child(_options, workspace, output, *, binding):
                    self.assertTrue(output.is_relative_to(workspace))
                    self.assertEqual(binding, bind_source(self.options, self.artifact))
                    output.write_text(json.dumps(value | changes))
                    return code, closed
                with patch.object(self.host, "native_child", fake_child):
                    result = market_qa.isolated_marketplace(self.host, self.options, bind_source(self.options, self.artifact))
                self.assertEqual(result["status"], expected)
                self.assertEqual(result.get("ownedApplicationClosed") is True,
                                 closed and changes.get("ownedApplicationLeaderReaped", True))


if __name__ == "__main__":
    unittest.main()
